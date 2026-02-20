import json
import os
import time
import boto3
import logging
from typing import Any, Dict, Tuple
from botocore.config import Config

from datadog_lambda.wrapper import datadog_lambda_wrapper
from datadog_lambda.metric import lambda_metric
# REMOVE THIS (it breaks on your current layer):
# from datadog_lambda.correlation_ids import get_correlation_ids

def _log_with_dd_context(message: str, **fields: Any) -> None:
    # Don't depend on datadog_lambda.correlation_ids (not present in some versions).
    # If ddtrace log injection is enabled, Datadog will correlate logs <-> traces automatically.
    log.info("%s %s", message, json.dumps({k: v for k, v in fields.items() if v is not None}))


# Optional tracing (works if ddtrace is included in your Lambda layer)
try:
    from ddtrace import tracer, patch_all  # type: ignore

    # Patches boto3/botocore, requests, etc. Safe to call once per container.
    patch_all()
    _DDTRACE_AVAILABLE = True
except Exception:
    tracer = None  # type: ignore
    _DDTRACE_AVAILABLE = False

# -----------------------------
# Logging (CloudWatch + Datadog)
# -----------------------------
log = logging.getLogger()
log.setLevel(logging.INFO)

# -----------------------------
# Config
# -----------------------------
MODEL_ID = os.environ.get("MODEL_ID", "amazon.nova-lite-v1:0")
AWS_REGION = os.environ.get("AWS_REGION", "us-east-1")

# Reduce retries so one request doesn't become multiple Bedrock calls
BOTO_CFG = Config(retries={"max_attempts": 1, "mode": "standard"})

# Bedrock Runtime (text gen)
brt = boto3.client("bedrock-runtime", region_name=AWS_REGION, config=BOTO_CFG)

# Bedrock Agent Runtime (Knowledge Bases RAG)
agent_rt = boto3.client("bedrock-agent-runtime", region_name=AWS_REGION, config=BOTO_CFG)

# Token/usage guardrails
MAX_PROMPT_CHARS = int(os.environ.get("MAX_PROMPT_CHARS", "6000"))
MAX_OUTPUT_TOKENS = int(os.environ.get("MAX_OUTPUT_TOKENS", "300"))

# Simple per-container rate limiting (helps avoid burst throttling)
MIN_SECONDS_BETWEEN_CALLS = float(os.environ.get("MIN_SECONDS_BETWEEN_CALLS", "1.5"))
_LAST_CALL_TS = 0.0

# Simple in-memory cache for repeated demo prompts
CACHE_TTL_SEC = int(os.environ.get("CACHE_TTL_SEC", "300"))
_CACHE: Dict[str, Dict[str, Any]] = {}

# Knowledge Base (Phase 3 - RAG)
KB_ID = os.environ.get("KB_ID", "")
KB_MODEL_ARN = os.environ.get("KB_MODEL_ARN", "")

# Datadog tags (set by Datadog, but safe defaults)
DD_SERVICE = os.environ.get("DD_SERVICE", "bolt-api")
DD_ENV = os.environ.get("DD_ENV", os.environ.get("ENV", "dev"))
DD_VERSION = os.environ.get("DD_VERSION", os.environ.get("VERSION", "0.0.0"))

# Cold start detection
_COLD_START = True


# -----------------------------
# Prompt templates (Phase 2)
# -----------------------------
PROMPT_TEMPLATES = [
    {
        "id": "incident_summary",
        "title": "Incident Summary",
        "description": "Summarize an incident update clearly for stakeholders.",
        "template": (
            "You are Bolt. Summarize the following incident update for stakeholders in 5-7 bullets. "
            "Include current status, impact, mitigations, and next steps:\n\n{input}"
        ),
    },
    {
        "id": "rca_draft",
        "title": "RCA Draft",
        "description": "Draft a root-cause analysis outline.",
        "template": (
            "You are Bolt. Create an RCA outline with sections: Timeline, Impact, Root Cause, "
            "Contributing Factors, Fix, Preventive Actions. Use the notes below:\n\n{input}"
        ),
    },
    {
        "id": "explain_like_im_5",
        "title": "Explain Simply",
        "description": "Explain the topic in very simple words.",
        "template": "Explain this in simple, non-technical terms with a short example:\n\n{input}",
    },
    {
        "id": "rewrite_professional",
        "title": "Rewrite Professional",
        "description": "Rewrite text to be professional and clear.",
        "template": "Rewrite the following to be professional, concise, and clear:\n\n{input}",
    },
    {
        "id": "summarize",
        "title": "Summarize",
        "description": "Summarize content into key bullets.",
        "template": "Summarize the following into 5 key bullets:\n\n{input}",
    },
]


def render_template(template_id: str, user_input: str) -> str:
    for t in PROMPT_TEMPLATES:
        if t["id"] == template_id:
            return (t.get("template") or "").replace("{input}", user_input or "")
    return user_input or ""


# -----------------------------
# CORS (Lambda-handled)
# -----------------------------
CORS_HEADERS = {
    "content-type": "application/json",
    "access-control-allow-origin": "*",
    "access-control-allow-headers": "content-type,authorization,x-amz-date,x-api-key,x-amz-security-token",
    "access-control-allow-methods": "OPTIONS,GET,POST",
    "access-control-max-age": "86400",
}


def build_response(status_code: int, body: Dict[str, Any]) -> Dict[str, Any]:
    return {"statusCode": status_code, "headers": CORS_HEADERS, "body": json.dumps(body)}


def extract_body(event: Dict[str, Any]) -> Dict[str, Any]:
    body = event.get("body")
    if body is None:
        return {}
    if isinstance(body, str):
        try:
            return json.loads(body)
        except Exception:
            return {}
    if isinstance(body, dict):
        return body
    return {}


def extract_text_from_nova_response(resp_json: Dict[str, Any]) -> str:
    # Common Nova-ish shape: {"output": {"message": {"content": [{"text": "..."}]}}}
    try:
        content = resp_json["output"]["message"]["content"]
        if isinstance(content, list) and content and "text" in content[0]:
            return content[0]["text"]
    except Exception:
        pass
    # Fallback: return full JSON for debugging (may be large)
    return json.dumps(resp_json)


def get_path_method(event: Dict[str, Any]) -> Tuple[str, str]:
    # HTTP API
    method = (event.get("requestContext", {}).get("http", {}).get("method") or "").upper()
    path = event.get("rawPath") or event.get("path") or ""
    # REST API fallback
    if not method:
        method = (event.get("httpMethod") or "").upper()
    return path, method


def compact_text(s: str, max_chars: int = 6000) -> str:
    s = s or ""
    return s if len(s) <= max_chars else s[:max_chars]


def _dd_tags_base(route: str, method: str) -> str:
    # Tags string format "k:v,k2:v2"
    # Keep it low-cardinality: no request_id, no user prompt, no raw path params.
    return ",".join(
        [
            f"service:{DD_SERVICE}",
            f"env:{DD_ENV}",
            f"version:{DD_VERSION}",
            f"route:{route}",
            f"method:{method}",
            f"model_id:{MODEL_ID}",
            f"region:{AWS_REGION}",
        ]
    )


def _log_with_dd_context(message: str, **fields: Any) -> None:
    # Adds Datadog trace/span correlation IDs into the log line if available
    try:
        corr = get_correlation_ids() or {}
    except Exception:
        corr = {}

    base = {
        "dd.trace_id": corr.get("dd.trace_id"),
        "dd.span_id": corr.get("dd.span_id"),
    }
    base.update(fields)
    log.info("%s %s", message, json.dumps({k: v for k, v in base.items() if v is not None}))


def _lambda_handler(event, context):
    global _LAST_CALL_TS, _COLD_START

    t0 = time.time()
    request_id = getattr(context, "aws_request_id", "unknown")

    if not isinstance(event, dict):
        event = {}

    path, method = get_path_method(event)

    # Derive a low-cardinality route label for metrics
    # (avoid including raw ids/query params)
    if path.endswith("/health"):
        route = "/health"
    elif path.endswith("/prompts"):
        route = "/prompts"
    elif path.endswith("/boom"):
        route = "/boom"
    elif path.endswith("/rag"):
        route = "/rag"
    elif path.endswith("/generate"):
        route = "/generate"
    else:
        route = "unknown"

    tags = _dd_tags_base(route=route, method=method)

    # CORS preflight (works for any route)
    if method == "OPTIONS":
        return {"statusCode": 204, "headers": CORS_HEADERS, "body": ""}

    # Basic request metric
    lambda_metric("bolt.request.count", 1, tags=tags)

    # Cold start metric (one per container)
    if _COLD_START:
        lambda_metric("bolt.cold_start", 1, tags=tags)
        _COLD_START = False

    _log_with_dd_context(
        "request_start",
        request_id=request_id,
        method=method,
        path=path,
        route=route,
        model_id=MODEL_ID,
        region=AWS_REGION,
        ddtrace_available=_DDTRACE_AVAILABLE,
    )

    # -----------------------------
    # Health endpoint (no Bedrock)
    # -----------------------------
    if path.endswith("/health"):
        _log_with_dd_context("health_check_ok", request_id=request_id)
        latency_ms = int((time.time() - t0) * 1000)
        lambda_metric("bolt.request.latency_ms", latency_ms, tags=tags)
        return build_response(
            200,
            {"ok": True, "model_id": MODEL_ID, "kb_id_set": bool(KB_ID), "request_id": request_id},
        )

    # -----------------------------
    # Prompts endpoint (Phase 2 - no Bedrock)
    # -----------------------------
    if path.endswith("/prompts") and method == "GET":
        latency_ms = int((time.time() - t0) * 1000)
        lambda_metric("bolt.request.latency_ms", latency_ms, tags=tags)
        return build_response(
            200,
            {
                "prompts": [
                    {"id": p["id"], "title": p["title"], "description": p["description"]}
                    for p in PROMPT_TEMPLATES
                ],
                "request_id": request_id,
            },
        )

    # -----------------------------
    # Error endpoint (forces an error)
    # -----------------------------
    if path.endswith("/boom"):
        lambda_metric("bolt.forced_error.count", 1, tags=tags)
        raise RuntimeError("boom_test_error")

    # -----------------------------
    # RAG endpoint: /rag (Phase 3 - Knowledge Base)
    # -----------------------------
    if path.endswith("/rag") and method == "POST":
        try:
            body = extract_body(event)
            question = (body.get("question") or "").strip()
            if not question:
                lambda_metric("bolt.request.bad_request.count", 1, tags=tags)
                return build_response(400, {"error": "Missing 'question'", "request_id": request_id})

            if not KB_ID or not KB_MODEL_ARN:
                lambda_metric("bolt.rag.misconfigured.count", 1, tags=tags)
                return build_response(
                    500,
                    {
                        "error": "KB_ID or KB_MODEL_ARN not set",
                        "hint": "Set environment variables KB_ID and KB_MODEL_ARN in Lambda",
                        "request_id": request_id,
                    },
                )

            # Local rate limit
            now = time.time()
            if now - _LAST_CALL_TS < MIN_SECONDS_BETWEEN_CALLS:
                lambda_metric("bolt.rate_limited.count", 1, tags=tags)
                return build_response(
                    429, {"error": "Rate limited (local). Retry shortly.", "request_id": request_id}
                )
            _LAST_CALL_TS = now

            question = compact_text(question, MAX_PROMPT_CHARS)

            _log_with_dd_context("rag_start", request_id=request_id, kb_id=KB_ID)

            # Trace span around Bedrock Agent call (if ddtrace is available)
            rag_t0 = time.time()
            if _DDTRACE_AVAILABLE and tracer is not None:
                with tracer.trace("bolt.rag.retrieve_and_generate", service=DD_SERVICE) as span:
                    span.set_tag("route", route)
                    span.set_tag("model_arn", KB_MODEL_ARN)
                    span.set_tag("kb_id", KB_ID)
                    span.set_tag("aws.region", AWS_REGION)
                    resp = agent_rt.retrieve_and_generate(
                        input={"text": question},
                        retrieveAndGenerateConfiguration={
                            "type": "KNOWLEDGE_BASE",
                            "knowledgeBaseConfiguration": {
                                "knowledgeBaseId": KB_ID,
                                "modelArn": KB_MODEL_ARN,
                            },
                        },
                    )
            else:
                resp = agent_rt.retrieve_and_generate(
                    input={"text": question},
                    retrieveAndGenerateConfiguration={
                        "type": "KNOWLEDGE_BASE",
                        "knowledgeBaseConfiguration": {
                            "knowledgeBaseId": KB_ID,
                            "modelArn": KB_MODEL_ARN,
                        },
                    },
                )

            rag_latency_ms = int((time.time() - rag_t0) * 1000)
            lambda_metric("bolt.rag.latency_ms", rag_latency_ms, tags=tags)
            lambda_metric("bolt.rag.success.count", 1, tags=tags)

            out_text = (resp.get("output") or {}).get("text", "")

            # Lightweight citations for UI
            citations = []
            for c in (resp.get("citations") or []):
                refs = []
                for r in (c.get("retrievedReferences") or []):
                    refs.append(
                        {
                            "location": r.get("location"),
                            "snippet": (r.get("content") or {}).get("text", ""),
                        }
                    )
                citations.append({"references": refs})

            latency_ms = int((time.time() - t0) * 1000)
            lambda_metric("bolt.request.latency_ms", latency_ms, tags=tags)

            _log_with_dd_context(
                "rag_ok",
                request_id=request_id,
                rag_latency_ms=rag_latency_ms,
                total_latency_ms=latency_ms,
                citations_count=len(citations),
            )

            return build_response(
                200,
                {
                    "output": out_text,
                    "citations": citations,
                    "latency_ms": latency_ms,
                    "rag_latency_ms": rag_latency_ms,
                    "request_id": request_id,
                },
            )

        except Exception as e:
            latency_ms = int((time.time() - t0) * 1000)
            msg = str(e)
            log.exception("request_id=%s rag_failed latency_ms=%d", request_id, latency_ms)

            lambda_metric("bolt.rag.error.count", 1, tags=tags)
            lambda_metric("bolt.request.latency_ms", latency_ms, tags=tags)

            if "ThrottlingException" in msg:
                lambda_metric("bolt.throttled.count", 1, tags=tags)
                return build_response(429, {"error": msg, "request_id": request_id})
            return build_response(500, {"error": msg, "request_id": request_id})

    # -----------------------------
    # Main endpoint: /generate (calls Bedrock Runtime)
    # -----------------------------
    if not path.endswith("/generate"):
        lambda_metric("bolt.request.not_found.count", 1, tags=tags)
        return build_response(
            404,
            {"error": "Not Found", "hint": "Use /health, /prompts, /generate, or /rag", "request_id": request_id},
        )

    try:
        body = extract_body(event)

        # Phase 2: allow either "prompt" OR template_id+input
        template_id = (body.get("template_id") or "").strip()
        user_input = (body.get("input") or "").strip()
        prompt = (body.get("prompt") or "").strip()

        if template_id:
            prompt = render_template(template_id, user_input).strip()

        if not prompt:
            lambda_metric("bolt.request.bad_request.count", 1, tags=tags)
            return build_response(
                400,
                {"error": "Missing 'prompt' OR provide 'template_id' with 'input'", "request_id": request_id},
            )

        # 1) Truncate prompt to reduce token usage
        prompt = compact_text(prompt, MAX_PROMPT_CHARS)

        # 2) Cache for repeated demo prompts (saves tokens)
        cached = _CACHE.get(prompt)
        if cached and (time.time() - cached["ts"] < CACHE_TTL_SEC):
            lambda_metric("bolt.cache.hit.count", 1, tags=tags)
            resp_body = dict(cached["resp"])
            resp_body.update({"cached": True})

            latency_ms = int((time.time() - t0) * 1000)
            lambda_metric("bolt.request.latency_ms", latency_ms, tags=tags)

            _log_with_dd_context(
                "generate_cache_hit",
                request_id=request_id,
                total_latency_ms=latency_ms,
                template_id=template_id or None,
            )
            return build_response(200, resp_body)

        lambda_metric("bolt.cache.miss.count", 1, tags=tags)

        # 3) Simple rate limit to reduce burst throttling
        now = time.time()
        if now - _LAST_CALL_TS < MIN_SECONDS_BETWEEN_CALLS:
            lambda_metric("bolt.rate_limited.count", 1, tags=tags)
            return build_response(
                429,
                {"error": "Rate limited (local). Retry shortly.", "request_id": request_id, "model_id": MODEL_ID},
            )
        _LAST_CALL_TS = now

        # ✅ Keep your log line
        log.info("LLM USED: BEDROCK")

        # ✅ Nova schema: inferenceConfig.maxTokens (no top-level max_tokens)
        payload = {
            "messages": [{"role": "user", "content": [{"text": prompt}]}],
            "inferenceConfig": {"maxTokens": MAX_OUTPUT_TOKENS},
        }

        invoke_t0 = time.time()

        # Trace span around Bedrock invoke (if ddtrace is available)
        if _DDTRACE_AVAILABLE and tracer is not None:
            with tracer.trace("bolt.bedrock.invoke_model", service=DD_SERVICE) as span:
                span.set_tag("route", route)
                span.set_tag("model_id", MODEL_ID)
                span.set_tag("aws.region", AWS_REGION)
                span.set_tag("template_id", template_id or "none")
                resp = brt.invoke_model(
                    modelId=MODEL_ID,
                    body=json.dumps(payload),
                    accept="application/json",
                    contentType="application/json",
                )
        else:
            resp = brt.invoke_model(
                modelId=MODEL_ID,
                body=json.dumps(payload),
                accept="application/json",
                contentType="application/json",
            )

        bedrock_latency_ms = int((time.time() - invoke_t0) * 1000)
        lambda_metric("bolt.bedrock.latency_ms", bedrock_latency_ms, tags=tags)
        lambda_metric("bolt.bedrock.success.count", 1, tags=tags)

        out = json.loads(resp["body"].read())
        text = extract_text_from_nova_response(out)

        latency_ms = int((time.time() - t0) * 1000)
        log.info("request_id=%s bedrock_invoke_ok latency_ms=%d", request_id, latency_ms)

        lambda_metric("bolt.request.latency_ms", latency_ms, tags=tags)

        resp_body = {
            "output": text,
            "model_id": MODEL_ID,
            "latency_ms": latency_ms,
            "bedrock_latency_ms": bedrock_latency_ms,
            "request_id": request_id,
        }

        _CACHE[prompt] = {"ts": time.time(), "resp": resp_body}

        _log_with_dd_context(
            "generate_ok",
            request_id=request_id,
            total_latency_ms=latency_ms,
            bedrock_latency_ms=bedrock_latency_ms,
            template_id=template_id or None,
        )

        return build_response(200, resp_body)

    except Exception as e:
        latency_ms = int((time.time() - t0) * 1000)
        msg = str(e)
        log.exception("request_id=%s bedrock_invoke_failed latency_ms=%d", request_id, latency_ms)

        lambda_metric("bolt.bedrock.error.count", 1, tags=tags)
        lambda_metric("bolt.request.latency_ms", latency_ms, tags=tags)

        # Return 429 for throttling/quota
        if "ThrottlingException" in msg or "Too many tokens per day" in msg:
            lambda_metric("bolt.throttled.count", 1, tags=tags)
            return build_response(429, {"error": msg, "request_id": request_id, "model_id": MODEL_ID})

        return build_response(500, {"error": msg, "request_id": request_id, "model_id": MODEL_ID})


lambda_handler = datadog_lambda_wrapper(_lambda_handler)
