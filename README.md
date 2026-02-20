# AI Incident Copilot

FastAPI Incident Copilot with:
- API: /health, /analyze
- Orchestrator: simple tool-calling loop (swap for Bedrock AgentCore later)
- Tools: logs, metrics, runbook retrieval (S3), terraform patch suggestion
- LLM: Bedrock (Claude/Titan) or mock mode
- Observability: ddtrace hooks (works locally if DD agent exists; in AWS use Datadog Lambda extension)

## Quickstart (LOCAL, no AWS required)
```bash
cd ai-incident-copilot
python3 -m venv .venv
source .venv/bin/activate
pip install -r docker/requirements.txt

# Run with mock LLM so you can demo without Bedrock:
export LLM_MODE=mock
bash scripts/local_run.sh
bash scripts/smoke_test.sh
# bolt
