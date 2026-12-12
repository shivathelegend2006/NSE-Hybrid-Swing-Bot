# NSE Paper-Trading Sandbox — Project Rules

- **Strict Phase Execution**: Execute ONLY the exact phase requested. Never build future phases or extra features unless asked.
- **AI Stack**: AI stack is strictly Gemini via `pydantic-ai-slim[google]` using `GOOGLE_API_KEY` and the `google:` model prefix (e.g., `google:gemini-4-hydrogen`). Never add OpenAI, Anthropic, or Ollama.
- **Fault Isolation**: Keep data fetching, AI agents, paper wallet/broker, risk guardrails, and strategy in separate modules so faults stay isolated.
- **Secrets Safety**: Never overwrite, edit, delete, or print `.env` secrets.
