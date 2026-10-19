# Using your own language-model credentials

Glimpse works without any language model: search, similar photos, statistics, duplicates,
trips, albums, upload and the MCP server need no credentials. The **query planner**
("snow in Vermont last winter" → prompts + filters) and the **assistant** ("What did I
do on my Japan trip?") need one of the providers below. Pick one, put the values in
`.env` (never committed) and `docker compose up -d api-service`.

## Option A — your own Google Cloud project (Gemini on Vertex AI)

Works with a free-trial or course-credit project; the whole MS2 evaluation cost cents.

1. Console → create or pick a project → note the **Project ID**.
2. Enable the **Vertex AI API** (search box → "Vertex AI API" → Enable).
3. IAM & Admin → Service Accounts → Create → role **Vertex AI User** → Keys → Add key → JSON.
   Save the file outside the repository, e.g. `~/secrets/glimpse-sa.json`.
4. In `.env`:
   ```
   LLM_PROVIDER=gemini
   GCP_PROJECT_ID=<your project id>
   SECRETS_DIR=/absolute/path/to/your/secrets        # folder that holds the key
   GCP_SA_KEY_FILE=glimpse-sa.json
   GEMINI_LOCATION=global
   GEMINI_MODEL=gemini-3.8-flash                     # or gemini-2.5-flash if 3.x is not enabled for you
   GEMINI_FAST_MODEL=gemini-2.5-flash
   ```
   Leave `GCS_BUCKET` as it is: the collector downloads the team's prebuilt library from the
   public bucket and skips uploading when your account cannot write to it.

## Option B — an Anthropic API key (Claude)

```
LLM_PROVIDER=anthropic
ANTHROPIC_API_KEY=sk-ant-...
ANTHROPIC_MODEL=claude-opus-5-5        # default; any current Claude model works
```

## Option C — a model you host yourself (vLLM, Ollama, TGI)

Anything that speaks the OpenAI chat-completions protocol with tool calling and images:

```
LLM_PROVIDER=openai_compat
OPENAI_COMPAT_BASE_URL=http://host.docker.internal:11434/v1    # e.g. Ollama on the host
OPENAI_COMPAT_MODEL=qwen2.5-vl:7b
OPENAI_COMPAT_API_KEY=none
```

## Check

```bash
curl -s localhost:8000/health        # "llm": "gemini/..." | "anthropic/..." | "openai_compat/..." | "none"
```

`"none"` means the credentials did not resolve; the API log says why.
