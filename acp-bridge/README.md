# acp-bridge

Local OpenAI-compatible HTTP bridge for Antigravity ACP (`agy acp --stdio`) and Ollama System One (`clef-flash`).

## Endpoints

- `GET /health`
- `GET /v1/models`
- `POST /v1/chat/completions` (streaming SSE and non-streaming JSON, with tool-calling support)
- `POST /v1/clef/gate` (fast pre-action safety & goal-alignment check via Ollama `/v1/systemone`)

## Build & Run

```bash
cargo build --release
./target/release/acp-bridge
```

## Environment Variables

| Variable | Default | Description |
| :--- | :--- | :--- |
| `ACP_BRIDGE_BIND` | `127.0.0.1:11435` | Listen address |
| `AGY_BIN` | `agy` | Path to `agy` CLI binary |
| `ACP_CWD` | current directory | Working directory passed to `session/new` |
| `OLLAMA_URL` | `http://127.0.0.1:11434` | Ollama server base URL |
| `CLEF_MODEL` | `clef-flash:9b-q8_0-4k` | Default System One model |
