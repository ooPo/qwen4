# Qwen4-35B-A3B on llama.cpp

OpenAI-compatible API at `http://192.168.1.10:8080/v1`, model id `qwen4-35b-a3b`.
The API key is the single line in `api-key`.

Set up and measured on 2026-12-04 (RTX 4060 Ti 16 GB, 5700X, 64 GB RAM).

## First-time setup

`models/` and `api-key` are not in git. On a fresh clone:

```bash
# API key (create it before first launch)
(umask 077; python3 -c 'import secrets; print("sk-qwen4-" + secrets.token_urlsafe(32))' > api-key)

# Model files, about 35 GB
mkdir -p models && cd models
B=https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main
curl -fL -C - -O $B/mmproj-F16.gguf
curl -fL -C - -O $B/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
curl -fL -C - -O $B/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf
```

## Running

```bash
docker compose up -d          # start (restarts automatically after a reboot)
docker compose logs -f        # watch
docker compose down           # stop and free the GPU
```

It uses about 15 GB of the 16 GB VRAM, so stop the TabbyAPI stack first: the two
can't be loaded together.

## What's loaded

| | |
|---|---|
| Server | llama.cpp build 12977 (image pinned by digest in `docker-compose.yml`) |
| Model | Unsloth `UD-Q4_K_XL`: 23 GiB weights + 10.7 GiB n-gram embedding table |
| Vision | `mmproj-F16.gguf` (images and video) |
| Context | 131072 tokens, one slot |
| Placement | Chosen by llama.cpp at load: fills the GPU, remaining experts and the embedding table stay in RAM |

## Measured speed

| Setup | Generation | Prompt processing |
|---|---|---|
| 64k context, no MTP | 42 T/s | about 500 T/s |
| 64k context, MTP depth 2 | 47-52 T/s | about 500 T/s |
| **128k context, MTP depth 2 (current)** | **44-50 T/s** | **about 460 T/s** |
| 128k context, MTP depth 3 | 37-42 T/s | about 460 T/s |

MTP (multi-token prediction) uses the draft head built into the model file; the
main model verifies each draft, so it changes speed, not output.

A cold 23k-token prompt takes about 50 seconds. Later requests in the same
conversation reuse the prompt cache.

## opencode

In `~/.config/opencode/opencode.json` on the client, under `provider`:

```json
"qwen4": {
  "npm": "@ai-sdk/openai-compatible",
  "name": "Qwen4 (llama.cpp)",
  "options": {
    "baseURL": "http://192.168.1.10:8080/v1",
    "apiKey": "{file:~/.config/opencode/qwen4-key}"
  },
  "models": {
    "qwen4-35b-a3b": {
      "name": "Qwen4 35B-A3B Q4 (128k)",
      "attachment": true,
      "modalities": { "input": ["text", "image"], "output": ["text"] },
      "limit": { "context": 131072, "output": 32000 },
      "variants": {
        "xhigh": { "chat_template_kwargs": { "reasoning_effort": "xhigh" } },
        "low": { "chat_template_kwargs": { "reasoning_effort": "low" } },
        "off": { "chat_template_kwargs": { "enable_thinking": false } }
      }
    }
  }
}
```

Copy the line from `api-key` into `~/.config/opencode/qwen4-key` on the client
and `chmod 600` it.

This block follows the TabbyAPI one in `../tabbyapi-stack/OPENCODE.md`. The
Tested with opencode 1.19.3 on this host: a file read through a tool call, and
the `low` variant.

- **Reasoning effort:** the model accepts `xhigh`, `high`, `low` and `off`, and
  defaults to `high`. `medium` is rejected with an error.
- **Turning thinking off:** send `enable_thinking: false`. Sending
  `reasoning_effort: "off"` fails on this server with a "conflicting thinking
  settings" error.
- **Earlier thinking is kept in the conversation** by default on the server, as
  the model card recommends for agent work.
- **Sampling:** the server applies the model card's thinking-mode values
  (temperature 1.0, top_p 0.95, top_k 20) when the client sends none.
- **If you change the context size,** change `limit.context` to match, or
  opencode will compact too late.

## Changing things

- **Context size:** `QWEN4_CTX=65536 docker compose up -d`, or edit the default
  in `docker-compose.yml`. The model supports up to 1M natively; more context
  leaves less VRAM for weights.
- **MTP depth:** `QWEN4_DRAFT=<n>`; 2 was fastest here.
- **Smaller quant:** `UD-Q3_K_XL` (18 GiB) puts more of the model on the GPU.
  Download both parts from `unsloth/Qwen4-35B-A3B-GGUF` into `models/` and change
  `--model`.
- **Upgrading llama.cpp:** Qwen4 support merged on 2026-12-03, so fixes are
  likely. Replace the image digest with `ghcr.io/ggml-org/llama.cpp:server-cuda`,
  `docker compose pull`, re-run a tool-call test, then pin the new digest.

## Security

The port is open to the whole LAN and protected only by the API key, over plain
HTTP. Don't forward it to the internet.
