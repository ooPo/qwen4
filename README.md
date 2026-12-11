# Qwen4-35B-A3B on llama.cpp

OpenAI-compatible API at `http://192.168.1.10:8080/v1`, model id `qwen4-35b-a3b`.
The API key is the single line in `api-key`. Tuned for agent coding with
opencode: fast prompt processing and fast rewrites of existing code.

How the settings were chosen, and every measurement behind them, is in
[TESTING.md](TESTING.md).

## First-time setup

`models/` and `api-key` are not in git. On a fresh clone:

```bash
# API key (create it before first launch)
(umask 077; python3 -c 'import secrets; print("sk-qwen4-" + secrets.token_urlsafe(32))' > api-key)

# Model files, about 59 GB
mkdir -p models && cd models
B=https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main
curl -fL -C - -O $B/mmproj-F16.gguf
curl -fL -C - -O $B/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
curl -fL -C - -O $B/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf
curl -fL -C - -O $B/engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file
```

Check them with `cd models && sha256sum -c ../models.sha256`. A first file
downloaded before 2026-12-07 has the old MTP head (`c70ce391c1a6…`); Unsloth's
`MTP/graft_mtp.py` patches it in place (about 0.6 GB downloaded, sha256-checked).

## Running

```bash
docker compose up -d          # start; comes back after a reboot
docker compose logs -f        # watch
docker compose stop           # stop and free the GPU; stays stopped, even after a reboot
docker compose start          # start it again
```

**Sleep on idle:** after 30 minutes without requests the server unloads the
model and its caches, freeing the VRAM and RAM. The next request reloads it:
about 10 s while the model files are still in the OS file cache, longer if
other work has pushed them out. The prompt cache is lost, so that first turn
re-reads its context. `GET /props` reports `is_sleeping`; `/health` stays 200
while asleep.

**Using the GPU for something else:** while loaded, the server takes almost all
of the 16 GB of VRAM, so other GPU work (a Vulkan target, for example) won't fit
beside it. Either wait until it sleeps, or `docker compose stop` it and
`docker compose start` it afterwards. If a request wakes it while other GPU work
is running, it sizes itself to the free VRAM at that moment: slower, and it
fails to load if too little is free.

## What to expect

Measured on a Ryzen 7 5700X, 64 GB DDR4-3000 and an RTX 4060 Ti 16 GB (full
details in [TESTING.md](TESTING.md#test-system)). Writing speed is limited by
the RAM bandwidth for the part of the model that doesn't fit on the GPU.

| Performance | |
|---|---|
| Writing new text | about 46 T/s (43-58 depending on the prompt) |
| Rewriting existing code | 84-94 T/s |
| Reading a prompt | about 1100 T/s: a cold 21k-token prompt in about 19 s, 120k tokens in about 2 min |
| Returning to a cached conversation | 0.1 s |
| Deep in a long conversation | barely slower: 46.6 T/s writing after a 120k-token prompt |
| Waking from sleep | about 10 s, plus re-reading the conversation |

| Resources | |
|---|---|
| VRAM | 15.5 of 16 GB loaded, up to 15.8 under load; 0.15 GB asleep |
| RAM | about 17 GiB for the server, plus a prompt cache of up to 16 GiB: about 33 of 64 GiB at most; 0.5 GiB asleep |
| Disk | 55 GiB in `models/` |
| Power, idle | GPU about 12 W, CPU package about 20 W, loaded or asleep |
| Power, generating | CPU package about 61-66 W, GPU fully busy |

`free` also shows a large "buff/cache": mostly the model files cached by the
OS, released whenever something else needs the memory. The server's own use is
the RssAnon and RssShmem lines of `/proc/<pid>/status`.

## What's loaded

| | |
|---|---|
| Server | llama.cpp build 13186 (image pinned by digest in `docker-compose.yml`) |
| Model | Unsloth `UD-Q4_K_XL`: 23 GiB of weights, with the official MTP head (2026-12-07 update) |
| N-gram table | Unsloth's Q8_0 table (20 GiB, loaded with `--ple`) instead of the quant's own IQ4_NL one, which must stay as the second split file. Read from disk as rows are needed, so it costs disk, not RAM |
| Vision | `mmproj-F16.gguf` (images and video) |
| Context | 131072 tokens, one slot, q8_0 KV cache |
| Drafting | MTP (the model's built-in draft head, 3 tokens) plus n-gram drafting (4-16 tokens) for text that repeats earlier context. The model verifies every draft, so output is unchanged |
| Prompt batch | 2048 tokens |
| Prompt cache | 16 GiB in RAM for conversations not in the slot |
| Placement | Chosen by llama.cpp at load: fills the GPU leaving 512 MiB free; the remaining weights are copied into RAM |
| Idle | Sleeps after 30 minutes without requests |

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
      "limit": { "context": 131072, "output": 16000 },
      "variants": {
        "xhigh": { "chat_template_kwargs": { "reasoning_effort": "xhigh" } },
        "low": { "chat_template_kwargs": { "reasoning_effort": "low" } },
        "off": {
          "chat_template_kwargs": { "enable_thinking": false },
          "temperature": 0.7, "top_p": 0.8, "presence_penalty": 1.5
        }
      }
    }
  }
}
```

Copy the line from `api-key` into `~/.config/opencode/qwen4-key` on the client
and `chmod 600` it. Tested with opencode 1.19.3.

- **Reasoning effort:** the model accepts `xhigh`, `high`, `low` and `off`, and
  defaults to `high`. `medium` is rejected with an error.
- **Turning thinking off:** send `enable_thinking: false` in
  `chat_template_kwargs`, or the top-level OpenAI field `reasoning_effort: "off"`.
  `reasoning_effort: "off"` inside `chat_template_kwargs` fails with a
  "conflicting thinking settings" error.
- **Earlier thinking is kept in the conversation** by default on the server, as
  the model card recommends for agent work.
- **Sampling:** the server applies the model card's thinking-mode values
  (temperature 1.0, top_p 0.95, top_k 20) when the client sends none. With
  thinking off, the model card recommends temperature 0.7, top_p 0.8 and
  presence_penalty 1.5, which the `off` variant sends; opencode passes variant
  fields into the request body as they are.
- **Compaction:** opencode compacts when the conversation reaches
  `limit.context` minus `limit.output`: about 115k tokens with the values
  above. Qwen4's replies, thinking included, are usually a few thousand tokens.
  If you change the server's context size, change `limit.context` to match.

## Options

Set these in a `.env` file next to `docker-compose.yml` (it is not in git) to
keep them, or put them in front of a single command
(`QWEN4_SLEEP=-1 docker compose up -d`). Either way, apply them with
`docker compose up -d`.

| Variable | Default | What it does |
|---|---|---|
| `QWEN4_CTX` | `131072` | Context size. Larger costs on every request: at 262144, about 7% slower writing and 12% slower prompts. The model supports up to 1M. Change opencode's `limit.context` to match |
| `QWEN4_CACHE_RAM` | `16384` | Prompt cache size in MiB. At 256k context, 24576 holds more long conversations |
| `QWEN4_SLEEP` | `1800` | Seconds idle before sleeping; `-1` keeps the model loaded all the time |
| `QWEN4_KV` | `q8_0` | KV cache type; `f16` uses twice the memory and is slower here |
| `QWEN4_UBATCH`, `QWEN4_BATCH` | `2048`, `2048` | Prompt batch. `512` gives the fastest writing (about 50-52 T/s) with prompts at about 500 T/s; `4096` for both reads prompts at about 1400 T/s but writes more slowly |
| `QWEN4_SPEC` | `draft-mtp,ngram-mod` | Drafting. `draft-mtp` alone drops n-gram drafting (code rewrites about 25% slower); `none` turns drafting off |
| `QWEN4_DRAFT` | `3` | MTP draft tokens |
| `QWEN4_PLE` | Q8_0 table | `Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf` goes back to the quant's own IQ4_NL n-gram table (same speed, twice the prediction drift) |
| `QWEN4_FIT_TARGET` | `512` | VRAM (MiB) left free when placing the weights. `1024` (llama.cpp's default) if anything ever runs out of GPU memory, for about 2% less speed |
| `QWEN4_IMAGE` | pinned digest | Server image; `upgrade-check.py --test` uses it to try a new build |

**Smaller quant:** `UD-Q3_K_XL` (18 GiB) puts more of the model on the GPU, at
some cost in quality. Download both parts from `unsloth/Qwen4-35B-A3B-GGUF`
into `models/` and change `--model` in `docker-compose.yml`.

## Upgrading

Qwen4 support in llama.cpp merged on 2026-12-03 and is still changing quickly.

```bash
python3 upgrade-check.py          # report: newer image? model files changed? watched PRs merged?
python3 upgrade-check.py --test   # pull the newest image, run functest.py and bench.py on it,
                                  # then go back to the pinned image (interrupts clients)
python3 upgrade-check.py --pin    # pin the newest image in docker-compose.yml and restart
```

After pinning, update the server build here and the results in TESTING.md, and
commit. The check never downloads model files: if they changed upstream, read
Unsloth's commit history first (an MTP-only change can be grafted), then update
`models.sha256`.

Not yet usable: Unsloth also publishes DFlash2 drafter files (`MTP/dflash-*`),
but llama.cpp's Qwen4 support for them is still an open PR (#33695).
`upgrade-check.py` reports when it merges.

## Test tools

With the server running:

- `python3 functest.py`: tool calls, reasoning effort, turning thinking off and
  image input; exits non-zero on a failure.
- `python3 bench.py LABEL`: writing speed, draft acceptance, a code rewrite and
  a cold 21k-token prompt.
- `python3 depthtest.py TOKENS`: a long cold prompt with three hidden facts;
  prompt speed, writing speed at that depth, and whether the facts are found.

How to read their results, and what they showed, is in [TESTING.md](TESTING.md).

## Security

The port is open to the whole LAN and protected only by the API key, over plain
HTTP. Don't forward it to the internet.
