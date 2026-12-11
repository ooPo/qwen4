# Qwen4-35B-A3B on llama.cpp

OpenAI-compatible API at `http://192.168.1.10:8080/v1`, model id `qwen4-35b-a3b`.
The API key is the single line in `api-key`.

Set up on 2026-12-04, upgraded and re-measured on 2026-12-11 on the system in
[Test system and results](#test-system-and-results).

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
curl -fL -C - -O $B/engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file   # 22 GB, see below
```

Check them with `cd models && sha256sum -c ../models.sha256`. A first file
downloaded before 2026-12-07 has the old MTP head (`c70ce391c1a6…`); Unsloth's
`MTP/graft_mtp.py` patches it in place (about 0.6 GB downloaded, sha256-checked).

## Running

```bash
docker compose up -d          # start (restarts automatically after a reboot)
docker compose logs -f        # watch
docker compose down           # stop and free the GPU
```

It uses about 15.5 GB of the 16 GB VRAM while loaded, so stop the TabbyAPI stack
first: the two can't be loaded together.

After 30 minutes without requests it sleeps: the model and its caches are
unloaded, freeing the VRAM and RAM for other work. The next request reloads it
(about 10 s while the model files are still in the OS file cache, longer if
other work has pushed them out); the prompt cache is lost, so that first turn
re-reads its context. `GET /props` reports `is_sleeping`; `/health` stays 200
while asleep, so Docker keeps reporting it healthy.

## What's loaded

| | |
|---|---|
| Server | llama.cpp build 13186 (image pinned by digest in `docker-compose.yml`) |
| Model | Unsloth `UD-Q4_K_XL`: 23 GiB weights, official MTP head (2026-12-07 update) |
| N-gram table | Unsloth's Q8_0 table (20 GiB, loaded with `--ple`) instead of the quant's own IQ4_NL one (10.7 GiB, still needed as the second split file). Read from disk as rows are needed; the OS caches the ones in use (about 1.6 GB after a day's testing) |
| Vision | `mmproj-F16.gguf` (images and video) |
| Context | 131072 tokens, one slot, q8_0 KV cache |
| Idle | Sleeps after 30 minutes without requests (`--sleep-idle-seconds 1800`) |
| Prompt cache | 16 GiB in RAM for conversations not in the slot: returning to one skips re-reading it (21k tokens: 0.1 s instead of 19 s) |
| Placement | Chosen by llama.cpp at load: fills the GPU (leaving 512 MiB free), remaining experts are copied into RAM |

## Test system and results

Measured on 2026-12-11. Other hardware will give different numbers: here the
limits are the 16 GB of VRAM and the DDR4 bandwidth for the experts that don't
fit on the GPU.

| | |
|---|---|
| CPU | AMD Ryzen 7 5700X, 8 cores / 16 threads (the server uses 8) |
| RAM | 64 GB DDR4-3000, 4 modules, dual channel (about 48 GB/s peak) |
| GPU | NVIDIA GeForce RTX 4060 Ti 16 GB, PCIe 4.0 x8, driver 620.70.06 (CUDA 13.5) |
| Motherboard | MSI B550M PRO-VDH WIFI |
| Storage | WD_BLACK SN850X 2 TB NVMe (models and n-gram table) |
| Software | Debian 13 (kernel 6.12.116), Docker 29.9.3, Compose v5.7.1, llama.cpp build 13186 |

### What the 2026-12-11 changes gained

"Before" is the 2026-12-04 settings (f16 KV cache, MTP depth 2, 512-token
batch, IQ4_NL n-gram table) on the same build, measured with `bench.py`.

| | Before | Now |
|---|---|---|
| Prompt processing | 433 T/s | 1090 T/s (2.5x) |
| Cold 21k-token prompt | about 48 s | about 19 s |
| Returning to an earlier conversation | often a full re-read: the 8 GiB cache held few conversations | 0.1 s from the 16 GiB prompt cache |
| Rewriting a file | 69 T/s (MTP alone; the test was added later) | 84-92 T/s |
| Writing new text | 44.6 T/s | about 46 T/s |
| Prediction drift (KL divergence, see below) | 0.028 | 0.013 |

### Resource use

| | |
|---|---|
| VRAM | 15.5 of 16 GB after loading, up to 15.8 under load (`--fit-target 512`) |
| RAM, server | about 17 GiB: 14.6 GiB of weights that don't fit on the GPU, 2.4 GiB other |
| RAM, prompt cache | grows to at most 16 GiB |
| RAM, at most | about 33 of 64 GiB |
| N-gram table | read from the NVMe as needed: 1.6 of 20 GB in the page cache after a day of testing |
| Disk | 55 GiB in `models/` |
| Idle, loaded | GPU 12 W, CPU package about 20 W |
| Asleep | VRAM 0.15 GB, server RAM 0.5 GiB; power the same as idle, loaded |

`free` also shows a large "buff/cache": that's mostly the model files cached
by the OS, released whenever something else needs the memory. The server's
own use is the RssAnon and RssShmem lines of `/proc/<pid>/status`.

## Measured speed

`python3 bench.py LABEL` with the server running: median of 6 short generations
(low effort, up to 768 tokens), a copy-heavy edit (return a 1000-token file
with one function renamed, like an agent rewriting a file), then a cold
21k-token prompt and the generation after it. It is seeded, so the same setup
produces the same text and draft acceptance; speeds vary by a few percent
between runs.

Build 13186, 128k context, q8_0 KV cache, MTP depth 3, `--load-mode none`:

| Prompt batch, drafting | Generation | File edit | After 21k prompt | Prompt processing |
|---|---|---|---|---|
| 512, MTP | 52 T/s | 69 T/s | 49 T/s | 499 T/s |
| 2048, MTP | 48 T/s | 69 T/s | 44 T/s | 1090 T/s |
| 4096, MTP | 47 T/s | 65 T/s | 44 T/s | 1400 T/s |
| 2048, MTP + n-gram (default 48-64 tokens) | 45 T/s | 58 T/s | 45 T/s | 1092 T/s |
| 2048, MTP + n-gram 2-8 | 46 T/s | 82 T/s | 42 T/s | 1094 T/s |
| **2048, MTP + n-gram 4-16 (current)** | **46 T/s** | **84-92 T/s** | **43-44 T/s** | **1090 T/s** |

The current setup trades about 12% of fresh-text generation speed for 2.2x
faster prompts (a cold 21k-token prompt in about 19 seconds instead of 42) and
about 30% faster file rewrites, which suits agent coding: each turn re-reads a
long context and much of the output copies existing code.

Earlier comparisons on the same build, 512 batch, MTP only:

| KV cache, MTP depth | Generation | After 21k prompt | Prompt processing | Draft acceptance |
|---|---|---|---|---|
| f16, 2 | 44.6 T/s | 46.5 T/s | 433 T/s | 57% |
| f16, 3 | 44.2 T/s | 43.5 T/s | 433 T/s | 49% |
| q8_0, 2 | 50.8 T/s | 42.5 T/s | 467 T/s | 62% |
| q8_0, 3 | 52.5 T/s | 50.4 T/s | 467 T/s | 58% |
| q8_0, 3, `--load-mode none` | 52.5 T/s | 50.7 T/s | 498 T/s | 58% |

The 2026-12-04 setup (build 12977, old MTP head, f16 KV, depth 2) measured
44-50 T/s and about 460 T/s with an earlier, informal method.

MTP (multi-token prediction) uses the draft head built into the model file; the
main model verifies each draft, so it changes speed, not output. The q8_0 KV
cache does change the numerics slightly (it is quantized), at half the memory
of f16.

Later requests in the same conversation reuse the prompt cache.

## Long context: 128k vs 256k (2026-12-11)

`python3 depthtest.py TOKENS` builds a cold prompt of Python source with three
facts hidden at 10%, 50% and 90% depth, then asks for all three.

| Context, prompt | Prompt processing | Generation at depth | Facts found |
|---|---|---|---|
| 128k context, 120k prompt | 1050 T/s (1.9 min) | 46.6 T/s | 3/3 |
| 256k context, 120k prompt | 950 T/s (2.1 min) | 40.8 T/s | 3/3 |
| 256k context, 240k prompt | 896 T/s (4.5 min) | 35.8 T/s | 3/3 |

Thanks to sparse attention (each token attends to at most 2048 selected
tokens), depth costs little: at 128k context, a 120k-token prompt generates as
fast as a short one. Going to a 256k context costs on every request, because
the larger KV cache leaves less VRAM for weights: 7% of raw decoding speed
(38.6 vs 41.5 T/s with drafting off) and about 12% of prompt processing (962
vs 1090 T/s on `bench.py`). With drafting on, a single-seed `bench.py` run
showed 40 vs 46 T/s, partly because the generated text changed. RAM peaked at
23 GiB with a 24 GiB prompt cache.

To run at 256k: `QWEN4_CTX=262144 QWEN4_CACHE_RAM=24576`, and set
`limit.context` to 262144 in opencode.

## N-gram table quality

`llama perplexity` on 46k tokens of Python, C, JavaScript and English prose,
with the KL divergence of each setup's predictions from the Q8_0 table with an
f16 KV cache (the most precise setup that fits). Rerunning the reference gives
exactly 0, so every difference below is real.

| Setup | Mean KL divergence | Same top token | Perplexity |
|---|---|---|---|
| IQ4_NL table, f16 KV | 0.028 | 96.4% | +0.32% ± 0.22% |
| Q8_0 table, q8_0 KV (current) | 0.013 | 97.3% | +0.01% ± 0.15% |
| IQ4_NL table, q8_0 KV (before) | 0.027 | 96.4% | +0.24% ± 0.22% |

The Q8_0 table halves the drift for no speed cost: without drafting both
tables decode at 41 T/s, and with drafting over 20 prompts and 4 seeds they
average 46.1 and 46.5 T/s (± 5). It doesn't cost RAM either: llama.cpp reads
table rows from disk as needed, so only the rows in use sit in the OS page
cache. It costs 22 GB of disk.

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
and `chmod 600` it.

This block follows the TabbyAPI one in `../tabbyapi-stack/OPENCODE.md`.
Tested with opencode 1.19.3 on this host: a file read through a tool call, and
the `low` variant.

- **Reasoning effort:** the model accepts `xhigh`, `high`, `low` and `off`, and
  defaults to `high`. `medium` is rejected with an error.
- **Turning thinking off:** send `enable_thinking: false` in
  `chat_template_kwargs`, or the top-level OpenAI field `reasoning_effort: "off"`.
  Putting `reasoning_effort: "off"` inside `chat_template_kwargs` fails with a
  "conflicting thinking settings" error (still true on build 13186).
- **Earlier thinking is kept in the conversation** by default on the server, as
  the model card recommends for agent work.
- **Sampling:** the server applies the model card's thinking-mode values
  (temperature 1.0, top_p 0.95, top_k 20) when the client sends none. With
  thinking off, the model card recommends temperature 0.7, top_p 0.8 and
  presence_penalty 1.5 instead, which the `off` variant above sends (checked
  with opencode 1.19.3: variant fields go into the request body as they are).
- **Compaction:** opencode compacts when the conversation reaches
  `limit.context` minus `limit.output`. With an output limit of 32000 that was
  about 99k of the 128k (all 5 compactions in the TabbyAPI history happened
  there); at 16000 it is about 115k. Qwen4's replies, thinking included, are
  usually a few thousand tokens.
- **If you change the context size,** change `limit.context` to match, or
  opencode will compact too late.

## Changing things

- **Context size:** `QWEN4_CTX=65536 docker compose up -d`, or edit the default
  in `docker-compose.yml`. The model supports up to 1M natively; more context
  leaves less VRAM for weights.
- **MTP depth:** `QWEN4_DRAFT=<n>`; 3 is fastest with the updated MTP head and
  q8_0 KV cache (2 was fastest with the old head).
- **KV cache type:** `QWEN4_KV=f16` to compare against the q8_0 default.
- **Prompt batch:** `QWEN4_UBATCH=512` for the fastest generation with slow
  prompts, or `QWEN4_UBATCH=4096 QWEN4_BATCH=4096` for faster prompts still.
- **Drafting:** `QWEN4_SPEC=draft-mtp` turns n-gram drafting off.
- **Smaller quant:** `UD-Q3_K_XL` (18 GiB) puts more of the model on the GPU.
  Download both parts from `unsloth/Qwen4-35B-A3B-GGUF` into `models/` and change
  `--model`.
- **N-gram table:** `QWEN4_PLE=Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf`
  goes back to the quant's own IQ4_NL table.
- **Sleep on idle:** `QWEN4_SLEEP=<seconds>`, or `-1` to keep the model loaded
  all the time.
- **VRAM margin:** `QWEN4_FIT_TARGET=1024` goes back to llama.cpp's default if
  anything ever runs out of GPU memory (about 2% slower).
- **Prompt cache size:** `QWEN4_CACHE_RAM=<MiB>`. The server itself uses about
  17 GiB of RAM before the cache fills, so at 16 GiB the total stays under
  about 33 GiB of the 64.
- **Not yet:** Unsloth also publishes DFlash2 drafter files (`MTP/dflash-*`), but
  llama.cpp's Qwen4 support for them is still an open PR (#33695) as of
  2026-12-11. `upgrade-check.py` reports when it merges.

## Upgrading

Qwen4 support in llama.cpp merged on 2026-12-03 and is still changing quickly.

```bash
python3 upgrade-check.py          # report: newer image? model files changed? watched PRs merged?
python3 upgrade-check.py --test   # pull the newest image, run functest.py and bench.py on it,
                                  # then go back to the pinned image (interrupts clients)
python3 upgrade-check.py --pin    # pin the newest image in docker-compose.yml and restart
```

After pinning, update the Server row and the speed table here, and commit.
The check never downloads model files: if they changed upstream, read
Unsloth's commit history first (an MTP-only change can be grafted), then
update `models.sha256`.

`python3 functest.py` tests the running server on its own: tool calls,
reasoning effort, turning thinking off, and image input.

## Security

The port is open to the whole LAN and protected only by the API key, over plain
HTTP. Don't forward it to the internet.
