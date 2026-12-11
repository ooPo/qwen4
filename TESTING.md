# Testing and tuning results

How the settings in `docker-compose.yml` were chosen. The README says how to use
the server and what to expect; this file holds the measurements behind it.

Most of this was measured on 2026-12-11, on llama.cpp build 13186.

## Test system

| | |
|---|---|
| CPU | AMD Ryzen 7 5700X, 8 cores / 16 threads (the server uses 8) |
| RAM | 64 GB DDR4-3000, 4 modules, dual channel (about 48 GB/s peak) |
| GPU | NVIDIA GeForce RTX 4060 Ti 16 GB, PCIe 4.0 x8, driver 620.70.06 (CUDA 13.5), drives no display |
| Motherboard | MSI B550M PRO-VDH WIFI |
| Storage | WD_BLACK SN850X 2 TB NVMe (models and n-gram table) |
| Software | Debian 13 (kernel 6.12.116), Docker 29.9.3, Compose v5.7.1 |

Other hardware will give different numbers. Here the limits are the 16 GB of
VRAM and the DDR4 bandwidth for the part of the model that doesn't fit on the
GPU.

## Methods

- **`bench.py`:** median of 6 short generations (low effort, up to 768
  tokens), a copy-heavy edit (return a 1000-token file with one function
  renamed, like an agent rewriting a file), then a cold 21k-token prompt and
  the generation after it. It is seeded, so the same setup produces the same
  text and draft acceptance; speeds still vary by a few percent between runs.
- **`depthtest.py`:** a cold prompt of Python source of a given length, with
  three facts hidden at 10%, 50% and 90% depth; measures prompt speed, writing
  speed at that depth, and whether all three facts are found.
- **`llama perplexity`** (in the server image as `/app/llama perplexity`), for
  quality: KL divergence of each setup's predictions from a reference setup,
  on 46k tokens of Python, C, JavaScript and English prose. Rerunning the
  reference gives exactly 0 on this machine, so small differences are real.
- **`functest.py`:** checks that nothing broke (tool calls, reasoning effort,
  thinking off, image input).

**A caveat that matters:** a change that alters the model's output (a different
n-gram table, KV cache type or batch size) also changes the generated text, and
so how many drafts are accepted. A single-seed drafted comparison can then
mislead: the Q8_0 n-gram table looked 7% slower on one seed and was equal over
20 prompts and 4 seeds. For such changes, compare with drafting off
(`QWEN4_SPEC=none`) or over several seeds.

## Overall gains on 2026-12-11

"Before" is the 2026-12-04 settings (f16 KV cache, MTP depth 2, 512-token
batch, IQ4_NL n-gram table, 8 GiB prompt cache) on build 13186.

| | Before | After |
|---|---|---|
| Prompt processing | 433 T/s | about 1100 T/s (2.5x) |
| Cold 21k-token prompt | about 48 s | about 19 s |
| Returning to an earlier conversation | often a full re-read: the 8 GiB cache held few conversations | 0.1 s from the 16 GiB prompt cache |
| Rewriting a file | 69 T/s (MTP alone; the test was added later) | 84-94 T/s |
| Writing new text | 44.6 T/s | about 46 T/s |
| Prediction drift (KL divergence) | 0.028 | 0.013 |

The 2026-12-04 setup on build 12977, with the old MTP head, measured 44-50 T/s
and about 460 T/s with an earlier, informal method.

## Speed

### KV cache and MTP depth

512 batch, MTP only:

| KV cache, MTP depth | Writing | After 21k prompt | Prompt processing | Draft acceptance |
|---|---|---|---|---|
| f16, 2 | 44.6 T/s | 46.5 T/s | 433 T/s | 57% |
| f16, 3 | 44.2 T/s | 43.5 T/s | 433 T/s | 49% |
| q8_0, 2 | 50.8 T/s | 42.5 T/s | 467 T/s | 62% |
| q8_0, 3 | 52.5 T/s | 50.4 T/s | 467 T/s | 58% |
| q8_0, 3, `--load-mode none` | 52.5 T/s | 50.7 T/s | 498 T/s | 58% |

The q8_0 cache is faster here since build 13186 (sparse attention decode
supports it) and uses half the memory of f16. It does change the numerics
slightly: KL divergence 0.013 from f16 (see Quality). `--load-mode none` copies
the weights kept on the CPU side into RAM instead of memory-mapping them: about
7% faster prompts, but that RAM is pinned and can't be reclaimed by other work.

### Prompt batch and drafting

q8_0 KV cache, MTP depth 3, `--load-mode none`:

| Prompt batch, drafting | Writing | File edit | After 21k prompt | Prompt processing |
|---|---|---|---|---|
| 512, MTP | 52 T/s | 69 T/s | 49 T/s | 499 T/s |
| 2048, MTP | 48 T/s | 69 T/s | 44 T/s | 1090 T/s |
| 4096, MTP | 47 T/s | 65 T/s | 44 T/s | 1400 T/s |
| 2048, MTP + n-gram (default 48-64 tokens) | 45 T/s | 58 T/s | 45 T/s | 1092 T/s |
| 2048, MTP + n-gram 2-8 | 46 T/s | 82 T/s | 42 T/s | 1094 T/s |
| **2048, MTP + n-gram 4-16 (chosen)** | **46 T/s** | **84-92 T/s** | **43-44 T/s** | **1090 T/s** |

From a 2048 batch, the weights kept in RAM are computed on the GPU during
prompt processing, which more than doubles prompt speed for about 8% slower
writing. 4096 costs too much writing speed (the slowest prompt dropped to 34
T/s). N-gram drafting only helps with short drafts: a rejected long draft is
expensive with part of the model in RAM. The chosen setup trades about 12% of
fresh-text writing speed for 2.2x faster prompts and about 30% faster
rewrites, which suits agent coding: each turn re-reads a long context and much
of the output copies existing code.

### VRAM margin

`--fit-target` sets how much VRAM llama.cpp leaves free when placing the
weights. Drafting off:

| Margin | VRAM used | Writing | Prompt processing |
|---|---|---|---|
| 1024 MiB (llama.cpp default) | 14.96 GB | 41.5 T/s | 1233 T/s |
| **512 MiB (chosen)** | 15.46 GB | 42.2 T/s | 1263 T/s |

Stress test at 512 MiB: `bench.py`, `functest.py`, a 120k-token prompt, and a
1920x1080 image after a 42k-token conversation. All passed with no memory
errors; VRAM peaked at 15.8 of 16.4 GB. Final `bench.py` with drafting on:
46.1 T/s writing, 94.4 T/s file edit, 1118 T/s prompts.

### CPU energy preference

The CPU normally runs with the `amd-pstate-epp` energy preference `power`.
`balance_performance` gave identical results: 42.3 vs 42.2 T/s writing and
1264 vs 1263 T/s prompts, drafting off. The CPU part of each token is limited
by RAM bandwidth, not clock speed, so the setting stays at `power`. CPU package
power: about 20 W idle, 61-66 W while generating.

## Quality: n-gram table and KV cache

KL divergence from the most precise setup that fits (Q8_0 n-gram table, f16 KV
cache), on 46k tokens of code and prose:

| Setup | Mean KL divergence | Same top token | Perplexity |
|---|---|---|---|
| IQ4_NL table, f16 KV | 0.028 | 96.4% | +0.32% ± 0.22% |
| IQ4_NL table, q8_0 KV (before) | 0.027 | 96.4% | +0.24% ± 0.22% |
| **Q8_0 table, q8_0 KV (chosen)** | **0.013** | **97.3%** | **+0.01% ± 0.15%** |

By kind of text (per-chunk results grouped by where each part of the test text
falls; 7-16 chunks each, so the ratios are rough):

| Text | IQ4_NL table, f16 KV | Q8_0 table, q8_0 KV | Same top token (the same two) |
|---|---|---|---|
| Python | 0.042 | 0.017 | 95.6% / 97.2% |
| C | 0.022 | 0.011 | 97.0% / 97.7% |
| JavaScript | 0.019 | 0.011 | 97.9% / 98.3% |
| English prose | 0.018 | 0.013 | 95.0% / 95.5% |

The compressed table hurt Python about twice as much as the other kinds of
text, while the q8_0 KV cache's effect is fairly even. The Python was from its
standard library, which the model has likely seen often in training; a table
of learned phrase knowledge plausibly matters most for familiar text. Either
way, the Q8_0 table helps code more than the overall average suggests. The
table itself is general-purpose: it was trained with the model on its whole
pretraining data, and Unsloth's versions differ only in precision.

The Q8_0 table halves the drift at no cost in speed: without drafting both
tables decode at 41 T/s, and with drafting, over 20 prompts and 4 seeds, they
average 46.1 and 46.5 T/s (± 5). It costs no RAM either: llama.cpp reads table
rows from disk as needed, and after a day of testing only 1.6 of its 20 GB sat
in the OS page cache. It costs 22 GB of disk.

## Long context: 128k vs 256k

| Context, prompt | Prompt processing | Writing at depth | Facts found |
|---|---|---|---|
| 128k context, 120k prompt | 1050 T/s (1.9 min) | 46.6 T/s | 3/3 |
| 256k context, 120k prompt | 950 T/s (2.1 min) | 40.8 T/s | 3/3 |
| 256k context, 240k prompt | 896 T/s (4.5 min) | 35.8 T/s | 3/3 |

Depth costs little: each token attends to at most 2048 selected tokens, so at
128k context a 120k-token prompt writes as fast as a short one. A larger
context costs on every request, because the larger KV cache leaves less VRAM
for the weights: at 256k, 7% slower writing (38.6 vs 41.5 T/s, drafting off)
and about 12% slower prompts (962 vs 1090 T/s). RAM peaked at 23 GiB with a
24 GiB prompt cache.

128k stays: opencode history up to 2026-12-11 showed no Qwen4 session over 47k
tokens, and every earlier compaction happened at opencode's compaction point
(about 99k with an output limit of 32000), not at the model's limit. Lowering
opencode's output limit to 16000 moved that point to about 115k at no cost.

## Sleep on idle

Tested with a 60-second timeout:

| | Loaded | Asleep |
|---|---|---|
| VRAM | 15.5 GB | 0.15 GB |
| Server RAM | 13.8 GiB | 0.5 GiB |
| GPU power | about 12 W | about 12 W |

The first request after sleeping answered in 9.7 s, including the reload, with
the model files still in the OS file cache. Placement, `functest.py` and
`bench.py` results afterwards matched the runs before sleeping exactly.
Sleeping frees memory but saves no power.

## Tried and rejected

- **4096 prompt batch:** 1400 T/s prompts, but writing slowed too much.
- **N-gram drafting with the default 48-64 token drafts:** slower than MTP
  alone. 2-8 token drafts were also worse than 4-16.
- **256k context:** works, but costs about 7-12% on every request for headroom
  that wasn't being used.
- **`balance_performance` CPU energy preference:** no change.
- **Not tried:** the MoE cache (`--moe-cache-mib`), aimed at models that don't
  fit in RAM; a second slot (`--parallel 2`), since opencode's side requests go
  to separate Ollama models. Also untested, each likely worth 2% or less: MTP
  depth 2 vs 3 with the current batch and drafting, and 6 or 7 CPU threads
  instead of 8.
