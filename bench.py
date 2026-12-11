"""Benchmark the running server: generation speed, draft acceptance, a copy-heavy
edit (like an agent rewriting a file), and a cold ~21k-token prompt. Seeded, so the same setup produces the same text and draft acceptance;
speeds still vary by a few percent between runs.
usage: python3 bench.py LABEL"""
import glob, json, os, statistics, sys, urllib.request

URL = "http://localhost:8080/v1/chat/completions"
KEY = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "api-key")).read().strip()
label = sys.argv[1] if len(sys.argv) > 1 else "run"


def chat(messages, max_tokens, **extra):
    body = {"model": "qwen4-35b-a3b", "messages": messages, "max_tokens": max_tokens,
            "seed": 1234, "cache_prompt": False, **extra}
    req = urllib.request.Request(URL, json.dumps(body).encode(),
                                 {"Content-Type": "application/json", "Authorization": f"Bearer {KEY}"})
    with urllib.request.urlopen(req, timeout=900) as r:
        return json.load(r)


GEN_PROMPTS = [
    "Write a Python function that parses an ISO 8601 duration string like P3DT4H5M into seconds, with tests.",
    "Explain how a B-tree differs from a binary search tree and why databases use B-trees.",
    "Rewrite this in idiomatic Rust: a function that reads a CSV file of name,age rows and returns the average age.",
]

# A long, cold prompt: Python stdlib source, about 23k tokens.
src, n = [], 0
for f in sorted(glob.glob(os.path.join(os.path.dirname(os.__file__), "*.py"))):
    t = open(f, errors="replace").read()
    src.append(t); n += len(t)
    if n > 80000: break
long_prompt = "".join(src)[:80000] + "\n\nSummarize what the code above does, file by file, in one sentence each."

chat([{"role": "user", "content": "hi"}], 8)  # warm-up

gen, acc = [], []
for p in GEN_PROMPTS:
    for _ in range(2):
        t = chat([{"role": "user", "content": p}], 768,
                 chat_template_kwargs={"reasoning_effort": "low"})["timings"]
        gen.append(t["predicted_per_second"])
        if t.get("draft_n"): acc.append(t["draft_n_accepted"] / t["draft_n"])

# Copy-heavy edit: return a whole file with one function renamed.
code = open(os.path.join(os.path.dirname(os.__file__), "bisect.py")).read()
t = chat([{"role": "user", "content": "Return this complete file with bisect_right renamed to bisect_upper "
           "everywhere. Output only the code.\n\n" + code}], 3000,
         chat_template_kwargs={"reasoning_effort": "low"})["timings"]
edit = {"edit_tokens": t["predicted_n"], "edit_tps": round(t["predicted_per_second"], 1),
        "edit_acceptance": round(t["draft_n_accepted"] / t["draft_n"], 3) if t.get("draft_n") else None}

t = chat([{"role": "user", "content": long_prompt}], 384,
         chat_template_kwargs={"reasoning_effort": "low"})["timings"]
print(json.dumps({
    "label": label,
    "gen_tps_median": round(statistics.median(gen), 1), "gen_tps_min": round(min(gen), 1),
    "gen_tps_max": round(max(gen), 1),
    "draft_acceptance": round(statistics.mean(acc), 3) if acc else None,
    "long_prompt_tokens": t["prompt_n"], "pp_tps": round(t["prompt_per_second"], 1),
    "gen_tps_after_long_prompt": round(t["predicted_per_second"], 1), **edit,
}))
