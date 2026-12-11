"""Long-context test: a cold prompt of N tokens of Python source with three facts
hidden at 10%, 50% and 90% depth. Measures prompt processing, generation speed at
that depth, and whether the model retrieves all three facts.
usage: python3 depthtest.py TOKENS [LABEL]    e.g. python3 depthtest.py 120000"""
import glob, json, os, sys, time, urllib.request

BASE = "http://localhost:8080"
KEY = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "api-key")).read().strip()
target = int(sys.argv[1])
label = sys.argv[2] if len(sys.argv) > 2 else f"depth-{target}"
NEEDLES = [  # (depth, fact, answer)
    (0.1, "The staging cluster's deploy password is violet-harbor-42.", "violet-harbor-42"),
    (0.5, "The on-call engineer for the billing service is Ilsa Moreno.", "Ilsa Moreno"),
    (0.9, "The retry limit for the ingest queue is 17 attempts.", "17"),
]
QUESTION = ("\n\nThree facts were stated in comments somewhere above. Answer briefly: "
            "1) What is the staging cluster's deploy password? 2) Who is the on-call engineer "
            "for the billing service? 3) What is the retry limit for the ingest queue?")


def post(path, body, timeout=3600):
    req = urllib.request.Request(BASE + path, json.dumps(body).encode(),
                                 {"Content-Type": "application/json", "Authorization": f"Bearer {KEY}"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def ntokens(text):
    return len(post("/tokenize", {"content": text})["tokens"])


# Enough Python source, in a fixed order so every run builds the same prompt.
lib = os.path.dirname(os.__file__)
files = sorted(glob.glob(os.path.join(lib, "*.py")) + glob.glob(os.path.join(lib, "*", "*.py")))
text, est = [], 0
for f in files:
    t = open(f, errors="replace").read()
    text.append(f"# ---- {os.path.relpath(f, lib)}\n{t}\n")
    est += len(t)
    if est > target * 4.5:
        break
text = "".join(text)

# Trim to the target token count (the tokenizer is exact; chars per token vary).
budget = target - ntokens(QUESTION) - 200
lo, hi = 0, len(text)
while hi - lo > 2000:
    mid = (lo + hi) // 2
    if ntokens(text[:mid]) <= budget: lo = mid
    else: hi = mid
text = text[:lo]
for depth, fact, _ in sorted(NEEDLES, reverse=True):  # insert deepest first so offsets hold
    cut = text.rfind("\n", 0, int(len(text) * depth)) + 1
    text = text[:cut] + f"# NOTE: {fact}\n" + text[cut:]

prompt = text + QUESTION
t0 = time.time()
r = post("/v1/chat/completions", {
    "model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": prompt}],
    "max_tokens": 1024, "seed": 1234, "cache_prompt": False,
    "chat_template_kwargs": {"reasoning_effort": "low"}})
wall = time.time() - t0
t, answer = r["timings"], r["choices"][0]["message"].get("content") or ""
found = [a for _, _, a in NEEDLES if a.lower() in answer.lower()]
print(json.dumps({
    "label": label, "prompt_tokens": t["prompt_n"], "prompt_s": round(t["prompt_ms"] / 1000, 1),
    "pp_tps": round(t["prompt_per_second"], 1), "gen_tokens": t["predicted_n"],
    "gen_tps": round(t["predicted_per_second"], 1), "wall_s": round(wall, 1),
    "retrieved": f"{len(found)}/{len(NEEDLES)}", "answer": answer.strip()[:300]}))
