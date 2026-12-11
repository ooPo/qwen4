"""Functional tests for the running server: tool calls, reasoning effort, turning
thinking off, and image input. Exits non-zero if anything that should work fails.
usage: python3 functest.py"""
import base64, json, os, struct, sys, urllib.error, urllib.request, zlib

URL = "http://localhost:8080/v1/chat/completions"
KEY = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "api-key")).read().strip()
failed = []


def chat(**body):
    body = {"model": "qwen4-35b-a3b", "max_tokens": 1024, "seed": 1234, **body}
    req = urllib.request.Request(URL, json.dumps(body).encode(),
                                 {"Content-Type": "application/json", "Authorization": f"Bearer {KEY}"})
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        return {"error": e.read().decode()[:300]}


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}{'  ' + detail if detail else ''}")
    if not ok:
        failed.append(name)


def msg(r):
    return r["choices"][0]["message"] if "choices" in r else {}


# Tool call, then a turn with the tool's result.
tools = [{"type": "function", "function": {"name": "read_file", "description": "Read a file",
          "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}}]
msgs = [{"role": "user", "content": "What's in /etc/hostname? Use the tool."}]
r = chat(messages=msgs, tools=tools)
calls = msg(r).get("tool_calls") or []
check("tool call", len(calls) == 1 and calls[0]["function"]["name"] == "read_file"
      and json.loads(calls[0]["function"]["arguments"]).get("path") == "/etc/hostname", r.get("error", ""))
if calls:
    msgs += [msg(r), {"role": "tool", "tool_call_id": calls[0]["id"], "content": "gpu-box\n"}]
    r = chat(messages=msgs, tools=tools)
    check("tool result turn", "gpu-box" in (msg(r).get("content") or ""), r.get("error", ""))

# Reasoning effort.
q = [{"role": "user", "content": "What is 17*23?"}]
for name, kw, thinks in [
        ("effort high (default)", {}, True),
        ("effort low", {"chat_template_kwargs": {"reasoning_effort": "low"}}, True),
        ("effort xhigh", {"chat_template_kwargs": {"reasoning_effort": "xhigh"}}, True),
        ("thinking off: enable_thinking false", {"chat_template_kwargs": {"enable_thinking": False}}, False),
        ("thinking off: top-level reasoning_effort", {"reasoning_effort": "off"}, False)]:
    r = chat(messages=q, **kw)
    m = msg(r)
    # With thinking off there must be no reasoning (the model may skip it on any level).
    ok = "391" in (m.get("content") or "") and (thinks or not m.get("reasoning_content"))
    check(name, ok, r.get("error", ""))

# Known limitations: reported, not failures. A change here is worth a README update.
for name, kw in [("effort medium", {"chat_template_kwargs": {"reasoning_effort": "medium"}}),
                 ("effort off in chat_template_kwargs", {"chat_template_kwargs": {"reasoning_effort": "off"}})]:
    r = chat(messages=q, **kw)
    print(f"INFO  {name}: {'still rejected' if 'error' in r else 'NOW ACCEPTED (update the README)'}")


# Image input: a 64x64 PNG, left half red, right half blue.
def png(w, h):
    rows = b"".join(b"\0" + b"".join(b"\xff\0\0" if x < w // 2 else b"\0\0\xff" for x in range(w)) for _ in range(h))
    ch = lambda t, d: struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d))
    return (b"\x89PNG\r\n\x1a\n" + ch(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + ch(b"IDAT", zlib.compress(rows)) + ch(b"IEND", b""))


img = "data:image/png;base64," + base64.b64encode(png(64, 64)).decode()
r = chat(messages=[{"role": "user", "content": [{"type": "image_url", "image_url": {"url": img}},
         {"type": "text", "text": "What two colours are in this image, left and right?"}]}],
         chat_template_kwargs={"reasoning_effort": "low"})
c = (msg(r).get("content") or "").lower()
check("image input", "red" in c and "blue" in c, r.get("error", ""))

print(f"\n{len(failed)} failed" + (f": {', '.join(failed)}" if failed else ""))
sys.exit(1 if failed else 0)
