"""Check for upstream updates to the llama.cpp server image and the model files.

usage:
  python3 upgrade-check.py          report only (changes nothing)
  python3 upgrade-check.py --test   also pull the newest image, run it in place of the
                                    pinned one, run functest.py and bench.py, then go
                                    back to the pinned image (interrupts opencode)
  python3 upgrade-check.py --pin    rewrite docker-compose.yml to the newest image
                                    (after --test passed) and restart the server

Model files are never downloaded here: if they changed upstream, it says so and how.
"""
import json, os, re, subprocess, sys, time, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
COMPOSE = os.path.join(HERE, "docker-compose.yml")
IMAGE_REPO = "ghcr.io/ggml-org/llama.cpp"
TAG = "server-cuda"
HF_REPO = "unsloth/Qwen4-35B-A3B-GGUF"
HF_FILES = {  # local name -> path in the Hugging Face repo
    "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf": "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
    "Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf": "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf",
    "mmproj-F16.gguf": "mmproj-F16.gguf",
    "Qwen4-35B-A3B-engram-Q8_0.gguf_file": "engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file",
}
# Open llama.cpp PRs worth knowing about when they merge.
WATCH_PRS = {33695: "DFlash2 drafter for Qwen4-35B-A3B (Unsloth's MTP/dflash-* files)"}
# Commit titles worth listing between the pinned and the newest build.
INTERESTING = re.compile(r"qwen4|mtp|dflash|spec|draft|ngram|moe-cache|\bple\b|sparse|q8_0|kv cache|server|chat|jinja|tool|cuda", re.I)


def get(url, headers=None):
    req = urllib.request.Request(url, headers={"User-Agent": "upgrade-check", **(headers or {})})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read(), r.headers


def get_json(url, headers=None):
    return json.loads(get(url, headers)[0])


def run(*cmd, env=None, check=True):
    return subprocess.run(cmd, cwd=HERE, env={**os.environ, **(env or {})}, check=check,
                          capture_output=True, text=True)


def pinned_image():
    m = re.search(r"QWEN4_IMAGE:-(" + re.escape(IMAGE_REPO) + r"@sha256:[0-9a-f]{64})\}", open(COMPOSE).read())
    if not m:
        sys.exit("can't find the pinned image in docker-compose.yml")
    return m.group(1)


def latest_image():
    token = get_json(f"https://ghcr.io/token?scope=repository:{IMAGE_REPO.split('/', 1)[1]}:pull")["token"]
    _, h = get(f"https://ghcr.io/v2/{IMAGE_REPO.split('/', 1)[1]}/manifests/{TAG}", {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.oci.image.index.v1+json, application/vnd.docker.distribution.manifest.list.v2+json"})
    return f"{IMAGE_REPO}@{h['docker-content-digest']}"


def image_build(image):
    """(build, commit) from llama-server --version; pulls the image if needed."""
    if run("docker", "image", "inspect", image, check=False).returncode != 0:
        print(f"  pulling {image} ...")
        run("docker", "pull", image)
    r = run("docker", "run", "--rm", "--entrypoint", "/app/llama-server", image, "--version", check=False)
    out = r.stdout + r.stderr
    m = re.search(r"build (\d+), commit ([0-9a-f]+)", out)
    return (m.group(1), m.group(2)) if m else (None, None)


def wait_healthy(timeout=600):
    start = time.time()
    while time.time() - start < timeout:
        try:
            get("http://localhost:8080/health")
            return True
        except Exception:
            if run("docker", "ps", "-q", "-f", "name=qwen4", "-f", "status=running").stdout.strip() == "":
                return False
            time.sleep(3)
    return False


def check_image(test):
    print("== llama.cpp server image")
    pinned, latest = pinned_image(), latest_image()
    if pinned == latest:
        print(f"  up to date ({latest.split('@')[1][:19]}...)")
        return None
    print(f"  pinned: {pinned.split('@')[1][:19]}...  newest {TAG}: {latest.split('@')[1][:19]}...")
    if not test:
        print("  run with --test to pull it and test it")
        return latest
    (old_b, old_c), (new_b, new_c) = image_build(pinned), image_build(latest)
    print(f"  build {old_b} ({old_c}) -> build {new_b} ({new_c})")
    if old_c and new_c:
        try:
            cmp = get_json(f"https://api.github.com/repos/ggml-org/llama.cpp/compare/{old_c}...{new_c}")
            titles = [c["commit"]["message"].split("\n")[0] for c in cmp.get("commits", [])]
            hits = [t for t in titles if INTERESTING.search(t)]
            print(f"  {cmp.get('ahead_by', len(titles))} commits, of which relevant:")
            for t in hits:
                print(f"    {t[:150]}")
        except Exception as e:
            print(f"  (couldn't list commits: {e})")
    return latest


def test_image(image):
    print(f"\n== testing {image.split('@')[1][:19]}... (server restarts twice)")
    ok = False
    try:
        run("docker", "compose", "up", "-d", "--force-recreate", env={"QWEN4_IMAGE": image})
        if not wait_healthy():
            print("  FAILED: server didn't start; last log lines:")
            print(run("docker", "compose", "logs", "--tail", "30", check=False).stdout)
            return False
        ft = subprocess.run([sys.executable, "-I", os.path.join(HERE, "functest.py")], cwd=HERE)
        print("\n  bench.py (compare with the results in TESTING.md):")
        subprocess.run([sys.executable, "-I", os.path.join(HERE, "bench.py"), "new-build"], cwd=HERE)
        ok = ft.returncode == 0
    finally:
        print("\n  back to the pinned image ...")
        run("docker", "compose", "up", "-d", "--force-recreate", check=False)
        print("  pinned server is back" if wait_healthy()
              else "  pinned server did NOT come back: check docker compose logs")
    print(f"  functional tests {'passed' if ok else 'FAILED'}"
          + ("; if bench.py looks no worse, pin it with --pin" if ok else ""))
    return ok


def pin(image):
    s = open(COMPOSE).read()
    old = pinned_image()
    build, commit = image_build(image)
    s = s.replace(old, image)
    s = re.sub(r"\(\d{4}-\d\d-\d\d, build \d+, commit [0-9a-f]+\)",
               f"({time.strftime('%Y-%m-%d')}, build {build}, commit {commit})", s)
    open(COMPOSE, "w").write(s)
    print(f"  docker-compose.yml now pins build {build}; restarting ...")
    run("docker", "compose", "up", "-d", "--force-recreate")
    print("  server healthy" if wait_healthy() else "  server did NOT come up: check docker compose logs")
    print("  update the server build in README.md and the results in TESTING.md, then commit")


def check_models():
    print("\n== model files (unsloth/Qwen4-35B-A3B-GGUF)")
    expected = dict(line.split()[::-1] for line in open(os.path.join(HERE, "models.sha256")) if line.strip())
    tree = {}
    for folder in {os.path.dirname(p) for p in HF_FILES.values()}:
        url = f"https://huggingface.co/api/models/{HF_REPO}/tree/main" + (f"/{folder}" if folder else "")
        tree.update({e["path"]: e for e in get_json(url) if e.get("lfs")})
    changed = False
    for local, remote in HF_FILES.items():
        up = tree.get(remote, {}).get("lfs", {}).get("oid")
        if up == expected.get(local):
            print(f"  up to date  {local}")
        else:
            changed = True
            print(f"  CHANGED     {local}\n              ours {expected.get(local, '?')[:12]}...  upstream {(up or 'missing')[:12]}...")
    if changed:
        print("  Read the commit history below and the repo's READMEs before downloading; for an")
        print("  MTP-only change, Unsloth's MTP/graft_mtp.py patches the file in place. Afterwards,")
        print("  update models.sha256 and check with: cd models && sha256sum -c ../models.sha256")
    commits = get_json(f"https://huggingface.co/api/models/{HF_REPO}/commits/main")[:5]
    print("  latest commits:")
    for c in commits:
        print(f"    {c['date'][:10]}  {c['title'][:110]}")


def check_prs():
    print("\n== watched llama.cpp pull requests")
    for n, why in WATCH_PRS.items():
        try:
            pr = get_json(f"https://api.github.com/repos/ggml-org/llama.cpp/pulls/{n}")
            state = "MERGED " + pr["merged_at"][:10] if pr.get("merged_at") else pr["state"]
            print(f"  #{n} {state}: {why}")
        except Exception as e:
            print(f"  #{n}: couldn't check ({e})")


def main():
    sys.stdout.reconfigure(line_buffering=True)  # keep order with the test scripts' output
    args = set(sys.argv[1:])
    if args - {"--test", "--pin"}:
        sys.exit(__doc__)
    latest = check_image(test="--test" in args or "--pin" in args)
    if latest and "--pin" in args:
        pin(latest)
    elif latest and "--test" in args:
        test_image(latest)
    check_models()
    check_prs()


if __name__ == "__main__":
    main()
