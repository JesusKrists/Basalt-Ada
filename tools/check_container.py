"""Model-free test inside the isolated Docker image. See docs/platforms.md."""
import http.client
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def request(path, body=None):
    conn = http.client.HTTPConnection("127.0.0.1", 8080, timeout=5)
    try:
        conn.request("GET" if body is None else "POST", path,
                     None if body is None else json.dumps(body), {"Content-Type": "application/json"})
        response = conn.getresponse()
        if response.status != 200:
            raise RuntimeError(f"{path} returned {response.status}")
        return json.load(response)
    finally:
        conn.close()


def main():
    if os.getuid() == 0 or not os.statvfs("/").f_flag & os.ST_RDONLY:
        raise RuntimeError("run as a non-root user with --read-only")
    if os.listdir("/sys/class/net") != ["lo"]:
        raise RuntimeError("run with --network=none")
    for name in ("bin/basalt", "serve/server.py", "tools/check_container.py", "data/draft-vocab/qwen4-mtp.txt"):
        with Path(name).open("rb") as f:
            if not f.read(1):
                raise RuntimeError(f"empty file: {name}")
    server = subprocess.Popen([sys.executable, "-m", "serve.server", "--mock-engine",
                               "--host", "127.0.0.1", "--port", "8080"])
    try:
        deadline = time.monotonic() + 30
        while True:
            try:
                models = request("/v1/models")
                break
            except ConnectionRefusedError:
                if server.poll() is not None or time.monotonic() >= deadline:
                    raise
                time.sleep(0.1)
        result = request("/v1/chat/completions", {
            "model": models["data"][0]["id"], "max_tokens": 128,
            "messages": [{"role": "user", "content": "Hello"}],
        })
        choice, = result["choices"]
        if choice["finish_reason"] != "stop" or "Hello from the mock engine." not in choice["message"]["content"]:
            raise RuntimeError("unexpected mock completion")
    finally:
        server.terminate()
        try:
            server.wait(timeout=15)
        except subprocess.TimeoutExpired:
            server.kill()
            server.wait()
            raise
    if server.returncode:
        raise RuntimeError(f"server exited with {server.returncode}")
    print("Mock completion and shutdown passed")


if __name__ == "__main__":
    main()
