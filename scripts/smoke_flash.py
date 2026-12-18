#!/usr/bin/env python3
"""smoke_flash.py [--port 8000] : real completions against the Flash TP4 server (stdlib only).
math+reasoning split, tool call (auto + forced), streaming, vision (generated red PNG), C1 decode speed."""
import argparse, base64, json, struct, time, urllib.request, zlib
ap = argparse.ArgumentParser(); ap.add_argument("--port", default="8000"); ap.add_argument("--host", default="127.0.0.1")
ap.add_argument("--speed-tokens", type=int, default=400); a = ap.parse_args()
B = f"http://{a.host}:{a.port}/v1"
def post(path, body, timeout=600):
    req = urllib.request.Request(B + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r: return json.load(r)
model = json.load(urllib.request.urlopen(B + "/models", timeout=10))["data"][0]["id"]
print("model", model)
res = []
def chk(name, ok, info=""):
    res.append(ok); print(("PASS " if ok else "FAIL ") + name, info[:200])
S = {"temperature": 0.3, "top_p": 1.0, "min_p": 0.005}
t = time.time(); d = post("/chat/completions", {"model": model, "messages": [{"role": "user", "content": "What is 17*23? Answer with the number."}],
     "reasoning_effort": "low", "max_tokens": 600, **S}); m = d["choices"][0]["message"]
chk("math 17*23", "391" in (m.get("content") or ""), f"{time.time()-t:.1f}s content={m.get('content')!r} reasoning_chars={len(m.get('reasoning') or '')}")
tools = [{"type": "function", "function": {"name": "get_weather", "description": "Get the current weather for a city.",
          "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
d = post("/chat/completions", {"model": model, "messages": [{"role": "user", "content": "What's the weather in Paris right now?"}],
     "tools": tools, "tool_choice": "auto", "reasoning_effort": "low", "max_tokens": 600, **S}); tc = d["choices"][0]["message"].get("tool_calls") or []
chk("tool auto", bool(tc) and tc[0]["function"]["name"] == "get_weather" and "paris" in tc[0]["function"]["arguments"].lower(), json.dumps(tc)[:160])
d = post("/chat/completions", {"model": model, "messages": [{"role": "user", "content": "Tell me about Lyon."}], "tools": tools,
     "tool_choice": {"type": "function", "function": {"name": "get_weather"}}, "reasoning_effort": "low", "max_tokens": 600, **S})
tc = d["choices"][0]["message"].get("tool_calls") or []
chk("tool forced", bool(tc) and tc[0]["function"]["name"] == "get_weather", json.dumps(tc)[:160])
req = urllib.request.Request(B + "/chat/completions", json.dumps({"model": model, "stream": True, "max_tokens": 200, "reasoning_effort": "low",
      "messages": [{"role": "user", "content": "Count from 1 to 10."}], **S}).encode(), {"Content-Type": "application/json"})
chunks = 0; text = ""
with urllib.request.urlopen(req, timeout=300) as r:
    for line in r:
        line = line.decode().strip()
        if line.startswith("data: ") and line != "data: [DONE]":
            chunks += 1; dl = json.loads(line[6:])["choices"][0]["delta"]; text += dl.get("content") or ""
chk("streaming", chunks > 5 and "10" in text, f"chunks={chunks} text={text[:60]!r}")
def png(w, h, rgb):
    raw = b"".join(b"\x00" + bytes(rgb) * w for _ in range(h))
    ck = lambda t, d: struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xffffffff)
    return b"\x89PNG\r\n\x1a\n" + ck(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + ck(b"IDAT", zlib.compress(raw)) + ck(b"IEND", b"")
img = "data:image/png;base64," + base64.b64encode(png(64, 64, (220, 20, 20))).decode()
d = post("/chat/completions", {"model": model, "messages": [{"role": "user", "content": [{"type": "text", "text": "What single color fills this image? One word."},
     {"type": "image_url", "image_url": {"url": img}}]}], "reasoning_effort": "low", "max_tokens": 400, **S})
c = (d["choices"][0]["message"].get("content") or "").lower(); chk("vision red", "red" in c, repr(c[:80]))
t = time.time(); d = post("/chat/completions", {"model": model, "messages": [{"role": "user", "content": "Write a detailed 600-word story about a lighthouse keeper."}],
     "reasoning_effort": "low", "max_tokens": a.speed_tokens, "temperature": 0.0, "ignore_eos": True})
el = time.time() - t; n = d["usage"]["completion_tokens"]
print(f"SPEED C1: {n} tokens in {el:.1f}s = {n/el:.1f} tok/s end-to-end (incl. prefill+reasoning)")
print(f"SMOKE {sum(res)}/{len(res)} passed")
