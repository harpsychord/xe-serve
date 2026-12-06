#!/usr/bin/env python3
"""Prefix-cache suite for multimodal (vision) requests, Qwen4-35B-A3B.

Companion to tests/test_prefix_cache_parity.py, which covers the text-only
cache. This suite covers the case that suite cannot reach: a request whose
message history contains an image.

Background
----------
As of v0.5.0 the scheduler gates prefix caching on the whole request:

    src/main.cpp:1858  const bool has_vis = !job->req.images.empty();
    src/main.cpp:1859  const bool pc_on = (!has_vis && prefix_cache_ != nullptr && ...);

`pc_on` false switches off Tier-1 live-slot reuse, the Tier-2 snapshot lookup
and the end-of-prefill save. Lines 1983 / 2027 / 2061 re-check
`vision_ctx.active()` for the checkpoint object and both save paths, and 2347
and 2777 do the same in the single-shot paths. The stated reason (comment at
2373) is that `<|image_pad|>` is a real token id, so a text prompt could in
principle reproduce an image prompt's token sequence and then restore a
snapshot that skipped the vision-embedding injection.

The gate is request-granular, but the hazard is boundary-granular. State at a
prefix that ENDS BEFORE the first image token was computed without any vision
embedding, so restoring it is safe for any image. State at or after an image
token is not. Measured on a Xe2 box before this suite existed: a text-only
multi-turn conversation cached 465/514 and 465/541 tokens, while the same
conversation with one image attached cached 0 on every turn, because the image
stays in the message history and every later turn is still a vision request.

Gates
-----
  V1 parity            every vision response is bit-identical to the same
                       request served with --no-prefix-cache
  V2 pre-image reuse   a conversation whose first user turn carries an image,
                       followed by text-only turns, must reuse the state that
                       precedes the first image token (cached_tokens > 0), and
                       must never restore past it (cached_tokens <= first
                       image token position)
  V3 anti-aliasing     two DIFFERENT images with the SAME dimensions produce
                       identical prompt token ids; each response must match
                       its own no-cache baseline, so a restored snapshot can
                       never carry one image's embeddings into another's run
  V4 metrics account.  vision requests must appear in the prefix-cache hit or
                       miss counters; today they are invisible to both

V2 and V4 are expected to FAIL against unmodified v0.5.0. They are the
regression tests that drive the fix. V1 and V3 must pass before and after it.

Usage (needs a GPU and the model, e.g. on a Xe2 box):

  python3 tests/test_vision_prefix_cache.py \
      --model /path/to/qwen4-35b-a3b-xebit4 \
      --ngram-table /path/to/qwen4-35b-a3b-PLE/ngram_int8_row128.bin \
      --device 1

--ngram-table is required for this model: the Qwen4 PLE layer fails closed
without a host N-gram table. Server logs are kept in a /tmp directory printed
at the end. Exits 0 on success, 1 on any gate failure.
"""
import argparse
import json
import signal
import struct
import subprocess
import sys
import tempfile
import time
import urllib.request
import zlib
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent

# ---------------------------------------------------------------------------
# Deterministic image + prompt fixtures.
#
# Images are written by a minimal PNG encoder rather than PIL so the suite has
# no third-party dependency. Both gate-V3 images use the SAME dimensions: the
# ViT grid comes from smart_resize on width/height alone, so two different
# pictures of one size yield the SAME <|image_pad|> run length and therefore
# the SAME prompt token ids. That is exactly the aliasing hazard.
# ---------------------------------------------------------------------------

IMAGE_W, IMAGE_H = 512, 384
IMAGE_TOKEN_ID = 248056  # <|image_pad|>, from config.json image_token_id


def _png_chunk(typ: bytes, data: bytes) -> bytes:
    return (struct.pack(">I", len(data)) + typ + data +
            struct.pack(">I", zlib.crc32(typ + data) & 0xFFFFFFFF))


def make_png(w: int, h: int, mode: int) -> bytes:
    """mode selects the pixel pattern; anything else is irrelevant to the cache."""
    rows = bytearray()
    for y in range(h):
        rows.append(0)  # filter type 0 (None)
        for x in range(w):
            if mode == 0:      # horizontal gradient, red-dominant
                rows += bytes(((x * 255) // max(w - 1, 1), 20, 40))
            elif mode == 1:    # vertical gradient, blue-dominant
                rows += bytes((20, 40, (y * 255) // max(h - 1, 1)))
            else:              # checkerboard
                v = 230 if ((x // 32) + (y // 32)) % 2 == 0 else 25
                rows += bytes((v, v, v))
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    return (b"\x89PNG\r\n\x1a\n" + _png_chunk(b"IHDR", ihdr) +
            _png_chunk(b"IDAT", zlib.compress(bytes(rows), 6)) +
            _png_chunk(b"IEND", b""))


def data_uri(png: bytes) -> str:
    import base64
    return "data:image/png;base64," + base64.b64encode(png).decode()


IMG_A = data_uri(make_png(IMAGE_W, IMAGE_H, 0))
IMG_B = data_uri(make_png(IMAGE_W, IMAGE_H, 1))

# Long enough to clear Tier2CheckpointPlan::kMinSystemPrefix (256 tokens), so
# the existing system-boundary checkpoint is a candidate restore point for a
# vision request even before any vision-specific boundary exists.
SYS = ("You are a precise assistant. Read the material carefully and answer only "
       "what is asked. " * 60)

# Substantial text placed BEFORE the image in the first user turn. Everything
# from the start of the conversation up to the image token is plain text state,
# so a later text-only turn may legitimately reuse it.
PRE_IMAGE = ("Background material follows. "
             "The archive catalogues seventeen thousand harbour records, each "
             "cross-referenced against tide tables and signal logs. "
             "Readers should note the discrepancies in the winter volumes. ") * 12

Q_SIBLING_A = "What colour dominates this image? Answer in one word.\n"
Q_SIBLING_B = "What colour dominates this image? Answer in one word.\n"  # identical text, different picture
FOLLOWUP = "Now repeat your previous answer in a slightly longer sentence.\n"


def conversation(image_uri: str, followups: int) -> list:
    """system + user(text + image) + (assistant, user text) * followups."""
    msgs = [{"role": "system", "content": SYS},
            {"role": "user", "content": [
                {"type": "text", "text": PRE_IMAGE},
                {"type": "image_url", "image_url": {"url": image_uri}}]}]
    for i in range(followups):
        msgs.append({"role": "assistant", "content": "A dominant colour pattern."})
        msgs.append({"role": "user", "content": FOLLOWUP})
    return msgs


# Master sequence. Labels are matched against the baseline phase by first
# occurrence, exactly as the text-only suite does.
SEQUENCE = [
    ("T0", conversation(IMG_A, 0)),   # cold, image present
    ("T1", conversation(IMG_A, 1)),   # text-only append after an image turn
    ("T2", conversation(IMG_A, 2)),   # two text-only appends
    ("S1", [{"role": "system", "content": SYS},
            {"role": "user", "content": [
                {"type": "text", "text": Q_SIBLING_A},
                {"type": "image_url", "image_url": {"url": IMG_A}}]}]),
    ("S2", [{"role": "system", "content": SYS},
            {"role": "user", "content": [
                {"type": "text", "text": Q_SIBLING_B},
                {"type": "image_url", "image_url": {"url": IMG_B}}]}]),
]


# ---------------------------------------------------------------------------
# Server management (mirrors tests/test_prefix_cache_parity.py)
# ---------------------------------------------------------------------------

class Server:
    def __init__(self, binary, model, kernels, device, port, extra_args, log_path,
                 max_seq, max_concurrent, ngram_table=None, args_think=False):
        cmd = [
            str(binary), "--serve",
            "--model", str(model),
            "--kernels", str(kernels),
            "--device", str(device),
            "--host", "127.0.0.1",
            "--port", str(port),
            "--max-seq", str(max_seq),
            "--max-concurrent", str(max_concurrent),
            "--vision",
            "--no-update-check",
        ]
        # The Qwen4 PLE layer fails closed without a host N-gram table; the model
        # directory alone is not enough to serve it.
        if ngram_table:
            cmd += ["--ngram-table", str(ngram_table)]
        cmd += list(extra_args)
        # This model emits a long reasoning trace by default. With thinking on,
        # a short max_tokens budget is consumed before any answer token, every
        # response comes back as empty content, and the V3 anti-aliasing gate
        # would compare two empty strings and pass for the wrong reason. The
        # suite therefore runs with thinking disabled unless --think is given.
        if not args_think:
            cmd.append("--no-think")
        self.port = port
        self.log_path = Path(log_path)
        self._log = open(self.log_path, "w")
        self.proc = subprocess.Popen(cmd, stdout=self._log, stderr=subprocess.STDOUT, cwd=str(REPO))

    def wait_ready(self, timeout_s):
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"server exited early (rc={self.proc.returncode}); see {self.log_path}")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/health", timeout=3) as r:
                    if r.status == 200:
                        return
            except Exception:
                time.sleep(2.0)
        raise RuntimeError(f"server not healthy after {timeout_s}s; see {self.log_path}")

    def log_text(self):
        try:
            return self.log_path.read_text(errors="replace")
        except OSError:
            return ""

    def stop(self):
        if self.proc.poll() is None:
            self.proc.send_signal(signal.SIGTERM)
            try:
                self.proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=10)
        try:
            self._log.close()
        except OSError:
            pass


def _post(port, path, obj, timeout_s=600):
    body = json.dumps(obj).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout_s) as r:
        return json.load(r)


def chat(port, messages, max_tokens, timeout_s=600):
    resp = _post(port, "/v1/chat/completions",
                 {"model": "qwen4", "messages": messages, "max_tokens": max_tokens,
                  "temperature": 0, "stream": False}, timeout_s)
    usage = resp.get("usage", {}) or {}
    details = usage.get("prompt_tokens_details", {}) or {}
    return {
        "text": resp["choices"][0]["message"]["content"],
        "prompt_tokens": usage.get("prompt_tokens", 0),
        "cached_tokens": details.get("cached_tokens"),
        "prompt_ms": (resp.get("timings", {}) or {}).get("prompt_ms", 0.0),
    }


def tokenize(port, messages):
    return _post(port, "/tokenize", {"messages": messages}, timeout_s=120)


def metrics(port):
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics", timeout=10) as r:
        body = r.read().decode()
    out = {}
    for line in body.splitlines():
        if line.startswith("#") or not line.strip():
            continue
        name, _, val = line.rpartition(" ")
        try:
            out[name] = float(val)
        except ValueError:
            continue
    return out


def first_image_pos(port, messages):
    """Index of the first <|image_pad|> token in the rendered prompt."""
    ids = tokenize(port, messages).get("tokens") or []
    for i, tid in enumerate(ids):
        if tid == IMAGE_TOKEN_ID:
            return i
    return None


def run_phase(name, args, port, extra_args, logdir):
    print(f"\n=== phase '{name}': port {port} {' '.join(extra_args)}")
    srv = Server(args.bin, args.model, args.kernels, args.device, port, extra_args,
                 Path(logdir) / f"{name}.log", args.max_seq, args.max_concurrent,
                 args.ngram_table, args.think)
    try:
        srv.wait_ready(args.load_timeout)
        results = []
        for label, msgs in SEQUENCE:
            r = chat(srv.port, msgs, args.max_tokens)
            r["label"] = label
            results.append(r)
            ct = r["cached_tokens"]
            print(f"  {label:3s} prompt_tokens={r['prompt_tokens']:5d} "
                  f"cached={str(ct):>5} prompt_ms={r['prompt_ms']:8.1f}")
        return srv, results
    except Exception:
        srv.stop()
        raise


def assert_startup_mode(srv, expect_substr, phase):
    line = next((l for l in srv.log_text().splitlines() if l.startswith("[prefix-cache]")), "")
    if expect_substr not in line:
        raise RuntimeError(f"phase '{phase}': expected '[prefix-cache] ...{expect_substr}...' in startup log, got: {line!r}")
    print(f"  startup: {line.strip()}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description="Prefix-cache suite for vision (multimodal) requests")
    ap.add_argument("--model", required=True, help="Path to the Qwen4-35B-A3B model directory")
    ap.add_argument("--bin", default=str(REPO / "build" / "xe-serve"))
    ap.add_argument("--kernels", default=str(REPO / "kernels"))
    ap.add_argument("--ngram-table", default=None,
                    help="host N-gram table for the Qwen4 PLE layer; required for this model "
                         "(it fails closed without one)")
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--port-base", type=int, default=8200, help="phases use port-base and port-base+1")
    ap.add_argument("--max-seq", type=int, default=8192)
    ap.add_argument("--max-concurrent", type=int, default=1)
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--think", action="store_true",
                    help="leave the model's reasoning trace enabled; the default disables it so "
                         "responses are short and comparable")
    ap.add_argument("--load-timeout", type=int, default=300)
    args = ap.parse_args()

    failures = []
    notes = []
    logdir = Path(tempfile.mkdtemp(prefix="pcvision-"))
    print(f"server logs: {logdir}")

    try:
        # ---- fixture sanity ----------------------------------------------
        # One throwaway server exists only to render the fixtures through the
        # same code path the real phases use, so token counts and the image
        # boundary are measured, not assumed.
        probe = Server(args.bin, args.model, args.kernels, args.device, args.port_base + 2,
                       [], Path(logdir) / "probe.log", args.max_seq, args.max_concurrent,
                       args.ngram_table, args.think)
        try:
            probe.wait_ready(args.load_timeout)
            sys_ids = tokenize(probe.port, [{"role": "system", "content": SYS}]).get("tokens") or []
            if len(sys_ids) < 256:
                raise RuntimeError(f"SYS fixture encodes to {len(sys_ids)} tokens; Tier2CheckpointPlan::"
                                   f"kMinSystemPrefix is 256, so the system checkpoint would never be "
                                   f"created and gate V2 could not pass. Lengthen SYS.")
            t0_ids = tokenize(probe.port, conversation(IMG_A, 0)).get("tokens") or []
            pos_a = first_image_pos(probe.port, conversation(IMG_A, 0))
            s1_ids = tokenize(probe.port, SEQUENCE[3][1]).get("tokens") or []
            s2_ids = tokenize(probe.port, SEQUENCE[4][1]).get("tokens") or []
        finally:
            probe.stop()

        print(f"  fixture: SYS={len(sys_ids)} tokens, T0 prompt={len(t0_ids)} tokens, "
              f"first image token at {pos_a}")
        if pos_a is None:
            failures.append("V3 fixture: no <|image_pad|> token found in the rendered prompt; "
                            "is --vision active and is the data URI a valid PNG?")
        # The two sibling prompts must render to IDENTICAL token ids. They carry
        # the same text and the same image dimensions, so only the picture bytes
        # differ. That is precisely the aliasing hazard the gate protects.
        if s1_ids != s2_ids:
            failures.append(f"V3 fixture: the sibling prompts do not render to identical token ids "
                            f"(lengths {len(s1_ids)} vs {len(s2_ids)}); the aliasing test would be "
                            f"vacuous")

        # ---- phase 1: baseline (no cache) --------------------------------
        srv_b, base = run_phase("baseline", args, args.port_base, ["--no-prefix-cache"], logdir)
        assert_startup_mode(srv_b, "disabled", "baseline")
        srv_b.stop()
        base_by_label = {}
        for r in base:
            base_by_label.setdefault(r["label"], []).append(r)

        # ---- phase 2: cache enabled --------------------------------------
        srv_c, cached = run_phase("cache", args, args.port_base + 1, [], logdir)
        assert_startup_mode(srv_c, "enabled", "cache")

        # V1 parity: every response bit-identical to the no-cache baseline.
        v1_ok = True
        for r in cached:
            b = base_by_label[r["label"]][0]
            if r["text"] != b["text"]:
                v1_ok = False
                failures.append(f"V1 parity: '{r['label']}' differs from baseline")
        print(f"\n[V1 parity         ] {'PASS' if v1_ok else 'FAIL'} ({len(cached)} responses vs baseline)")

        # V2 pre-image reuse: text-only turns appended after an image turn must
        # reuse the state before the first image token, and must not restore
        # past it.
        v2_ok = True
        v2_detail = []
        for label in ("T1", "T2"):
            r = next(x for x in cached if x["label"] == label)
            ct = r["cached_tokens"] or 0
            fired = ct > 0
            bounded = (pos_a is None) or (ct <= pos_a)
            v2_detail.append(f"{label}: cached={ct}" + ("" if fired else " (no reuse)"))
            if not fired:
                v2_ok = False
                failures.append(f"V2 pre-image reuse: '{label}' cached 0 tokens; the prefix before "
                                f"the first image token is plain text state and should be reusable")
            if not bounded:
                v2_ok = False
                failures.append(f"V2 restore-past-image: '{label}' cached {ct} tokens, past the first "
                                f"image token at {pos_a}; a snapshot spanning an image must never be "
                                f"restored for a different vision run")
        print(f"[V2 pre-image reuse] {'PASS' if v2_ok else 'FAIL'} ({'; '.join(v2_detail)})")

        # V3 anti-aliasing: same token ids, different image bytes.
        c1 = next(x for x in cached if x["label"] == "S1")
        c2 = next(x for x in cached if x["label"] == "S2")
        b1 = base_by_label["S1"][0]
        b2 = base_by_label["S2"][0]
        v3_ok = (c1["text"] == b1["text"]) and (c2["text"] == b2["text"])
        if not v3_ok:
            failures.append("V3 anti-aliasing: a sibling image response differs from its own "
                            "no-cache baseline; a restored snapshot may be carrying another "
                            "image's vision embeddings")
        if c1["text"] == c2["text"]:
            notes.append("V3 warn: the two different images produced identical text "
                         f"({c1['text']!r}); the aliasing hazard is still covered by the baseline "
                         "comparison, but the fixture is not exercising visual discrimination")
        else:
            notes.append(f"V3 info: image A -> {c1['text']!r}, image B -> {c2['text']!r}")
        print(f"[V3 anti-aliasing  ] {'PASS' if v3_ok else 'FAIL'} (identical token ids, different image bytes)")

        # V4 metrics accounting: vision requests must be visible to the counters.
        # The cache phase was just driven by run_phase(); re-fire one request and
        # watch the counters move.
        m0 = metrics(srv_c.port)
        chat(srv_c.port, conversation(IMG_A, 0), args.max_tokens)
        m1 = metrics(srv_c.port)
        hits = (m1.get('xe_serve_prefix_cache_hits_total{tier="live"}', 0) - m0.get('xe_serve_prefix_cache_hits_total{tier="live"}', 0) +
                m1.get('xe_serve_prefix_cache_hits_total{tier="snapshot"}', 0) - m0.get('xe_serve_prefix_cache_hits_total{tier="snapshot"}', 0))
        miss = m1.get("xe_serve_prefix_cache_misses_total", 0) - m0.get("xe_serve_prefix_cache_misses_total", 0)
        srv_c.stop()

        v4_ok = (hits + miss) >= 1
        if not v4_ok:
            failures.append("V4 metrics accounting: a vision request moved neither the hit nor the "
                            "miss counter; vision traffic is invisible to /metrics and dashboards "
                            "understate the problem")
        print(f"[V4 metrics account] {'PASS' if v4_ok else 'FAIL'} (1 vision request -> hits={hits:.0f} misses={miss:.0f})")

    finally:
        print(f"\nserver logs kept in: {logdir}")

    print()
    for n in notes:
        print(n)
    if failures:
        print("\nFAILURES:")
        for f in failures:
            print("  -", f)
        sys.exit(1)
    print("ALL VISION PREFIX-CACHE CHECKS PASSED")


if __name__ == "__main__":
    main()