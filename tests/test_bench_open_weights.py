# -*- coding: utf-8 -*-
"""سكربت القياس يعمل على بوابة حقيقية (خادم aiohttp) بنموذج وهمي: تقرير سليم، 429 تحت الضغط، فشل واضح."""
import asyncio
import importlib.util
import json
import pathlib
import sys
import threading

import pytest
from aiohttp import web

from ai.open_weights_gateway import build_app

_spec = importlib.util.spec_from_file_location(
    "bench_open_weights", pathlib.Path(__file__).resolve().parents[1] / "scripts" / "bench_open_weights.py")
bench = importlib.util.module_from_spec(_spec)
sys.modules["bench_open_weights"] = bench
_spec.loader.exec_module(bench)

TOKEN = "tok-bench"


class Backend:
    model_id, device = "fake/open-weights", "cpu"

    def __init__(self, ready=True, delay=0.0, answer="القرار: افحص ACK أولاً لأنه أرخص فحص ممكن."):
        self.ready, self.delay, self.answer = ready, delay, answer

    def generate(self, messages, max_new_tokens, temperature):
        import time
        time.sleep(self.delay)
        return self.answer, 5, 7


def _serve(backend, **kw):
    loop, holder, started = asyncio.new_event_loop(), {}, threading.Event()

    async def start():
        runner = web.AppRunner(build_app(backend, TOKEN, **kw))
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        holder["port"], holder["runner"] = site._server.sockets[0].getsockname()[1], runner
        started.set()

    threading.Thread(target=lambda: (asyncio.set_event_loop(loop), loop.run_until_complete(start()),
                                     loop.run_forever()), daemon=True).start()
    assert started.wait(10)
    return holder, loop


def _stop(holder, loop):
    asyncio.run_coroutine_threadsafe(holder["runner"].cleanup(), loop).result(10)
    loop.call_soon_threadsafe(loop.stop)


def _bench(port, tmp_path, monkeypatch, *extra):
    monkeypatch.setenv("NSM_LOCAL_LLM_KEY", TOKEN)
    out = tmp_path / "r.json"
    code = bench.main(["--url", f"http://127.0.0.1:{port}", "--out", str(out), "--load-timeout", "6", *extra])
    return code, json.loads(out.read_text(encoding="utf-8"))


def test_healthy_gateway_report(tmp_path, monkeypatch):
    holder, loop = _serve(Backend())
    try:
        code, rep = _bench(holder["port"], tmp_path, monkeypatch, "--burst", "4")
    finally:
        _stop(holder, loop)
    assert code == 0 and rep["verdict"] == "ok" and rep["load"]["ready"]
    assert rep["summary"]["sequential_ok"] == "4/4" and rep["summary"]["empty_answers"] == 0
    assert rep["summary"]["answers_mostly_arabic"] == 4 and rep["summary"]["tok_per_s_median"] > 0
    assert rep["burst"]["served"] == 4 and rep["burst"]["rejected_429"] == 0
    assert all("text" in r for r in rep["sequential"])          # الإجابات محفوظة للمراجعة


def test_burst_over_queue_limit_counts_429(tmp_path, monkeypatch):
    holder, loop = _serve(Backend(delay=0.4), max_queue=2)
    try:
        code, rep = _bench(holder["port"], tmp_path, monkeypatch, "--burst", "8")
    finally:
        _stop(holder, loop)
    b = rep["burst"]
    assert b["rejected_429"] >= 1 and b["served"] + b["rejected_429"] + b["other_failures"] == 8
    assert b["served"] >= 1 and b["other_failures"] == 0


def test_model_never_ready_fails_with_clear_verdict(tmp_path, monkeypatch):
    holder, loop = _serve(Backend(ready=False))
    try:
        code, rep = _bench(holder["port"], tmp_path, monkeypatch, "--load-timeout", "3")
    finally:
        _stop(holder, loop)
    assert code == 1 and rep["verdict"].startswith("fail") and rep["load"]["ready"] is False


def test_missing_key_exits_with_message(monkeypatch):
    monkeypatch.delenv("NSM_LOCAL_LLM_KEY", raising=False)
    with pytest.raises(SystemExit, match="NSM_LOCAL_LLM_KEY"):
        bench.main(["--url", "http://127.0.0.1:1"])


def test_helpers():
    assert bench.arabic_ratio("مرحبا بالعالم") > 0.99 and bench.arabic_ratio("hello") == 0.0
    assert bench.arabic_ratio("") == 0.0 and bench.pct([], 0.5) is None
    assert bench.pct([1, 2, 3, 4, 100], 0.95) == 100


# ── --thinking: مقارنة التفكير بعدمه على الجهاز الحقيقي ─────────────────────────────────────
class ThinkBackend(Backend):
    supports_thinking = True

    def __init__(self, raw=None, n_out=7, **kw):
        super().__init__(**kw)
        self.raw = raw or "نفحص ACK أولاً</think>\n\nالقرار: افحص ACK أولاً لأنه أرخص فحص ممكن."
        self.n_out, self.seen = n_out, []

    def generate(self, messages, max_new_tokens, temperature, thinking=None):
        self.seen.append(thinking)
        return (self.raw if thinking else self.answer), 5, self.n_out


def _bench_think(tmp_path, monkeypatch, backend, *extra):
    holder, loop = _serve(backend, thinking_budget=50)
    try:
        return _bench(holder["port"], tmp_path, monkeypatch, "--burst", "1", *extra)
    finally:
        _stop(holder, loop)


@pytest.mark.parametrize("flag,expected", [("on", True), ("off", False), ("default", False)])
def test_thinking_flag_reaches_gateway_and_is_reported(tmp_path, monkeypatch, flag, expected):
    b = ThinkBackend()
    code, rep = _bench_think(tmp_path, monkeypatch, b, "--thinking", flag)
    assert code == 0 and rep["summary"]["thinking"] == flag
    assert b.seen and all(s is expected for s in b.seen)               # default = سياسة الخادم (مُطفأة)
    assert all((r["reasoning_chars"] > 0) == expected for r in rep["sequential"])
    assert rep["summary"]["truncated_thinking"] == 0


def test_truncated_thinking_is_counted_and_warned(tmp_path, monkeypatch):
    b = ThinkBackend(raw="تفكير لم ينتهِ", n_out=10_000)                # n_out ≥ max_new → قُطع قبل الجواب
    code, rep = _bench_think(tmp_path, monkeypatch, b, "--thinking", "on")
    n = len(rep["sequential"])
    assert rep["summary"]["truncated_thinking"] == n and rep["summary"]["empty_answers"] == n
    assert rep["verdict"].startswith("warn") and code == 0
