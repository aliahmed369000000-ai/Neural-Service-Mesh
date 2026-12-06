# -*- coding: utf-8 -*-
"""بوابة النموذج مفتوح الأوزان: مصادقة، تحقق مدخلات، طابور محدود، وربط حقيقي بمسار استدلال العقدة."""
import asyncio
import threading
import time

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from ai import mesh_task_protocol as mt
from ai.open_weights_gateway import build_app, main

TOKEN = "t0k3n-for-tests"
AUTH = {"Authorization": f"Bearer {TOKEN}"}
BODY = {"messages": [{"role": "user", "content": "اختبار"}], "max_tokens": 32}


class FakeBackend:
    model_id = "fake/open-weights"
    device = "cpu"

    def __init__(self, ready=True, delay=0.0, answer="القرار: افحص ACK أولاً. الأسباب: أرخص فحص."):
        self.ready, self.delay, self.answer, self.calls = ready, delay, answer, []

    def generate(self, messages, max_new_tokens, temperature):
        self.calls.append((messages, max_new_tokens, temperature))
        time.sleep(self.delay)
        return self.answer, 5, 7


def _run(backend, scenario, **kw):
    """يشغّل scenario(client) على خادم aiohttp حقيقي بلا اعتماد على إضافات async في pytest."""
    async def go():
        async with TestClient(TestServer(build_app(backend, TOKEN, **kw))) as c:
            return await scenario(c)
    return asyncio.run(go())


def test_health_is_public_and_has_no_secret():
    async def sc(c):
        r = await c.get("/health")
        return r.status, await r.json(), await r.text()
    status, j, txt = _run(FakeBackend(), sc)
    assert status == 200 and j["ready"] is True and j["model"] == "fake/open-weights"
    assert TOKEN not in txt


def test_auth_required_everywhere_else():
    b = FakeBackend()

    async def sc(c):
        out = []
        for hdr in ({}, {"Authorization": "Bearer wrong"}, {"Authorization": TOKEN}, {"Authorization": "Bearer تجربة"}):
            out.append((await c.post("/v1/chat/completions", json=BODY, headers=hdr)).status)
            out.append((await c.get("/v1/models", headers=hdr)).status)
        return out
    assert set(_run(b, sc)) == {401}
    assert b.calls == []                                  # لا توليد قبل المصادقة


def test_chat_completion_openai_shape():
    b = FakeBackend()

    async def sc(c):
        r = await c.post("/v1/chat/completions", json=BODY, headers=AUTH)
        m = await c.get("/v1/models", headers=AUTH)
        return r.status, await r.json(), await m.json()
    status, j, models = _run(b, sc)
    assert status == 200 and j["object"] == "chat.completion"
    assert j["choices"][0]["message"] == {"role": "assistant", "content": b.answer}
    assert j["usage"]["total_tokens"] == 12 and j["model"] == "fake/open-weights"
    assert models["data"][0]["id"] == "fake/open-weights"


@pytest.mark.parametrize("body,code", [
    ({"messages": []}, "messages_must_be_list_of_1_to_24"),
    ({"messages": [{"role": "tool", "content": "x"}]}, "invalid_message"),
    ({"messages": [{"role": "user", "content": 5}]}, "invalid_message"),
    ({"messages": [{"role": "user", "content": "   "}]}, "messages_total_chars_must_be_1_to_12000"),
    ({"messages": [{"role": "user", "content": "x" * 12001}]}, "messages_total_chars_must_be_1_to_12000"),
    ({**BODY, "stream": True}, "stream_not_supported"),
    ({**BODY, "max_tokens": "abc"}, "invalid_generation_params"),
])
def test_input_validation(body, code):
    b = FakeBackend()

    async def sc(c):
        r = await c.post("/v1/chat/completions", json=body, headers=AUTH)
        return r.status, await r.json()
    status, j = _run(b, sc)
    assert status == 400 and j["error"]["code"] == code and b.calls == []


def test_invalid_json_and_caps():
    b = FakeBackend()

    async def sc(c):
        r = await c.post("/v1/chat/completions", data="{not json", headers=AUTH)
        await c.post("/v1/chat/completions", json={**BODY, "max_tokens": 99999, "temperature": 9}, headers=AUTH)
        return r.status
    assert _run(b, sc) == 400
    _, n, temp = b.calls[0]
    assert n == 512 and temp == 2.0                       # سقف التوكنات والحرارة


def test_model_loading_returns_503():
    async def sc(c):
        r = await c.post("/v1/chat/completions", json=BODY, headers=AUTH)
        h = await c.get("/health")
        return r.status, r.headers["Retry-After"], (await r.json())["error"]["code"], (await h.json())["ready"]
    assert _run(FakeBackend(ready=False), sc) == (503, "10", "model_loading", False)


def test_queue_limit_rejects_with_429_and_serves_rest():
    b = FakeBackend(delay=0.25)

    async def sc(c):
        rs = await asyncio.gather(*[c.post("/v1/chat/completions", json=BODY, headers=AUTH) for _ in range(4)])
        return sorted(r.status for r in rs), [r.headers.get("Retry-After") for r in rs if r.status == 429]
    codes, retry = _run(b, sc, max_queue=2)
    assert codes == [200, 200, 429, 429] and retry == ["5", "5"]
    assert len(b.calls) == 2


def test_backend_error_is_not_leaked():
    class Boom(FakeBackend):
        def generate(self, *a):
            raise RuntimeError("secret-internal-path /root/x")

    async def sc(c):
        r = await c.post("/v1/chat/completions", json=BODY, headers=AUTH)
        return r.status, await r.text()
    status, txt = _run(Boom(), sc)
    assert status == 500 and "RuntimeError" in txt and "secret-internal-path" not in txt


def test_build_app_refuses_empty_token():
    with pytest.raises(ValueError):
        build_app(FakeBackend(), "  ")


def test_cli_refuses_to_start_without_token(monkeypatch, capsys):
    monkeypatch.delenv("NSM_LOCAL_LLM_KEY", raising=False)
    assert main(["--port", "0"]) == 2
    assert "NSM_LOCAL_LLM_KEY" in capsys.readouterr().err


# ── الربط الحقيقي: استدلال العقدة ← LLMFallback(local) ← البوابة (HTTP فعلي) ─────────────
@pytest.fixture
def live_gateway():
    backend = FakeBackend()
    loop = asyncio.new_event_loop()
    holder = {}
    started = threading.Event()

    async def _run():
        runner = web.AppRunner(build_app(backend, TOKEN))
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        holder["port"] = site._server.sockets[0].getsockname()[1]
        holder["runner"] = runner
        started.set()

    t = threading.Thread(target=lambda: (asyncio.set_event_loop(loop), loop.run_until_complete(_run()), loop.run_forever()), daemon=True)
    t.start()
    assert started.wait(10)
    yield holder["port"], backend
    asyncio.run_coroutine_threadsafe(holder["runner"].cleanup(), loop).result(10)
    loop.call_soon_threadsafe(loop.stop)


def _env(monkeypatch, port, key=TOKEN):
    monkeypatch.setenv("NSM_LOCAL_LLM_URL", f"http://127.0.0.1:{port}/v1")
    monkeypatch.setenv("NSM_LOCAL_MODEL", "fake/open-weights")
    monkeypatch.setenv("NSM_LLM_PROVIDER_PREF", "local")
    if key is None:
        monkeypatch.delenv("NSM_LOCAL_LLM_KEY", raising=False)
    else:
        monkeypatch.setenv("NSM_LOCAL_LLM_KEY", key)


def test_node_reasoning_uses_open_weights_gateway_end_to_end(live_gateway, monkeypatch):
    port, backend = live_gateway
    _env(monkeypatch, port)
    out = mt.execute_reasoning_request({"task_id": "t1", "prompt": "ما أول فحص آمن؟", "require_live": True})
    assert out["ok"] is True and out["live_llm"] is True
    assert out["provider"] == "local" and out["model"] == "fake/open-weights"
    assert out["answer"] == backend.answer
    assert backend.calls and backend.calls[0][0][-1]["content"].startswith("ما أول فحص آمن؟")
    assert backend.calls[0][0][0]["role"] == "system"     # تعليمات الاستدلال المدقَّق وصلت للنموذج


def test_wrong_gateway_key_is_not_a_silent_success(live_gateway, monkeypatch):
    port, backend = live_gateway
    _env(monkeypatch, port, key="wrong")
    out = mt.execute_reasoning_request({"task_id": "t2", "prompt": "اختبار", "require_live": True})
    assert out["ok"] is False and out["error"] == "live_llm_unavailable"
    assert backend.calls == []


def test_missing_gateway_key_is_rejected_too(live_gateway, monkeypatch):
    port, backend = live_gateway
    _env(monkeypatch, port, key=None)
    out = mt.execute_reasoning_request({"task_id": "t3", "prompt": "اختبار", "require_live": True})
    assert out["ok"] is False and backend.calls == []


def test_multi_node_consensus_over_one_shared_model(live_gateway, monkeypatch):
    """عقد عدّة تسأل البوابة المشتركة ثم يُدمَج استدلالها بإجماع لامركزي."""
    port, backend = live_gateway
    _env(monkeypatch, port)
    results = []
    for i in range(3):
        r = mt.execute_reasoning_request({"task_id": f"n{i}", "prompt": "ما أول فحص؟", "require_live": True})
        r["node_id"] = f"mesh_node_{i + 1:02d}"
        results.append(r)
    merged = mt.merge_reasoning_results(results)
    assert merged["consensus_reached"] and merged["nodes_voted"] == 3
    assert mt.reputation_deltas_from_consensus(merged) == {f"mesh_node_0{i}": 1 for i in (1, 2, 3)}


def test_autoload_loads_model_in_background_then_serves():
    class Loadable(FakeBackend):
        def __init__(self):
            super().__init__(ready=False)

        def load(self):
            time.sleep(0.2)
            self.ready = True

    b = Loadable()

    async def sc(c):
        early = await c.post("/v1/chat/completions", json=BODY, headers=AUTH)
        await asyncio.sleep(0.6)
        late = await c.post("/v1/chat/completions", json=BODY, headers=AUTH)
        return early.status, late.status
    assert _run(b, sc, autoload=True) == (503, 200)


# ── قيم Qwen2.5 الحقيقية: المسار الحتمي لا يترك تعارضاً مع generation_config ─────────────
def test_transformers_version_guard():
    from ai.open_weights_gateway import check_transformers_version as chk
    chk("4.37.0"); chk("4.43.1"); chk("5.25.0"); chk("4.38.0.dev0"); chk("weird")
    with pytest.raises(RuntimeError, match="4.37"):
        chk("4.36.2")
    with pytest.raises(RuntimeError):
        chk("3.9.0")


def test_gen_kwargs_greedy_clears_sampling_flags_and_sampling_keeps_temperature():
    from ai.open_weights_gateway import build_gen_kwargs
    g = build_gen_kwargs(64, 0.0, 151643)
    assert g["do_sample"] is False and g["pad_token_id"] == 151643
    assert g["temperature"] is None and g["top_p"] is None and g["top_k"] is None
    s = build_gen_kwargs(64, 0.7, 151643)
    assert s["do_sample"] is True and s["temperature"] == 0.7
    assert "top_p" not in s and "top_k" not in s       # تبقى قيم generation_config للنموذج


def test_greedy_kwargs_pass_strict_generation_config_validation():
    pytest.importorskip("transformers")
    from transformers import GenerationConfig
    from ai.open_weights_gateway import build_gen_kwargs
    # القيم حرفياً من generation_config.json لـQwen/Qwen2.5-0.5B-Instruct
    base = dict(bos_token_id=151643, pad_token_id=151643, do_sample=True, eos_token_id=[151645, 151643],
                repetition_penalty=1.1, temperature=0.7, top_p=0.8, top_k=20)
    GenerationConfig(**{**base, **build_gen_kwargs(32, 0.0, 151643)}).validate(strict=True)
    with pytest.raises(ValueError):   # دليل أن الإصلاح ضروري: بدونه التحقق الصارم يرفض
        GenerationConfig(**{**base, "do_sample": False}).validate(strict=True)


def test_reasoning_temperature_env_makes_generation_deterministic(live_gateway, monkeypatch):
    """بلا NSM_REASONING_TEMPERATURE تُرسَل 0.4 (عيّنة عشوائية)؛ وبها 0 يصير التوليد حتمياً."""
    port, backend = live_gateway
    _env(monkeypatch, port)
    monkeypatch.delenv("NSM_REASONING_TEMPERATURE", raising=False)
    mt.execute_reasoning_request({"task_id": "d0", "prompt": "اختبار", "require_live": True})
    monkeypatch.setenv("NSM_REASONING_TEMPERATURE", "0")
    mt.execute_reasoning_request({"task_id": "d1", "prompt": "اختبار", "require_live": True})
    default_t, det_t = backend.calls[-2][2], backend.calls[-1][2]
    assert default_t > 0.05 and det_t <= 0.05


def test_reasoning_temperature_env_ignores_garbage(monkeypatch):
    for bad in ("", "abc", "-1", "nan", "inf"):
        monkeypatch.setenv("NSM_REASONING_TEMPERATURE", bad)
        assert mt._reasoning_temperature() is None
    monkeypatch.setenv("NSM_REASONING_TEMPERATURE", "0.2")
    assert mt._reasoning_temperature() == 0.2


# ── وضع بلا توكن (صريح) + حدود الإساءة ───────────────────────────────────────────────────
def _run_anon(backend, scenario, **kw):
    async def go():
        async with TestClient(TestServer(build_app(backend, "", allow_anonymous=True, **kw))) as c:
            return await scenario(c)
    return asyncio.run(go())


def test_anonymous_requires_explicit_opt_in():
    with pytest.raises(ValueError):
        build_app(FakeBackend(), "")
    with pytest.raises(ValueError):
        build_app(FakeBackend(), "  ", allow_anonymous=False)


def test_anonymous_serves_without_token_and_health_says_so():
    async def sc(c):
        r = await c.post("/v1/chat/completions", json=BODY)
        m = await c.get("/v1/models")
        h = await (await c.get("/health")).json()
        return r.status, m.status, h["auth"]
    assert _run_anon(FakeBackend(), sc) == (200, 200, "anonymous")


def test_anonymous_per_client_rate_limit_and_independent_clients():
    async def sc(c):
        a = [(await c.post("/v1/chat/completions", json=BODY, headers={"CF-Connecting-IP": "1.1.1.1"})).status
             for _ in range(4)]
        r = await c.post("/v1/chat/completions", json=BODY, headers={"CF-Connecting-IP": "1.1.1.1"})
        other = await c.post("/v1/chat/completions", json=BODY, headers={"CF-Connecting-IP": "2.2.2.2"})
        return a, r.status, int(r.headers["Retry-After"]), (await r.json())["error"]["code"], other.status
    a, st, retry, code, other = _run_anon(FakeBackend(), sc, anon_rate_per_min=4)
    assert a == [200] * 4 and st == 429 and 1 <= retry <= 61 and code == "rate_limited"
    assert other == 200                                   # عميل آخر لا يتأثر


def test_anonymous_global_limit_stops_ip_rotation():
    async def sc(c):
        out = []
        for i in range(5):
            out.append((await c.post("/v1/chat/completions", json=BODY,
                                     headers={"CF-Connecting-IP": f"9.9.9.{i}"})).status)
        return out
    assert _run_anon(FakeBackend(), sc, anon_rate_per_min=10, anon_global_per_min=3) == [200, 200, 200, 429, 429]


def test_anonymous_invalid_requests_still_validated():
    b = FakeBackend()

    async def sc(c):
        r = await c.post("/v1/chat/completions", json={"messages": []})
        return r.status
    assert _run_anon(b, sc) == 400 and b.calls == []


def test_token_mode_has_no_rate_limit_and_unchanged():
    async def sc(c):
        return [(await c.post("/v1/chat/completions", json=BODY, headers=AUTH)).status for _ in range(35)]
    assert set(_run(FakeBackend(), sc)) == {200}          # الحد يخص الوضع المجهول فقط


def test_cli_no_auth_flag_is_explicit(monkeypatch, capsys):
    import ai.open_weights_gateway as gw
    monkeypatch.delenv("NSM_LOCAL_LLM_KEY", raising=False)
    monkeypatch.delenv("NSM_GATEWAY_NO_AUTH", raising=False)
    assert gw.main(["--port", "0"]) == 2
    assert "--no-auth" in capsys.readouterr().err
    seen = {}
    monkeypatch.setattr(gw.web, "run_app", lambda app, **kw: seen.update(app=app, **kw))
    monkeypatch.setattr(gw, "TransformersBackend", lambda model, **kw: FakeBackend())
    assert gw.main(["--no-auth", "--port", "0"]) == 0 and "app" in seen
    assert "بلا مصادقة" in capsys.readouterr().err


def test_node_reasoning_works_against_anonymous_gateway_without_key(monkeypatch):
    backend = FakeBackend()
    loop = asyncio.new_event_loop()
    holder, started = {}, threading.Event()

    async def _start():
        runner = web.AppRunner(build_app(backend, "", allow_anonymous=True))
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        holder["port"], holder["runner"] = site._server.sockets[0].getsockname()[1], runner
        started.set()

    threading.Thread(target=lambda: (asyncio.set_event_loop(loop), loop.run_until_complete(_start()),
                                     loop.run_forever()), daemon=True).start()
    assert started.wait(10)
    try:
        _env(monkeypatch, holder["port"], key=None)       # العقدة بلا NSM_LOCAL_LLM_KEY
        out = mt.execute_reasoning_request({"task_id": "anon1", "prompt": "اختبار", "require_live": True})
        assert out["ok"] is True and out["live_llm"] is True and out["answer"] == backend.answer
    finally:
        asyncio.run_coroutine_threadsafe(holder["runner"].cleanup(), loop).result(10)
        loop.call_soon_threadsafe(loop.stop)


# ── نموذج يفكّر: فصل سلسلة التفكير عن الجواب، سياسة التفكير، ميزانية رموز، اختيار النموذج ─────────────
from ai.open_weights_gateway import (  # noqa: E402
    DEFAULT_MODEL, build_chat_prompt, choose_model, decode_new_tokens, split_reasoning,
    template_supports_thinking,
)


class ThinkBackend(FakeBackend):
    supports_thinking = True

    def __init__(self, raw="", n_out=7, **kw):
        super().__init__(**kw)
        self.raw, self.n_out = raw, n_out

    def generate(self, messages, max_new_tokens, temperature, thinking=None):
        self.calls.append((messages, max_new_tokens, temperature, thinking))
        return self.raw, 5, self.n_out


RAW = "نفحص ACK أولاً لأنه أرخص</think>\n\nالقرار: افحص ACK."


def _chat(backend, body=None, **kw):
    async def sc(c):
        r = await c.post("/v1/chat/completions", json={**BODY, **(body or {})}, headers=AUTH)
        return r.status, await r.json()
    return _run(backend, sc, **kw)


def test_split_reasoning_cases():
    assert split_reasoning("خطة</think>\n\nجواب") == ("خطة", "جواب", False)             # فتح التفكير مُدرَج بالقالب
    assert split_reasoning("<think>خطة</think>جواب") == ("خطة", "جواب", False)
    assert split_reasoning("<think>خطة بلا نهاية") == ("خطة بلا نهاية", "", True)        # فُتح ولم يُغلق
    assert split_reasoning("تفكير مقطوع", thinking=True, truncated=True) == ("تفكير مقطوع", "", True)
    assert split_reasoning("تفكير مقطوع", thinking=False, truncated=True) == ("", "تفكير مقطوع", False)
    assert split_reasoning("جواب عادي") == ("", "جواب عادي", False)
    assert split_reasoning("") == ("", "", False)


def test_chat_separates_reasoning_from_answer():
    status, j = _chat(ThinkBackend(RAW))
    msg = j["choices"][0]["message"]
    assert status == 200 and msg["content"] == "القرار: افحص ACK."          # العقدة لا ترى سلسلة التفكير
    assert msg["reasoning_content"] == "نفحص ACK أولاً لأنه أرخص"
    assert "</think>" not in msg["content"] and j["choices"][0]["finish_reason"] == "stop"


def test_thinking_policy_budget_and_request_override():
    b = ThinkBackend(RAW)
    _chat(b, thinking_budget=100)                                              # الافتراضي: مُطفأ
    assert b.calls[-1][1] == 32 and b.calls[-1][3] is False
    _chat(b, {"chat_template_kwargs": {"enable_thinking": True}}, thinking_budget=100)
    assert b.calls[-1][1] == 32 + 100 and b.calls[-1][3] is True               # ميزانية التفكير فوق طلب الجواب
    _chat(b, default_thinking=True, thinking_budget=100)                       # سياسة الخادم تُطبَّق إن غاب الطلب
    assert b.calls[-1][1] == 132 and b.calls[-1][3] is True
    _chat(b, {"chat_template_kwargs": {"enable_thinking": False}}, default_thinking=True, thinking_budget=100)
    assert b.calls[-1][1] == 32 and b.calls[-1][3] is False                    # الطلب يتغلّب على السياسة


def test_truncated_thinking_returns_empty_content_not_polluted_answer():
    b = ThinkBackend("تفكير طويل لم ينتهِ", n_out=132)                         # n_out == max_new → قُطع
    status, j = _chat(b, {"chat_template_kwargs": {"enable_thinking": True}}, thinking_budget=100)
    ch = j["choices"][0]
    assert status == 200 and ch["message"]["content"] == ""                    # العقدة تعدّه فشلاً نظيفاً فتُعيد على بديل
    assert ch["message"]["reasoning_content"] == "تفكير طويل لم ينتهِ"
    assert ch["finish_reason"] == "length" and j["nsm_thinking"] == {"enabled": True, "unfinished": True}


def test_invalid_chat_template_kwargs_rejected():
    for bad in ("x", {"enable_thinking": "yes"}, ["a"]):
        status, j = _chat(ThinkBackend(RAW), {"chat_template_kwargs": bad})
        assert status == 400 and j["error"]["code"] == "invalid_chat_template_kwargs"


def test_non_thinking_backend_unchanged_and_ignores_thinking_params():
    b = FakeBackend()                                                           # لا supports_thinking ولا وسيط thinking
    status, j = _chat(b, {"chat_template_kwargs": {"enable_thinking": True}})
    msg = j["choices"][0]["message"]
    assert status == 200 and "reasoning_content" not in msg and "nsm_thinking" not in j
    assert b.calls[-1][1] == 32 and len(b.calls[-1]) == 3


def test_health_reports_thinking_policy():
    async def sc(c):
        return await (await c.get("/health")).json()
    j = _run(ThinkBackend(RAW), sc, thinking_budget=100, default_thinking=True)
    assert j["thinking"] == {"supports": True, "default": True, "budget": 100}


def test_choose_model_chain_by_gpu_memory():
    big = "Qwen/Qwen3.8-27B"
    assert choose_model(None) == [DEFAULT_MODEL]                               # بلا GPU: لا نموذج تفكير بطيء
    assert choose_model(4.0) == [DEFAULT_MODEL]
    assert choose_model(5.5) == ["Qwen/Qwen3.5-2B", DEFAULT_MODEL]
    assert choose_model(14.7) == ["Qwen/Qwen3.5-9B", "Qwen/Qwen3.5-4B", "Qwen/Qwen3.5-2B", DEFAULT_MODEL]  # T4: 9B بـ4-bit
    assert choose_model(22.5)[0] == big                                         # L4: 27B بـ4-bit
    assert choose_model(40.0)[:2] == [big, "Qwen/Qwen3.5-9B"] and choose_model(40.0)[-1] == DEFAULT_MODEL


def test_resolve_quant_auto_by_fit():
    from ai.open_weights_gateway import resolve_quant
    big, nine, four = "Qwen/Qwen3.8-27B", "Qwen/Qwen3.5-9B", "Qwen/Qwen3.5-4B"
    assert resolve_quant(big, "auto", 22.5) == "4bit" and resolve_quant(big, "auto", 40.0) == "4bit"
    assert resolve_quant(big, "auto", 80.0) == "none"          # bf16 كامل يتسع
    assert resolve_quant(nine, "auto", 14.7) == "4bit"         # T4
    assert resolve_quant(nine, "auto", 24.0) == "none"
    assert resolve_quant(four, "auto", 14.7) == "none"
    assert resolve_quant(DEFAULT_MODEL, "auto", 14.7) == "none"  # نموذج غير معروف الحجم: بلا تكميم
    assert resolve_quant(big, "auto", None) == "none"            # CPU: bitsandbytes يحتاج CUDA
    assert resolve_quant(four, "4bit", 14.7) == "4bit" and resolve_quant(big, "none", 24.0) == "none"
    with pytest.raises(ValueError):
        resolve_quant(big, "8bit", 24.0)


def test_anonymous_has_no_rate_limit_by_default():
    async def sc(c):
        return [(await c.post("/v1/chat/completions", json=BODY, headers={"CF-Connecting-IP": "1.1.1.1"})).status
                for _ in range(150)]
    assert set(_run_anon(FakeBackend(), sc)) == {200}           # لا 429 رغم 150 طلباً من عميل واحد


def test_health_reports_quant_and_cli_default_has_no_limit(monkeypatch, capsys):
    import ai.open_weights_gateway as gw
    b = FakeBackend()
    b.quant = "4bit"

    async def sc(c):
        return (await (await c.get("/health")).json())["quant"]
    assert _run(b, sc) == "4bit"
    seen = {}
    monkeypatch.setattr(gw.web, "run_app", lambda app, **kw: seen.update(app=app))
    monkeypatch.setattr(gw, "TransformersBackend", lambda model, **kw: seen.update(quant=kw.get("quant")) or FakeBackend())
    monkeypatch.delenv("NSM_LOCAL_QUANT", raising=False)
    assert gw.main(["--no-auth", "--port", "0"]) == 0
    err = capsys.readouterr().err
    assert "بلا حد طلبات" in err and seen["quant"] == "auto"
    assert gw.main(["--no-auth", "--port", "0", "--anon-rate-per-min", "15", "--quant", "4bit"]) == 0
    assert "حد 15 طلب/دقيقة" in capsys.readouterr().err and seen["quant"] == "4bit"


class _Tok:
    all_special_tokens = ["<|im_end|>", "<think>", "</think>"]

    def __init__(self, template=None):
        self.chat_template, self.kw = template, None

    def decode(self, ids, skip_special_tokens=True):
        return "خطةجواب" if skip_special_tokens else "<think>خطة</think>جواب<|im_end|>"

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, **kw):
        self.kw = kw
        return "PROMPT"


def test_template_supports_thinking_detection():
    assert template_supports_thinking(_Tok("{% if enable_thinking %}x{% endif %}"))
    assert template_supports_thinking(_Tok("...<think>\n..."))
    assert template_supports_thinking(_Tok({"default": "a", "tool": "b <think>"}))
    assert not template_supports_thinking(_Tok("<|im_start|>user"))
    assert not template_supports_thinking(_Tok(None))


def test_decode_keeps_think_tags_but_strips_other_special_tokens():
    tok = _Tok()
    assert decode_new_tokens(tok, [1], keep_think=True) == "<think>خطة</think>جواب"   # حتى لو كانت الوسوم "خاصة"
    assert decode_new_tokens(tok, [1], keep_think=False) == "خطةجواب"                # المسار القديم لم يتغيّر


def test_chat_prompt_passes_enable_thinking_only_when_supported():
    t = _Tok()
    build_chat_prompt(t, [], thinking=True, supports_thinking=True)
    assert t.kw == {"enable_thinking": True}
    build_chat_prompt(t, [], thinking=False, supports_thinking=True)
    assert t.kw == {"enable_thinking": False}
    build_chat_prompt(t, [], thinking=True, supports_thinking=False)               # قالب لا يعرفه: لا وسائط زائدة
    assert t.kw == {}
    build_chat_prompt(t, [], thinking=None, supports_thinking=True)
    assert t.kw == {}
