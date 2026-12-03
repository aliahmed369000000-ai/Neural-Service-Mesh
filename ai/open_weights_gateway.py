# -*- coding: utf-8 -*-
"""
ai/open_weights_gateway.py — بوابة نموذج مفتوح الأوزان لعقد NSM (Colab/Kaggle/محلي)
==============================================================================
تُحمِّل نسخة **واحدة** من نموذج مفتوح الأوزان (الافتراضي Qwen2.5-0.5B-Instruct) وتكشفها
عبر واجهة متوافقة مع OpenAI (`POST /v1/chat/completions`) محمية بتوكن Bearer. عقد NSM
(`execute_reasoning_request` ← `LLMFallback`) تستهلكها بلا أي تغيير في مسار الاستدلال:

    NSM_LOCAL_LLM_URL=http://127.0.0.1:7799/v1   # ينتهي بـ /v1 ⇒ صيغة OpenAI
    NSM_LOCAL_LLM_KEY=<التوكن نفسه>               # يُرسَل كـ Authorization: Bearer
    NSM_LOCAL_MODEL=Qwen/Qwen2.5-0.5B-Instruct
    NSM_LLM_PROVIDER_PREF=local                   # اختياري: لا مزوّد سحابي إطلاقاً

التشغيل:
    NSM_LOCAL_LLM_KEY=... python -m ai.open_weights_gateway --port 7799

ملاحظات تصميم:
  • نسخة واحدة من النموذج لكل جلسة (لا 28 نسخة) والتوليد متسلسل بقفل واحد؛ الطلبات الزائدة
    عن --max-queue تُرفض فوراً بـ429 (Retry-After) بدل أن تتراكم وتنتهي مهلتها.
  • التحميل يجري في الخلفية: /health يعمل فوراً ويُظهر ready=false، و/v1/chat/completions
    يعيد 503 model_loading حتى يكتمل التحميل.
  • /health عام ولا يحوي أسراراً؛ كل ما عداه يتطلب Bearer (مقارنة ثابتة الزمن).
  • لا يُنفَّذ أي كود من النموذج أو من الطلب (trust_remote_code=False)، والبث stream غير مدعوم.
"""
from __future__ import annotations

import argparse
import asyncio
import collections
import logging
import os
import re
import secrets
import sys
import time
import uuid
from typing import Any, Dict, List, Optional, Tuple

from aiohttp import web

logger = logging.getLogger("OpenWeightsGateway")

DEFAULT_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
TOKEN_ENV = "NSM_LOCAL_LLM_KEY"
MAX_TOTAL_CHARS = 12000
MAX_NEW_TOKENS_CAP = 512
_ROLES = {"system", "user", "assistant"}


MIN_TRANSFORMERS = (4, 37)  # معمارية qwen2 غير معروفة قبلها (KeyError: 'qwen2')


def check_transformers_version(version: str, minimum: Tuple[int, int] = MIN_TRANSFORMERS) -> None:
    """يرفض إصدار transformers الأقدم من الحدّ برسالة واضحة بدل KeyError غامض عند تحميل Qwen2."""
    nums = []
    for part in str(version).split(".")[:2]:
        m = re.match(r"\d+", part)
        if not m:
            return  # صيغة غير مألوفة (نسخة تطوير): لا نحجب بلا دليل
        nums.append(int(m.group()))
    if len(nums) == 2 and tuple(nums) < minimum:
        raise RuntimeError(
            f"transformers {version} أقدم من الحد الأدنى {'.'.join(map(str, minimum))} "
            f"لنماذج Qwen2؛ نفّذ: pip install -U 'transformers>={'.'.join(map(str, minimum))}'")


def build_gen_kwargs(max_new_tokens: int, temperature: float, pad_token_id: Optional[int]) -> Dict[str, Any]:
    """وسائط generate. في المسار الحتمي (temperature<=0.05) تُصفَّر temperature/top_p/top_k صراحةً
    لأن generation_config لـQwen يحمل 0.7/0.8/20 فتبقى متعارضة مع do_sample=False (تحذير)."""
    sample = temperature > 0.05
    kw: Dict[str, Any] = {"max_new_tokens": max_new_tokens, "do_sample": sample,
                          "pad_token_id": pad_token_id}
    if sample:
        kw["temperature"] = temperature
    else:
        kw.update(temperature=None, top_p=None, top_k=None)
    return kw


class TransformersBackend:
    """مولّد HuggingFace transformers. الاستيراد والتحميل كسولان كي تبقى الوحدة خفيفة."""

    def __init__(self, model_id: str = DEFAULT_MODEL):
        self.model_id = model_id
        self.device = "unloaded"
        self.ready = False
        self._tok = None
        self._model = None

    def load(self) -> None:
        import torch
        import transformers
        from transformers import AutoModelForCausalLM, AutoTokenizer

        check_transformers_version(transformers.__version__)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        tok = AutoTokenizer.from_pretrained(self.model_id, trust_remote_code=False)
        kwargs: Dict[str, Any] = {"torch_dtype": dtype, "low_cpu_mem_usage": True}
        if self.device == "cuda":
            kwargs["device_map"] = "auto"
        model = AutoModelForCausalLM.from_pretrained(self.model_id, trust_remote_code=False, **kwargs)
        if self.device == "cpu":
            model = model.to("cpu")
        model.eval()
        self._tok, self._model = tok, model
        self.ready = True

    def generate(self, messages: List[Dict[str, str]], max_new_tokens: int,
                 temperature: float) -> Tuple[str, int, int]:
        import torch

        tok, model = self._tok, self._model
        text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tok(text, return_tensors="pt").to(self.device if self.device != "cuda" else model.device)
        pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
        gen_kwargs = build_gen_kwargs(max_new_tokens, temperature, pad)
        with torch.inference_mode():
            out = model.generate(**inputs, **gen_kwargs)
        n_in = int(inputs["input_ids"].shape[1])
        new = out[0][n_in:]
        return tok.decode(new, skip_special_tokens=True).strip(), n_in, int(new.shape[0])


def _err(status: int, code: str, **headers: str) -> web.Response:
    return web.json_response({"error": {"message": code, "type": code, "code": code}},
                             status=status, headers=headers or None)


def build_app(backend: Any, token: str, *, max_queue: int = 8,
              max_total_chars: int = MAX_TOTAL_CHARS,
              max_new_tokens_cap: int = MAX_NEW_TOKENS_CAP,
              autoload: bool = False, allow_anonymous: bool = False,
              anon_rate_per_min: int = 30, anon_global_per_min: int = 120) -> web.Application:
    """يبني تطبيق aiohttp حول أي backend له: model_id, device, ready, generate(messages, n, temp).

    بلا توكن لا يعمل إلا بـallow_anonymous=True صراحةً؛ عندها تُطبَّق حدود طلبات لكل عميل
    ولكل البوابة (anon_rate_per_min / anon_global_per_min) لأن لا شيء آخر يمنع الإساءة.
    """
    anonymous = not token or not str(token).strip()
    if anonymous and not allow_anonymous:
        raise ValueError("gateway_token_required")
    expected = b"" if anonymous else f"Bearer {token}".encode("utf-8")
    hits: Dict[str, "collections.deque[float]"] = {}
    global_hits: "collections.deque[float]" = collections.deque()
    app = web.Application(client_max_size=64 * 1024)
    state: Dict[str, Any] = {"inflight": 0, "served": 0, "load_error": None}
    if autoload:   # backend.load() في الخلفية عند الإقلاع (CLI)
        app.on_startup.append(lambda _app: _load_in_background(backend, state))
    gen_lock = asyncio.Lock()

    def authed(request: web.Request) -> bool:
        if anonymous:
            return True
        got = request.headers.get("Authorization", "").encode("utf-8", "replace")
        return secrets.compare_digest(got, expected)

    def _client_id(request: web.Request) -> str:
        fwd = request.headers.get("CF-Connecting-IP") or request.headers.get("X-Forwarded-For", "")
        return (fwd.split(",")[0].strip() or request.remote or "unknown")[:64]

    def _rate_limited(request: web.Request) -> Optional[int]:
        """ثوانٍ للانتظار إن تجاوز العميل (أو البوابة كلها) الحد في آخر 60ث، وإلا None."""
        if not anonymous:
            return None
        now = time.monotonic()
        while global_hits and now - global_hits[0] > 60:
            global_hits.popleft()
        if len(hits) > 2000:                       # لا ينمو القاموس بلا حد
            for k in [k for k, q in hits.items() if not q or now - q[-1] > 60]:
                hits.pop(k, None)
        q = hits.setdefault(_client_id(request), collections.deque())
        while q and now - q[0] > 60:
            q.popleft()
        if len(q) >= anon_rate_per_min:
            return max(1, int(60 - (now - q[0])) + 1)
        if len(global_hits) >= anon_global_per_min:
            return max(1, int(60 - (now - global_hits[0])) + 1)
        q.append(now)
        global_hits.append(now)
        return None

    async def health(request: web.Request) -> web.Response:
        return web.json_response({
            "ok": True, "model": backend.model_id, "device": getattr(backend, "device", "unknown"),
            "ready": bool(backend.ready), "load_error": state["load_error"],
            "queue": state["inflight"], "auth": "anonymous" if anonymous else "bearer_required",
        })

    async def models(request: web.Request) -> web.Response:
        if not authed(request):
            return _err(401, "gateway_auth_required")
        return web.json_response({"object": "list", "data": [
            {"id": backend.model_id, "object": "model", "owned_by": "open-weights-local"}]})

    async def chat(request: web.Request) -> web.Response:
        if not authed(request):
            return _err(401, "gateway_auth_required")
        wait = _rate_limited(request)
        if wait is not None:
            return _err(429, "rate_limited", **{"Retry-After": str(wait)})
        try:
            body = await request.json()
        except Exception:
            return _err(400, "invalid_json")
        if not isinstance(body, dict):
            return _err(400, "invalid_json")
        if body.get("stream"):
            return _err(400, "stream_not_supported")
        msgs = body.get("messages")
        if not isinstance(msgs, list) or not 1 <= len(msgs) <= 24:
            return _err(400, "messages_must_be_list_of_1_to_24")
        clean: List[Dict[str, str]] = []
        total = 0
        for m in msgs:
            if (not isinstance(m, dict) or m.get("role") not in _ROLES
                    or not isinstance(m.get("content"), str)):
                return _err(400, "invalid_message")
            total += len(m["content"])
            clean.append({"role": m["role"], "content": m["content"]})
        if total < 1 or not any(m["content"].strip() for m in clean) or total > max_total_chars:
            return _err(400, f"messages_total_chars_must_be_1_to_{max_total_chars}")
        try:
            raw_max = body.get("max_tokens", body.get("max_completion_tokens", 256))
            max_new = max(1, min(int(raw_max), max_new_tokens_cap))
            temperature = max(0.0, min(float(body.get("temperature", 0.0)), 2.0))
        except (TypeError, ValueError):
            return _err(400, "invalid_generation_params")
        if not backend.ready:
            return _err(503, "model_load_failed" if state["load_error"] else "model_loading",
                        **{"Retry-After": "10"})
        if state["inflight"] >= max_queue:
            return _err(429, "gateway_busy", **{"Retry-After": "5"})
        state["inflight"] += 1
        started = time.time()
        try:
            async with gen_lock:
                text, n_in, n_out = await asyncio.to_thread(backend.generate, clean, max_new, temperature)
        except Exception as exc:  # لا نسرّب تفاصيل داخلية للعميل
            logger.warning("inference failed: %s: %s", type(exc).__name__, exc)
            return _err(500, f"inference_failed:{type(exc).__name__}")
        finally:
            state["inflight"] -= 1
        state["served"] += 1
        return web.json_response({
            "id": f"chatcmpl-{uuid.uuid4().hex[:24]}", "object": "chat.completion",
            "created": int(started), "model": backend.model_id,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": text},
                         "finish_reason": "length" if n_out >= max_new else "stop"}],
            "usage": {"prompt_tokens": n_in, "completion_tokens": n_out, "total_tokens": n_in + n_out},
            "latency_ms": round((time.time() - started) * 1000, 2),
        })

    app.add_routes([web.get("/health", health), web.get("/v1/models", models),
                    web.post("/v1/chat/completions", chat)])
    return app


async def _load_in_background(backend: Any, state: Dict[str, Any]) -> None:
    """يحمّل النموذج في خيط خلفي كي يبدأ /health بالاستجابة فوراً."""
    if getattr(backend, "ready", False):
        return

    async def _job() -> None:
        try:
            await asyncio.to_thread(backend.load)
            logger.info("✅ model ready: %s on %s", backend.model_id, getattr(backend, "device", "?"))
        except Exception as exc:
            state["load_error"] = type(exc).__name__
            logger.error("❌ model load failed: %s: %s", type(exc).__name__, exc)

    state["load_task"] = asyncio.ensure_future(_job())


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="NSM open-weights gateway (OpenAI-compatible)")
    ap.add_argument("--model", default=os.getenv("NSM_LOCAL_MODEL", "").strip() or DEFAULT_MODEL)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7799)
    ap.add_argument("--max-queue", type=int, default=8)
    ap.add_argument("--no-auth", action="store_true",
                    default=os.getenv("NSM_GATEWAY_NO_AUTH", "").strip() == "1",
                    help="تشغيل بلا توكن (صريح): أي من يعرف الرابط يستهلك النموذج — تُطبَّق حدود طلبات")
    ap.add_argument("--anon-rate-per-min", type=int, default=30, help="حد طلبات العميل/دقيقة بلا توكن")
    args = ap.parse_args(argv)
    token = "" if args.no_auth else os.getenv(TOKEN_ENV, "").strip()
    if not token and not args.no_auth:
        print(f"❌ عيّن {TOKEN_ENV} (توكن Bearer) قبل التشغيل، أو مرّر --no-auth صراحةً لتشغيل بلا مصادقة.", file=sys.stderr)
        return 2
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    app = build_app(TransformersBackend(args.model), token, max_queue=args.max_queue, autoload=True,
                    allow_anonymous=args.no_auth, anon_rate_per_min=args.anon_rate_per_min)
    if args.no_auth:
        print("⚠️ وضع بلا مصادقة: أي عميل يصل للرابط يستهلك النموذج "
              f"(حد {args.anon_rate_per_min} طلب/دقيقة لكل عميل).", file=sys.stderr, flush=True)
    print(f"🚀 open-weights gateway: {args.model} on {args.host}:{args.port} "
          f"({'بلا توكن' if args.no_auth else 'token prefix ' + token[:4] + '…'})", flush=True)
    web.run_app(app, host=args.host, port=args.port, print=None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
