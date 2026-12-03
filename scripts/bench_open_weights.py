# -*- coding: utf-8 -*-
"""قياس بوابة النموذج المفتوح الأوزان (ai/open_weights_gateway) على جهاز حقيقي (Colab/GPU/CPU).

يقيس: زمن التحميل حتى ready، ثم لكل سؤال عربي الزمن والتوكنات وتوكن/ث، ثم حزمة طلبات متزامنة
لقياس رفض الطابور (429) والإنتاجية، ثم يطبع تقريراً JSON ويحفظه. لا يحكم على جودة الإجابات
(يحفظها كاملة للمراجعة البشرية)؛ يفحص فقط أنها غير فارغة وعربية في الغالب.

    NSM_LOCAL_LLM_KEY=... python scripts/bench_open_weights.py --url http://127.0.0.1:7799 --out bench.json
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import statistics
import sys
import time
from typing import Any, Dict, List, Optional

import aiohttp

PROMPTS = [
    "ما عاصمة اليمن؟ أجب بجملة واحدة.",
    "اشرح باختصار الفرق بين الذكاء الاصطناعي والتعلم الآلي.",
    "أنت محرك استدلال. لدينا ثلاث عقد وإحداها لا ترد: ما أول فحص تقترحه ولماذا؟",
    "لخّص في سطرين: لماذا نستخدم نسخة واحدة من النموذج بدل نسخة لكل عقدة؟",
]
_AR = re.compile(r"[\u0600-\u06FF]")


def arabic_ratio(text: str) -> float:
    letters = [c for c in text if c.isalpha()]
    return (sum(1 for c in letters if _AR.match(c)) / len(letters)) if letters else 0.0


def pct(values: List[float], q: float) -> Optional[float]:
    if not values:
        return None
    v = sorted(values)
    return round(v[min(len(v) - 1, int(round(q * (len(v) - 1))))], 2)


async def wait_ready(session, base: str, timeout: float) -> Dict[str, Any]:
    t0, last = time.time(), {}
    while time.time() - t0 < timeout:
        try:
            async with session.get(f"{base}/health") as r:
                last = await r.json()
            if last.get("load_error"):
                return {"ready": False, "load_error": last["load_error"], "waited_s": round(time.time() - t0, 2)}
            if last.get("ready"):
                return {"ready": True, "waited_s": round(time.time() - t0, 2),
                        "device": last.get("device"), "model": last.get("model")}
        except Exception as exc:  # الخادم لم يبدأ بعد
            last = {"error": f"{type(exc).__name__}"}
        await asyncio.sleep(2)
    return {"ready": False, "timeout_s": timeout, "last_health": last}


async def one(session, base: str, headers, model: str, prompt: str, max_tokens: int,
              thinking: str = "default") -> Dict[str, Any]:
    t0 = time.time()
    body = {"model": model, "max_tokens": max_tokens, "temperature": 0.0,
            "messages": [{"role": "system", "content": "أجب بالعربية بإيجاز."},
                         {"role": "user", "content": prompt}]}
    if thinking in ("on", "off"):   # default = سياسة البوابة نفسها (لا نتجاوزها)
        body["chat_template_kwargs"] = {"enable_thinking": thinking == "on"}
    try:
        async with session.post(f"{base}/v1/chat/completions", json=body, headers=headers) as r:
            status, data = r.status, await r.json(content_type=None)
    except Exception as exc:
        return {"ok": False, "status": None, "error": type(exc).__name__, "s": round(time.time() - t0, 3)}
    dt = time.time() - t0
    if status != 200:
        code = ((data or {}).get("error") or {}).get("code") if isinstance(data, dict) else None
        return {"ok": False, "status": status, "error": code, "s": round(dt, 3)}
    choice = data["choices"][0]
    text = choice["message"]["content"]
    reasoning = choice["message"].get("reasoning_content") or ""
    n_out = int((data.get("usage") or {}).get("completion_tokens") or 0)
    return {"ok": True, "status": 200, "s": round(dt, 3), "completion_tokens": n_out,
            "tok_per_s": round(n_out / dt, 2) if dt > 0 and n_out else None,
            "non_empty": bool(text.strip()), "arabic_ratio": round(arabic_ratio(text), 2), "text": text,
            "reasoning_chars": len(reasoning), "finish_reason": choice.get("finish_reason")}


async def run(args) -> Dict[str, Any]:
    base = args.url.rstrip("/")
    if base.endswith("/v1"):
        base = base[:-3]
    key = os.getenv("NSM_LOCAL_LLM_KEY", "").strip()
    if not key:
        raise SystemExit("عيّن NSM_LOCAL_LLM_KEY (نفس توكن البوابة)")
    headers = {"Authorization": f"Bearer {key}"}
    timeout = aiohttp.ClientTimeout(total=args.request_timeout)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        load = await wait_ready(session, base, args.load_timeout)
        report: Dict[str, Any] = {"load": load, "sequential": [], "burst": {}}
        if not load.get("ready"):
            report["verdict"] = "fail: النموذج لم يجهز"
            return report
        model = load.get("model") or "model"
        thinking = getattr(args, "thinking", "default")
        for _ in range(max(1, args.runs)):
            for p in PROMPTS:
                report["sequential"].append({"prompt": p, **await one(session, base, headers, model, p, args.max_tokens, thinking)})
        t0 = time.time()
        burst = await asyncio.gather(*[one(session, base, headers, model, PROMPTS[i % len(PROMPTS)], args.max_tokens, thinking)
                                       for i in range(args.burst)])
        wall = time.time() - t0
        ok = [b for b in burst if b["ok"]]
        report["burst"] = {"requests": len(burst), "served": len(ok),
                           "rejected_429": sum(1 for b in burst if b["status"] == 429),
                           "other_failures": sum(1 for b in burst if not b["ok"] and b["status"] != 429),
                           "wall_s": round(wall, 2),
                           "throughput_req_per_s": round(len(ok) / wall, 3) if wall > 0 else None}
    seq_ok = [r for r in report["sequential"] if r["ok"]]
    tps = [r["tok_per_s"] for r in seq_ok if r.get("tok_per_s")]
    report["summary"] = {
        "sequential_ok": f"{len(seq_ok)}/{len(report['sequential'])}",
        "latency_s_p50": pct([r["s"] for r in seq_ok], 0.5), "latency_s_p95": pct([r["s"] for r in seq_ok], 0.95),
        "tok_per_s_median": round(statistics.median(tps), 2) if tps else None,
        "empty_answers": sum(1 for r in seq_ok if not r["non_empty"]),
        "answers_mostly_arabic": sum(1 for r in seq_ok if r["arabic_ratio"] >= 0.6),
        "thinking": getattr(args, "thinking", "default"),
        "reasoning_chars_median": statistics.median(r["reasoning_chars"] for r in seq_ok) if seq_ok else None,
        # انقطع التفكير بسقف الرموز قبل الجواب: ارفع --thinking-budget في البوابة أو عطّل التفكير
        "truncated_thinking": sum(1 for r in seq_ok if r["finish_reason"] == "length" and not r["non_empty"]),
    }
    bad = len(report["sequential"]) - len(seq_ok)
    report["verdict"] = "ok" if not bad and not report["summary"]["empty_answers"] else f"warn: {bad} فشل، {report['summary']['empty_answers']} فارغة"
    return report


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--url", default="http://127.0.0.1:7799")
    ap.add_argument("--runs", type=int, default=1, help="تكرار مجموعة الأسئلة التسلسلية")
    ap.add_argument("--burst", type=int, default=12, help="عدد الطلبات المتزامنة لاختبار الطابور")
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--load-timeout", type=float, default=900.0)
    ap.add_argument("--request-timeout", type=float, default=600.0)
    ap.add_argument("--thinking", choices=("default", "on", "off"), default="default",
                    help="سياسة التفكير للطلبات: default = سياسة البوابة، on/off = تجاوزها (للمقارنة على جهازك)")
    ap.add_argument("--out", default="bench_open_weights.json")
    args = ap.parse_args(argv)
    report = asyncio.run(run(args))
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    slim = {k: v for k, v in report.items() if k != "sequential"}
    print(json.dumps(slim, ensure_ascii=False, indent=2))
    print(f"\nالتقرير الكامل (بنصوص الإجابات): {args.out}")
    return 0 if str(report.get("verdict", "")).startswith(("ok", "warn")) else 1


if __name__ == "__main__":
    sys.exit(main())
