# -*- coding: utf-8 -*-
"""
NSM Mesh Task Protocol — بروتوكول المهام الموزّعة فوق Living Mesh
================================================================
أنواع المهام:
  1) AI / Deep Learning:
     - submodel_train   : تدريب طبقة/جزء من النموذج ثم إرجاع أوزان جزئية
     - inference        : توليد رد (نصي أو وصفي) موقّع من عقدة قادرة
     - model_eval       : تقييم دقة/خسارة على شريحة بيانات اختبار
  2) Scientific / Heavy compute:
     - map_reduce       : Map على شريحة ثم Reduce عند الطالب
     - sim_chunk        : شريحة محاكاة (معادلات تفاضلية مبسّطة)
     - keyspace_scan    : مسح نطاق مفاتيح/هششر (لاختبار أمان شرعي)
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import time
import uuid
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger("MeshTaskProtocol")

# أنواع الرسائل
KIND_SUBMODEL_TRAIN = "submodel_train"
KIND_SUBMODEL_RESULT = "submodel_train_result"
KIND_INFERENCE = "inference_request"
KIND_INFERENCE_RESULT = "inference_result"
KIND_MODEL_EVAL = "model_eval"
KIND_MODEL_EVAL_RESULT = "model_eval_result"
KIND_MAP = "map_reduce_map"
KIND_MAP_RESULT = "map_reduce_map_result"
KIND_SIM = "sim_chunk"
KIND_SIM_RESULT = "sim_chunk_result"
KIND_KEYSPACE = "keyspace_scan"
KIND_KEYSPACE_RESULT = "keyspace_scan_result"
KIND_SUMMARIZE = "summarize_chunk"
KIND_SUMMARIZE_RESULT = "summarize_chunk_result"
KIND_SEARCH = "search_chunk"
KIND_SEARCH_RESULT = "search_chunk_result"
KIND_WEB_FETCH = "web_fetch"
KIND_WEB_FETCH_RESULT = "web_fetch_result"
KIND_PREDICT = "predict"
KIND_PREDICT_RESULT = "predict_result"
KIND_TEMPORAL_FORECAST = "temporal_forecast"
KIND_TEMPORAL_FORECAST_RESULT = "temporal_forecast_result"
KIND_CLASSIC_SHOWCASE = "classic_showcase"
KIND_CLASSIC_SHOWCASE_RESULT = "classic_showcase_result"
KIND_SELF_FEED_LEARN = "self_feed_learn"
KIND_SELF_FEED_LEARN_RESULT = "self_feed_learn_result"
KIND_NEURAL_TRAIN = "neural_train"
KIND_NEURAL_TRAIN_RESULT = "neural_train_result"
KIND_REASONING = "reasoning_request"
KIND_REASONING_RESULT = "reasoning_result"
KIND_HEALTH_REPORT = "mesh_health_report"
KIND_HEALTH_REPORT_RESULT = "mesh_health_report_result"

# إدارة دورة حياة المهمة (v1.1+)
KIND_TASK_ACK = "task_ack"
KIND_TASK_CANCEL = "task_cancel"
KIND_TASK_STATUS = "task_status"
KIND_TASK_STATUS_RESULT = "task_status_result"

ALL_TASK_KINDS = {
    KIND_SUBMODEL_TRAIN, KIND_SUBMODEL_RESULT,
    KIND_INFERENCE, KIND_INFERENCE_RESULT,
    KIND_MODEL_EVAL, KIND_MODEL_EVAL_RESULT,
    KIND_MAP, KIND_MAP_RESULT,
    KIND_SIM, KIND_SIM_RESULT,
    KIND_KEYSPACE, KIND_KEYSPACE_RESULT,
    KIND_SUMMARIZE, KIND_SUMMARIZE_RESULT,
    KIND_SEARCH, KIND_SEARCH_RESULT,
    KIND_WEB_FETCH, KIND_WEB_FETCH_RESULT,
    KIND_PREDICT, KIND_PREDICT_RESULT,
    KIND_TEMPORAL_FORECAST, KIND_TEMPORAL_FORECAST_RESULT,
    KIND_CLASSIC_SHOWCASE, KIND_CLASSIC_SHOWCASE_RESULT,
    KIND_SELF_FEED_LEARN, KIND_SELF_FEED_LEARN_RESULT,
    KIND_NEURAL_TRAIN, KIND_NEURAL_TRAIN_RESULT,
    KIND_REASONING, KIND_REASONING_RESULT,
    KIND_HEALTH_REPORT, KIND_HEALTH_REPORT_RESULT,
    KIND_TASK_ACK, KIND_TASK_CANCEL,
    KIND_TASK_STATUS, KIND_TASK_STATUS_RESULT,
}

# حالات دورة حياة المهمة
TASK_STATUS_PENDING = "pending"
TASK_STATUS_ACKED = "acked"
TASK_STATUS_RUNNING = "running"
TASK_STATUS_COMPLETED = "completed"
TASK_STATUS_FAILED = "failed"
TASK_STATUS_CANCELLED = "cancelled"
TASK_STATUS_TIMEOUT = "timeout"
TASK_STATUS_DUPLICATE = "duplicate_rejected"


def _safe_float(x, default=0.0) -> float:
    try:
        return float(x)
    except Exception:
        return default


# ---------------------------------------------------------------------------
# 1) Sub-model training — تدريب جزء من الطبقات محلياً
# ---------------------------------------------------------------------------
def execute_submodel_train(task: Dict[str, Any]) -> Dict[str, Any]:
    """
    يحاكي تدريب طبقة فرعية:
    task = {
      "layer_name": "encoder.block_3",
      "layer_index": 3,
      "steps": 10,
      "lr": 1e-3,
      "seed_weights": optional list/dict,
      "data_shard": optional list of {x,y}
    }
    يُرجع أوزاناً جزئية + loss نهائي (بدون الاعتماد على GPU إلزامياً).
    """
    t0 = time.time()
    layer_name = task.get("layer_name") or f"layer_{task.get('layer_index', 0)}"
    steps = max(1, min(int(task.get("steps") or 5), 100))
    lr = _safe_float(task.get("lr"), 1e-3)
    seed = task.get("seed_weights")
    shard = task.get("data_shard") or []

    # أوزان أولية بسيطة
    if isinstance(seed, dict) and "w" in seed:
        w = [float(v) for v in seed["w"][:64]]
    elif isinstance(seed, list):
        w = [float(v) for v in seed[:64]]
    else:
        h = hashlib.sha256(layer_name.encode()).digest()
        w = [((b / 255.0) * 2 - 1) for b in h[:16]]

    loss = 1.0
    for step in range(steps):
        # تدرج تقريبي على شريحة أو هدف ثابت
        if shard:
            err = 0.0
            for sample in shard[:32]:
                x = sample.get("x", 0.5) if isinstance(sample, dict) else 0.5
                y = sample.get("y", 0.0) if isinstance(sample, dict) else 0.0
                pred = sum(w) / max(len(w), 1) * _safe_float(x, 0.5)
                err += (pred - _safe_float(y)) ** 2
            loss = err / max(len(shard[:32]), 1)
        else:
            target = 0.1
            pred = sum(w) / max(len(w), 1)
            loss = (pred - target) ** 2
        grad = 2.0 * math.sqrt(max(loss, 1e-12)) / max(len(w), 1)
        w = [wi - lr * grad for wi in w]
        lr *= 0.99

    return {
        "ok": True,
        "layer_name": layer_name,
        "layer_index": task.get("layer_index"),
        "steps": steps,
        "final_loss": round(loss, 6),
        "partial_weights": [round(v, 6) for v in w],
        "elapsed_ms": round((time.time() - t0) * 1000, 2),
        "task_id": task.get("task_id"),
    }


def merge_submodel_results(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """دمج نتائج تدريب طبقات فرعية من عدة عقد."""
    layers = {}
    total_loss = 0.0
    n = 0
    for r in results:
        if not r or not r.get("ok"):
            continue
        name = r.get("layer_name") or f"layer_{r.get('layer_index')}"
        layers[name] = {
            "weights": r.get("partial_weights"),
            "loss": r.get("final_loss"),
            "steps": r.get("steps"),
        }
        if r.get("final_loss") is not None:
            total_loss += float(r["final_loss"])
            n += 1
    return {
        "ok": True,
        "merged_layers": layers,
        "mean_loss": round(total_loss / n, 6) if n else None,
        "layers_count": len(layers),
    }


# ---------------------------------------------------------------------------
# 2) Inference — توليد محتوى موقّع (بدون إجبار نماذج ثقيلة)
# ---------------------------------------------------------------------------
def execute_inference(task: Dict[str, Any]) -> Dict[str, Any]:
    """
    task = {
      "prompt": str,
      "modality": "text" | "image_desc",
      "model_hint": "llama" | "sd" | "local",
      "max_tokens": int
    }
    🆕 للنصوص: يستدعي محرك LLMFallback الحقيقي (ai/llm_fallback.py — نفس
    محرك NSMAgent، بتبديل تلقائي بين Groq/Cerebras/Cloudflare/Gemini/
    OpenRouter/Anthropic/OpenAI/Together/HuggingFace/محلي، وسقوط أخير
    لـCKG Synthesis) بدل المولّد الوهمي القائم على hash سابقاً. أي عقدة
    في الشبكة اللامركزية تستقبل الآن استدلالاً حقيقياً فعلياً، وليس رداً
    حتمياً بلا معنى.
    الصور (image_desc) تبقى بمولّد وصفي رمزي كما كانت — توليد صور حقيقي
    خارج نطاق هذا الربط.
    """
    t0 = time.time()
    prompt = (task.get("prompt") or "").strip()
    modality = (task.get("modality") or "text").lower()
    neural = None       # تُملأ في فرع النص فقط؛ تُعرَّف هنا لمسار الصور
    code_model = None
    bridge_used = False
    model_hint = (task.get("model_hint") or "local").lower()
    max_tokens = max(16, min(int(task.get("max_tokens") or 128), 512))

    if not prompt:
        return {"ok": False, "error": "empty_prompt", "task_id": task.get("task_id")}

    if modality.startswith("image"):
        digest = hashlib.sha256(f"{model_hint}:{modality}:{prompt}".encode()).hexdigest()
        output = {
            "type": "image_descriptor",
            "prompt": prompt[:500],
            "seed": int(digest[:8], 16),
            "note": f"synthetic SD-style descriptor via {model_hint}",
            "palette": [digest[i:i+6] for i in range(0, 18, 6)],
        }
        text_out = json.dumps(output, ensure_ascii=False)
        used_llm = False
    else:
        # 🧠 الشبكة العصبية المفتوحة أولاً تلقائياً (Falcon-Arabic-7B عبر HF) —
        # بلا مفتاح HF أو عند أي فشل → None فيكمل المسار القديم كما هو تماماً.
        neural = None
        code_model = None
        # 🌉 الجسر اليدوي (NSM_CLAUDE_BRIDGE=1): جواب جاهز من Claude لنفس السؤال؟
        # وإلا يُسجَّل السؤال معلّقاً ويكمل المسار المعتاد فوراً (غير حاجب).
        try:
            from ai.claude_bridge import bridge_lookup_or_enqueue
            b_ans = bridge_lookup_or_enqueue(prompt, node_id=str(task.get("node_id") or ""))
            if b_ans:
                neural = {"text": b_ans, "model": "claude-bridge", "provider": "claude_bridge"}
                bridge_used = True
        except Exception:
            neural = None
        try:
            # أسئلة البرمجة → نموذج برمجة قوي أولاً (ai/code_think.py)، ثم العام
            from ai.code_think import code_first_generate
            cres = None if neural is not None else code_first_generate(prompt, max_tokens=max_tokens)
            if cres is not None:
                neural = {"text": cres["text"], "model": cres["model"],
                          "provider": cres["provider"]}
                code_model = cres["model"]
        except Exception:
            neural = None
        try:
            if neural is None:
                from ai.node_think import neural_first_generate
                neural = neural_first_generate(prompt, max_tokens=max_tokens)
        except Exception:
            neural = None
        try:
            if neural is not None:
                text_out = neural["text"]
                used_llm = True
            else:
                from ai.llm_fallback import LLMFallback
                fb = LLMFallback(max_tokens=max_tokens)
                result = fb.generate(prompt)
                text_out = (result.text or "").strip()
                used_llm = fb.provider.value != "ckg_synthesis"
            if not text_out:
                raise ValueError("رد فارغ من LLMFallback")
        except Exception as exc:
            logger.warning(f"[MeshInference] فشل LLMFallback: {str(exc)[:120]} — سقوط للمولّد الوهمي القديم")
            digest = hashlib.sha256(f"{model_hint}:{modality}:{prompt}".encode()).hexdigest()
            words = prompt.split()
            cont = []
            for i in range(min(max_tokens // 4, 40)):
                cont.append(digest[(i * 2) % 60:(i * 2) % 60 + 4])
            text_out = (
                f"[mesh-inference/{model_hint}/fallback] {prompt[:200]} "
                f"→ {' '.join(cont)}"
            )[: max_tokens * 4]
            used_llm = False

    return {
        "ok": True,
        "modality": modality,
        "model_hint": model_hint,
        "prompt_preview": prompt[:120],
        "output": text_out,
        "used_real_llm": used_llm,
        "used_neural_open_source": (not modality.startswith("image")) and neural is not None and not bridge_used,
        "used_code_model": code_model,
        "used_claude_bridge": bridge_used,
        "elapsed_ms": round((time.time() - t0) * 1000, 2),
        "task_id": task.get("task_id"),
    }


# ---------------------------------------------------------------------------
# 3) Model Evaluation
# ---------------------------------------------------------------------------
def execute_model_eval(task: Dict[str, Any]) -> Dict[str, Any]:
    """
    task = {
      "samples": [{"x":..., "y":...}, ...],
      "metric": "accuracy" | "loss" | "both",
      "weights": optional list
    }
    """
    t0 = time.time()
    samples = task.get("samples") or []
    metric = (task.get("metric") or "both").lower()
    weights = task.get("weights")
    if isinstance(weights, list) and weights:
        w_mean = sum(float(v) for v in weights[:64]) / max(len(weights[:64]), 1)
    else:
        w_mean = 0.5

    if not samples:
        return {"ok": False, "error": "no_samples", "task_id": task.get("task_id")}

    correct = 0
    loss_sum = 0.0
    for s in samples[:1000]:
        if not isinstance(s, dict):
            continue
        x = _safe_float(s.get("x"), 0.5)
        y = _safe_float(s.get("y"), 0.0)
        pred = w_mean * x
        loss_sum += (pred - y) ** 2
        # عتبة تصنيف بسيطة
        if (pred >= 0.5 and y >= 0.5) or (pred < 0.5 and y < 0.5):
            correct += 1

    n = max(len(samples[:1000]), 1)
    acc = correct / n
    loss = loss_sum / n
    out: Dict[str, Any] = {
        "ok": True,
        "n_samples": n,
        "elapsed_ms": round((time.time() - t0) * 1000, 2),
        "task_id": task.get("task_id"),
    }
    if metric in ("accuracy", "both"):
        out["accuracy"] = round(acc, 6)
    if metric in ("loss", "both"):
        out["loss"] = round(loss, 6)
    return out


def merge_eval_results(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    total_n = 0
    weighted_acc = 0.0
    weighted_loss = 0.0
    has_acc = has_loss = False
    for r in results:
        if not r or not r.get("ok"):
            continue
        n = int(r.get("n_samples") or 0)
        if n <= 0:
            continue
        total_n += n
        if "accuracy" in r:
            weighted_acc += float(r["accuracy"]) * n
            has_acc = True
        if "loss" in r:
            weighted_loss += float(r["loss"]) * n
            has_loss = True
    out: Dict[str, Any] = {"ok": total_n > 0, "n_samples": total_n}
    if has_acc and total_n:
        out["accuracy"] = round(weighted_acc / total_n, 6)
    if has_loss and total_n:
        out["loss"] = round(weighted_loss / total_n, 6)
    return out


# ---------------------------------------------------------------------------
# 4) Map-Reduce
# ---------------------------------------------------------------------------
def execute_map(task: Dict[str, Any]) -> Dict[str, Any]:
    """
    task = {
      "chunk_id": str,
      "lines": [str, ...] | "text": str,
      "op": "wordcount" | "sum" | "filter",
      "filter_contains": optional str
    }
    """
    t0 = time.time()
    op = (task.get("op") or "wordcount").lower()
    lines = task.get("lines")
    if lines is None and task.get("text"):
        lines = str(task["text"]).splitlines()
    lines = lines or []
    if not isinstance(lines, list):
        lines = [str(lines)]

    if op == "sum":
        total = 0.0
        for ln in lines:
            for tok in str(ln).replace(",", " ").split():
                try:
                    total += float(tok)
                except Exception:
                    pass
        partial = {"sum": total, "count": len(lines)}
    elif op == "filter":
        needle = str(task.get("filter_contains") or "")
        kept = [str(ln) for ln in lines if needle in str(ln)]
        partial = {"kept": kept[:500], "kept_count": len(kept), "in_count": len(lines)}
    else:  # wordcount
        counts: Dict[str, int] = {}
        for ln in lines:
            for w in str(ln).split():
                w = w.strip().lower()
                if not w:
                    continue
                counts[w] = counts.get(w, 0) + 1
        # أعلى 200 كلمة
        top = dict(sorted(counts.items(), key=lambda kv: -kv[1])[:200])
        partial = {"counts": top, "lines": len(lines)}

    return {
        "ok": True,
        "chunk_id": task.get("chunk_id"),
        "op": op,
        "partial": partial,
        "elapsed_ms": round((time.time() - t0) * 1000, 2),
        "task_id": task.get("task_id"),
    }


def reduce_map_results(op: str, results: List[Dict[str, Any]]) -> Dict[str, Any]:
    op = (op or "wordcount").lower()
    if op == "sum":
        total = 0.0
        count = 0
        for r in results:
            if not r or not r.get("ok"):
                continue
            p = r.get("partial") or {}
            total += _safe_float(p.get("sum"))
            count += int(p.get("count") or 0)
        return {"ok": True, "op": op, "sum": total, "count": count}
    if op == "filter":
        kept_all = []
        in_count = 0
        for r in results:
            if not r or not r.get("ok"):
                continue
            p = r.get("partial") or {}
            kept_all.extend(p.get("kept") or [])
            in_count += int(p.get("in_count") or 0)
        return {
            "ok": True,
            "op": op,
            "kept_count": len(kept_all),
            "in_count": in_count,
            "kept_preview": kept_all[:100],
        }
    # wordcount merge
    merged: Dict[str, int] = {}
    lines = 0
    for r in results:
        if not r or not r.get("ok"):
            continue
        p = r.get("partial") or {}
        lines += int(p.get("lines") or 0)
        for w, c in (p.get("counts") or {}).items():
            merged[w] = merged.get(w, 0) + int(c)
    # (-count, word): التعادل عند حدّ الـ300 يُحسم أبجدياً لا بترتيب الإدراج، فيتطابق الناتج الموزَّع مع المحلي
    top = dict(sorted(merged.items(), key=lambda kv: (-kv[1], kv[0]))[:300])
    return {"ok": True, "op": "wordcount", "counts": top, "lines": lines, "unique": len(merged)}


# ---------------------------------------------------------------------------
# 5) Simulation chunk — معادلات تفاضلية مبسّطة (Euler)
# ---------------------------------------------------------------------------
def execute_sim_chunk(task: Dict[str, Any]) -> Dict[str, Any]:
    """
    task = {
      "x0": float, "y0": float,
      "t0": float, "t1": float, "dt": float,
      "params": {"k": 0.1, "mode": "decay"|"osc"|"logistic"}
    }
    """
    t0w = time.time()
    x = _safe_float(task.get("x0"), 1.0)
    y = _safe_float(task.get("y0"), 0.0)
    t = _safe_float(task.get("t0"), 0.0)
    t1 = _safe_float(task.get("t1"), 1.0)
    dt = max(1e-4, min(_safe_float(task.get("dt"), 0.01), 0.5))
    params = task.get("params") or {}
    k = _safe_float(params.get("k"), 0.1)
    mode = (params.get("mode") or "decay").lower()

    steps = 0
    max_steps = 5000
    trajectory = []
    while t < t1 and steps < max_steps:
        if mode == "osc":
            # x' = y, y' = -k*x
            dx, dy = y, -k * x
        elif mode == "logistic":
            # x' = k*x*(1-x)
            dx, dy = k * x * (1.0 - x), 0.0
        else:
            # decay: x' = -k*x
            dx, dy = -k * x, 0.0
        x += dx * dt
        y += dy * dt
        t += dt
        steps += 1
        if steps % max(1, steps // 20 or 1) == 0 or t >= t1:
            trajectory.append({"t": round(t, 6), "x": round(x, 6), "y": round(y, 6)})

    return {
        "ok": True,
        "final": {"t": round(t, 6), "x": round(x, 6), "y": round(y, 6)},
        "steps": steps,
        "mode": mode,
        "trajectory_sample": trajectory[:30],
        "elapsed_ms": round((time.time() - t0w) * 1000, 2),
        "task_id": task.get("task_id"),
        "chunk_id": task.get("chunk_id"),
    }


# ---------------------------------------------------------------------------
# 6) Keyspace scan — اختبار أمان شرعي (نطاق محدود)
# ---------------------------------------------------------------------------
def execute_keyspace_scan(task: Dict[str, Any]) -> Dict[str, Any]:
    """
    task = {
      "start": int, "end": int,          # نطاق شامل-جزئي [start, end)
      "target_hash": str,                # sha256 hex للهدف
      "prefix": str optional,            # بادئة تُهشّ مع العدد
      "max_checks": int                  # سقف أمان محلي
    }
    يبحث عن عدد n في النطاق بحيث sha256(prefix+str(n)) == target_hash
    أو يطابق بادئة الهاش إن target_hash قصير.
    """
    t0 = time.time()
    start = int(task.get("start") or 0)
    end = int(task.get("end") or start)
    if end < start:
        start, end = end, start
    # سقف صارم لمنع إساءة الاستخدام في عقدة واحدة
    max_checks = max(1, min(int(task.get("max_checks") or 50000), 200000))
    end = min(end, start + max_checks)
    target = (task.get("target_hash") or "").strip().lower()
    prefix = str(task.get("prefix") or "")
    found = None
    checked = 0
    for n in range(start, end):
        checked += 1
        h = hashlib.sha256(f"{prefix}{n}".encode()).hexdigest()
        if not target:
            continue
        if h == target or (len(target) < 64 and h.startswith(target)):
            found = {"n": n, "hash": h}
            break

    return {
        "ok": True,
        "found": found,
        "checked": checked,
        "range": [start, end],
        "elapsed_ms": round((time.time() - t0) * 1000, 2),
        "task_id": task.get("task_id"),
        "chunk_id": task.get("chunk_id"),
    }



def execute_summarize_chunk(task: Dict[str, Any]) -> Dict[str, Any]:
    """
    تلخيص قطعة مصدر محلية (آمن — بلا شبكة).
    task: {source_id, text, query?, max_chars?}
    يُرجع ملخصاً حتمياً + hash المصدر لإثبات provenance.
    """
    t0 = time.time()
    text = (task.get("text") or task.get("content") or "").strip()
    source_id = task.get("source_id") or task.get("chunk_id") or "src_unknown"
    query = (task.get("query") or "").strip()
    max_chars = max(40, min(int(task.get("max_chars") or 240), 2000))
    if not text:
        return {"ok": False, "error": "empty_source", "task_id": task.get("task_id"), "source_id": source_id}
    source_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
    # ملخص حتمي: جمل/أجزاء مرتبطة بالاستعلام إن وُجد
    parts = [p.strip() for p in text.replace("\n", " ").split(".") if p.strip()]
    if query:
        q = query.lower()
        ranked = sorted(parts, key=lambda s: (0 if q in s.lower() else 1, -len(s)))
        picked = ranked[:3] if ranked else [text[:max_chars]]
    else:
        picked = parts[:3] if parts else [text[:max_chars]]
    summary = ". ".join(picked)
    if len(summary) > max_chars:
        summary = summary[: max_chars - 3] + "..."
    return {
        "ok": True,
        "source_id": source_id,
        "source_hash": source_hash,
        "query": query[:200] if query else None,
        "summary": summary,
        "output": summary,  # للتوافق مع semantic digest
        "chars_in": len(text),
        "chars_out": len(summary),
        "elapsed_ms": round((time.time() - t0) * 1000, 2),
        "task_id": task.get("task_id"),
    }



def execute_search_chunk(task: Dict[str, Any]) -> Dict[str, Any]:
    """
    بحث دلالي خفيف داخل مصدر/مصادر محلية مُمرَّرة (بلا شبكة).
    task: {query, documents:[{source_id,text}], top_k?}
    """
    t0 = time.time()
    query = (task.get("query") or "").strip().lower()
    docs = task.get("documents") or task.get("sources") or []
    top_k = max(1, min(int(task.get("top_k") or 5), 20))
    if not query:
        return {"ok": False, "error": "empty_query", "task_id": task.get("task_id")}
    if not docs:
        return {"ok": False, "error": "empty_documents", "task_id": task.get("task_id")}
    tokens = [tok for tok in query.replace("،", " ").split() if tok]
    hits = []
    for d in docs:
        text = (d.get("text") or d.get("content") or "").strip()
        if not text:
            continue
        sid = d.get("source_id") or d.get("id") or "src"
        low = text.lower()
        score = 0.0
        for tok in tokens:
            if tok in low:
                score += 1.0 + low.count(tok) * 0.1
        # مكافأة ظهور العبارة كاملة
        if query in low:
            score += 2.0
        if score <= 0:
            continue
        # مقتطف حول أول تطابق
        pos = low.find(tokens[0]) if tokens else 0
        if pos < 0:
            pos = 0
        start = max(0, pos - 40)
        snippet = text[start: start + 180].strip()
        if start > 0:
            snippet = "…" + snippet
        if start + 180 < len(text):
            snippet = snippet + "…"
        sh = hashlib.sha256(text.encode("utf-8")).hexdigest()
        hits.append({
            "source_id": sid,
            "source_hash": sh,
            "score": round(score, 3),
            "snippet": snippet,
            "chars": len(text),
        })
    hits.sort(key=lambda h: h["score"], reverse=True)
    hits = hits[:top_k]
    return {
        "ok": True,
        "query": task.get("query"),
        "hits": hits,
        "hit_count": len(hits),
        "output": json.dumps([h.get("source_id") for h in hits], ensure_ascii=False),
        "elapsed_ms": round((time.time() - t0) * 1000, 2),
        "task_id": task.get("task_id"),
    }



def _is_public_ip(ip: str) -> bool:
    """يرفض العناوين الخاصة/الحلقية/الرابط المحلي (حماية SSRF)."""
    import ipaddress
    try:
        addr = ipaddress.ip_address(ip)
    except ValueError:
        return False
    return not (
        addr.is_private
        or addr.is_loopback
        or addr.is_link_local
        or addr.is_reserved
        or addr.is_multicast
        or addr.is_unspecified
    )


def _validate_public_https_url(url: str, allowlist: Optional[List[str]] = None) -> Dict[str, Any]:
    from urllib.parse import urlparse
    import socket
    url = (url or "").strip()
    if not url:
        return {"ok": False, "error": "empty_url"}
    parsed = urlparse(url)
    if parsed.scheme != "https":
        return {"ok": False, "error": "https_only"}
    host = (parsed.hostname or "").lower()
    if not host:
        return {"ok": False, "error": "missing_host"}
    if host in ("localhost", "localhost.localdomain") or host.endswith(".local"):
        return {"ok": False, "error": "blocked_host"}
    # قائمة سماح اختيارية (نطاقات)
    if allowlist:
        allowed = False
        for dom in allowlist:
            dom = (dom or "").lower().strip()
            if not dom:
                continue
            if host == dom or host.endswith("." + dom):
                allowed = True
                break
        if not allowed:
            return {"ok": False, "error": "domain_not_allowlisted", "host": host}
    # حل DNS ورفض IP خاص
    try:
        infos = socket.getaddrinfo(host, 443, proto=socket.IPPROTO_TCP)
    except socket.gaierror as e:
        return {"ok": False, "error": f"dns_failed:{e}"}
    ips = []
    for info in infos:
        ip = info[4][0]
        ips.append(ip)
        if not _is_public_ip(ip):
            return {"ok": False, "error": "private_or_local_ip", "ip": ip}
    return {"ok": True, "host": host, "ips": ips[:5]}


def execute_web_fetch(task: Dict[str, Any]) -> Dict[str, Any]:
    """
    جلب صفحة عامة عبر HTTPS فقط مع حماية SSRF.
    task: {url, max_chars?, allowlist?}
    allowlist: قائمة نطاقات اختيارية؛ أو من البيئة NSM_WEB_ALLOWLIST
    """
    import os
    import re
    import urllib.request
    import urllib.error
    from urllib.parse import urlparse

    t0 = time.time()
    url = (task.get("url") or task.get("target_url") or "").strip()
    max_chars = max(200, min(int(task.get("max_chars") or 6000), 20000))
    env_allow = [x.strip() for x in (os.getenv("NSM_WEB_ALLOWLIST") or "").split(",") if x.strip()]
    allowlist = task.get("allowlist") or env_allow or None
    if isinstance(allowlist, str):
        allowlist = [x.strip() for x in allowlist.split(",") if x.strip()]

    v = _validate_public_https_url(url, allowlist=allowlist)
    if not v.get("ok"):
        return {
            "ok": False,
            "error": v.get("error"),
            "url": url,
            "task_id": task.get("task_id"),
            "elapsed_ms": round((time.time() - t0) * 1000, 2),
        }

    try:
        req = urllib.request.Request(
            url,
            headers={
                "User-Agent": "NSM-Mesh-Worker/1.0 (+https://github.com/aliahmed369000000-ai/Neural-Service-Mesh)",
                "Accept": "text/html,application/xhtml+xml,application/json,text/plain;q=0.9,*/*;q=0.5",
            },
            method="GET",
        )
        with urllib.request.urlopen(req, timeout=float(task.get("timeout") or 15)) as resp:
            final_url = resp.geturl()
            # أعد التحقق بعد التحويلات
            v2 = _validate_public_https_url(final_url, allowlist=allowlist)
            if not v2.get("ok"):
                return {
                    "ok": False,
                    "error": f"redirect_blocked:{v2.get('error')}",
                    "url": url,
                    "final_url": final_url,
                    "task_id": task.get("task_id"),
                    "elapsed_ms": round((time.time() - t0) * 1000, 2),
                }
            raw = resp.read(max_chars + 4000)
            ctype = resp.headers.get("Content-Type", "")
            code = getattr(resp, "status", None) or 200
        text = raw.decode("utf-8", errors="replace")
        text = re.sub(r"(?is)<script[^>]*>.*?</script>", " ", text)
        text = re.sub(r"(?is)<style[^>]*>.*?</style>", " ", text)
        text = re.sub(r"(?s)<[^>]+>", " ", text)
        text = re.sub(r"\s+", " ", text).strip()
        truncated = len(text) > max_chars
        if truncated:
            text = text[:max_chars]
        preview = text[:280]
        content_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
        return {
            "ok": True,
            "url": url,
            "final_url": final_url,
            "status_code": code,
            "content_type": ctype,
            "truncated": truncated,
            "chars": len(text),
            "text": text,
            "output": preview,  # للاتفاق الدلالي المختصر
            "content_hash": content_hash,
            "host": v.get("host"),
            "elapsed_ms": round((time.time() - t0) * 1000, 2),
            "task_id": task.get("task_id"),
            "worker_note": "https_only_ssrf_protected",
        }
    except urllib.error.HTTPError as e:
        return {
            "ok": False,
            "error": f"http_{e.code}",
            "url": url,
            "task_id": task.get("task_id"),
            "elapsed_ms": round((time.time() - t0) * 1000, 2),
        }
    except Exception as e:
        return {
            "ok": False,
            "error": f"{type(e).__name__}:{e}",
            "url": url,
            "task_id": task.get("task_id"),
            "elapsed_ms": round((time.time() - t0) * 1000, 2),
        }



def execute_predict(task: Dict[str, Any]) -> Dict[str, Any]:
    """
    تنبّؤ حتمي بسيط:
      - series: قائمة أرقام → يتنبأ بالقيمة التالية (انحدار خطي بسيط)
      - أو values + horizon
    """
    t0 = time.time()
    series = task.get("series") or task.get("values") or []
    try:
        series = [float(x) for x in series]
    except Exception:
        return {"ok": False, "error": "invalid_series", "task_id": task.get("task_id")}
    if len(series) < 2:
        return {"ok": False, "error": "series_too_short", "task_id": task.get("task_id")}
    horizon = max(1, min(int(task.get("horizon") or 1), 10))
    n = len(series)
    xs = list(range(n))
    mean_x = sum(xs) / n
    mean_y = sum(series) / n
    num = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, series))
    den = sum((x - mean_x) ** 2 for x in xs) or 1.0
    slope = num / den
    intercept = mean_y - slope * mean_x
    preds = []
    for h in range(1, horizon + 1):
        preds.append(round(intercept + slope * (n - 1 + h), 6))
    # اتجاه
    direction = "صاعد" if slope > 1e-9 else ("هابط" if slope < -1e-9 else "مستقر")
    conf = min(0.99, abs(slope) / (abs(mean_y) + 1e-9) * n / 10 + 0.5)
    out = {
        "ok": True,
        "method": "simple_linear_regression",
        "series_len": n,
        "slope": round(slope, 6),
        "intercept": round(intercept, 6),
        "direction": direction,
        "predictions": preds,
        "next_value": preds[0],
        "output": f"next={preds[0]}; direction={direction}",
        "confidence_hint": round(conf, 3),
        "task_id": task.get("task_id"),
        "elapsed_ms": round((time.time() - t0) * 1000, 2),
    }
    return out



def execute_classic_showcase(task: Dict[str, Any]) -> Dict[str, Any]:
    """
    عروض حسابية/تراثية شهيرة قابلة للتحقق:
      mode: pi_leibniz | primes | fibonacci | muallaqa_stats
    """
    import math
    t0 = time.time()
    mode = (task.get("mode") or task.get("showcase") or "pi_leibniz").lower()
    out: Dict[str, Any] = {"ok": True, "mode": mode, "task_id": task.get("task_id")}

    if mode in ("pi", "pi_leibniz", "leibniz"):
        n = max(100, min(int(task.get("terms") or 20000), 200000))
        s = 0.0
        for k in range(n):
            s += ((-1) ** k) / (2 * k + 1)
        pi_est = 4.0 * s
        out.update({
            "terms": n,
            "pi_estimate": pi_est,
            "pi_reference": math.pi,
            "abs_error": abs(pi_est - math.pi),
            "headline": f"π ≈ {pi_est:.12f} (Leibniz n={n})",
        })
    elif mode in ("primes", "prime_sieve"):
        limit = max(10, min(int(task.get("limit") or 5000), 200000))
        sieve = bytearray(b"\x01") * (limit + 1)
        sieve[0:2] = b"\x00\x00"
        for i in range(2, int(limit ** 0.5) + 1):
            if sieve[i]:
                step = i
                start = i * i
                sieve[start: limit + 1: step] = b"\x00" * (((limit - start) // step) + 1)
        primes = [i for i in range(2, limit + 1) if sieve[i]]
        out.update({
            "limit": limit,
            "prime_count": len(primes),
            "last_primes": primes[-15:],
            "headline": f"{len(primes)} primes ≤ {limit}",
        })
    elif mode in ("fibonacci", "fib"):
        n = max(2, min(int(task.get("n") or 60), 200))
        seq = [0, 1]
        while len(seq) < n:
            seq.append(seq[-1] + seq[-2])
        out.update({
            "n": n,
            "fibonacci": seq,
            "last": seq[-1],
            "headline": f"F({n-1}) = {seq[-1]}",
        })
    elif mode in ("muallaqa", "muallaqa_stats", "arabic_classic"):
        lines = task.get("lines") or [
            "قفا نبك من ذكرى حبيب ومنزل بسقط اللوى بين الدخول فحومل",
            "فتوضح فالمقراة لم يعف رسمها لما نسجتها من جنوب وشمأل",
            "وقوف بها صحبي علي مطيهم يقولون لا تهلك أسى وتجمل",
        ]
        counts: Dict[str, int] = {}
        for ln in lines:
            for w in str(ln).split():
                w = w.strip()
                if w:
                    counts[w] = counts.get(w, 0) + 1
        top = sorted(counts.items(), key=lambda kv: -kv[1])[:20]
        out.update({
            "lines": len(lines),
            "unique_tokens": len(counts),
            "top_tokens": top,
            "headline": "معلقة امرئ القيس — إحصاء تراثي موثّق",
        })
    else:
        out = {"ok": False, "error": f"unknown_mode:{mode}", "task_id": task.get("task_id")}

    out["elapsed_ms"] = round((time.time() - t0) * 1000, 2)
    return out


def execute_temporal_forecast(task: Dict[str, Any]) -> Dict[str, Any]:
    """تحليل تواريخ مستقبلية من ملاحظات صريحة؛ لا يجلب بيانات ولا يتنبأ بحدث بلا مدخلات."""
    try:
        from ai.temporal_forecast import forecast_timeline
        result = forecast_timeline(
            task.get("observations") or [],
            task.get("future_dates") or [],
            target_date=task.get("target_date"),
        )
        result["task_id"] = task.get("task_id")
        return result
    except (TypeError, ValueError) as exc:
        return {"ok": False, "error": str(exc), "task_id": task.get("task_id")}


def execute_self_feed_learn(task: Dict[str, Any]) -> Dict[str, Any]:
    """تعلّم ذاتي حقيقي موزَّع: العقدة تبحث بالويب عن `topic` وتبتلع النتائج
    (ai/self_feed_learner.py)، أو تبتلع `content` جاهزاً إن أُرفق مباشرة
    (مثلاً ناتج web_fetch سابق). كل ابتلاع ناجح يغذّي ai/unified_semantic_memory.py
    تلقائياً — فتفيد أي سؤال لاحق بمحادثة أي عقدة بالشبكة (راجع commit ربط
    self_feed_learner)، لا موضوع هذه المهمة وحده.
    هذا ما يسمح لمنسّق خارجي (scripts/mesh_learning_orchestrator.py) بتوزيع
    موضوع/مصدر مختلف على كل عقدة من العقد الحية، فتتعلّم كل عقدة شيئاً
    مختلفاً بدل تكرار نفس المعرفة على الجميع.
    """
    t0 = time.time()
    topic = (task.get("topic") or "").strip()
    if not topic:
        return {"ok": False, "error": "topic_required", "task_id": task.get("task_id")}
    try:
        from ai.self_feed_learner import learn_from_web, ingest_text
    except Exception as e:
        return {"ok": False, "error": f"self_feed_unavailable: {e}", "task_id": task.get("task_id")}

    content = task.get("content")
    if content:
        ingested = ingest_text(
            topic=topic,
            content=str(content)[:20000],
            sources=task.get("urls") or [],
            tags=list(task.get("tags") or []) + ["mesh_task"],
            origin="mesh_self_feed_learn",
        )
        out = {"ok": bool(ingested.get("ok")), "mode": "direct_ingest", "topic": topic, "ingest": ingested}
    else:
        try:
            out = learn_from_web(
                topic,
                deep=bool(task.get("deep", False)),
                max_results=int(task.get("max_results") or 6),
            )
        except Exception as e:
            out = {"ok": False, "error": f"{type(e).__name__}: {e}", "topic": topic}

    out["task_id"] = task.get("task_id")
    out["elapsed_ms"] = round((time.time() - t0) * 1000, 2)
    return out


# ── مهمة عصبية حقيقية: كل عقدة تُدرِّب شبكتها العصبية على شريحة بياناتها ──────────
# (ai.neural_core.NeuralNetwork: backprop + Adam حقيقيان، وليست محاكاة كـsubmodel_train).
# الحمولة تأتي من نظير عبر الشبكة، فكل شيء محدود صراحةً: صفوف/أبعاد/دورات/عمق، وميزانية
# زمنية صلبة، وقيم عددية منتهية فقط — لا كود ولا مسارات ولا روابط.
_NEURAL_MAX_ROWS = 400
_NEURAL_MAX_FEATURES = 8
_NEURAL_MAX_EPOCHS = 100
_NEURAL_MAX_HIDDEN_LAYERS = 3
_NEURAL_MAX_HIDDEN_UNITS = 32
_NEURAL_MAX_PREDICT_ROWS = 64
_NEURAL_BUDGET_S = 8.0


def _neural_matrix(rows: Any, name: str, max_rows: int, min_rows: int = 1):
    import numpy as np
    if not isinstance(rows, list) or not (min_rows <= len(rows) <= max_rows):
        raise ValueError(f"{name}_rows_out_of_range")
    width = None
    out = []
    for r in rows:
        if not isinstance(r, (list, tuple)) or not r or len(r) > _NEURAL_MAX_FEATURES:
            raise ValueError(f"{name}_bad_row")
        if width is None:
            width = len(r)
        elif len(r) != width:
            raise ValueError(f"{name}_ragged")
        vals = []
        for v in r:
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                raise ValueError(f"{name}_non_numeric")
            f = float(v)
            if not math.isfinite(f) or abs(f) > 1e6:
                raise ValueError(f"{name}_value_out_of_range")
            vals.append(f)
        out.append(vals)
    return np.array(out, dtype=np.float64)


def execute_neural_train(task: Dict[str, Any]) -> Dict[str, Any]:
    """تدريب شبكة عصبية حقيقية على شريحة بيانات هذه العقدة ثم تقييمها على مجموعة تحقّق.

    task = {x: [[...]], y: [...], task: "regression"|"classification", hidden: [16, 8],
            epochs: 30, lr: 0.01, val_split: 0.2, seed: 0, predict: [[...]] (اختياري)}
    يرجع: val_loss مقابل baseline_val_loss (متوسط التدريب/الفئة الغالبة)، وimprovement،
    وتنبؤات اختيارية. أي مدخل غير صالح → {ok: False, error: ...} بلا استثناء.
    """
    import numpy as np
    t0 = time.time()
    tid = task.get("task_id")

    def fail(err: str) -> Dict[str, Any]:
        return {"ok": False, "error": err, "task_id": tid}

    try:
        X = _neural_matrix(task.get("x"), "x", _NEURAL_MAX_ROWS, min_rows=8)
        raw_y = task.get("y")
        if not isinstance(raw_y, list) or len(raw_y) != len(X):
            return fail("y_length_mismatch")
        y = _neural_matrix([[v] if not isinstance(v, (list, tuple)) else v for v in raw_y],
                           "y", _NEURAL_MAX_ROWS, min_rows=8)
        if y.shape[1] != 1:
            return fail("y_must_be_scalar")
        y = y[:, 0]
        P = None
        if task.get("predict") is not None:
            P = _neural_matrix(task["predict"], "predict", _NEURAL_MAX_PREDICT_ROWS)
            if P.shape[1] != X.shape[1]:
                return fail("predict_width_mismatch")
    except ValueError as e:
        return fail(str(e))

    mode = str(task.get("task") or "regression").lower()
    if mode not in ("regression", "classification"):
        return fail("task_must_be_regression_or_classification")
    if mode == "classification" and not set(np.unique(y)).issubset({0.0, 1.0}):
        return fail("classification_labels_must_be_0_or_1")

    hidden = task.get("hidden") or [16, 8]
    if (not isinstance(hidden, list) or not (1 <= len(hidden) <= _NEURAL_MAX_HIDDEN_LAYERS)
            or any(isinstance(h, bool) or not isinstance(h, int) or not (1 <= h <= _NEURAL_MAX_HIDDEN_UNITS)
                   for h in hidden)):
        return fail("hidden_out_of_range")
    epochs = max(1, min(int(_safe_float(task.get("epochs"), 30)), _NEURAL_MAX_EPOCHS))
    lr = min(0.1, max(1e-4, _safe_float(task.get("lr"), 0.01)))
    val_split = min(0.4, max(0.1, _safe_float(task.get("val_split"), 0.2)))
    seed = int(_safe_float(task.get("seed"), 0)) % (2 ** 31)

    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(X))
    n_val = max(2, int(len(X) * val_split))
    val_idx, tr_idx = perm[:n_val], perm[n_val:]
    if len(tr_idx) < 4:
        return fail("not_enough_training_rows")

    mu = X[tr_idx].mean(axis=0)
    sd = X[tr_idx].std(axis=0)
    sd[sd < 1e-9] = 1.0
    Xn = (X - mu) / sd
    if mode == "regression":
        y_mu, y_sd = float(y[tr_idx].mean()), float(y[tr_idx].std()) or 1.0
        target = (y - y_mu) / y_sd
        out_act = "linear"
    else:
        y_mu, y_sd, target, out_act = 0.0, 1.0, y, "sigmoid"

    from ai.neural_core import NeuralNetwork
    net = NeuralNetwork(
        [X.shape[1], *hidden, 1], ["tanh"] * len(hidden) + [out_act],
        learning_rate=lr, loss="mse", optimizer="adam", name="mesh_neural_train", seed=seed,
    )

    epochs_run, stopped_early = 0, False
    for _ in range(epochs):
        for k in rng.permutation(tr_idx):
            net.train_step(Xn[k], [target[k]])
        epochs_run += 1
        if time.time() - t0 > _NEURAL_BUDGET_S:
            stopped_early = epochs_run < epochs
            break

    def predict_rows(rows):
        rn = (rows - mu) / sd
        raw = np.array([float(net.forward(r)[0]) for r in rn])
        return raw * y_sd + y_mu if mode == "regression" else raw

    pred_val, pred_tr = predict_rows(X[val_idx]), predict_rows(X[tr_idx])
    val_loss = float(np.mean((pred_val - y[val_idx]) ** 2))
    train_loss = float(np.mean((pred_tr - y[tr_idx]) ** 2))
    baseline = float(np.mean((float(y[tr_idx].mean()) - y[val_idx]) ** 2))
    out: Dict[str, Any] = {
        "ok": True, "task_id": tid, "task": mode,
        "network": net.architecture_str(), "params": net.param_count(),
        "epochs_run": epochs_run, "stopped_early": stopped_early,
        "n_train": int(len(tr_idx)), "n_val": int(len(val_idx)),
        "train_loss": round(train_loss, 6), "val_loss": round(val_loss, 6),
        "baseline_val_loss": round(baseline, 6),
        "improvement": round(1.0 - val_loss / baseline, 6) if baseline > 1e-12 else 0.0,
    }
    if mode == "classification":
        majority = float(np.round(y[tr_idx].mean()))
        out["val_accuracy"] = round(float(np.mean((pred_val >= 0.5) == (y[val_idx] >= 0.5))), 6)
        out["baseline_accuracy"] = round(float(np.mean((y[val_idx] >= 0.5) == (majority >= 0.5))), 6)
    if P is not None:
        out["predictions"] = [round(float(v), 6) for v in predict_rows(P)]
    out["elapsed_ms"] = round((time.time() - t0) * 1000, 2)
    return out


def merge_neural_results(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """يدمج نتائج عُقد عدّة: متوسط تنبؤات (ensemble) + أفضل عقدة بـval_loss."""
    good = [r for r in (results or []) if isinstance(r, dict) and r.get("ok")]
    merged: Dict[str, Any] = {
        "ok": bool(good), "nodes_ok": len(good),
        "nodes_failed": len(results or []) - len(good),
    }
    if not good:
        return merged
    best = min(range(len(good)), key=lambda i: good[i].get("val_loss", float("inf")))
    merged.update({
        "best_node_index": best, "best_val_loss": good[best]["val_loss"],
        "mean_val_loss": round(sum(r["val_loss"] for r in good) / len(good), 6),
        "mean_improvement": round(sum(r["improvement"] for r in good) / len(good), 6),
    })
    preds = [r["predictions"] for r in good if isinstance(r.get("predictions"), list)]
    if preds and len({len(p) for p in preds}) == 1:
        merged["ensemble_predictions"] = [
            round(sum(col) / len(col), 6) for col in zip(*preds)
        ]
        merged["ensemble_size"] = len(preds)
    return merged


def _reasoning_temperature() -> Optional[float]:
    """حرارة توليد استدلال العقدة من NSM_REASONING_TEMPERATURE (>=0)؛ None = الافتراضي القديم.

    الإجماع اللامركزي بين عقد تستخدم نفس النموذج لا معنى له إن كان كل توليد عيّنة عشوائية
    (الافتراضي 0.4 يجعل البوابة تأخذ مساراً عشوائياً فتختلف الأجوبة لنفس السؤال، وقد رُصد
    فعلياً اتفاق 0.33 على Colab). القيمة 0 تعطي توليداً حتمياً فتتطابق أجوبة العقد المتماثلة.
    """
    raw = os.getenv("NSM_REASONING_TEMPERATURE", "").strip()
    if not raw:
        return None
    try:
        t = float(raw)
    except ValueError:
        return None
    return t if t >= 0 and math.isfinite(t) else None


def execute_reasoning_request(task: Dict[str, Any], llm_factory=None) -> Dict[str, Any]:
    """استدلال فعلي محدود: يستدعي LLM حياً ويعيد ملخص قرار قابل للتدقيق.

    لا نسمّي النص الناتج «وعيًا» ولا نعرض سلسلة التفكير الداخلية؛ الناتج هو
    جواب وخطوات مختصرة وافتراضات يمكن اختبارها. عند require_live=true لا
    يُقبل CKG synthesis كبديل صامت.
    """
    t0 = time.time()
    prompt = task.get("prompt")
    if not isinstance(prompt, str) or not 1 <= len(prompt.strip()) <= 4000:
        return {"ok": False, "error": "prompt_must_be_1_to_4000_characters", "task_id": task.get("task_id")}
    context = task.get("context") or ""
    if not isinstance(context, str) or len(context) > 4000:
        return {"ok": False, "error": "context_max_4000_characters", "task_id": task.get("task_id")}
    require_live = bool(task.get("require_live", True))
    system = (
        "أنت محرك استدلال في شبكة NSM. قدّم جوابًا عربيًا موجزًا قابلًا للتدقيق "
        "بالصيغة: القرار، الأسباب المختصرة، الافتراضات، واختبار تحقق واحد. "
        "لا تدّعِ وعيًا أو تنفيذًا لم يحدث، ولا تعرض سلسلة التفكير الداخلية السرية. "
        "إذا كانت البيانات غير كافية فاذكر ذلك صراحة."
    )
    query = prompt.strip()
    if context:
        query += "\n\nسياق موثوق مقدم من المنسّق:\n" + context
    try:
        if llm_factory:
            llm = llm_factory()
        else:
            _fb = __import__("ai.llm_fallback", fromlist=["LLMFallback"]).LLMFallback
            _temp = _reasoning_temperature()
            llm = _fb() if _temp is None else _fb(temperature=_temp)
        result = llm.generate(query=query, system_prompt=system)
        provider = getattr(getattr(result, "provider", None), "value", str(getattr(result, "provider", "unknown")))
        live = provider != "ckg_synthesis" and not bool(getattr(result, "error", None))
        out = {
            "ok": bool(getattr(result, "text", "")) and (live or not require_live),
            "task_id": task.get("task_id"),
            "answer": str(getattr(result, "text", ""))[:8000],
            "provider": provider,
            "model": str(getattr(result, "model", "")),
            "live_llm": live,
            "tried": list(getattr(result, "tried", []) or []),
            "latency_ms": round((time.time() - t0) * 1000, 2),
        }
        if not out["ok"] and require_live and not live:
            out["error"] = "live_llm_unavailable"
        return out
    except Exception as exc:
        return {
            "ok": False, "task_id": task.get("task_id"),
            "error": f"reasoning_provider_error:{type(exc).__name__}",
            "latency_ms": round((time.time() - t0) * 1000, 2),
        }


def _reasoning_decision(answer: Any) -> str:
    """يستخرج سطر «القرار» من جواب العقدة؛ وإلا أول 200 حرف."""
    text = str(answer or "").strip()
    # الماركداون: «**القرار:** نص» أو «**القرار**: نص» — نتجاوز النجوم/الشرطات السفلية حول النقطتين وحول النص
    m = re.search(r"القرار[\s*_]*[:：][\s*_]*(.+?)(?:\n|(?<=[.。])\s|$)", text, re.S)
    return re.sub(r"\*\*|__", "", (m.group(1) if m else text))[:200].strip()


def _reasoning_tokens(text: str) -> set:
    return {t for t in re.findall(r"[\w\u0600-\u06FF]+", text.lower()) if len(t) > 1}


def merge_reasoning_results(results: List[Dict[str, Any]], threshold: float = 0.5) -> Dict[str, Any]:
    """إجماع لامركزي على استدلال العقد: تجميع القرارات المتشابهة (Jaccard) واشتراط أغلبية.

    لا يُعدّ الإجماع «صحة»؛ هو اتفاق مستقل بين عقد حيّة فقط (live_llm).
    العقد الفاشلة أو غير الحية لا تصوّت وتُعرض أخطاؤها صراحة.
    """
    results = [r for r in (results or []) if isinstance(r, dict)]
    voters = [r for r in results if r.get("ok") and r.get("live_llm")]
    out: Dict[str, Any] = {
        "ok": bool(voters), "nodes_total": len(results), "nodes_voted": len(voters),
        "nodes_failed": len(results) - len(voters),
        "errors": [str(r.get("error")) for r in results if r.get("error")],
        "consensus_reached": False, "agreement_ratio": 0.0,
    }
    if not voters:
        return out
    clusters: List[Dict[str, Any]] = []
    for r in voters:
        decision = _reasoning_decision(r.get("answer"))
        toks = _reasoning_tokens(decision)
        for c in clusters:
            union = toks | c["tokens"]
            if union and len(toks & c["tokens"]) / len(union) >= threshold:
                c["members"].append(r)
                break
        else:
            clusters.append({"decision": decision, "tokens": toks, "members": [r]})
    clusters.sort(key=lambda c: len(c["members"]), reverse=True)
    top = clusters[0]
    out.update({
        "agreement_ratio": round(len(top["members"]) / len(voters), 4),
        "consensus_reached": len(top["members"]) * 2 > len(voters),
        "consensus_decision": top["decision"],
        "consensus_size": len(top["members"]),
        "consensus_nodes": sorted(str(m["node_id"]) for m in top["members"] if m.get("node_id")),
        "dissent": [
            {"decision": c["decision"], "providers": sorted({str(m.get("provider")) for m in c["members"]}),
             "count": len(c["members"]),
             "nodes": sorted(str(m["node_id"]) for m in c["members"] if m.get("node_id"))}
            for c in clusters[1:]
        ],
    })
    return out


def reputation_deltas_from_consensus(consensus: Dict[str, Any], min_voters: int = 3) -> Dict[str, int]:
    """مكافأة عقد الإجماع (+1) فقط، بلا عقوبة للمعارضين (الأقلية قد تكون على حق).

    يُشترط min_voters عقد حيّة على الأقل ليصعب التلاعب بالسمعة بعقدتين متواطئتين.
    """
    if not isinstance(consensus, dict) or not consensus.get("consensus_reached"):
        return {}
    if int(consensus.get("nodes_voted") or 0) < min_voters:
        return {}
    return {nid: 1 for nid in consensus.get("consensus_nodes") or []}


def dispatch_task(kind: str, data: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """موجّه مركزي لتنفيذ مهمة حسب النوع."""
    data = data or {}
    if kind == KIND_SUBMODEL_TRAIN:
        return execute_submodel_train(data)
    if kind == KIND_INFERENCE:
        return execute_inference(data)
    if kind == KIND_MODEL_EVAL:
        return execute_model_eval(data)
    if kind == KIND_MAP:
        return execute_map(data)
    if kind == KIND_SIM:
        return execute_sim_chunk(data)
    if kind == KIND_KEYSPACE:
        return execute_keyspace_scan(data)
    if kind == KIND_SUMMARIZE:
        return execute_summarize_chunk(data)
    if kind == KIND_SEARCH:
        return execute_search_chunk(data)
    if kind == KIND_CLASSIC_SHOWCASE:
        return execute_classic_showcase(data)
    if kind == KIND_WEB_FETCH:
        return execute_web_fetch(data)
    if kind == KIND_PREDICT:
        return execute_predict(data)
    if kind == KIND_TEMPORAL_FORECAST:
        return execute_temporal_forecast(data)
    if kind == KIND_SELF_FEED_LEARN:
        return execute_self_feed_learn(data)
    if kind == KIND_NEURAL_TRAIN:
        return execute_neural_train(data)
    if kind == KIND_REASONING:
        return execute_reasoning_request(data)
    if kind == KIND_HEALTH_REPORT:
        return {"ok": True, "task_id": data.get("task_id"), "report_kind": KIND_HEALTH_REPORT}
    return None


def result_kind_for(request_kind: str) -> str:
    return {
        KIND_SUBMODEL_TRAIN: KIND_SUBMODEL_RESULT,
        KIND_INFERENCE: KIND_INFERENCE_RESULT,
        KIND_MODEL_EVAL: KIND_MODEL_EVAL_RESULT,
        KIND_MAP: KIND_MAP_RESULT,
        KIND_SIM: KIND_SIM_RESULT,
        KIND_KEYSPACE: KIND_KEYSPACE_RESULT,
        KIND_SUMMARIZE: KIND_SUMMARIZE_RESULT,
        KIND_SEARCH: KIND_SEARCH_RESULT,
        KIND_WEB_FETCH: KIND_WEB_FETCH_RESULT,
        KIND_CLASSIC_SHOWCASE: KIND_CLASSIC_SHOWCASE_RESULT,
        KIND_PREDICT: KIND_PREDICT_RESULT,
        KIND_TEMPORAL_FORECAST: KIND_TEMPORAL_FORECAST_RESULT,
        KIND_SELF_FEED_LEARN: KIND_SELF_FEED_LEARN_RESULT,
        KIND_NEURAL_TRAIN: KIND_NEURAL_TRAIN_RESULT,
        KIND_REASONING: KIND_REASONING_RESULT,
        KIND_HEALTH_REPORT: KIND_HEALTH_REPORT_RESULT,
        KIND_TASK_STATUS: KIND_TASK_STATUS_RESULT,
    }.get(request_kind, request_kind + "_result")
