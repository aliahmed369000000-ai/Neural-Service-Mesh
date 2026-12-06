# -*- coding: utf-8 -*-
"""
Mesh Job Orchestrator — طبقة إدارة مهام خفيفة فوق Living Mesh RPC
================================================================
المرحلة A:
  - إسناد مهمة إلى N عمال (حسب القدرات/الصحة/السمعة)
  - جمع النتائج عبر request_from_peer
  - اختيار فائز: first_success | majority | best_reputation
  - إعادة محاولة محدودة عند فشل عامل (لا عند duplicate_rejected)
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import math
import os
import logging
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional

logger = logging.getLogger("MeshJobOrchestrator")

STRATEGY_FIRST = "first_success"
STRATEGY_MAJORITY = "majority"
STRATEGY_REPUTATION = "best_reputation"
ALL_STRATEGIES = {STRATEGY_FIRST, STRATEGY_MAJORITY, STRATEGY_REPUTATION}

# retry_failed="auto": ميزانية الإعادة تُحسب من موثوقية العمال المستهدفين (انظر _auto_retry_budget)
RETRY_AUTO = "auto"

# أخطاء لا تُعاد محاولتها على نفس task_id
NON_RETRYABLE_ERRORS = frozenset({
    "duplicate_rejected",
    "task_cancelled",
    "missing_capabilities",
    "cancelled_early",   # أُلغي لأن نصاب الاتفاق اكتمل — ليس عيباً في العامل
    # شرط مسبق ناقص في العميل (لم يتبادل المفتاح العام مع العامل) لا عيب في العامل: لا يُعاد، لا يُحمَّل
    # سمعة ولا يفتح قاطع الدائرة (رصد حيّ: غيابه فتح القاطع لكل العمال الثلاثة معاً).
    "peer_key_not_exchanged",
})


# حقول دلالية فقط — تُستبعد المعرّفات الفريدة لكل عامل (task_id/worker/receipt/…)
_SEMANTIC_KEYS = (
    "ok", "output", "error", "modality", "model_hint", "prompt_preview",
    "counts", "mean_loss", "accuracy", "loss", "found", "value",
    "layers_count", "text_out", "summary",
    # نتيجة map_reduce_map كلها داخل partial (counts/sum/kept…): بدونه كان الـdigest {"ok": True} لأي نتيجة
    # ناجحة فيتفق عامل بيزنطي مع الصادقين ويفوز ويكسب السمعة. حتمي بين العمال السليمين (قِيس على عقد حقيقية).
    # sim_chunk وsubmodel_train ما زالا بنفس الثغرة عمداً: انظر ملاحظة الكوميت.
    "partial",
)


def semantic_payload(result: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """يستخرج الجسم الدلالي للمقارنة بين عمال مختلفين."""
    if not result or not isinstance(result, dict):
        return {}
    body = {}
    for k in _SEMANTIC_KEYS:
        if k in result:
            body[k] = result.get(k)
    # إن لم يوجد أي مفتاح معروف: خذ كل شيء عدا الحقول الفريدة
    if not body:
        skip = {
            "task_id", "worker_node", "receipt", "node_id", "elapsed_ms",
            "job_id", "retry_of", "from", "signature",
        }
        body = {k: v for k, v in result.items() if k not in skip}
    return body


def _result_digest(result: Optional[Dict[str, Any]]) -> Optional[str]:
    """هاش دلالي للاتفاق — لا يعتمد على task_id/worker_node/receipt."""
    if not result or not isinstance(result, dict):
        return None
    body = semantic_payload(result)
    if not body:
        return None
    return hashlib.sha256(
        json.dumps(body, sort_keys=True, default=str, ensure_ascii=False).encode()
    ).hexdigest()


class MeshJobOrchestrator:
    def __init__(self, mesh_node, health_layer=None):
        self.node = mesh_node
        self.health = health_layer
        self._jobs: Dict[str, Dict[str, Any]] = {}
        # توزيع متوازٍ لعمال المهمة الواحدة (NSM_ORCH_PARALLEL=0 يعيد التسلسلي القديم)
        self.parallel_dispatch = os.getenv("NSM_ORCH_PARALLEL", "1").strip().lower() not in (
            "0", "false", "no", "off")
        # خروج مبكر عند اكتمال أغلبية الاتفاق في majority (NSM_ORCH_EARLY_QUORUM=0 يعطّله)
        self.early_quorum = os.getenv("NSM_ORCH_EARLY_QUORUM", "1").strip().lower() not in (
            "0", "false", "no", "off")
        # قاطع دائرة لكل عامل: بعد NSM_ORCH_BREAKER_THRESHOLD إخفاقات متتالية قابلة للإعادة
        # يُعزل العامل NSM_ORCH_BREAKER_COOLDOWN_S ثانية (يتضاعف مع كل انفتاح متتالٍ حتى السقف)،
        # ثم يُسمح بمحاولة اختبار واحدة. NSM_ORCH_BREAKER_THRESHOLD=0 يعطّله.
        self.breaker_threshold = self._env_int("NSM_ORCH_BREAKER_THRESHOLD", 3)
        self.breaker_cooldown_s = float(self._env_int("NSM_ORCH_BREAKER_COOLDOWN_S", 60))
        self.breaker_max_cooldown_s = float(self._env_int("NSM_ORCH_BREAKER_MAX_COOLDOWN_S", 600))
        self._breakers: Dict[str, Dict[str, Any]] = {}
        # سقف سجل المهام في الذاكرة: كل تقرير يحمل نتائج المحاولات (قد تتضمن نص صفحات ويب)،
        # والعقدة طويلة العمر فكان القاموس ينمو بلا حد. الأقدم يُقلَّم أولاً (0 = بلا سقف).
        self.max_jobs = self._env_int("NSM_ORCH_MAX_JOBS", 300)

    def _store_job(self, job_id: str, report: Dict[str, Any]) -> None:
        """يحفظ تقرير مهمة منتهية ويُقلّم الأقدم عند تجاوز السقف (ترتيب الإدراج = الأقدمية)."""
        self._jobs.pop(job_id, None)
        self._jobs[job_id] = report
        if self.max_jobs > 0:
            while len(self._jobs) > self.max_jobs:
                self._jobs.pop(next(iter(self._jobs)), None)

    @staticmethod
    def _env_int(name: str, default: int) -> int:
        try:
            return max(0, int(os.getenv(name, str(default))))
        except ValueError:
            return default

    # ---------- قاطع الدائرة ----------
    def _breaker_record(self, peer_id: Optional[str], ok: bool) -> None:
        """نجاح يغلق القاطع ويصفّر العدّاد؛ إخفاق متتالٍ يفتحه عند بلوغ العتبة (مع تضاعف المهلة)."""
        if not peer_id or self.breaker_threshold <= 0:
            return
        st = self._breakers.setdefault(peer_id, {"fails": 0, "opens": 0, "until": 0.0})
        if ok:
            st.update(fails=0, opens=0, until=0.0)
            return
        st["fails"] += 1
        if st["fails"] >= self.breaker_threshold:
            cooldown = min(self.breaker_max_cooldown_s,
                           self.breaker_cooldown_s * (2 ** st["opens"]))
            st["opens"] += 1
            st["fails"] = 0
            st["until"] = time.time() + cooldown
            logger.warning("قاطع الدائرة فُتح للعامل %s لمدة %.0fث", peer_id, cooldown)

    def _breaker_open(self, peer_id: Optional[str]) -> bool:
        """True أثناء فترة العزل فقط؛ بعد انقضائها يُسمح بمحاولة اختبار (نصف مفتوح)."""
        st = self._breakers.get(peer_id or "")
        return bool(st) and time.time() < st["until"]

    def breaker_status(self) -> Dict[str, Dict[str, Any]]:
        """لقطة للعمال المعزولين حالياً (للمراقبة/الواجهة)."""
        now = time.time()
        return {pid: {"retry_in_s": round(st["until"] - now, 1), "opens": st["opens"]}
                for pid, st in self._breakers.items() if now < st["until"]}

    @staticmethod
    def _majority_reached(attempts: List[Dict[str, Any]], needed: int) -> bool:
        """هل بلغت أكبر كتلة اتفاق (بالـdigest) `needed` نتيجة ناجحة؟"""
        counts: Dict[str, int] = {}
        for a in attempts:
            if a.get("ok") and a.get("result") is not None:
                d = a.get("digest") or f"unique_{a.get('task_id')}"
                counts[d] = counts.get(d, 0) + 1
        return bool(counts) and max(counts.values()) >= needed

    @staticmethod
    def _valid_score(v) -> Optional[float]:
        """درجة موثوقية صالحة في [0,1] أو None (bool/نص/NaN/inf مهملة؛ خارج المدى يُقصّ)."""
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            return None
        return min(1.0, max(0.0, float(v)))

    def _auto_retry_budget(self, workers: List[Dict[str, Any]]) -> int:
        """ميزانية إعادة المحاولة من الفشل المتوقَّع: ceil(Σ (1 − موثوقية_العامل)).

        الموثوقية من neural_score للعامل (يضيفها rank_workers) وإلا من node.neural_score،
        ومجهولة/تالفة = 0.5 محايدة. الحدّ الأدنى 1 (= الافتراضي القديم) فلا يقلّ شيء عنه،
        والسقف NSM_ORCH_AUTO_RETRY_MAX (الافتراضي 3). عمال موثوقون ⇒ 1؛ غير موثوقين ⇒ أكثر.
        neural_score درجة موثوقية 0..1 (مزيج الشبكة ومعدل النجاح) وليست احتمالاً معايَراً،
        فالناتج تقدير تقريبي لا ضمان.
        """
        try:
            cap = max(1, int(os.getenv("NSM_ORCH_AUTO_RETRY_MAX", "3")))
        except ValueError:
            cap = 3
        fn = getattr(self.node, "neural_score", None)
        rep_map = None
        expected_failures = 0.0
        for w in workers or []:
            s = self._valid_score(w.get("neural_score"))
            if s is None and callable(fn):
                if rep_map is None:
                    try:
                        rep_map = self.node.get_reputation() or {}
                    except Exception:
                        rep_map = {}
                try:
                    s = self._valid_score(fn(w.get("peer_id") or w.get("id"), rep_map))
                except Exception:
                    s = None
            expected_failures += 1.0 - (0.5 if s is None else s)
        return max(1, min(cap, math.ceil(round(expected_failures, 6))))

    def _resolve_retry_budget(self, retry_failed: Any, workers: List[Dict[str, Any]]) -> int:
        """يحوّل retry_failed إلى عدد صحيح ≥ 0 مهما كان المُدخَل (HTTP/JSON قد يمرّر أي شيء).

        - "auto" (أي حالة أحرف) ⇒ _auto_retry_budget.
        - عدد صحيح/عشري محدود أو نص رقمي ("2") ⇒ يُقصّ إلى ≥ 0 (0 يعطّل الإعادة صراحةً).
        - None/bool/NaN/inf/نص غير رقمي ⇒ الافتراضي القديم 1 بدل انهيار المهمة عند `> 0`.
        """
        if isinstance(retry_failed, str):
            text = retry_failed.strip().lower()
            if text == RETRY_AUTO:
                return self._auto_retry_budget(workers)
            try:
                retry_failed = float(text)
            except ValueError:
                return 1
        if isinstance(retry_failed, bool) or not isinstance(retry_failed, (int, float)):
            return 1
        if not math.isfinite(retry_failed):
            return 1
        return max(0, int(retry_failed))

    def jobs_status(self) -> Dict[str, int]:
        """لقطة لسجل المهام: المحفوظ حالياً والسقف (0 = بلا سقف) — للمراقبة/الواجهة."""
        return {"stored": len(self._jobs), "max": self.max_jobs}

    def _rank_workers(
        self,
        require_capabilities=None,
        max_workers: int = 5,
    ) -> List[Dict[str, Any]]:
        """ترتيب العمال مع تأخير من فُتح قاطعهم إلى آخر القائمة (لا حذفهم).

        من يطلب أول N عمال لا يصله المعزول ما دام هناك سليم يكفي، وإن لم يكفِ السليمون يُستكمل
        بالمعزولين (فتح آمن) فلا تُصاب الشبكة بالشلل لمجرد أن عمالها تعثّروا معاً."""
        want = max(1, max_workers)
        if not self._breakers:
            return self._rank_workers_raw(require_capabilities, want)
        pool = self._rank_workers_raw(require_capabilities, want + len(self._breakers))
        healthy = [w for w in pool if not self._breaker_open(w.get("peer_id") or w.get("id"))]
        tripped = [w for w in pool if self._breaker_open(w.get("peer_id") or w.get("id"))]
        return (healthy + tripped)[:want]

    def _rank_workers_raw(
        self,
        require_capabilities=None,
        max_workers: int = 5,
    ) -> List[Dict[str, Any]]:
        if self.health is not None and hasattr(self.health, "rank_workers"):
            return self.health.rank_workers(
                require_capabilities=require_capabilities,
                max_workers=max_workers,
            )
        peers = self.node._get_active_peers_list(require_capabilities=require_capabilities)
        out = []
        for p in peers:
            if p.get("id") == self.node.node_id:
                continue
            # 🆕 not p.get("port") — وليس p.get("port") is None — يستبعد
            # port=0 أيضاً، لا None فقط. وُجد بتكليف شبكة حقيقية (seed +
            # عاملان) بمهمة تلخيص جماعي فعلية: عقدة عميل انضمت بـport=0
            # (لا تستقبل اتصالات — شائع لعقدة/سكربت منظِّم لا خادم له)
            # انتشرت عبر gossip كقرين عادي؛ هذا الفحص كان يسمح لها بالمرور
            # (port=0 ليس None)، فتُختار كـ'عامل' ويُرسَل لها عمل فعلي،
            # محاولة اتصال بـhost:0 مضمونة الفشل تستهلك timeout_per_task
            # كاملاً (رُصد تجريبياً: محاولة اتصال حقيقية فعلية استغرقت
            # 15 ثانية كاملة قبل أن يسقط الفشل ويُعاد توجيه المهمة). نفس
            # النمط المعيب تكرَّر في 8 مواضع أخرى عبر 3 ملفات — صُحِّحت
            # كلها بهذا الكوميت.
            if not p.get("host") or not p.get("port"):
                continue
            out.append({
                "peer_id": p.get("id"),
                "host": p.get("host"),
                "port": p.get("port"),
                "capabilities": p.get("capabilities") or [],
                "reputation": 0,
                "selection_score": 100.0,
            })
        return out[: max(1, max_workers)]

    def _reputation(self, peer_id: str) -> int:
        try:
            rep = self.node.get_reputation(peer_id) or {}
            return int(rep.get("score") or 0)
        except Exception:
            return 0

    async def _dispatch_one(
        self,
        worker: Dict[str, Any],
        kind: str,
        payload: Dict[str, Any],
        timeout: float,
    ) -> Dict[str, Any]:
        """إرسال لعامل واحد + تدريب المستشار العصبي على النتيجة. أخطاء NON_RETRYABLE
        (عيب في المهمة لا في العامل) لا تُحتسب فشلاً للعامل فلا يُظلَم في ترتيبه."""
        out = await self._dispatch_one_raw(worker, kind, payload, timeout)
        if out.get("error") not in NON_RETRYABLE_ERRORS:
            self._breaker_record(out.get("worker"), bool(out.get("ok")))
        rec = getattr(self.node, "record_dispatch_outcome", None)
        if rec is not None and out.get("error") not in NON_RETRYABLE_ERRORS:
            try:
                rec(out.get("host"), out.get("port"), bool(out.get("ok")),
                    out.get("rtt_ms"), target_id=out.get("worker"))
            except Exception:
                pass
        return out

    async def _dispatch_one_raw(
        self,
        worker: Dict[str, Any],
        kind: str,
        payload: Dict[str, Any],
        timeout: float,
    ) -> Dict[str, Any]:
        host, port = worker.get("host"), worker.get("port")
        peer_id = worker.get("peer_id") or worker.get("id")
        task_id = payload.get("task_id") or f"jobtask_{uuid.uuid4().hex[:10]}"
        data = dict(payload)
        data["task_id"] = task_id
        t0 = time.time()
        try:
            res = await self.node.request_from_peer(
                host, int(port), kind, data, timeout=timeout
            )
        except Exception as e:
            return {
                "ok": False,
                "worker": peer_id,
                "host": host,
                "port": port,
                "task_id": task_id,
                "error": f"{type(e).__name__}: {e}",
                "rtt_ms": round((time.time() - t0) * 1000, 2),
                "result": None,
                "digest": None,
            }
        result = res.get("result") if isinstance(res, dict) else None
        err = None
        if isinstance(result, dict) and result.get("error"):
            err = result.get("error")
        elif isinstance(res, dict) and res.get("error"):
            err = res.get("error")
        ok = bool(res.get("ok") and result is not None and (result.get("ok", True)))
        if err in NON_RETRYABLE_ERRORS:
            ok = False
        return {
            "ok": ok,
            "worker": peer_id,
            "host": host,
            "port": port,
            "task_id": task_id,
            "acked": bool(res.get("acked")) if isinstance(res, dict) else False,
            "error": err,
            "rtt_ms": round((time.time() - t0) * 1000, 2),
            "result": result,
            "digest": _result_digest(result) if result else None,
            "rpc": {
                "mode": res.get("mode") if isinstance(res, dict) else None,
                "from": res.get("from") if isinstance(res, dict) else None,
            },
        }

    async def _dispatch_many(
        self,
        jobs: List[Any],
        timeout: float,
    ) -> List[Dict[str, Any]]:
        """يرسل (worker, kind, payload) لعدة عمال **بالتوازي** ويعيد النتائج بنفس الترتيب.

        كان الإرسال تسلسلياً (await داخل for) فتتراكم المهل: 3 عمال × 12ث = 36ث. لكل عامل
        task_id فريد فلا تنفيذ مزدوج. استثناء عامل واحد يصبح محاولة فاشلة ولا يُسقط البقية.
        """
        if not jobs:
            return []
        if not self.parallel_dispatch or len(jobs) == 1:
            return [await self._dispatch_one(w, k, p, timeout) for w, k, p in jobs]
        return list(await asyncio.gather(*[self._dispatch_safe(w, k, p, timeout) for w, k, p in jobs]))

    async def _dispatch_safe(self, worker: Dict[str, Any], kind: str, payload: Dict[str, Any],
                             timeout: float) -> Dict[str, Any]:
        """_dispatch_one بحيث يصبح أي استثناء (عدا الإلغاء) محاولة فاشلة بدل إسقاط الباقين."""
        try:
            return await self._dispatch_one(worker, kind, payload, timeout)
        except Exception as e:  # noqa: BLE001 — CancelledError ليس Exception فيمرّ كما هو
            return {
                "ok": False, "worker": worker.get("peer_id") or worker.get("id"),
                "host": worker.get("host"), "port": worker.get("port"), "task_id": payload.get("task_id"),
                "error": f"{type(e).__name__}: {e}", "rtt_ms": None, "result": None, "digest": None,
            }

    async def _dispatch_with_early_retry(
        self,
        first_jobs: List[Any],
        kind: str,
        payload: Dict[str, Any],
        job_id: str,
        used_peers: set,
        *,
        require_capabilities,
        n_workers: int,
        retry_failed: int,
        timeout: float,
        stop_when: Optional[Callable[[List[Dict[str, Any]]], bool]] = None,
    ):
        """توزيع متوازٍ مع إطلاق بديل **فور** فشل أي عامل (دون انتظار أبطأ الباقين).

        stop_when(attempts_done): إن أعاد True توقّف الانتظار وأُلغي ما بقي معلّقاً
        (تظهر محاولاته بـerror="cancelled_early" ولا تُحاسَب على العامل).

        يعيد (attempts, retries_done): المحاولات الأولى بترتيب العمال ثم إعادات المحاولة بترتيب إطلاقها.
        الفشل غير القابل للإعادة (NON_RETRYABLE_ERRORS) لا يُعاد، والحدّ الأقصى retry_failed.
        """
        first = [asyncio.ensure_future(self._dispatch_safe(w, k, p, timeout)) for w, k, p in first_jobs]
        index = {t: i for i, t in enumerate(first)}
        results: List[Any] = [None] * len(first)
        retry_tasks: List[Any] = []
        pending = set(first)
        alternates: Optional[List[Dict[str, Any]]] = None
        retries_done = 0

        async def _retry(w, task_payload, orig_id):
            att = await self._dispatch_safe(w, kind, task_payload, timeout)
            att["retry_of"] = orig_id
            return att

        try:
            while pending:
                done, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
                for t in done:
                    if t in index:
                        results[index[t]] = t.result()
                if stop_when is not None:
                    finished = [r for r in results if r is not None]
                    finished += [rt.result() for rt in retry_tasks
                                 if rt.done() and not rt.cancelled()]
                    if stop_when(finished):
                        break
                for t in done:
                    att = t.result()
                    if t in index:
                        results[index[t]] = att
                    # فشل البديل نفسه يُطلق بديلاً تالياً ما دامت ميزانية retry_failed باقية
                    if (att.get("ok") or retries_done >= retry_failed
                            or (att.get("error") or "unknown") in NON_RETRYABLE_ERRORS):
                        continue
                    if alternates is None:
                        extra = self._rank_workers(
                            require_capabilities=require_capabilities,
                            max_workers=n_workers + retry_failed + 2,
                        )
                        alternates = [w for w in extra
                                      if (w.get("peer_id") or w.get("id")) not in used_peers]
                    if not alternates:
                        continue
                    w = alternates.pop(0)
                    used_peers.add(w.get("peer_id") or w.get("id"))
                    task_payload = dict(payload)
                    task_payload["task_id"] = f"{job_id}_retry_{uuid.uuid4().hex[:6]}"
                    task_payload["retry_of"] = att.get("task_id")
                    rt = asyncio.ensure_future(_retry(w, task_payload, att.get("task_id")))
                    retry_tasks.append(rt)
                    pending.add(rt)
                    retries_done += 1
        finally:
            for t in list(pending):
                t.cancel()
        for i, r in enumerate(results):
            if r is None:   # أُلغي مبكراً: محاولة صريحة بدل None كي يبقى الترتيب والتدقيق سليمين
                w, _k, p = first_jobs[i]
                results[i] = {
                    "ok": False, "worker": w.get("peer_id") or w.get("id"),
                    "host": w.get("host"), "port": w.get("port"),
                    "task_id": p.get("task_id"), "error": "cancelled_early",
                    "rtt_ms": None, "result": None, "digest": None,
                }
        return (results + [rt.result() for rt in retry_tasks if rt.done() and not rt.cancelled()],
                retries_done)

    def _select_winner(
        self,
        attempts: List[Dict[str, Any]],
        strategy: str,
    ) -> Dict[str, Any]:
        successes = [a for a in attempts if a.get("ok") and a.get("result") is not None]
        if not successes:
            return {
                "winner": None,
                "agreement": 0.0,
                "strategy": strategy,
                "reason": "no_successful_results",
            }

        if strategy == STRATEGY_FIRST:
            # أسرع نجاح
            best = min(successes, key=lambda a: a.get("rtt_ms") if a.get("rtt_ms") is not None else 1e9)
            return {
                "winner": best,
                "agreement": 1.0 / max(1, len(attempts)),
                "strategy": strategy,
                "reason": "first_success_lowest_rtt",
            }

        if strategy == STRATEGY_REPUTATION:
            best = max(
                successes,
                key=lambda a: (
                    self._reputation(a.get("worker") or ""),
                    -1 * (a.get("rtt_ms") or 0),
                ),
            )
            return {
                "winner": best,
                "agreement": 1.0,
                "strategy": strategy,
                "reason": "best_reputation",
                "reputation": self._reputation(best.get("worker") or ""),
            }

        # majority by digest
        buckets: Dict[str, List[Dict[str, Any]]] = {}
        for a in successes:
            d = a.get("digest") or f"unique_{a.get('task_id')}"
            buckets.setdefault(d, []).append(a)
        top_digest, top_list = max(buckets.items(), key=lambda kv: len(kv[1]))
        # ضمن المجموعة: أعلى سمعة ثم أقل RTT
        winner = max(
            top_list,
            key=lambda a: (
                self._reputation(a.get("worker") or ""),
                -1 * (a.get("rtt_ms") or 0),
            ),
        )
        agreement = len(top_list) / max(1, len(successes))
        return {
            "winner": winner,
            "agreement": round(agreement, 3),
            "strategy": STRATEGY_MAJORITY,
            "reason": "majority_digest",
            "digest": top_digest,
            "cluster_size": len(top_list),
            "success_count": len(successes),
        }

    async def submit_job(
        self,
        kind: str,
        payload: Dict[str, Any] = None,
        *,
        n_workers: int = 3,
        strategy: str = STRATEGY_MAJORITY,
        require_capabilities=None,
        timeout_per_task: float = 12.0,
        retry_failed: Any = 1,
        worker_list: Optional[List[Dict[str, Any]]] = None,
        quorum: int = 2,
    ) -> Dict[str, Any]:
        """
        يرسل المهمة إلى عدة عمال ويجمع النتائج ويختار فائزاً.
        كل عامل يحصل على task_id فريد مرتبط بـ job_id.
        retry_failed: عدد صحيح (الافتراضي 1) أو "auto" ليحسب الميزانية من موثوقية العمال
        المستهدفين (انظر _auto_retry_budget)؛ القيمة المعتمدة تظهر في التقرير كـ retry_budget.
        """
        strategy = strategy if strategy in ALL_STRATEGIES else STRATEGY_MAJORITY
        job_id = f"job_{uuid.uuid4().hex[:12]}"
        payload = dict(payload or {})
        payload.setdefault("job_id", job_id)

        workers = worker_list or self._rank_workers(
            require_capabilities=require_capabilities,
            max_workers=max(1, n_workers),
        )
        workers = workers[: max(1, n_workers)]
        if not workers:
            report = {
                "ok": False,
                "job_id": job_id,
                "error": "no_workers_available",
                "strategy": strategy,
                "attempts": [],
                "winner": None,
            }
            self._store_job(job_id, report)
            return report

        retry_failed = self._resolve_retry_budget(retry_failed, workers)

        attempts: List[Dict[str, Any]] = []
        used_peers = set()
        t0 = time.time()

        first_jobs = []
        for i, w in enumerate(workers):
            peer = w.get("peer_id") or w.get("id")
            used_peers.add(peer)
            task_payload = dict(payload)
            task_payload["task_id"] = f"{job_id}_w{i}_{uuid.uuid4().hex[:6]}"
            first_jobs.append((w, kind, task_payload))
        # أغلبية صريحة من المستهدفين (لا مجرد النصاب) كي لا يمكن لتأخّر الباقين قلب النتيجة
        stop_when = None
        if strategy == STRATEGY_MAJORITY and self.early_quorum and len(first_jobs) > 1:
            needed = max(max(1, int(quorum)), len(first_jobs) // 2 + 1)
            stop_when = lambda done_atts: self._majority_reached(done_atts, needed)  # noqa: E731
        early = self.parallel_dispatch and len(first_jobs) > 1 and (retry_failed > 0 or stop_when is not None)
        if early:
            att_list, retries_done = await self._dispatch_with_early_retry(
                first_jobs, kind, payload, job_id, used_peers,
                require_capabilities=require_capabilities, n_workers=n_workers,
                retry_failed=retry_failed, timeout=timeout_per_task, stop_when=stop_when)
            attempts.extend(att_list)
        else:
            attempts.extend(await self._dispatch_many(first_jobs, timeout_per_task))

        # إعادة محاولة للفشل القابل للإعادة على عمال لم يُستخدموا (المسار التسلسلي/عامل واحد)
        failed = [
            a for a in attempts
            if not a.get("ok") and (a.get("error") or "unknown") not in NON_RETRYABLE_ERRORS
        ]
        if not early:
            retries_done = 0
        if not early and retry_failed > 0 and failed:
            extra = self._rank_workers(
                require_capabilities=require_capabilities,
                max_workers=n_workers + retry_failed + 2,
            )
            alternates = [
                w for w in extra
                if (w.get("peer_id") or w.get("id")) not in used_peers
            ]
            for a in failed[:retry_failed]:
                if not alternates:
                    break
                w = alternates.pop(0)
                peer = w.get("peer_id") or w.get("id")
                used_peers.add(peer)
                task_payload = dict(payload)
                task_payload["task_id"] = f"{job_id}_retry_{uuid.uuid4().hex[:6]}"
                task_payload["retry_of"] = a.get("task_id")
                att = await self._dispatch_one(w, kind, task_payload, timeout_per_task)
                att["retry_of"] = a.get("task_id")
                attempts.append(att)
                retries_done += 1

        selection = self._select_winner(attempts, strategy)
        winner = selection.get("winner")

        # --- المرحلة B: نصاب الاتفاق + سمعة أوثق ---
        quorum_n = max(1, int(quorum))
        cluster_size = int(selection.get("cluster_size") or (1 if winner else 0))
        success_count = sum(1 for a in attempts if a.get("ok"))
        quorum_met = False
        if winner and strategy == STRATEGY_MAJORITY:
            quorum_met = cluster_size >= quorum_n
        elif winner and strategy in (STRATEGY_FIRST, STRATEGY_REPUTATION):
            # نجاح واحد كافٍ لهذه الاستراتيجيات، لكن نسجّل إن وصل النصاب
            quorum_met = success_count >= quorum_n
        elif winner:
            quorum_met = True

        winner_digest = (winner or {}).get("digest")
        for a in attempts:
            pid = a.get("worker")
            if not pid:
                continue
            try:
                if not a.get("ok"):
                    if a.get("error") not in NON_RETRYABLE_ERRORS:
                        self.node.update_reputation(pid, delta=-1, reason=f"job_fail:{job_id}")
                    continue
                # نجاح ضمن كتلة الاتفاق
                if winner_digest and a.get("digest") == winner_digest and quorum_met:
                    self.node.update_reputation(pid, delta=2, reason=f"job_quorum_agree:{job_id}")
                elif a.get("ok") and quorum_met and a.get("digest") != winner_digest:
                    # نتيجة ناجحة لكنها خارجة عن الأغلبية
                    self.node.update_reputation(pid, delta=0, reason=f"job_dissent:{job_id}")
                elif a.get("ok"):
                    self.node.update_reputation(pid, delta=1, reason=f"job_ok:{job_id}")
            except Exception:
                pass

        report = {
            "ok": winner is not None and (quorum_met if strategy == STRATEGY_MAJORITY else True),
            "job_id": job_id,
            "kind": kind,
            "strategy": strategy,
            "n_workers_targeted": len(workers),
            "attempts_count": len(attempts),
            "success_count": success_count,
            "retries_done": retries_done,
            "retry_budget": retry_failed,
            "elapsed_ms": round((time.time() - t0) * 1000, 2),
            "quorum_required": quorum_n,
            "quorum_met": quorum_met,
            "selection": {k: v for k, v in selection.items() if k != "winner"},
            "winner": {
                "worker": winner.get("worker"),
                "task_id": winner.get("task_id"),
                "digest": winner.get("digest"),
                "rtt_ms": winner.get("rtt_ms"),
                "result": winner.get("result"),
            } if winner else None,
            "all_results": [
                {
                    "worker": a.get("worker"),
                    "task_id": a.get("task_id"),
                    "ok": a.get("ok"),
                    "error": a.get("error"),
                    "rtt_ms": a.get("rtt_ms"),
                    "digest": a.get("digest"),
                    "acked": a.get("acked"),
                    "retry_of": a.get("retry_of"),
                }
                for a in attempts
            ],
            "ts": datetime.now(timezone.utc).isoformat(),
        }
        if strategy == STRATEGY_MAJORITY and winner and not quorum_met:
            report["ok"] = False
            report["error"] = "quorum_not_met"
            report["reason"] = (
                f"cluster_size={cluster_size} < quorum_required={quorum_n}"
            )

        # سجل قرار قابل للتدقيق على حالة العقدة المنظمة
        try:
            self._persist_job_decision(report)
        except Exception as e:
            logger.warning(f"⚠️ persist job decision failed: {e}")

        self._store_job(job_id, report)
        logger.info(
            f"📦 job {job_id} ok={report['ok']} success={report['success_count']}/"
            f"{report['attempts_count']} quorum_met={quorum_met} strategy={strategy}"
        )
        return report

    def _persist_job_decision(self, report: Dict[str, Any]) -> None:
        """يحفظ قرار المهمة في network_state للعقدة المنظمة (provenance خفيف)."""
        if not hasattr(self.node, "_load_state"):
            return
        _txn = getattr(self.node, "_state_txn", None)
        import contextlib as _cl
        with (_txn() if _txn else _cl.nullcontext()):
            state = self.node._load_state()
            ledger = state.setdefault("job_decisions", {})
            ledger[report["job_id"]] = {
                "job_id": report.get("job_id"),
                "kind": report.get("kind"),
                "ok": report.get("ok"),
                "strategy": report.get("strategy"),
                "quorum_required": report.get("quorum_required"),
                "quorum_met": report.get("quorum_met"),
                "agreement": (report.get("selection") or {}).get("agreement"),
                "winner_worker": (report.get("winner") or {}).get("worker"),
                "winner_digest": (report.get("winner") or {}).get("digest"),
                "success_count": report.get("success_count"),
                "attempts_count": report.get("attempts_count"),
                "workers": [a.get("worker") for a in (report.get("all_results") or [])],
                "ts": report.get("ts"),
                "error": report.get("error"),
            }
            # احتفظ بآخر 200 قرار
            if len(ledger) > 200:
                for k in sorted(ledger.keys())[: len(ledger) - 200]:
                    ledger.pop(k, None)
            self.node._save_state(state)


    async def submit_collective_summary(
        self,
        query: str,
        sources: List[Dict[str, Any]],
        *,
        n_workers: int = 3,
        redundancy: int = 1,
        strategy: str = STRATEGY_MAJORITY,
        quorum: int = 2,
        timeout_per_task: float = 12.0,
        require_capabilities=None,
        worker_list: Optional[List[Dict[str, Any]]] = None,
        retry_failed: Any = 1,
    ) -> Dict[str, Any]:
        """
        تلخيص جماعي لمصادر محلية مع إثبات:
          - كل مصدر له source_id + source_hash
          - يُوزَّع على العمال (مع redundancy اختيارية)
          - يُجمع الملخص والفائز عبر submit_job / أو دمج ملخصات المصادر
        sources: [{"source_id": str, "text": str}, ...]
        لا يصل للشبكة الخارجية — آمن افتراضياً.
        """
        from ai import mesh_task_protocol as mt

        query = (query or "").strip()
        sources = [s for s in (sources or []) if (s.get("text") or "").strip()]
        if not sources:
            return {"ok": False, "error": "no_sources", "query": query}

        workers = worker_list or self._rank_workers(
            require_capabilities=require_capabilities or ["text"],
            max_workers=max(n_workers, len(sources) * max(1, redundancy)),
        )
        job_id = f"csum_{uuid.uuid4().hex[:12]}"
        # بدون عمال: تنفيذ محلي على العقدة المنظمة (مناسب لتجربة المنتج)
        if not workers:
            per_source = []
            t0 = time.time()
            for si, src in enumerate(sources):
                sid = src.get("source_id") or f"src_{si}"
                text = (src.get("text") or "").strip()
                source_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
                local = mt.execute_summarize_chunk({
                    "source_id": sid, "text": text, "query": query,
                    "task_id": f"{job_id}_local_{si}",
                })
                per_source.append({
                    "source_id": sid,
                    "source_hash": source_hash,
                    "ok": bool(local.get("ok")),
                    "quorum_met": True,
                    "agreement": 1.0,
                    "summary": local.get("summary") or local.get("output"),
                    "winner_worker": getattr(self.node, "node_id", "local"),
                    "winner_digest": _result_digest(local),
                    "job_id": job_id,
                    "attempts": [],
                })
            ok_sources = [s for s in per_source if s.get("ok") and s.get("summary")]
            combined = " | ".join(f"[{s['source_id']}] {s['summary']}" for s in ok_sources)
            out = {
                "ok": len(ok_sources) > 0,
                "job_id": job_id,
                "kind": "collective_summary",
                "query": query,
                "sources_total": len(sources),
                "sources_ok": len(ok_sources),
                "combined_summary": combined,
                "per_source": per_source,
                "provenance": [
                    {"source_id": s["source_id"], "source_hash": s["source_hash"],
                     "worker": s.get("winner_worker"), "digest": s.get("winner_digest"),
                     "quorum_met": True}
                    for s in per_source
                ],
                "elapsed_ms": round((time.time() - t0) * 1000, 2),
                "ts": datetime.now(timezone.utc).isoformat(),
                "mode": "local_fallback",
            }
            self._store_job(job_id, out)
            try:
                self._persist_job_decision({
                    "job_id": job_id, "kind": "collective_summary", "ok": out["ok"],
                    "strategy": strategy, "quorum_required": quorum, "quorum_met": True,
                    "selection": {}, "winner": {}, "success_count": len(ok_sources),
                    "attempts_count": len(sources), "all_results": [], "ts": out["ts"],
                    "error": None if out["ok"] else "all_sources_failed",
                })
            except Exception:
                pass
            return out

        per_source = []
        t0 = time.time()

        # لكل مصدر: redundancy عمال (أو 1)
        red = max(1, min(int(redundancy), 3))
        for si, src in enumerate(sources):
            sid = src.get("source_id") or f"src_{si}"
            text = (src.get("text") or "").strip()
            source_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
            # اختر عمالاً لهذا المصدر
            picks = []
            for r in range(red):
                w = workers[(si + r) % len(workers)]
                picks.append(w)
            # فريدون
            seen = set()
            uniq = []
            for w in picks:
                pid = w.get("peer_id") or w.get("id")
                if pid in seen:
                    continue
                seen.add(pid)
                uniq.append(w)
            if not uniq:
                uniq = workers[:1]

            report = await self.submit_job(
                mt.KIND_SUMMARIZE,
                {
                    "job_id": job_id,
                    "source_id": sid,
                    "text": text,
                    "query": query,
                    "max_chars": int(src.get("max_chars") or 240),
                },
                n_workers=len(uniq),
                strategy=strategy,
                quorum=min(quorum, len(uniq)),
                timeout_per_task=timeout_per_task,
                retry_failed=retry_failed,
                worker_list=uniq,
                require_capabilities=require_capabilities or ["text"],
            )
            winner_res = ((report.get("winner") or {}).get("result")) or {}
            per_source.append({
                "source_id": sid,
                "source_hash": source_hash,
                "ok": report.get("ok"),
                "quorum_met": report.get("quorum_met"),
                "agreement": (report.get("selection") or {}).get("agreement"),
                "summary": winner_res.get("summary") or winner_res.get("output"),
                "winner_worker": (report.get("winner") or {}).get("worker"),
                "winner_digest": (report.get("winner") or {}).get("digest"),
                "job_id": report.get("job_id"),
                "attempts": report.get("all_results"),
            })

        ok_sources = [s for s in per_source if s.get("ok") and s.get("summary")]
        combined = " | ".join(
            f"[{s['source_id']}] {s['summary']}" for s in ok_sources
        )
        provenance = [
            {
                "source_id": s["source_id"],
                "source_hash": s["source_hash"],
                "worker": s.get("winner_worker"),
                "digest": s.get("winner_digest"),
                "quorum_met": s.get("quorum_met"),
            }
            for s in per_source
        ]
        out = {
            "ok": len(ok_sources) > 0,
            "job_id": job_id,
            "kind": "collective_summary",
            "query": query,
            "sources_total": len(sources),
            "sources_ok": len(ok_sources),
            "combined_summary": combined,
            "per_source": per_source,
            "provenance": provenance,
            "elapsed_ms": round((time.time() - t0) * 1000, 2),
            "ts": datetime.now(timezone.utc).isoformat(),
        }
        try:
            self._persist_job_decision({
                "job_id": job_id,
                "kind": "collective_summary",
                "ok": out["ok"],
                "strategy": strategy,
                "quorum_required": quorum,
                "quorum_met": all(s.get("quorum_met") for s in ok_sources) if ok_sources else False,
                "selection": {"agreement": None},
                "winner": {"worker": None, "digest": None},
                "success_count": len(ok_sources),
                "attempts_count": len(sources),
                "all_results": [{"worker": p.get("worker")} for p in provenance],
                "ts": out["ts"],
                "error": None if out["ok"] else "all_sources_failed",
            })
        except Exception:
            pass
        self._store_job(job_id, out)
        logger.info(
            f"📚 collective_summary {job_id} ok={out['ok']} "
            f"sources={out['sources_ok']}/{out['sources_total']}"
        )
        return out

    def list_decisions(self, limit: int = 20) -> List[Dict[str, Any]]:
        """قرارات محفوظة في حالة العقدة (دفتر خفيف)."""
        if not hasattr(self.node, "_load_state"):
            return []
        state = self.node._load_state()
        ledger = state.get("job_decisions") or {}
        items = list(ledger.values())
        items.sort(key=lambda x: x.get("ts") or "", reverse=True)
        return items[: max(1, limit)]


    def _apply_attempt_reputation(self, attempts: List[Dict[str, Any]], job_id: str, tag: str) -> None:
        """سمعة العمال من نتيجة محاولاتهم في مهمة لا إجماع فيها (كل عامل يعالج شريحة مختلفة).

        نجاح ⇒ +1، وفشل قابل للإعادة ⇒ -1 (نفس أوزان job_ok/job_fail في submit_job). أخطاء
        NON_RETRYABLE (عيب في المهمة لا في العامل) محايدة فلا يُظلَم العامل. فشل التحديث لا يُسقط المهمة.
        """
        for a in attempts:
            pid = a.get("worker")
            if not pid:
                continue
            try:
                if a.get("ok"):
                    self.node.update_reputation(pid, delta=1, reason=f"{tag}_ok:{job_id}")
                elif (a.get("error") or "unknown") not in NON_RETRYABLE_ERRORS:
                    self.node.update_reputation(pid, delta=-1, reason=f"{tag}_fail:{job_id}")
            except Exception:
                pass

    async def _retry_failed_shards(
        self,
        jobs: List[Any],
        first: List[Dict[str, Any]],
        *,
        retry_budget: int,
        workers: List[Dict[str, Any]],
        require_capabilities=None,
        n_workers: int = 3,
        timeout: float = 12.0,
    ):
        """يعيد شريحة العامل الفاشل (فشل قابل للإعادة) على عامل بديل لم يُستخدم.

        كان فشل عامل في البحث الجماعي يُسقط وثائق شريحته بصمت. الآن تُعاد الشريحة نفسها
        بـ task_id جديد (retry_of = المحاولة الأصلية) حتى ميزانية retry_budget الكلية، على جولات
        متوازية؛ فشل البديل يُعاد بدوره ما بقيت ميزانية وبدلاء. يرجع (محاولات_إضافية, عدد_الإعادات).
        """
        def _retryable(a):
            return not a.get("ok") and (a.get("error") or "unknown") not in NON_RETRYABLE_ERRORS

        pending = [(j, a) for j, a in zip(jobs, first) if _retryable(a)]
        extra: List[Dict[str, Any]] = []
        retries_done = 0
        if not pending or retry_budget <= 0:
            return extra, retries_done
        used = {w.get("peer_id") or w.get("id") for w in workers}
        used |= {a.get("worker") for a in first if a.get("worker")}
        try:
            ranked = self._rank_workers(
                require_capabilities=require_capabilities,
                max_workers=n_workers + retry_budget + 2,
            )
        except Exception:
            ranked = []
        alternates = [w for w in ranked if (w.get("peer_id") or w.get("id")) not in used]
        while pending and retries_done < retry_budget and alternates:
            batch = pending[: min(len(alternates), retry_budget - retries_done)]
            rest = pending[len(batch):]
            new_jobs = []
            for (_w, kind, payload), att in batch:
                w = alternates.pop(0)
                used.add(w.get("peer_id") or w.get("id"))
                p2 = dict(payload)
                p2["task_id"] = f"{payload.get('job_id', 'shard')}_sretry_{uuid.uuid4().hex[:6]}"
                p2["retry_of"] = att.get("task_id")
                new_jobs.append((w, kind, p2))
            results = await self._dispatch_many(new_jobs, timeout)
            again = []
            for nj, att, res in zip(new_jobs, [a for _, a in batch], results):
                res["retry_of"] = att.get("task_id")
                extra.append(res)
                retries_done += 1
                if _retryable(res):
                    again.append((nj, res))
            pending = again + rest
        return extra, retries_done

    async def submit_collective_search(
        self,
        query: str,
        corpus: List[Dict[str, Any]],
        *,
        top_k: int = 5,
        n_workers: int = 3,
        strategy: str = STRATEGY_MAJORITY,
        quorum: int = 1,
        timeout_per_task: float = 12.0,
        then_summarize: bool = False,
        require_capabilities=None,
        worker_list: Optional[List[Dict[str, Any]]] = None,
        retry_failed: Any = 1,
    ) -> Dict[str, Any]:
        """
        بحث معرفي متعدد المصادر — corpus مُمرَّر فقط (لا HTTP خارجي / لا SSRF).
        يوزّع الوثائق على العمال، يدمج النتائج حسب score، ويعيد hashes + snippets.
        إن then_summarize=True يمرّر أفضل المصادر إلى submit_collective_summary.
        retry_failed: شريحة عامل فاشل (غير NON_RETRYABLE) تُعاد على عامل بديل لم يُستخدم بدل ضياع
        وثائقها بصمت؛ عدد صحيح (الافتراضي 1، 0 يعطّل) أو "auto"؛ تظهر القيمة كـ retry_budget.
        """
        from ai import mesh_task_protocol as mt

        query = (query or "").strip()
        corpus = [d for d in (corpus or []) if (d.get("text") or d.get("content") or "").strip()]
        if not query:
            return {"ok": False, "error": "empty_query"}
        if not corpus:
            return {"ok": False, "error": "empty_corpus"}

        workers = worker_list or self._rank_workers(
            require_capabilities=require_capabilities or ["text"],
            max_workers=max(1, n_workers),
        )
        workers = workers[: max(1, n_workers)]
        job_id = f"csearch_{uuid.uuid4().hex[:12]}"
        t0 = time.time()
        retry_budget = self._resolve_retry_budget(retry_failed, workers)
        retries_done = 0

        # توزيع الوثائق على العمال (شرائح)
        if workers:
            shards: List[List[Dict[str, Any]]] = [[] for _ in workers]
            for i, doc in enumerate(corpus):
                shards[i % len(workers)].append(doc)
            attempts = []
            search_jobs = []
            for i, w in enumerate(workers):
                docs = shards[i]
                if not docs:
                    continue
                payload = {
                    "job_id": job_id,
                    "query": query,
                    "documents": [
                        {
                            "source_id": d.get("source_id") or d.get("id") or f"doc_{i}_{j}",
                            "text": d.get("text") or d.get("content") or "",
                        }
                        for j, d in enumerate(docs)
                    ],
                    "top_k": top_k,
                }
                search_jobs.append((w, mt.KIND_SEARCH, payload))
            first = await self._dispatch_many(search_jobs, timeout_per_task)
            attempts.extend(first)
            extra_atts, retries_done = await self._retry_failed_shards(
                search_jobs, first, retry_budget=retry_budget, workers=workers,
                require_capabilities=require_capabilities or ["text"],
                n_workers=n_workers, timeout=timeout_per_task)
            attempts.extend(extra_atts)
            self._apply_attempt_reputation(attempts, job_id, "search")
        else:
            # محلي على العقدة المنظمة
            local = mt.execute_search_chunk({
                "query": query,
                "documents": corpus,
                "top_k": top_k,
                "task_id": f"{job_id}_local",
            })
            attempts = [{
                "ok": bool(local.get("ok")),
                "worker": getattr(self.node, "node_id", "local"),
                "result": local,
                "error": local.get("error"),
                "rtt_ms": local.get("elapsed_ms"),
                "digest": _result_digest(local),
            }]

        # دمج الإصابات
        merged: Dict[str, Dict[str, Any]] = {}
        for att in attempts:
            if not att.get("ok"):
                continue
            hits = ((att.get("result") or {}).get("hits") or [])
            for h in hits:
                sid = h.get("source_id")
                if not sid:
                    continue
                prev = merged.get(sid)
                if prev is None or float(h.get("score") or 0) > float(prev.get("score") or 0):
                    entry = dict(h)
                    entry["worker"] = att.get("worker")
                    merged[sid] = entry
        ranked = sorted(merged.values(), key=lambda x: float(x.get("score") or 0), reverse=True)[: max(1, top_k)]

        out = {
            "ok": len(ranked) > 0,
            "job_id": job_id,
            "kind": "collective_search",
            "query": query,
            "corpus_size": len(corpus),
            "hit_count": len(ranked),
            "hits": ranked,
            "provenance": [
                {
                    "source_id": h.get("source_id"),
                    "source_hash": h.get("source_hash"),
                    "score": h.get("score"),
                    "worker": h.get("worker"),
                }
                for h in ranked
            ],
            "workers_used": [a.get("worker") for a in attempts],
            "attempts_ok": sum(1 for a in attempts if a.get("ok")),
            "retries_done": retries_done,
            "retry_budget": retry_budget,
            "elapsed_ms": round((time.time() - t0) * 1000, 2),
            "ts": datetime.now(timezone.utc).isoformat(),
        }
        if not out["ok"]:
            out["error"] = "no_hits"

        # تلخيص اختياري لأفضل المصادر
        if then_summarize and ranked:
            # استرجع النص الكامل من corpus
            by_id = {
                (d.get("source_id") or d.get("id")): (d.get("text") or d.get("content") or "")
                for d in corpus
            }
            sources = []
            for h in ranked:
                sid = h.get("source_id")
                text = by_id.get(sid) or ""
                if text:
                    sources.append({"source_id": sid, "text": text})
            if sources:
                summary = await self.submit_collective_summary(
                    query,
                    sources,
                    n_workers=max(1, len(workers) or 1),
                    redundancy=1,
                    strategy=strategy,
                    quorum=min(quorum, max(1, len(workers) or 1)),
                    timeout_per_task=timeout_per_task,
                    worker_list=workers or None,
                    require_capabilities=require_capabilities or ["text"],
                    retry_failed=retry_failed,
                )
                out["summary"] = {
                    "ok": summary.get("ok"),
                    "combined_summary": summary.get("combined_summary"),
                    "provenance": summary.get("provenance"),
                    "job_id": summary.get("job_id"),
                }

        try:
            self._persist_job_decision({
                "job_id": job_id,
                "kind": "collective_search",
                "ok": out["ok"],
                "strategy": strategy,
                "quorum_required": quorum,
                "quorum_met": out.get("attempts_ok", 0) >= max(1, min(quorum, len(workers) or 1)),
                "selection": {"agreement": None},
                "winner": {"worker": None, "digest": None},
                "success_count": out.get("hit_count"),
                "attempts_count": len(attempts),
                "all_results": [{"worker": a.get("worker")} for a in attempts],
                "ts": out["ts"],
                "error": out.get("error"),
            })
        except Exception:
            pass
        self._store_job(job_id, out)
        logger.info(
            f"🔎 collective_search {job_id} ok={out['ok']} hits={out.get('hit_count')} "
            f"corpus={len(corpus)}"
        )
        return out


    async def submit_web_task(
        self,
        url: str,
        *,
        n_workers: int = 1,
        strategy: str = STRATEGY_FIRST,
        quorum: int = 1,
        max_chars: int = 6000,
        timeout_per_task: float = 20.0,
        allowlist: Optional[List[str]] = None,
        worker_list: Optional[List[Dict[str, Any]]] = None,
        retry_failed: Any = 1,
    ) -> Dict[str, Any]:
        """تكليف عامل/عمال بجلب صفحة HTTPS عامة (محمي من SSRF)."""
        from ai import mesh_task_protocol as mt
        url = (url or "").strip()
        if not url:
            return {"ok": False, "error": "empty_url"}
        payload = {
            "url": url,
            "max_chars": max_chars,
            "timeout": timeout_per_task,
        }
        if allowlist:
            payload["allowlist"] = list(allowlist)
        report = await self.submit_job(
            mt.KIND_WEB_FETCH,
            payload,
            n_workers=max(1, n_workers),
            strategy=strategy,
            quorum=max(1, quorum),
            timeout_per_task=timeout_per_task,
            retry_failed=retry_failed,
            worker_list=worker_list,
            require_capabilities=["web"],
        )
        report["task_type"] = "web_fetch"
        report["url"] = url
        return report

    def get_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        return self._jobs.get(job_id)

    def list_jobs(self, limit: int = 20) -> List[Dict[str, Any]]:
        items = list(self._jobs.values())
        items.sort(key=lambda x: x.get("ts") or "", reverse=True)
        return items[: max(1, limit)]
