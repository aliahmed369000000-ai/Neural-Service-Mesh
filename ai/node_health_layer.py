# -*- coding: utf-8 -*-
"""
NSM Node Health & Verifiable Task Layer
=======================================
طبقة موحّدة فوق LivingMeshNode:
  - صحة العقدة والمسارات (health / routes)
  - مهام قابلة للتحقق عبر إيصال موقّع + digest النتيجة
  - اختيار المسار (مباشر / relay) حسب RTT والسمعة
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
from ai.capability_attestation import collect_capabilities

logger = logging.getLogger("NodeHealthLayer")

TASK_LOG_MAX = 2000  # أقصى عدد إدخالات في سجل المهام؛ الأقدم يُحذف أولاً
TASK_JOURNAL_KEY = "task_journal"


class NodeHealthLayer:
    def __init__(self, mesh_node):
        self.node = mesh_node
        self._route_cache: Dict[str, Dict[str, Any]] = {}
        self._task_log: List[Dict[str, Any]] = self._load_task_log()
        try:
            from ai.mesh_learning_engine import MeshLearningEngine
            # 🆕 كانت MeshLearningEngine(node) — اسم المتغيّر node غير معرَّف
            # إطلاقاً في __init__ (المعامل الحقيقي اسمه mesh_node)؛ كل إنشاء
            # NodeHealthLayer كان يرفع NameError هنا فوراً، يلتقطه except
            # العام أدناه صامتاً، فـself.learning كانت None دائماً على كل
            # عقدة شُغِّلت على الإطلاق — تحقّقت بتشغيل عقدة حقيقية فعلاً
            # وطباعة الاستثناء المكتوم: NameError: name 'node' is not
            # defined. النتيجة العملية: /v2/learn/status و/v2/learn/cycle
            # كانا يرجعان 503 learning_engine_unavailable دائماً، ولا مهمة
            # واحدة كانت تُغذّي MeshLearningEngine.learn_from_task عبر
            # record_task_result أدناه (self.learning is not None يفشل
            # دائماً) — التعلّم من نتائج المهام كان معطَّلاً بالكامل.
            self.learning = MeshLearningEngine(mesh_node)
        except Exception as e:
            logger.warning(f"NodeHealthLayer: تعذّر تفعيل MeshLearningEngine: {e}")
            self.learning = None

    def _load_task_log(self) -> List[Dict[str, Any]]:
        """استعادة سجل المهام من حالة العقدة بعد إعادة التشغيل."""
        try:
            state = self.node._load_state()
            saved = state.get(TASK_JOURNAL_KEY) or []
            if isinstance(saved, list):
                return saved[-TASK_LOG_MAX:]
        except Exception as exc:
            logger.warning("تعذر استعادة سجل المهام: %s", exc)
        return []

    def _persist_task_log(self) -> None:
        """حفظ السجل في network_state عبر مسار الحفظ الموجود في العقدة."""
        try:
            state = self.node._load_state()
            state[TASK_JOURNAL_KEY] = self._task_log[-TASK_LOG_MAX:]
            self.node._save_state(state)
        except Exception as exc:
            # لا يمنع فشل التخزين المحلي تنفيذ المهمة أو إرسال الإيصال.
            logger.warning("تعذر حفظ سجل المهام: %s", exc)

    def _log_task(self, entry: Dict[str, Any]) -> None:
        """إضافة إدخال لسجل المهام مع حد أقصى واستمرارية عبر إعادة التشغيل."""
        self._task_log.append(entry)
        if len(self._task_log) > TASK_LOG_MAX:
            del self._task_log[: len(self._task_log) - TASK_LOG_MAX]
        self._persist_task_log()

    # ------------------------------------------------------------------
    # صحة
    # ------------------------------------------------------------------
    def health(self) -> Dict[str, Any]:
        snap = self.node.network_health_snapshot()
        rep = self.node.get_reputation(self.node.node_id)
        attestation = collect_capabilities()
        report = {
            "status": "ok",
            "layer": "nsm-health-v1",
            "capabilities": attestation["capabilities"],
            "capability_attestation_id": attestation["attestation_id"],
            "node_id": snap.get("node_id"),
            "online_peers": snap.get("online_peers"),
            "known_nodes": snap.get("known_nodes"),
            "reputation": rep.get("score", 0),
            "receipts": snap.get("receipts"),
            "content_objects": snap.get("content_objects"),
            "identity_fp": snap.get("identity_pub_fingerprint"),
            "routes_cached": len(self._route_cache),
            "tasks_logged": len(self._task_log),
            "learning_power": (self.learning.power_score() if self.learning else None),
            "learning_lessons": ((self.learning.state.get("stats") or {}).get("lessons") if self.learning else 0),
            "ts": datetime.now(timezone.utc).isoformat(),
        }
        canonical = json.dumps(report, sort_keys=True, separators=(",", ":"))
        report["signature"] = self.node.sign_message(canonical)
        return report

    @staticmethod
    def verify_health_report(public_key_pem: bytes, report: Dict[str, Any]) -> bool:
        """التحقق من أن تقرير الصحة لم يُعدّل بعد توقيعه."""
        if not isinstance(report, dict) or not report.get("signature"):
            return False
        body = {key: value for key, value in report.items() if key != "signature"}
        canonical = json.dumps(body, sort_keys=True, separators=(",", ":"))
        from ai.living_mesh import LivingMeshNode
        return bool(LivingMeshNode.verify_signature(public_key_pem, canonical, report["signature"]))

    def routes_table(self) -> Dict[str, Any]:
        """جدول مسارات معروف: أقران + آخر RTT + سمعة."""
        peers = self.node._get_active_peers_list()
        rep_all = self.node.get_reputation()
        rows = []
        for p in peers:
            pid = p.get("id")
            if pid == self.node.node_id:
                continue
            # 🆕 قرين بـhost فارغ أو port=0 (عادة عقدة/سكربت منظِّم لا
            # خادم له يستقبل اتصالات — انظر التعليق في
            # ai/mesh_job_orchestrator.py::_rank_workers) غير قابل للاتصال
            # إطلاقاً؛ كان يمر هنا رغم ذلك لأن routes_table() لا تُصفّي
            # أصلاً (الفحص السابق في rank_workers() كان في مسار fallback
            # فقط، لا يُستخدَم أبداً طالما routes_table() ترجع صفاً واحداً
            # على الأقل)، فيظهر كمسار مُرتَّب صالح ويُختار فعلياً للعمل.
            if not p.get("host") or not p.get("port"):
                continue
            cached = self._route_cache.get(pid) or {}
            rows.append({
                "peer_id": pid,
                "host": p.get("host"),
                "port": p.get("port"),
                "capabilities": p.get("capabilities") or [],
                "last_rtt_ms": cached.get("rtt_ms", p.get("last_rtt_ms")),
                "reachable": cached.get("ok"),
                "reputation": (rep_all.get(pid) or {}).get("score", 0),
                "path": cached.get("path", "direct"),
            })
        rows.sort(key=lambda r: (r.get("last_rtt_ms") is None, r.get("last_rtt_ms") or 1e9))
        return {"node_id": self.node.node_id, "routes": rows, "count": len(rows)}

    async def probe_routes(self, timeout: float = 4.0) -> Dict[str, Any]:
        """يفحص كل الأقران ويحدّث كاش المسارات."""
        results = await self.node.measure_peers_health(timeout=timeout)
        for r in results:
            pid = r.get("peer_id") or f"{r.get('host')}:{r.get('port')}"
            self._route_cache[pid] = {
                "ok": bool(r.get("ok")),
                "rtt_ms": r.get("rtt_ms"),
                "path": "direct" if r.get("ok") else "down",
                "probed_at": time.time(),
                "error": r.get("error"),
            }
        return {"probed": len(results), "reachable": sum(1 for r in results if r.get("ok")), "details": results}

    def best_route(self, require_capabilities=None) -> Optional[Dict[str, Any]]:
        """يختار أفضل مسار: reachable + أقل RTT + سمعة أعلى."""
        table = self.routes_table()["routes"]
        need = None
        if require_capabilities:
            need = {require_capabilities} if isinstance(require_capabilities, str) else set(require_capabilities)
        candidates = []
        for r in table:
            if need and not need.issubset(set(r.get("capabilities") or [])):
                continue
            if r.get("reachable") is False:
                continue
            candidates.append(r)
        if not candidates:
            # لا كاش بعد — خذ من قائمة الأقران النشطين
            peers = self.node._get_active_peers_list(require_capabilities=require_capabilities)
            for p in peers:
                if p.get("id") == self.node.node_id:
                    continue
                if p.get("host") and p.get("port"):
                    return {"peer_id": p.get("id"), "host": p["host"], "port": p["port"], "path": "direct"}
            return None
        candidates.sort(
            key=lambda r: (
                r.get("last_rtt_ms") is None,
                r.get("last_rtt_ms") or 1e9,
                -int(r.get("reputation") or 0),
            )
        )
        return candidates[0]

    # ------------------------------------------------------------------
    # مهام قابلة للتحقق
    # ------------------------------------------------------------------
    @staticmethod
    def result_digest(result: Dict[str, Any]) -> str:
        return hashlib.sha256(
            json.dumps(result, sort_keys=True, default=str).encode()
        ).hexdigest()

    def verify_receipt(self, receipt: Dict[str, Any], result: Dict[str, Any] = None) -> Dict[str, Any]:
        """يتحقق من إيصال موقّع (+ تطابق digest إن وُجدت النتيجة)."""
        if not receipt:
            return {"ok": False, "error": "empty_receipt"}
        body = {k: receipt[k] for k in receipt if k != "signature"}
        canonical = json.dumps(body, sort_keys=True)
        node_id = receipt.get("node_id")
        sig = receipt.get("signature")
        if not node_id or not sig:
            return {"ok": False, "error": "missing_fields"}
        key_path = self.node.keys_dir / f"{node_id}.pub"
        if node_id == self.node.node_id:
            pub = self.node._pub_pem().encode()
        elif key_path.exists():
            pub = key_path.read_bytes()
        else:
            return {"ok": False, "error": "unknown_signer"}
        sig_ok = self.node.verify_signature(pub, canonical, sig)
        digest_ok = True
        if result is not None and receipt.get("result_digest"):
            digest_ok = self.result_digest(result) == receipt["result_digest"]
        return {
            "ok": bool(sig_ok and digest_ok),
            "signature_valid": bool(sig_ok),
            "digest_valid": bool(digest_ok),
            "node_id": node_id,
            "task_id": receipt.get("task_id"),
        }

    async def submit_verifiable_task(
        self,
        kind: str,
        payload: Dict[str, Any],
        host: str = None,
        port: int = None,
        local: bool = False,
    ) -> Dict[str, Any]:
        """
        يرسل/ينفّذ مهمة ويعيد نتيجة + إيصال قابل للتحقق.
        local=True: تنفيذ محلي فوري عبر mesh_task_protocol.
        """
        from ai import mesh_task_protocol as mt

        task_id = payload.get("task_id") or f"vt_{int(time.time()*1000)}_{kind[:8]}"
        payload = dict(payload)
        payload["task_id"] = task_id
        t0 = time.time()

        if local or host is None:
            result = await asyncio.to_thread(mt.dispatch_task, kind, payload)
            if result is None:
                return {"ok": False, "error": f"unknown_kind:{kind}", "task_id": task_id}
            receipt = self.node.issue_execution_receipt(task_id, kind, result)
            entry = {
                "task_id": task_id,
                "kind": kind,
                "mode": "local",
                "ok": bool(result.get("ok")),
                "elapsed_ms": round((time.time() - t0) * 1000, 2),
                "receipt": receipt,
                "result": result,
            }
            self._log_task(entry)
            # حلقة تعلّم: كل مهمة موثّقة ترفع مهارة الشبكة
            if self.learning is not None:
                try:
                    entry["learning"] = self.learning.learn_from_task(
                        kind, result, receipt, task_id
                    )
                except Exception as e:
                    entry["learning"] = {"ok": False, "error": str(e)}
            return entry

        disp = await self.node.dispatch_mesh_task(host, int(port), kind, payload)
        entry = {
            "task_id": task_id,
            "kind": kind,
            "mode": "remote",
            "dispatch": disp,
            "elapsed_ms": round((time.time() - t0) * 1000, 2),
            "ok": bool(disp.get("ok")),
        }
        self._log_task(entry)
        return entry

    def recent_tasks(self, limit: int = 20) -> List[Dict[str, Any]]:
        return self._task_log[-limit:]

    # ------------------------------------------------------------------
    # #6 اختيار أفضل عامل حسب الصحة والكمون والسمعة
    # ------------------------------------------------------------------
    @staticmethod
    def _neural_weight() -> float:
        """وزن الشبكة العصبية في selection_score (مقياسه: reachable ±1000، سمعة ×5، RTT حتى 200).
        NSM_NEURAL_RANK_WEIGHT=0 يعطّل."""
        import os
        try:
            return max(0.0, float(os.getenv("NSM_NEURAL_RANK_WEIGHT", "300")))
        except ValueError:
            return 300.0

    def rank_workers(
        self,
        require_capabilities=None,
        max_workers: int = 10,
    ) -> List[Dict[str, Any]]:
        """يرتب العمال: reachable أولاً، ثم أقل RTT، ثم أعلى سمعة."""
        table = self.routes_table()["routes"]
        need = None
        if require_capabilities:
            need = {require_capabilities} if isinstance(require_capabilities, str) else set(require_capabilities)

        neural_w = self._neural_weight()
        neural_fn = getattr(self.node, "neural_score", None)
        try:
            rep_map = self.node.get_reputation() or {}
        except Exception:
            rep_map = {}

        def neural_of(pid):
            if neural_fn is None or neural_w <= 0 or not pid:
                return None
            try:
                v = neural_fn(pid, rep_map)
            except Exception:
                return None
            return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None

        ranked = []
        for r in table:
            if need and not need.issubset(set(r.get("capabilities") or [])):
                continue
            score = 0.0
            if r.get("reachable") is True:
                score += 1000.0
            elif r.get("reachable") is False:
                score -= 500.0
            rtt = r.get("last_rtt_ms")
            if rtt is not None:
                score += max(0.0, 200.0 - float(rtt))  # أسرع = أعلى
            score += float(r.get("reputation") or 0) * 5.0
            # الشبكة العصبية: احتمال نجاح المهمة التالية عند هذا العامل. محايد (0) عند
            # 0.5 (قرين غير معروف)، +W لمن يُنجز دائماً، −W لمن يفشل دائماً. يسبق التحويل
            # (failover) فيجرّب العامل الأوثق أولاً بدل الأقل كموناً فقط. W=0 يعطّله.
            p_ok = neural_of(r.get("peer_id"))
            if p_ok is not None:
                score += (p_ok - 0.5) * 2.0 * neural_w
            ranked.append({**r, "selection_score": round(score, 2),
                           **({"neural_score": round(p_ok, 4)} if p_ok is not None else {})})

        # إن لم يوجد كاش، استخدم الأقران النشطين
        if not ranked:
            peers = self.node._get_active_peers_list(require_capabilities=require_capabilities)
            for p in peers:
                if p.get("id") == self.node.node_id:
                    continue
                if not p.get("host") or not p.get("port"):
                    continue
                ranked.append({
                    "peer_id": p.get("id"),
                    "host": p.get("host"),
                    "port": p.get("port"),
                    "capabilities": p.get("capabilities") or [],
                    "last_rtt_ms": p.get("last_rtt_ms"),
                    "reachable": None,
                    "reputation": 0,
                    "path": "direct",
                    "selection_score": 100.0,
                })

        ranked.sort(key=lambda x: -x.get("selection_score", 0))
        return ranked[: max(1, max_workers)]

    def select_best_worker(self, require_capabilities=None) -> Optional[Dict[str, Any]]:
        """#6 يختار أفضل عامل واحد."""
        ranked = self.rank_workers(require_capabilities=require_capabilities, max_workers=1)
        return ranked[0] if ranked else self.best_route(require_capabilities=require_capabilities)

    # ------------------------------------------------------------------
    # #7 استمرار المهام عند سقوط عامل (failover)
    # ------------------------------------------------------------------
    def _bump_reputation(self, peer_id: Optional[str], delta: int, reason: str) -> None:
        """دفتر السمعة ثانوي: فشله (قفل ملف/قرص) لا يجوز أن يُسقط مهمة نُفّذت فعلاً أو يكرّر إرسالها.

        بلا معرّف عامل لا شيء يُسجَّل (كان يُكافأ معرّف وهمي "unknown" فيُلوَّث الدفتر).
        """
        if not peer_id:
            return
        try:
            self.node.update_reputation(peer_id, delta=delta, reason=reason)
        except Exception as exc:  # noqa: BLE001
            logger.warning("reputation update skipped (%s %+d): %s", peer_id, delta, exc)

    def _worker_at_fault(self, disp: Any) -> bool:
        """هل يُحتسب فشل هذا الإرسال على العامل؟ رفض ناتج عن المهمة نفسها (مكررة/ملغاة/قدرات)
        لا يُعاقَب عليه العامل، بنفس قاعدة dispatch_mesh_task وMeshJobOrchestrator."""
        fn = getattr(self.node, "_dispatch_not_workers_fault", None)
        try:
            return not (callable(fn) and fn(disp))
        except Exception:  # noqa: BLE001
            return True

    async def submit_with_failover(
        self,
        kind: str,
        payload: Dict[str, Any],
        require_capabilities=None,
        max_attempts: int = 3,
        prefer_local_fallback: bool = True,
        hedge_after_s: Any = None,
    ) -> Dict[str, Any]:
        """
        يكلّف أفضل عامل؛ عند الفشل ينتقل للتالي.
        يحفظ حالة المهمة في task journal لاستئناف لاحق.

        hedge_after_s="auto" يحسبها من كمون أول عامل المرصود (node.hedge_delay_s).
        hedge_after_s (اختياري، الافتراضي None = السلوك التسلسلي القديم): إن لم يردّ العامل
        خلال هذه المدة يُرسَل الطلب لعامل ثانٍ دون إلغاء الأول (hedged request)، ويفوز أول
        نجاح ويُلغى الباقي. تحذير: قد تُنفَّذ المهمة مرتين فاستعمله للمهام idempotent فقط.
        """
        from ai import mesh_task_protocol as mt

        task_id = payload.get("task_id") or f"fo_{int(time.time()*1000)}_{kind[:8]}"
        payload = dict(payload)
        payload["task_id"] = task_id
        journal = {
            "task_id": task_id,
            "kind": kind,
            "payload": payload,
            "status": "pending",
            "attempts": [],
            "created_at": time.time(),
        }
        self._log_task({"task_id": task_id, "kind": kind, "mode": "failover_start"})

        workers = self.rank_workers(require_capabilities=require_capabilities, max_workers=max_attempts)
        t0 = time.time()

        if hedge_after_s == "auto":
            w0 = workers[0] if workers else {}
            try:
                hedge_after_s = self.node.hedge_delay_s(w0.get("host"), int(w0.get("port")), w0.get("peer_id"))
            except Exception:  # noqa: BLE001
                hedge_after_s = 5.0
        if isinstance(hedge_after_s, (int, float)) and hedge_after_s > 0 and len(workers[:max_attempts]) > 1:
            won = await self._race_workers(kind, payload, workers[:max_attempts], float(hedge_after_s),
                                           journal, task_id, t0)
            if won is not None:
                return won
            workers = []   # كل العمال جُرّبوا داخل السباق؛ انتقل للاحتياطي المحلي/الفشل

        for i, w in enumerate(workers[:max_attempts]):
            host, port = w.get("host"), w.get("port")
            if not host or not port:
                continue
            attempt = {
                "worker": w.get("peer_id"),
                "host": host,
                "port": port,
                "selection_score": w.get("selection_score"),
                "attempt": i + 1,
            }
            try:
                disp = await self.node.dispatch_mesh_task(
                    host, int(port), kind, payload, target_id=w.get("peer_id"), use_relay=True
                )
                attempt["dispatch"] = disp
                if disp.get("ok"):
                    journal["status"] = "dispatched"
                    journal["assigned_worker"] = w.get("peer_id")
                    journal["attempts"].append(attempt)
                    entry = {
                        "task_id": task_id,
                        "kind": kind,
                        "mode": "failover_remote",
                        "ok": True,
                        "worker": w.get("peer_id"),
                        "attempts": i + 1,
                        "elapsed_ms": round((time.time() - t0) * 1000, 2),
                        "dispatch": disp,
                        "journal": journal,
                    }
                    self._log_task(entry)
                    self._bump_reputation(w.get("peer_id"), 1, "failover_success")
                    return entry
                attempt["error"] = "dispatch_not_ok"
            except Exception as e:
                attempt["error"] = str(e)
            journal["attempts"].append(attempt)
            # عامل ساقط — خفّض سمعته قليلاً (إلا إن كان الرفض من المهمة نفسها)
            if self._worker_at_fault(attempt.get("dispatch")):
                self._bump_reputation(w.get("peer_id"), -1, "failover_worker_down")

        # كل العمال فشلوا — تنفيذ محلي كاستمرارية
        if prefer_local_fallback:
            result = await asyncio.to_thread(mt.dispatch_task, kind, payload)
            if result is not None:
                receipt = self.node.issue_execution_receipt(task_id, kind, result)
                journal["status"] = "completed_local_fallback"
                entry = {
                    "task_id": task_id,
                    "kind": kind,
                    "mode": "failover_local",
                    "ok": bool(result.get("ok")),
                    "attempts": len(journal["attempts"]),
                    "elapsed_ms": round((time.time() - t0) * 1000, 2),
                    "result": result,
                    "receipt": receipt,
                    "journal": journal,
                }
                self._log_task(entry)
                return entry

        journal["status"] = "failed"
        entry = {
            "task_id": task_id,
            "kind": kind,
            "mode": "failover_exhausted",
            "ok": False,
            "attempts": len(journal["attempts"]),
            "elapsed_ms": round((time.time() - t0) * 1000, 2),
            "journal": journal,
        }
        self._log_task(entry)
        return entry

    async def _race_workers(self, kind: str, payload: Dict[str, Any], workers: List[Dict[str, Any]],
                            hedge_after_s: float, journal: Dict[str, Any], task_id: str,
                            t0: float) -> Optional[Dict[str, Any]]:
        """سباق hedged: يطلق العامل التالي بعد hedge_after_s (أو فور فشل الجميع) ويفوز أول نجاح.

        يعيد entry النجاح، أو None إن فشل كل العمال. خاسرو السباق يُلغون بلا عقوبة سمعة.
        """
        cands = [w for w in workers if w.get("host") and w.get("port")]
        pending: Dict[Any, Any] = {}
        nxt = 0

        def launch() -> None:
            nonlocal nxt
            w = cands[nxt]
            nxt += 1
            attempt = {
                "worker": w.get("peer_id"), "host": w.get("host"), "port": w.get("port"),
                "selection_score": w.get("selection_score"),
                "attempt": len(journal["attempts"]) + len(pending) + 1, "hedged": nxt > 1,
            }
            fut = asyncio.ensure_future(self.node.dispatch_mesh_task(
                w["host"], int(w["port"]), kind, payload, target_id=w.get("peer_id"), use_relay=True))
            pending[fut] = (w, attempt)

        if not cands:
            return None
        launch()
        winner = None
        try:
            while pending and winner is None:
                done, _ = await asyncio.wait(
                    set(pending), timeout=hedge_after_s if nxt < len(cands) else None,
                    return_when=asyncio.FIRST_COMPLETED)
                if not done:
                    launch()          # بطيء: أطلق عاملاً إضافياً دون إلغاء الأول
                    continue
                for fut in done:
                    w, attempt = pending.pop(fut)
                    try:
                        disp = fut.result()
                        attempt["dispatch"] = disp
                        ok = bool(disp.get("ok"))
                    except Exception as e:  # noqa: BLE001
                        attempt["error"] = str(e)
                        ok = False
                    if ok and winner is None:
                        winner = (w, attempt, disp)
                        journal["attempts"].append(attempt)
                    elif ok:
                        attempt["superseded"] = True
                        journal["attempts"].append(attempt)
                    else:
                        attempt.setdefault("error", "dispatch_not_ok")
                        journal["attempts"].append(attempt)
                        if self._worker_at_fault(attempt.get("dispatch")):
                            self._bump_reputation(w.get("peer_id"), -1, "failover_worker_down")
                if winner is None and not pending and nxt < len(cands):
                    launch()          # فشل سريع: التالي فوراً دون انتظار المهلة
        finally:
            losers = list(pending.items())
            for fut, (_w, attempt) in losers:
                fut.cancel()
                attempt["error"] = "cancelled_hedge_loser"
                journal["attempts"].append(attempt)
            if losers:
                await asyncio.gather(*[f for f, _ in losers], return_exceptions=True)
        if winner is None:
            return None
        w, _attempt, disp = winner
        journal["status"] = "dispatched"
        journal["assigned_worker"] = w.get("peer_id")
        entry = {
            "task_id": task_id, "kind": kind, "mode": "failover_remote_hedged", "ok": True,
            "worker": w.get("peer_id"), "attempts": len(journal["attempts"]),
            "elapsed_ms": round((time.time() - t0) * 1000, 2), "dispatch": disp, "journal": journal,
        }
        self._log_task(entry)
        self._bump_reputation(w.get("peer_id"), 1, "failover_success")
        return entry

    def resume_pending_tasks(self) -> List[Dict[str, Any]]:
        """يعيد المهام التي بقيت pending/failed من السجل (للاستئناف بعد إعادة التشغيل)."""
        pending = [
            t for t in self._task_log
            if (t.get("journal") or {}).get("status") in ("pending", "failed", "dispatched")
            or t.get("mode") == "failover_exhausted"
        ]
        return pending


    def get_task_status(self, task_id: str) -> Optional[Dict[str, Any]]:
        """حالة مهمة من سجل LivingMeshNode المحلي."""
        return self.node.get_task_status(task_id)

    def cancel_task(self, task_id: str) -> Dict[str, Any]:
        """إلغاء مهمة محلية عبر السجل."""
        return self.node.cancel_local_task(task_id)

    def list_tasks(self, status: str = None, limit: int = 50) -> List[Dict[str, Any]]:
        return self.node.list_tasks(status=status, limit=limit)

    def orchestrator(self):
        """مدير مهام متعدد العمال (مرحلة A)."""
        from ai.mesh_job_orchestrator import MeshJobOrchestrator
        if not hasattr(self, "_orchestrator") or self._orchestrator is None:
            self._orchestrator = MeshJobOrchestrator(self.node, health_layer=self)
        return self._orchestrator

    async def submit_job(self, kind: str, payload: dict = None, **kwargs):
        return await self.orchestrator().submit_job(kind, payload, **kwargs)

    def cognitive_net(self, quorum: int = 2, require_independent: bool = True):
        """واجهة مختصرة لشبكة التنفيذ المعرفي القابلة للتحقق."""
        from ai.verifiable_cognitive_net import VerifiableCognitiveNet
        return VerifiableCognitiveNet(self.node, quorum=quorum, require_independent=require_independent)
