# -*- coding: utf-8 -*-
"""
ai/btc_mesh_bridge.py — جسر بين بوابة Bitcoin P2P (ai/btc_p2p.py) وشبكة LivingMesh الموقّعة
=========================================================================================
  • btc_event : عقدة البوابة تنشر لبقية العقد ملخّص ما استقبلته من شبكة Bitcoin (tx/block).
                الكتل بلا بيانات خام؛ المعاملات الخام فقط إن كانت صغيرة. النتيجة وصفية (structure/pow فقط).
  • btc_submit: أي عقدة تطلب من عقدة بوابة بثّ معاملة/كتلة خام. معطّل افتراضياً؛ يتطلب NSM_BTC_MESH_SUBMIT=1
                على عقدة البوابة، ولا يتجاوز فحوص btc_p2p (بنية/PoW). لا مفاتيح ولا توقيع Bitcoin هنا.
كل الرسائل تمر عبر قناة LivingMesh الموقّعة والمشفّرة؛ هذا الجسر لا يضيف نقل شبكة خاصاً به.
"""
from __future__ import annotations

import asyncio
import collections
import logging
import os
import time
from typing import Any, Dict, Optional

logger = logging.getLogger("BtcMeshBridge")

BTC_EVENT_KIND = "btc_event"
BTC_SUBMIT_KIND = "btc_submit"
BTC_SUBMIT_ACK_KIND = "btc_submit_ack"
MAX_EVENT_HEX = 100_000          # لا ننشر معاملات خام أكبر (≈100KB hex)
MAX_SUBMIT_HEX = 8_000_000       # كتلة قصوى 4MB = 8M حرف hex
MAX_EVENTS_PER_SEC = 20
MAX_FANOUT = 16


def mesh_submit_enabled(env_value: Optional[str] = None) -> bool:
    v = os.getenv("NSM_BTC_MESH_SUBMIT") if env_value is None else env_value
    return str(v or "").strip().lower() in {"1", "true", "yes", "on"}


class BtcMeshBridge:
    def __init__(self, mesh_node, gateway=None, *, allow_submit: Optional[bool] = None, ack_timeout: float = 20.0):
        self.mesh_node = mesh_node
        self.gateway = gateway
        self.allow_submit = mesh_submit_enabled() if allow_submit is None else bool(allow_submit)
        self.ack_timeout = ack_timeout
        self.remote_events: "collections.deque[Dict[str, Any]]" = collections.deque(maxlen=50)
        self._seen: "collections.OrderedDict[str, None]" = collections.OrderedDict()
        self._window_start, self._window_count = time.monotonic(), 0
        self.stats = {"events_published": 0, "events_received": 0, "events_dropped": 0,
                      "submits_accepted": 0, "submits_refused": 0}
        mesh_node._btc_bridge = self

    # --- نشر أحداث البوابة ----------------------------------------------------
    async def publish_event(self, kind: str, data: Dict[str, Any]) -> int:
        """يُمرَّر كـ on_event للبوابة. يعيد عدد الأقران الذين أُرسل لهم."""
        now = time.monotonic()
        if now - self._window_start >= 1.0:
            self._window_start, self._window_count = now, 0
        if self._window_count >= MAX_EVENTS_PER_SEC:
            self.stats["events_dropped"] += 1
            return 0
        self._window_count += 1
        payload = {"event": kind, "origin": self.mesh_node.node_id,
                   "data": {k: v for k, v in data.items() if k != "hex"}}
        raw_hex = data.get("hex")
        if kind == "tx" and isinstance(raw_hex, str) and len(raw_hex) <= MAX_EVENT_HEX:
            payload["data"]["hex"] = raw_hex
        peers = [p for p in self.mesh_node._get_active_peers_list()
                 if p.get("id") != self.mesh_node.node_id and p.get("host") and p.get("port")][:MAX_FANOUT]
        if not peers:
            return 0
        results = await asyncio.gather(*(
            self.mesh_node.send_to_peer(str(p["host"]), int(p["port"]), BTC_EVENT_KIND, payload)
            for p in peers), return_exceptions=True)
        sent = sum(1 for r in results if r is True)
        self.stats["events_published"] += 1
        return sent

    def receive_event(self, payload: Dict[str, Any], sender_id: str = "") -> Dict[str, Any]:
        """حدث وارد من عقدة بوابة أخرى: يُسجَّل في ذاكرة محدودة مع إزالة التكرار. لا إعادة نشر (يمنع الفيضان)."""
        if not isinstance(payload, dict) or not isinstance(payload.get("data"), dict):
            return {"ok": False, "error": "bad_event"}
        data = payload["data"]
        ident = str(data.get("txid") or data.get("hash") or "")
        if len(ident) != 64:
            return {"ok": False, "error": "bad_event_id"}
        if ident in self._seen:
            return {"ok": True, "duplicate": True}
        self._seen[ident] = None
        while len(self._seen) > 5_000:
            self._seen.popitem(last=False)
        self.stats["events_received"] += 1
        self.remote_events.append({"event": str(payload.get("event"))[:16], "from": str(sender_id)[:64],
                                   "ts": time.time(), **{k: v for k, v in data.items() if k != "hex"}})
        return {"ok": True, "duplicate": False}

    # --- طلب بثّ من الشبكة ------------------------------------------------------
    async def handle_submit(self, data: Dict[str, Any], sender_id: str = "") -> Dict[str, Any]:
        data = data if isinstance(data, dict) else {}
        if self.gateway is None:
            return {"ok": False, "error": "no_btc_gateway_on_this_node"}
        if not self.allow_submit:
            self.stats["submits_refused"] += 1
            return {"ok": False, "error": "mesh_submit_disabled"}
        kind, raw_hex = data.get("type"), data.get("hex")
        if kind not in ("tx", "block") or not isinstance(raw_hex, str) or not raw_hex or len(raw_hex) > MAX_SUBMIT_HEX:
            self.stats["submits_refused"] += 1
            return {"ok": False, "error": "bad_submit"}
        rep = await (self.gateway.broadcast_tx(raw_hex) if kind == "tx" else self.gateway.submit_block(raw_hex))
        self.stats["submits_accepted" if rep.get("ok") else "submits_refused"] += 1
        logger.info("btc_submit %s from %s -> %s", kind, sender_id, rep.get("ok"))
        return rep

    async def submit_via_mesh(self, host: str, port: int, kind: str, raw_hex: str) -> Dict[str, Any]:
        """من عقدة عادية: اطلب من عقدة بوابة معروفة بثّ معاملة/كتلة خام."""
        resp = await self.mesh_node.request_from_peer(
            host, port, BTC_SUBMIT_KIND, {"type": kind, "hex": raw_hex},
            timeout=self.ack_timeout, expect_result_kind=BTC_SUBMIT_ACK_KIND)
        return {"ok": bool(resp.get("ok")) and bool((resp.get("result") or {}).get("ok")),
                "result": resp.get("result"), "error": resp.get("error")}

    def status(self) -> Dict[str, Any]:
        return {"allow_submit": self.allow_submit, "has_gateway": self.gateway is not None,
                "stats": dict(self.stats), "remote_events": list(self.remote_events)[-10:]}
