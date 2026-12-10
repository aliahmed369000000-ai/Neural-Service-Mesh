# -*- coding: utf-8 -*-
"""ربط تعدين NSM الداخلي بنقل LivingMesh الآمن بين العقد."""
from __future__ import annotations

import asyncio
import threading
import time
from typing import Any, Dict, Optional

from ai.pow_chain import Block, ChainParams, PowNode

POW_BLOCK_KIND = "pow_block"
POW_BLOCK_ACK_KIND = "pow_block_ack"
POW_CHAIN_SYNC_REQUEST_KIND = "pow_chain_sync_request"
POW_CHAIN_SYNC_RESULT_KIND = "pow_chain_sync_result"
DEFAULT_ACK_TIMEOUT_SEC = 1.0
DEFAULT_CHAIN_SYNC_PAGE_SIZE = 32


def pow_mining_enabled(cli_override: Optional[bool] = None, env_value: Optional[str] = None) -> bool:
    """التعدين مفعّل افتراضياً لكل عقدة، مع احترام تعطيل CLI أو البيئة."""
    if cli_override is not None:
        return bool(cli_override)
    if env_value is None:
        return True
    return str(env_value).strip().lower() in {"1", "true", "yes", "on"}


class PowNetworkService:
    """عامل شبكة لعقدة PoW واحدة فوق قناة LivingMesh الموقعة والمشفرة.

    يُبقي التحقق المحلي متزامناً وخفيفاً، ويرسل البلوك إلى الأقران النشطين
    بالتوازي عبر RPC مع انتظار إقرارهم. قيمة timeout افتراضية ثانية واحدة؛
    زمن الشبكة الخارجي لا يمكن ضمانه، لذلك يُعاد قياسه ويُعرض في status().
    """

    def __init__(
        self,
        mesh_node,
        loop: asyncio.AbstractEventLoop,
        params: Optional[ChainParams] = None,
        ack_timeout: float = DEFAULT_ACK_TIMEOUT_SEC,
    ):
        self.mesh_node = mesh_node
        self.loop = loop
        self.ack_timeout = max(0.1, float(ack_timeout))
        self.pow_node = PowNode(mesh_node.node_id, params=params, broadcast=self._queue_broadcast)
        self._stop = threading.Event()
        self._miner_thread: Optional[threading.Thread] = None
        self._state_lock = threading.RLock()
        self._last_verification: Dict[str, Any] = {}
        self._last_broadcast: Dict[str, Any] = {}
        self._last_sync: Dict[str, Any] = {}
        mesh_node._pow_service = self

    def _queue_broadcast(self, block: Dict[str, Any], sender_id: str) -> None:
        """جدولة الغوسيب من خيط التعدين أو استقبال الشبكة إلى حلقة aiohttp."""
        if not self.loop or self.loop.is_closed() or not self.loop.is_running():
            return
        try:
            future = asyncio.run_coroutine_threadsafe(self.broadcast_block(block), self.loop)
            future.add_done_callback(self._log_broadcast_failure)
        except RuntimeError:
            # إغلاق حلقة aiohttp بالتزامن مع إيقاف العقدة.
            return

    @staticmethod
    def _log_broadcast_failure(future) -> None:
        try:
            future.result()
        except Exception:
            import logging
            logging.getLogger("PowNetworkService").exception("فشل بث كتلة PoW")

    async def broadcast_block(self, block: Dict[str, Any]) -> Dict[str, Any]:
        """إرسال كتلة إلى الأقران النشطين بالتوازي وانتظار إقرارات التحقق."""
        started = time.monotonic()
        try:
            block_hash = Block.from_dict(block).hash_hex()
        except (TypeError, ValueError, KeyError):
            block_hash = ""
        peers = self.mesh_node._get_active_peers_list()
        targets = [
            p for p in peers
            if p.get("id") != self.mesh_node.node_id
            and p.get("host") and p.get("port")
        ]

        async def _send(peer: Dict[str, Any]) -> Dict[str, Any]:
            try:
                response = await self.mesh_node.request_from_peer(
                    str(peer["host"]), int(peer["port"]), POW_BLOCK_KIND,
                    {"block": block}, timeout=self.ack_timeout,
                    expect_result_kind=POW_BLOCK_ACK_KIND,
                )
                ack = response.get("result") or {}
                return {
                    "peer_id": peer.get("id"),
                    "ok": bool(response.get("ok")) and bool(ack.get("ok")),
                    "status": ack.get("status") or response.get("error"),
                    "verify_ms": ack.get("verify_ms"),
                }
            except Exception as exc:
                return {"peer_id": peer.get("id"), "ok": False,
                        "status": f"{type(exc).__name__}:{str(exc)[:120]}"}

        results = await asyncio.gather(*(_send(peer) for peer in targets))
        report = {
            "block_hash": block_hash,
            "peer_count": len(targets),
            "acknowledged": sum(1 for r in results if r.get("ok")),
            "elapsed_ms": round((time.monotonic() - started) * 1000, 3),
            "within_one_second": (time.monotonic() - started) <= self.ack_timeout,
            "acks": results,
        }
        with self._state_lock:
            self._last_broadcast = report
        return report

    async def receive_block_message(self, data: Dict[str, Any], sender_id: str = "") -> Dict[str, Any]:
        """التحقق من كتلة واردة وإرجاع إقرار موقّع للمرسل."""
        started = time.monotonic()
        data = data if isinstance(data, dict) else {}
        block = data.get("block")
        task_id = data.get("task_id")
        if not isinstance(block, dict):
            status = "invalid:bad_block"
            block_hash = ""
        else:
            try:
                block_hash = Block.from_dict(block).hash_hex()
                status = await asyncio.to_thread(
                    self.pow_node.receive_block, block, str(sender_id or "")
                )
            except Exception as exc:
                status = f"invalid:{type(exc).__name__}"
                block_hash = ""
        verify_ms = round((time.monotonic() - started) * 1000, 3)
        connected = status in ("added", "reorg", "side")
        report = {
            "ok": not status.startswith("invalid"),
            "status": status,
            "connected": connected,
            "block_hash": block_hash,
            "node_id": self.mesh_node.node_id,
            "height": self.pow_node.chain.height(),
            "verify_ms": verify_ms,
            "task_id": task_id,
        }
        with self._state_lock:
            self._last_verification = report
        return report

    def _chain_locator(self) -> list[Dict[str, Any]]:
        """Hashes كثيفة قرب الطرف وأقل كثافة كلما ابتعدنا لاكتشاف أعلى سلف مشترك."""
        main_chain = self.pow_node.chain.main_chain()
        height = len(main_chain) - 1
        locator: list[Dict[str, Any]] = []
        cursor, step = height, 1
        while cursor > 0:
            locator.append({"height": cursor, "hash": main_chain[cursor].hash_hex()})
            if len(locator) >= 10:
                step *= 2
            cursor = max(0, cursor - step)
        locator.append({"height": 0, "hash": main_chain[0].hash_hex()})
        return locator

    def chain_sync_page(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """إرجاع صفحة محدودة بعد أعلى سلف مشترك، أو بعد from_height عند صفحات لاحقة."""
        data = data if isinstance(data, dict) else {}
        try:
            limit = max(1, min(64, int(data.get("limit", DEFAULT_CHAIN_SYNC_PAGE_SIZE))))
            main_chain = self.pow_node.chain.main_chain()
            height = len(main_chain) - 1
            locator = data.get("locator")
            if isinstance(locator, list):
                from_height = None
                for item in locator[:256]:
                    if not isinstance(item, dict):
                        continue
                    try:
                        candidate_height = int(item.get("height", -1))
                    except (TypeError, ValueError):
                        continue
                    if (0 <= candidate_height <= height
                            and main_chain[candidate_height].hash_hex() == item.get("hash")):
                        from_height = candidate_height
                        break
                if from_height is None:
                    return {"ok": False, "error": "no_common_ancestor", "height": height}
            else:
                requested_from = max(0, int(data.get("from_height", 0)))
                from_height = min(requested_from, height)
        except (TypeError, ValueError):
            return {"ok": False, "error": "bad_sync_request"}
        blocks = main_chain[from_height + 1:from_height + 1 + limit]
        return {
            "ok": True,
            "height": height,
            "from_height": from_height,
            "blocks": [block.to_dict() for block in blocks],
            "task_id": data.get("task_id"),
        }

    async def _sync_peer(self, peer: Dict[str, Any]) -> Dict[str, Any]:
        peer_id = str(peer.get("id") or "")
        host, port = str(peer.get("host") or ""), int(peer.get("port") or 0)
        cursor = None
        pages = received = accepted = 0
        remote_height = 0
        limit = DEFAULT_CHAIN_SYNC_PAGE_SIZE
        try:
            while pages < 1024:
                request_data = {"limit": limit}
                if cursor is None:
                    request_data["locator"] = self._chain_locator()
                else:
                    request_data["from_height"] = cursor
                response = await self.mesh_node.request_from_peer(
                    host, port, POW_CHAIN_SYNC_REQUEST_KIND, request_data,
                    timeout=5.0, expect_result_kind=POW_CHAIN_SYNC_RESULT_KIND,
                )
                result = response.get("result") or {}
                if not response.get("ok") or not result.get("ok"):
                    return {"peer_id": peer_id, "ok": False,
                            "error": response.get("error") or result.get("error") or "sync_rejected",
                            "blocks_received": received, "blocks_accepted": accepted}
                remote_height = max(0, int(result.get("height") or 0))
                page_from = max(0, int(result.get("from_height") or 0))
                if cursor is None:
                    cursor = page_from
                blocks = result.get("blocks") or []
                if not isinstance(blocks, list) or not blocks:
                    break
                for block in blocks:
                    status = self.pow_node.receive_block(block, peer_id, broadcast=False)
                    received += 1
                    if status.startswith("invalid") or status == "orphan":
                        return {"peer_id": peer_id, "ok": False,
                                "error": f"bad_chain_block:{status}",
                                "blocks_received": received, "blocks_accepted": accepted}
                    if status in ("added", "reorg", "side"):
                        accepted += 1
                cursor = page_from + len(blocks)
                pages += 1
                if cursor >= remote_height or len(blocks) < limit:
                    break
            return {"peer_id": peer_id, "ok": True, "remote_height": remote_height,
                    "local_height": self.pow_node.chain.height(),
                    "blocks_received": received, "blocks_accepted": accepted, "pages": pages}
        except Exception as exc:
            return {"peer_id": peer_id, "ok": False,
                    "error": f"{type(exc).__name__}:{str(exc)[:120]}",
                    "blocks_received": received, "blocks_accepted": accepted}

    async def sync_from_peers(self) -> Dict[str, Any]:
        """مزامنة catch-up/anti-entropy مع الأقران النشطين بالتوازي."""
        peers = self.mesh_node._get_active_peers_list()
        targets = [
            p for p in peers
            if p.get("id") != self.mesh_node.node_id
            and p.get("host") and p.get("port")
        ]
        results = await asyncio.gather(*(self._sync_peer(peer) for peer in targets))
        report = {
            "peer_count": len(targets),
            "synced_peers": sum(1 for item in results if item.get("ok")),
            "blocks_received": sum(int(item.get("blocks_received") or 0) for item in results),
            "blocks_accepted": sum(int(item.get("blocks_accepted") or 0) for item in results),
            "height": self.pow_node.chain.height(),
            "peers": results,
        }
        with self._state_lock:
            self._last_sync = report
        return report

    def _mine_loop(self) -> None:
        """تعدين مستقل مع فاصل محلي ثابت لتقليل سباقات الكتل وإعطاء الشبكة وقتاً للتقارب."""
        spacing = max(0.1, float(self.pow_node.chain.params.target_spacing))
        while not self._stop.is_set():
            started = time.monotonic()
            result = self.pow_node.mine_once(self._stop)
            if self._stop.is_set():
                break
            if result in ("added", "reorg", "side"):
                deadline = started + spacing
            elif result is None:
                # تغيّر الطرف أثناء البحث بسبب كتلة قرين؛ لا تبدأ محاولة جديدة فوراً.
                deadline = time.monotonic() + spacing
            else:
                self._stop.wait(0.05)
                continue
            while not self._stop.is_set() and time.monotonic() < deadline:
                self._stop.wait(min(0.05, max(0.0, deadline - time.monotonic())))

    def start_mining(self) -> bool:
        """بدء عامل تعدين واحد لهذه العقدة؛ لا يشغّل التعدين عن بُعد."""
        if self._miner_thread and self._miner_thread.is_alive():
            return False
        self._stop.clear()
        self._miner_thread = threading.Thread(
            target=self._mine_loop,
            name=f"nsm-pow-{self.mesh_node.node_id[:12]}",
            daemon=True,
        )
        self._miner_thread.start()
        return True

    def stop_mining(self, timeout: float = 3.0) -> None:
        self._stop.set()
        thread = self._miner_thread
        if thread and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=max(0.0, timeout))
        if thread and not thread.is_alive():
            self._miner_thread = None

    def status(self) -> Dict[str, Any]:
        with self._state_lock:
            last_verification = dict(self._last_verification)
            last_broadcast = dict(self._last_broadcast)
            last_sync = dict(self._last_sync)
        tip = self.pow_node.chain.tip()
        return {
            "ok": True,
            "node_id": self.mesh_node.node_id,
            "network_id": self.pow_node.chain.params.network_id,
            "mining_active": bool(self._miner_thread and self._miner_thread.is_alive()),
            "height": self.pow_node.chain.height(),
            "tip_hash": tip.hash_hex(),
            "stats": dict(self.pow_node.stats),
            "last_verification": last_verification,
            "last_broadcast": last_broadcast,
            "last_sync": last_sync,
            "ack_timeout_sec": self.ack_timeout,
        }
