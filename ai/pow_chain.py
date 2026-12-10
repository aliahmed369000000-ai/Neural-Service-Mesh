# -*- coding: utf-8 -*-
"""
ai/pow_chain.py — سلسلة إثبات عمل (Proof-of-Work) لامركزية بين عقد NSM
====================================================================
من يجد الرقم (nonce) الصحيح أولاً يبثّ كتلته، وتتحقق منها بقية العقد بعملية هاش واحدة
مزدوجة (microseconds) ثم تضيفها؛ وعند التفرّع تُعتمد السلسلة الأكثر عملاً تراكمياً.

الصيغة مطابقة لبيتكوين: ترويسة 80 بايت (version, prev, merkle, time, bits, nonce)، هاش SHA-256 مزدوج،
هدف مضغوط (bits)، شجرة Merkle، إعادة ضبط الصعوبة كل N كتلة، ووسيط الزمن (MTP) لآخر 11 كتلة.
اختبارات الوحدة تتحقق من كتلة Bitcoin الأولى الحقيقية (genesis) بهذا المدقّق نفسه.

⚠️ هذه سلسلة **داخلية خاصة بشبكة NSM** لا تُعدّن بيتكوين الحقيقي ولا قيمة مالية لها:
  • تعدين بيتكوين الحقيقي يتطلب هاشاً أمام هدف الشبكة الحالي (ASIC بمئات التيراهاش) ولا قيمة فيه لـCPU/GPU عام؛
  • ولا يصلح الاتصال بمجمّع (stratum) من هذه الوحدة: الكتل هنا لا تُقبل على شبكة بيتكوين.
الأمان: لا مفاتيح ولا محفظة هنا، ولا تلمس ai/crypto_wallet.py.
"""
from __future__ import annotations

import hashlib
import struct
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

VERSION = 1
MAX_ORPHANS = 100


# ---------------------------------------------------------------------------
# أدوات الهاش والهدف (Bitcoin-compatible)
# ---------------------------------------------------------------------------
def sha256d(data: bytes) -> bytes:
    return hashlib.sha256(hashlib.sha256(data).digest()).digest()


def bits_to_target(bits: int) -> int:
    """الصيغة المضغوطة → هدف. ترفض السالب (بت الإشارة) كما في بيتكوين."""
    exp = bits >> 24
    mant = bits & 0x007FFFFF
    if bits & 0x00800000:
        raise ValueError("negative_target")
    if exp <= 3:
        return mant >> (8 * (3 - exp))
    return mant << (8 * (exp - 3))


def target_to_bits(target: int) -> int:
    if target <= 0:
        raise ValueError("target_must_be_positive")
    size = (target.bit_length() + 7) // 8
    if size <= 3:
        compact = target << (8 * (3 - size))
    else:
        compact = target >> (8 * (size - 3))
    if compact & 0x00800000:
        compact >>= 8
        size += 1
    return compact | (size << 24)


def work_for_bits(bits: int) -> int:
    """العمل المتوقع لكتلة بهذا الهدف: 2^256 / (target+1)."""
    return (1 << 256) // (bits_to_target(bits) + 1)


def hash_meets_target(h: bytes, target: int) -> bool:
    return int.from_bytes(h, "little") <= target


def merkle_root(txs: List[str]) -> bytes:
    if not txs:
        raise ValueError("no_transactions")
    layer = [sha256d(t.encode("utf-8")) for t in txs]
    while len(layer) > 1:
        if len(layer) % 2:
            layer.append(layer[-1])
        layer = [sha256d(layer[i] + layer[i + 1]) for i in range(0, len(layer), 2)]
    return layer[0]


# ---------------------------------------------------------------------------
# الترويسة والكتلة
# ---------------------------------------------------------------------------
@dataclass
class BlockHeader:
    version: int
    prev: bytes          # بالترتيب الداخلي (internal byte order)
    merkle: bytes
    time: int
    bits: int
    nonce: int

    def pack(self) -> bytes:
        return struct.pack("<I32s32sIII", self.version, self.prev, self.merkle,
                           self.time, self.bits, self.nonce)

    def hash(self) -> bytes:
        return sha256d(self.pack())


def _u32(v: Any, name: str) -> int:
    if not isinstance(v, int) or isinstance(v, bool) or not 0 <= v <= 0xFFFFFFFF:
        raise ValueError(f"bad_{name}")
    return v


def _hex32(v: Any, name: str) -> bytes:
    if not isinstance(v, str) or len(v) != 64:
        raise ValueError(f"bad_{name}")
    try:
        return bytes.fromhex(v)[::-1]
    except ValueError:
        raise ValueError(f"bad_{name}")


@dataclass
class Block:
    header: BlockHeader
    txs: List[str] = field(default_factory=list)

    def hash(self) -> bytes:
        return self.header.hash()

    def hash_hex(self) -> str:            # عرض بيتكوين: الترتيب معكوس
        return self.hash()[::-1].hex()

    def to_dict(self) -> Dict[str, Any]:
        h = self.header
        return {"version": h.version, "prev": h.prev[::-1].hex(), "merkle": h.merkle[::-1].hex(),
                "time": h.time, "bits": h.bits, "nonce": h.nonce, "txs": list(self.txs)}

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Block":
        if not isinstance(d, dict):
            raise ValueError("bad_block")
        txs = d.get("txs")
        if not isinstance(txs, list) or not all(isinstance(t, str) for t in txs):
            raise ValueError("bad_txs")
        hdr = BlockHeader(_u32(d.get("version"), "version"), _hex32(d.get("prev"), "prev"),
                          _hex32(d.get("merkle"), "merkle"), _u32(d.get("time"), "time"),
                          _u32(d.get("bits"), "bits"), _u32(d.get("nonce"), "nonce"))
        return cls(hdr, txs)


# ---------------------------------------------------------------------------
# معاملات السلسلة والسلسلة نفسها
# ---------------------------------------------------------------------------
@dataclass
class ChainParams:
    network_id: str = "nsm-pow-1"
    genesis_bits: int = 0x1F00FFFF       # ≈ 65 ألف هاش/كتلة — مناسب لـPython
    genesis_time: int = 1_700_000_000
    retarget_interval: int = 144
    target_spacing: int = 10             # ثوانٍ بين الكتل
    max_future_drift: int = 7200
    max_txs: int = 500
    max_tx_bytes: int = 4096


@dataclass
class _Entry:
    block: Block
    height: int
    work: int
    parent: Optional[bytes]


class Chain:
    def __init__(self, params: Optional[ChainParams] = None, now_fn: Callable[[], float] = time.time):
        self.params = params or ChainParams()
        self.now_fn = now_fn
        self._lock = threading.RLock()
        self.index: Dict[bytes, _Entry] = {}
        self._orphans: Dict[bytes, List[Block]] = {}
        self._orphan_count = 0
        self._connected_this_add: List[Block] = []
        g = self._make_genesis()
        gh = g.hash()
        self.index[gh] = _Entry(g, 0, work_for_bits(g.header.bits), None)
        self._tip = gh

    # --- genesis حتمي: كل العقد ذات المعاملات نفسها تحصل على الكتلة نفسها ---
    def _make_genesis(self) -> Block:
        p = self.params
        txs = [f"coinbase:genesis:0:{p.network_id}"]
        target = bits_to_target(p.genesis_bits)
        base = struct.pack("<I32s32sII", VERSION, b"\x00" * 32, merkle_root(txs), p.genesis_time, p.genesis_bits)
        nonce = 0
        while not hash_meets_target(sha256d(base + struct.pack("<I", nonce)), target):
            nonce += 1
        return Block(BlockHeader(VERSION, b"\x00" * 32, merkle_root(txs), p.genesis_time, p.genesis_bits, nonce), txs)

    # --- استعلامات ---
    def tip_hash(self) -> bytes:
        with self._lock:
            return self._tip

    def tip(self) -> Block:
        with self._lock:
            return self.index[self._tip].block

    def height(self) -> int:
        with self._lock:
            return self.index[self._tip].height

    def total_work(self) -> int:
        with self._lock:
            return self.index[self._tip].work

    def main_chain(self) -> List[Block]:
        with self._lock:
            out, h = [], self._tip
            while h is not None:
                e = self.index[h]
                out.append(e.block)
                h = e.parent
            return out[::-1]

    def median_time_past(self, h: bytes) -> int:
        with self._lock:
            times, cur = [], h
            while cur is not None and len(times) < 11:
                e = self.index[cur]
                times.append(e.block.header.time)
                cur = e.parent
            times.sort()
            return times[len(times) // 2]

    def expected_bits(self, parent_hash: bytes) -> int:
        with self._lock:
            p = self.params
            e = self.index[parent_hash]
            if (e.height + 1) % p.retarget_interval != 0:
                return e.block.header.bits
            first = e
            for _ in range(p.retarget_interval - 1):
                first = self.index[first.parent]
            span = p.retarget_interval * p.target_spacing
            actual = e.block.header.time - first.block.header.time
            actual = max(span // 4, min(span * 4, actual))
            new = bits_to_target(e.block.header.bits) * actual // span
            return target_to_bits(min(max(new, 1), bits_to_target(p.genesis_bits)))

    # --- التحقق ---
    def _cheap_pow_ok(self, block: Block) -> bool:
        try:
            t = bits_to_target(block.header.bits)
        except ValueError:
            return False
        return 0 < t <= bits_to_target(self.params.genesis_bits) and hash_meets_target(block.hash(), t)

    def _validate(self, block: Block, parent: _Entry) -> Optional[str]:
        p, hdr, txs = self.params, block.header, block.txs
        if not 1 <= len(txs) <= p.max_txs:
            return "tx_count"
        if any(len(t.encode("utf-8")) > p.max_tx_bytes for t in txs):
            return "tx_size"
        height = parent.height + 1
        parts = txs[0].split(":")
        if len(parts) < 4 or parts[0] != "coinbase" or parts[2] != str(height):
            return "coinbase"
        if any(t.startswith("coinbase:") for t in txs[1:]):
            return "extra_coinbase"
        if hdr.bits != self.expected_bits(hdr.prev):
            return "bits"
        if merkle_root(txs) != hdr.merkle:
            return "merkle"
        if not hash_meets_target(block.hash(), bits_to_target(hdr.bits)):
            return "pow"
        if hdr.time <= self.median_time_past(hdr.prev):
            return "time_old"
        if hdr.time > self.now_fn() + p.max_future_drift:
            return "time_future"
        return None

    def add_block(self, block: Block) -> str:
        """added | reorg | side | duplicate | orphan | invalid:<سبب>"""
        with self._lock:
            self._connected_this_add = []
            h = block.hash()
            if h in self.index:
                return "duplicate"
            parent = self.index.get(block.header.prev)
            if parent is None:
                if not self._cheap_pow_ok(block):
                    return "invalid:pow"
                bucket = self._orphans.setdefault(block.header.prev, [])
                if any(b.hash() == h for b in bucket):
                    return "duplicate"
                if self._orphan_count >= MAX_ORPHANS:
                    return "invalid:orphan_pool_full"
                bucket.append(block)
                self._orphan_count += 1
                return "orphan"
            err = self._validate(block, parent)
            if err:
                return "invalid:" + err
            status = self._connect(block, h, parent)
            self._connect_orphans(h)
            return status

    def add_block_and_collect(self, block: Block) -> tuple[str, List[Block]]:
        """يضيف كتلة ويجمع ذرياً جميع الكتل التي اتصلت نتيجة وصولها."""
        with self._lock:
            status = self.add_block(block)
            blocks, self._connected_this_add = self._connected_this_add, []
            return status, blocks

    def _connect(self, block: Block, h: bytes, parent: _Entry) -> str:
        self._connected_this_add.append(block)
        work = parent.work + work_for_bits(block.header.bits)
        self.index[h] = _Entry(block, parent.height + 1, work, block.header.prev)
        current = self.index[self._tip]
        # كسر تعادل العمل بقاعدة حتمية كي تتقارب العقد التي ترى كتل الفرع نفسها
        # بترتيبات وصول مختلفة؛ العمل الأعلى يبقى دائماً المعيار الأول.
        if work > current.work or (work == current.work and h < self._tip):
            reorg = block.header.prev != self._tip
            self._tip = h
            return "reorg" if reorg else "added"
        return "side"

    def _connect_orphans(self, h: bytes) -> None:
        stack = [h]
        while stack:
            ph = stack.pop()
            for ob in self._orphans.pop(ph, []):
                self._orphan_count -= 1
                parent = self.index[ph]
                if self._validate(ob, parent) is None:
                    oh = ob.hash()
                    if oh not in self.index:
                        self._connect(ob, oh, parent)
                        stack.append(oh)


# ---------------------------------------------------------------------------
# المُعدِّن
# ---------------------------------------------------------------------------
def mine_block(chain: Chain, miner_id: str, txs=(), stop: Optional[threading.Event] = None,
               now_fn: Optional[Callable[[], float]] = None) -> Optional[Block]:
    """يبحث عن nonce على طرف السلسلة الحالي. يعيد None إن وصلت كتلة أحدث (تغيّر الطرف) أو طُلب الإيقاف."""
    now_fn = now_fn or chain.now_fn
    parent = chain.tip_hash()
    bits = chain.expected_bits(parent)
    target = bits_to_target(bits)
    height = chain.index[parent].height + 1
    mtp = chain.median_time_past(parent)
    miner = str(miner_id).replace(":", "_")[:64]
    for extra in range(1 << 32):
        txs_all = [f"coinbase:{miner}:{height}:{extra}"] + list(txs)
        merkle = merkle_root(txs_all)
        ts = max(int(now_fn()), mtp + 1)
        base = hashlib.sha256(struct.pack("<I32s32sII", VERSION, parent, merkle, ts, bits))
        for nonce in range(1 << 32):
            h = base.copy()
            h.update(nonce.to_bytes(4, "little"))
            if int.from_bytes(hashlib.sha256(h.digest()).digest(), "little") <= target:
                return Block(BlockHeader(VERSION, parent, merkle, ts, bits, nonce), txs_all)
            if nonce & 0x3FFF == 0x3FFF:
                if (stop is not None and stop.is_set()) or chain.tip_hash() != parent:
                    return None
    return None


def benchmark_hashrate(seconds: float = 0.5) -> float:
    base = hashlib.sha256(b"x" * 76)
    n, t0 = 0, time.time()
    while time.time() - t0 < seconds:
        for i in range(2000):
            h = base.copy()
            h.update(i.to_bytes(4, "little"))
            hashlib.sha256(h.digest()).digest()
        n += 2000
    return n / (time.time() - t0)


# ---------------------------------------------------------------------------
# العقدة: تعدّن، تستقبل، تتحقق، تعيد البث
# ---------------------------------------------------------------------------
class PowNode:
    def __init__(self, node_id: str, params: Optional[ChainParams] = None,
                 broadcast: Optional[Callable[[Dict[str, Any], str], None]] = None,
                 now_fn: Callable[[], float] = time.time):
        self.node_id = node_id
        self.chain = Chain(params, now_fn)
        self.broadcast = broadcast          # broadcast(block_dict, sender_id)
        self.stats = {"mined": 0, "accepted": 0, "rejected": 0, "reorgs": 0}

    def receive_block(self, block_dict: Dict[str, Any], sender: str = "", *, broadcast: bool = True) -> str:
        try:
            block = Block.from_dict(block_dict)
        except ValueError as exc:
            self.stats["rejected"] += 1
            return f"invalid:{exc}"
        status, connected = self.chain.add_block_and_collect(block)
        if status.startswith("invalid"):
            self.stats["rejected"] += 1
        elif status in ("added", "reorg", "side"):
            self.stats["accepted"] += max(1, len(connected))
            if status == "reorg":
                self.stats["reorgs"] += 1
            if broadcast and self.broadcast:  # بثّ الكتل الواردة العادية، لا دفعات المزامنة
                for accepted_block in connected or [block]:
                    self.broadcast(accepted_block.to_dict(), self.node_id)
        return status

    def mine_once(self, stop: Optional[threading.Event] = None, txs=()) -> Optional[str]:
        block = mine_block(self.chain, self.node_id, txs, stop)
        if block is None:
            return None
        status, connected = self.chain.add_block_and_collect(block)
        if status in ("added", "reorg"):
            self.stats["mined"] += 1
            if self.broadcast:
                for accepted_block in connected or [block]:
                    self.broadcast(accepted_block.to_dict(), self.node_id)
        return status

    def run(self, stop: threading.Event, max_height: Optional[int] = None) -> None:
        while not stop.is_set() and (max_height is None or self.chain.height() < max_height):
            self.mine_once(stop)

    def export_chain(self) -> List[Dict[str, Any]]:
        return [b.to_dict() for b in self.chain.main_chain()]

    def sync(self, blocks: List[Dict[str, Any]]) -> None:
        for d in blocks:
            self.receive_block(d, "sync")


def simulate_network(n_nodes: int = 4, blocks: int = 8, params: Optional[ChainParams] = None,
                     timeout: float = 120.0) -> Dict[str, Any]:
    """سباق حقيقي بين n عقدة في خيوط منفصلة: كل كتلة مبثوثة تتحقق منها البقية وتُضاف."""
    params = params or ChainParams()
    nodes: List[PowNode] = []

    def bcast(d: Dict[str, Any], sender: str) -> None:
        for n in nodes:
            if n.node_id != sender:
                n.receive_block(d, sender)

    nodes.extend(PowNode(f"mesh_node_{i + 1:02d}", params, bcast) for i in range(n_nodes))
    stop = threading.Event()
    threads = [threading.Thread(target=n.run, args=(stop, blocks), daemon=True) for n in nodes]
    t0 = time.time()
    for t in threads:
        t.start()
    while time.time() - t0 < timeout and not all(n.chain.height() >= blocks for n in nodes):
        time.sleep(0.05)
    stop.set()
    for t in threads:
        t.join(timeout=5)
    best = max(nodes, key=lambda n: n.chain.total_work())
    for n in nodes:                       # مزامنة نهائية (تُحاكي المزامنة الدورية في الشبكة الحقيقية)
        n.sync(best.export_chain())
    winners = [b.txs[0].split(":")[1] for b in best.chain.main_chain()[1:]]
    return {"nodes": [{"id": n.node_id, "height": n.chain.height(), "tip": n.chain.tip().hash_hex()[:16],
                       **n.stats} for n in nodes],
            "converged": len({n.chain.tip_hash() for n in nodes}) == 1,
            "winners_by_height": winners, "seconds": round(time.time() - t0, 2),
            "best_chain": best.export_chain()}


if __name__ == "__main__":      # python -m ai.pow_chain  → سباق تجريبي سريع
    import json
    print("هاش/ث (خيط واحد):", round(benchmark_hashrate()))
    rep = simulate_network(4, 6)
    rep.pop("best_chain")
    print(json.dumps(rep, ensure_ascii=False, indent=1))
