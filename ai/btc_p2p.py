# -*- coding: utf-8 -*-
"""
ai/btc_p2p.py — بوابة اتصال حقيقية بشبكة Bitcoin P2P (استقبال معاملات، استقبال كتل، بث معاملة/كتلة)
====================================================================================================
تتحدث مع عقد Bitcoin الحقيقية بالبروتوكول السلكي الأصلي (version/verack، inv/getdata، tx، block، ping/pong).
بلا اعتماديات خارجية (asyncio + hashlib فقط).

ما تفعله:
  • اتصال صادر بعدة أقران (اكتشاف عبر DNS seeds أو قائمة صريحة) + استماع وارد اختياري.
  • استقبال المعاملات المُعلَن عنها (inv → getdata → tx): تحليل كامل للصيغة (بما فيها SegWit)،
    حساب txid/wtxid، فحوص بنيوية، وتخزين في mempool خفيف محدود الحجم.
  • استقبال الكتل: فحص الترويسة (PoW + هدف ≤ حدّ الشبكة + حدّ أدنى للصعوبة) وجذر Merkle (مع كشف CVE-2012-2459)
    وبنية الـcoinbase.
  • بث معاملة خام (broadcast_tx) وبث كتلة خام (submit_block) بعد التحقق المحلي؛ تُعلَن بـ inv وتُخدَّم عند getdata.

ما لا تفعله (صراحةً):
  • ليست عقدة تحقق كاملة: لا تنفّذ Script ولا تتحقق من UTXO ولا من إعادة ضبط الصعوبة ولا من سلسلة الترويسات.
    لذلك «verified» هنا تعني فحوص بنيوية + PoW فقط، وتُوسَم النتائج بذلك. لا تُعِد بثّ ما تستقبله إلى أقران آخرين.
  • الكتلة التي تُبثّ على mainnet يجب أن تحمل PoW حقيقياً بصعوبة الشبكة الفعلية؛ لا تقبلها الشبكة غير ذلك،
    ولا تُحاول هذه الوحدة أي تعدين (تعدين NSM الداخلي في ai/pow_chain.py سلسلة خاصة منفصلة).
  • لا مفاتيح ولا محفظة ولا توقيع.
سلسلة الترويسات (اختيارية: track_headers=True أو NSM_BTC_HEADERS=1):
  • مزامنة ترويسات headers-first من الأقران، مع تحقق كامل لكل ترويسة: ربط بالأب، الصعوبة المتوقعة بالضبط
    (إعادة ضبط كل 2016 كتلة، وقاعدة الـ20 دقيقة على testnet، وثبات regtest)، PoW، median-time-past، حدّ المستقبل.
  • اختيار أفضل سلسلة بالعمل المتراكم (chainwork) مع تفرّعات وإعادة تنظيم؛ تخدم getheaders لأقرانها.
  • الكتل المستقبَلة/المبثوثة يجب أن ترتبط بترويسة معروفة بصعوبة صحيحة (لا كتل يتيمة ولا بصعوبة مزيّفة).
  • الكلفة: ≈233 بايت/ترويسة (مقيسة على 200 ألف ترويسة) أي ≈217MB لسلسلة mainnet الكاملة بالاستكمال؛ لذلك هي معطّلة افتراضياً.
  • signet: تُتحقق الصعوبة وPoW لكن توقيع تحدّي signet لا يُتحقق منه.
الافتراضي في node_launcher: معطّلة؛ تُفعَّل صراحةً بـ --btc-p2p أو NSM_BTC_P2P=1.
"""
from __future__ import annotations

import asyncio
import hashlib
import logging
import os
import random
import struct
import time
from array import array
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Dict, List, Optional, Tuple

logger = logging.getLogger("BtcP2P")

PROTOCOL_VERSION = 70016
USER_AGENT = b"/NSM-Gateway:0.1/"
NODE_WITNESS = 1 << 3
MAX_MESSAGE_PAYLOAD = 4_000_000 + 1_000     # حدّ بروتوكول Core للرسالة
MAX_INV_ITEMS = 50_000
MAX_ADDR_ITEMS = 1_000
MAX_HEADERS = 2_000
MAX_TX_SIZE = 400_000                        # حدّ سياسة standardness التقريبي (وزن 400k)
MAX_BLOCK_SIZE = 4_000_000
MAX_MONEY = 21_000_000 * 100_000_000
MAX_FUTURE_BLOCK_TIME = 2 * 60 * 60
HANDSHAKE_TIMEOUT = 15.0
PING_INTERVAL = 60.0
IDLE_TIMEOUT = 20 * 60.0

MSG_TX = 1
MSG_BLOCK = 2
MSG_WITNESS_FLAG = 1 << 30
MSG_WITNESS_TX = MSG_TX | MSG_WITNESS_FLAG
MSG_WITNESS_BLOCK = MSG_BLOCK | MSG_WITNESS_FLAG


# ---------------------------------------------------------------------------
# الشبكات
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class NetParams:
    name: str
    magic: bytes
    port: int
    seeds: Tuple[str, ...]
    pow_limit_bits: int
    min_difficulty: float     # حدّ أدنى لصعوبة الكتل المقبولة (يمنع كتلاً رخيصة مزيّفة على mainnet)
    genesis_header: bytes = b""
    no_retarget: bool = False        # regtest: الصعوبة ثابتة
    allow_min_diff: bool = False     # testnet: قاعدة «كتلة بصعوبة دنيا إن تأخرت أكثر من 20 دقيقة»
    retarget_interval: int = 2016


_GENESIS_MERKLE = bytes.fromhex("3ba3edfd7a7b12b27ac72c3e67768f617fc81bc3888a51323a9fb8aa4b1e5e4a")


def _genesis_header(timestamp: int, bits: int, nonce: int) -> bytes:
    return struct.pack("<i32s32sIII", 1, b"\x00" * 32, _GENESIS_MERKLE, timestamp, bits, nonce)


NETWORKS: Dict[str, NetParams] = {
    "mainnet": NetParams(
        "mainnet", bytes.fromhex("f9beb4d9"), 8333,
        ("seed.bitcoin.sipa.be", "dnsseed.bluematt.me", "seed.bitcoin.jonasschnelli.ch",
         "seed.btc.petertodd.net", "seed.bitcoin.sprovoost.nl", "dnsseed.emzy.de", "seed.bitcoin.wiz.biz"),
        0x1D00FFFF, 1e12, _genesis_header(1231006505, 0x1D00FFFF, 2083236893)),
    "testnet": NetParams(
        "testnet", bytes.fromhex("0b110907"), 18333,
        ("testnet-seed.bitcoin.jonasschnelli.ch", "seed.tbtc.petertodd.net", "testnet-seed.bluematt.me"),
        0x1D00FFFF, 0.0, _genesis_header(1296688602, 0x1D00FFFF, 414098458), allow_min_diff=True),
    "signet": NetParams(
        "signet", bytes.fromhex("0a03cf40"), 38333,
        ("seed.signet.bitcoin.sprovoost.nl",), 0x1E0377AE, 0.0, _genesis_header(1598918400, 0x1E0377AE, 52613770)),
    "regtest": NetParams(
        "regtest", bytes.fromhex("fabfb5da"), 18444, (), 0x207FFFFF, 0.0,
        _genesis_header(1296688602, 0x207FFFFF, 2), no_retarget=True),
}


def get_network(name: str) -> NetParams:
    try:
        return NETWORKS[name.strip().lower()]
    except (KeyError, AttributeError):
        raise ValueError(f"unknown_network:{name}") from None


# ---------------------------------------------------------------------------
# ترميز أساسي
# ---------------------------------------------------------------------------
def sha256d(data: bytes) -> bytes:
    return hashlib.sha256(hashlib.sha256(data).digest()).digest()


def encode_varint(n: int) -> bytes:
    if n < 0:
        raise ValueError("negative_varint")
    if n < 0xFD:
        return bytes([n])
    if n <= 0xFFFF:
        return b"\xfd" + struct.pack("<H", n)
    if n <= 0xFFFFFFFF:
        return b"\xfe" + struct.pack("<I", n)
    return b"\xff" + struct.pack("<Q", n)


class ParseError(ValueError):
    pass


class Reader:
    __slots__ = ("buf", "pos")

    def __init__(self, buf: bytes, pos: int = 0):
        self.buf = buf
        self.pos = pos

    def read(self, n: int) -> bytes:
        if n < 0 or self.pos + n > len(self.buf):
            raise ParseError("truncated")
        out = self.buf[self.pos:self.pos + n]
        self.pos += n
        return out

    def u8(self) -> int:
        return self.read(1)[0]

    def u32(self) -> int:
        return struct.unpack("<I", self.read(4))[0]

    def i64(self) -> int:
        return struct.unpack("<q", self.read(8))[0]

    def varint(self) -> int:
        first = self.u8()
        if first < 0xFD:
            return first
        if first == 0xFD:
            v, floor = struct.unpack("<H", self.read(2))[0], 0xFD
        elif first == 0xFE:
            v, floor = struct.unpack("<I", self.read(4))[0], 0x10000
        else:
            v, floor = struct.unpack("<Q", self.read(8))[0], 0x100000000
        if v < floor:
            raise ParseError("non_canonical_varint")
        return v

    def count(self, limit: int) -> int:
        n = self.varint()
        if n > limit:
            raise ParseError("count_too_large")
        return n

    def remaining(self) -> int:
        return len(self.buf) - self.pos


# ---------------------------------------------------------------------------
# إطار الرسائل
# ---------------------------------------------------------------------------
def encode_message(magic: bytes, command: str, payload: bytes = b"") -> bytes:
    cmd = command.encode("ascii")
    if len(cmd) > 12:
        raise ValueError("command_too_long")
    return magic + cmd.ljust(12, b"\x00") + struct.pack("<I", len(payload)) + sha256d(payload)[:4] + payload


def decode_header(header: bytes, magic: bytes) -> Tuple[str, int, bytes]:
    if len(header) != 24:
        raise ParseError("short_header")
    if header[:4] != magic:
        raise ParseError("bad_magic")
    raw_cmd = header[4:16]
    stripped = raw_cmd.rstrip(b"\x00")
    if b"\x00" in stripped or not all(32 < c < 127 for c in stripped) or not stripped:
        raise ParseError("bad_command")
    length = struct.unpack("<I", header[16:20])[0]
    if length > MAX_MESSAGE_PAYLOAD:
        raise ParseError("payload_too_large")
    return stripped.decode("ascii"), length, header[20:24]


def _net_addr(ip: str = "0.0.0.0", port: int = 0, services: int = 0, with_time: bool = False) -> bytes:
    try:
        parts = [int(x) for x in ip.split(".")]
        if len(parts) != 4 or any(not 0 <= x <= 255 for x in parts):
            raise ValueError
        packed = b"\x00" * 10 + b"\xff\xff" + bytes(parts)
    except ValueError:
        packed = b"\x00" * 16
    out = struct.pack("<Q", services) + packed + struct.pack(">H", port)
    return (struct.pack("<I", int(time.time())) + out) if with_time else out


def build_version(*, nonce: int, start_height: int = 0, services: int = NODE_WITNESS,
                  peer_ip: str = "0.0.0.0", peer_port: int = 0, relay: bool = True,
                  now: Optional[int] = None) -> bytes:
    return (struct.pack("<iQq", PROTOCOL_VERSION, services, int(now if now is not None else time.time()))
            + _net_addr(peer_ip, peer_port) + _net_addr()
            + struct.pack("<Q", nonce) + encode_varint(len(USER_AGENT)) + USER_AGENT
            + struct.pack("<i", start_height) + (b"\x01" if relay else b"\x00"))


def parse_version(payload: bytes) -> Dict[str, Any]:
    r = Reader(payload)
    version = struct.unpack("<i", r.read(4))[0]
    services = struct.unpack("<Q", r.read(8))[0]
    timestamp = r.i64()
    r.read(26)
    r.read(26)
    nonce = struct.unpack("<Q", r.read(8))[0]
    ua_len = r.count(256)
    user_agent = r.read(ua_len).decode("utf-8", "replace")
    start_height = struct.unpack("<i", r.read(4))[0]
    relay = bool(r.u8()) if r.remaining() else True
    return {"version": version, "services": services, "timestamp": timestamp, "nonce": nonce,
            "user_agent": user_agent, "start_height": start_height, "relay": relay}


def build_inv(items: List[Tuple[int, bytes]]) -> bytes:
    return encode_varint(len(items)) + b"".join(struct.pack("<I", t) + h for t, h in items)


def parse_inv(payload: bytes) -> List[Tuple[int, bytes]]:
    r = Reader(payload)
    n = r.count(MAX_INV_ITEMS)
    out = [(r.u32(), r.read(32)) for _ in range(n)]
    if r.remaining():
        raise ParseError("trailing_bytes")
    return out


# ---------------------------------------------------------------------------
# المعاملات
# ---------------------------------------------------------------------------
@dataclass
class TxIn:
    prev_txid: bytes
    prev_index: int
    script_sig: bytes
    sequence: int
    witness: List[bytes] = field(default_factory=list)


@dataclass
class TxOut:
    value: int
    script_pubkey: bytes


@dataclass
class Tx:
    version: int
    vin: List[TxIn]
    vout: List[TxOut]
    locktime: int
    raw: bytes
    txid: bytes
    wtxid: bytes
    has_witness: bool

    @property
    def txid_hex(self) -> str:
        return self.txid[::-1].hex()

    @property
    def wtxid_hex(self) -> str:
        return self.wtxid[::-1].hex()

    def is_coinbase(self) -> bool:
        return len(self.vin) == 1 and self.vin[0].prev_txid == b"\x00" * 32 and self.vin[0].prev_index == 0xFFFFFFFF

    def total_out(self) -> int:
        return sum(o.value for o in self.vout)

    def summary(self) -> Dict[str, Any]:
        return {"txid": self.txid_hex, "wtxid": self.wtxid_hex, "size": len(self.raw),
                "inputs": len(self.vin), "outputs": len(self.vout),
                "total_out_sats": self.total_out(), "segwit": self.has_witness}


def parse_tx_from(r: Reader) -> Tx:
    start = r.pos
    version = struct.unpack("<i", r.read(4))[0]
    has_witness = False
    if r.pos + 2 <= len(r.buf) and r.buf[r.pos] == 0x00 and r.buf[r.pos + 1] != 0x00:
        if r.buf[r.pos + 1] != 0x01:
            raise ParseError("bad_segwit_flag")
        r.pos += 2
        has_witness = True
    body_start = r.pos
    n_in = r.count(100_000)
    if n_in == 0:
        raise ParseError("no_inputs")
    vin: List[TxIn] = []
    for _ in range(n_in):
        prev = r.read(32)
        idx = r.u32()
        sl = r.count(MAX_TX_SIZE)
        script = r.read(sl)
        vin.append(TxIn(prev, idx, script, r.u32()))
    n_out = r.count(100_000)
    if n_out == 0:
        raise ParseError("no_outputs")
    vout: List[TxOut] = []
    for _ in range(n_out):
        value = r.i64()
        sl = r.count(MAX_TX_SIZE)
        vout.append(TxOut(value, r.read(sl)))
    body_end = r.pos
    if has_witness:
        any_wit = False
        for tin in vin:
            n_items = r.count(MAX_TX_SIZE)
            for _ in range(n_items):
                tin.witness.append(r.read(r.count(MAX_TX_SIZE)))
            any_wit = any_wit or n_items > 0
        if not any_wit:
            raise ParseError("superfluous_witness")
    locktime = r.u32()
    end = r.pos
    raw = r.buf[start:end]
    stripped = r.buf[start:start + 4] + r.buf[body_start:body_end] + r.buf[end - 4:end]
    txid = sha256d(stripped)
    wtxid = sha256d(raw) if has_witness else txid
    return Tx(version, vin, vout, locktime, bytes(raw), txid, wtxid, has_witness)


def check_tx_structure(tx: Tx, *, allow_coinbase: bool = False) -> Optional[str]:
    """فحوص بنيوية فقط (ليست تحقق Script/UTXO). تعيد None عند النجاح أو سبب الرفض."""
    if len(tx.raw) > MAX_BLOCK_SIZE:
        return "tx_too_large"
    total = 0
    for o in tx.vout:
        if o.value < 0 or o.value > MAX_MONEY:
            return "bad_output_value"
        total += o.value
        if total > MAX_MONEY:
            return "total_out_too_large"
    seen = set()
    for i in tx.vin:
        key = (i.prev_txid, i.prev_index)
        if key in seen:
            return "duplicate_inputs"
        seen.add(key)
    if tx.is_coinbase():
        if not allow_coinbase:
            return "unexpected_coinbase"
        if not 2 <= len(tx.vin[0].script_sig) <= 100:
            return "bad_coinbase_length"
    else:
        if any(i.prev_txid == b"\x00" * 32 and i.prev_index == 0xFFFFFFFF for i in tx.vin):
            return "null_prevout"
    return None


def parse_tx(raw: bytes) -> Tx:
    if len(raw) > MAX_BLOCK_SIZE:
        raise ParseError("tx_too_large")
    r = Reader(raw)
    tx = parse_tx_from(r)
    if r.remaining():
        raise ParseError("trailing_bytes")
    return tx


# ---------------------------------------------------------------------------
# الكتل
# ---------------------------------------------------------------------------
def bits_to_target(bits: int) -> int:
    exp, mant = bits >> 24, bits & 0x007FFFFF
    if bits & 0x00800000:
        raise ValueError("negative_target")
    return mant >> (8 * (3 - exp)) if exp <= 3 else mant << (8 * (exp - 3))


def merkle_root_of(txids: List[bytes]) -> Tuple[bytes, bool]:
    """جذر Merkle + علم التعديل (CVE-2012-2459: زوج متطابق في أي مستوى)."""
    if not txids:
        raise ValueError("no_transactions")
    layer, mutated = list(txids), False
    while len(layer) > 1:
        for i in range(0, len(layer) - 1, 2):
            if layer[i] == layer[i + 1]:
                mutated = True
        if len(layer) % 2:
            layer.append(layer[-1])
        layer = [sha256d(layer[i] + layer[i + 1]) for i in range(0, len(layer), 2)]
    return layer[0], mutated


@dataclass
class BtcBlock:
    version: int
    prev: bytes
    merkle: bytes
    time: int
    bits: int
    nonce: int
    txs: List[Tx]
    raw: bytes

    @property
    def header(self) -> bytes:
        return self.raw[:80]

    def hash(self) -> bytes:
        return sha256d(self.header)

    def hash_hex(self) -> str:
        return self.hash()[::-1].hex()

    def summary(self) -> Dict[str, Any]:
        return {"hash": self.hash_hex(), "prev": self.prev[::-1].hex(), "time": self.time,
                "bits": f"{self.bits:08x}", "tx_count": len(self.txs), "size": len(self.raw)}


def parse_block(raw: bytes) -> BtcBlock:
    if len(raw) < 81 or len(raw) > MAX_BLOCK_SIZE:
        raise ParseError("bad_block_size")
    r = Reader(raw)
    version = struct.unpack("<i", r.read(4))[0]
    prev, merkle = r.read(32), r.read(32)
    t, bits, nonce = r.u32(), r.u32(), r.u32()
    n = r.count(MAX_BLOCK_SIZE // 60)
    if n == 0:
        raise ParseError("no_transactions")
    txs = [parse_tx_from(r) for _ in range(n)]
    if r.remaining():
        raise ParseError("trailing_bytes")
    return BtcBlock(version, prev, merkle, t, bits, nonce, txs, bytes(raw))


def check_block(block: BtcBlock, net: NetParams, now: Optional[float] = None) -> Optional[str]:
    """PoW + بنية + Merkle. لا تتحقق من الصعوبة المتوقعة ولا Scripts ولا UTXO."""
    try:
        target = bits_to_target(block.bits)
        limit = bits_to_target(net.pow_limit_bits)
    except ValueError:
        return "bad_bits"
    if target <= 0 or target > limit:
        return "target_above_pow_limit"
    if net.min_difficulty > 0 and target * net.min_difficulty > limit:
        return "difficulty_below_floor"
    if int.from_bytes(block.hash(), "little") > target:
        return "insufficient_pow"
    if block.time > (now if now is not None else time.time()) + MAX_FUTURE_BLOCK_TIME:
        return "time_too_far_in_future"
    if not block.txs[0].is_coinbase():
        return "first_tx_not_coinbase"
    for tx in block.txs[1:]:
        if tx.is_coinbase():
            return "multiple_coinbase"
    for i, tx in enumerate(block.txs):
        why = check_tx_structure(tx, allow_coinbase=(i == 0))
        if why:
            return f"bad_tx:{why}"
    root, mutated = merkle_root_of([t.txid for t in block.txs])
    if root != block.merkle:
        return "bad_merkle_root"
    if mutated:
        return "merkle_mutated"
    return None


# ---------------------------------------------------------------------------
# سلسلة الترويسات
# ---------------------------------------------------------------------------
POW_SPACING = 600
MEDIAN_TIME_SPAN = 11
MAX_FORK_HEADERS = 5_000
_ZERO32 = b"\x00" * 32


def target_to_bits(target: int) -> int:
    """ترميز compact مطابق لـ Bitcoin Core (GetCompact)."""
    if target <= 0:
        return 0
    size = (target.bit_length() + 7) // 8
    compact = target << (8 * (3 - size)) if size <= 3 else target >> (8 * (size - 3))
    if compact & 0x00800000:
        compact >>= 8
        size += 1
    return compact | (size << 24)


def block_work(bits: int) -> int:
    return (1 << 256) // (bits_to_target(bits) + 1)


def _hdr_time(h: bytes) -> int:
    return struct.unpack_from("<I", h, 68)[0]


def _hdr_bits(h: bytes) -> int:
    return struct.unpack_from("<I", h, 72)[0]


class HeaderChain:
    """سلسلة ترويسات بأفضل عمل متراكم. السلسلة الرئيسة في bytearray مضغوط (80 بايت/ارتفاع)؛ التفرّعات في قاموس صغير."""

    def __init__(self, net: NetParams):
        if len(net.genesis_header) != 80:
            raise ValueError("no_genesis_header")
        self.net = net
        self._hdr = bytearray(net.genesis_header)
        self._tip_hash = sha256d(net.genesis_header)
        self._idx: Dict[bytes, int] = {self._tip_hash: 0}
        self._forks: "OrderedDict[bytes, Tuple[bytes, int]]" = OrderedDict()
        self._tip_work = block_work(_hdr_bits(net.genesis_header))
        self.stats = {"reorgs": 0, "max_reorg_depth": 0}
        self._dirty_from: Optional[int] = None     # أدنى ارتفاع تغيّر بإعادة تنظيم منذ آخر حفظ
        # _wb[h] = bits الذي تعيده قاعدة walk-back لـtestnet عندما يكون h هو الأب: bits الكتلة إن كانت على حدّ إعادة الضبط
        # أو بصعوبة غير دنيا، وإلا _wb[h-1]. تجعل التحقق O(1) بدل المشي حتى 2016 سلفاً (كان يبطّئ testnet ~10×).
        self._wb = array("I", [_hdr_bits(net.genesis_header)])

    def _wb_value(self, height: int, bits: int, parent_wb: int) -> int:
        if height % self.net.retarget_interval == 0 or bits != self.net.pow_limit_bits:
            return bits
        return parent_wb

    # --- استعلامات ---------------------------------------------------------
    @property
    def height(self) -> int:
        return len(self._hdr) // 80 - 1

    @property
    def tip_hash(self) -> bytes:
        return self._tip_hash

    @property
    def chainwork(self) -> int:
        return self._tip_work

    def header_at(self, height: int) -> bytes:
        return bytes(self._hdr[height * 80:height * 80 + 80])

    def __contains__(self, h: bytes) -> bool:
        return h in self._idx or h in self._forks

    def is_main(self, h: bytes) -> bool:
        return h in self._idx

    def height_of(self, h: bytes) -> Optional[int]:
        if h in self._idx:
            return self._idx[h]
        f = self._forks.get(h)
        return f[1] if f else None

    def locator(self) -> List[bytes]:
        out: List[bytes] = []
        step, h = 1, self.height
        while h > 0:
            out.append(sha256d(self.header_at(h)))
            if len(out) >= 10:
                step *= 2
            h -= step
        out.append(sha256d(self.header_at(0)))
        return out

    def headers_after(self, locator: List[bytes], stop: bytes = _ZERO32, limit: int = MAX_HEADERS) -> List[bytes]:
        start = 1
        for hsh in locator[:101]:
            hh = self._idx.get(hsh)
            if hh is not None:
                start = hh + 1
                break
        out: List[bytes] = []
        for i in range(start, min(self.height + 1, start + limit)):
            hdr = self.header_at(i)
            out.append(hdr)
            if stop != _ZERO32 and sha256d(hdr) == stop:
                break
        return out

    # --- داخلي -------------------------------------------------------------
    def _ancestors(self, start_hash: bytes, count: int) -> List[bytes]:
        """الترويسة start_hash وأسلافها (الأحدث أولاً) حتى count، عبر التفرّعات ثم السلسلة الرئيسة."""
        out: List[bytes] = []
        cur = start_hash
        while len(out) < count:
            if cur in self._idx:
                h = self._idx[cur]
                lo = max(0, h - (count - len(out)) + 1)
                out.extend(self.header_at(i) for i in range(h, lo - 1, -1))
                break
            f = self._forks.get(cur)
            if f is None:
                break
            out.append(f[0])
            cur = f[0][4:36]
        return out

    def _expected_bits(self, parent_hash: bytes, parent_height: int, new_time: int,
                       anc: List[bytes]) -> int:
        net = self.net
        parent = anc[0]
        pbits = _hdr_bits(parent)
        if net.no_retarget:
            return pbits
        interval = net.retarget_interval
        if (parent_height + 1) % interval:
            if not net.allow_min_diff:
                return pbits
            if new_time > _hdr_time(parent) + 2 * POW_SPACING:
                return net.pow_limit_bits
            if self._idx.get(parent_hash) == parent_height:       # الأب على السلسلة الرئيسة: O(1)
                return self._wb[parent_height]
            if _hdr_bits(parent) == net.pow_limit_bits and len(anc) < interval:
                anc = self._ancestors(parent_hash, min(interval, parent_height + 1))
            i = 0
            while ((parent_height - i) % interval != 0 and _hdr_bits(anc[i]) == net.pow_limit_bits
                   and i + 1 < len(anc)):
                i += 1
            return _hdr_bits(anc[i])
        full = self._ancestors(parent_hash, interval)
        if len(full) < interval:
            raise ValueError("insufficient_ancestors")
        timespan = _hdr_time(parent) - _hdr_time(full[-1])
        target_span = interval * POW_SPACING
        timespan = max(target_span // 4, min(target_span * 4, timespan))
        new_target = bits_to_target(pbits) * timespan // target_span
        return target_to_bits(min(new_target, bits_to_target(net.pow_limit_bits)))

    def _work_between(self, lo_exclusive: int, hi_inclusive: int) -> int:
        return sum(block_work(_hdr_bits(self.header_at(i))) for i in range(lo_exclusive + 1, hi_inclusive + 1))

    # --- الإضافة -----------------------------------------------------------
    def add_header(self, hdr: bytes, now: Optional[float] = None) -> Tuple[Optional[str], str]:
        """يعيد (خطأ|None، الحالة): known / extended / fork / reorg. «unknown_parent» ليس انتهاكاً بل نقص سلف."""
        if len(hdr) != 80:
            return "bad_header_size", ""
        h = sha256d(hdr)
        if h in self._idx or h in self._forks:
            return None, "known"
        parent_hash = hdr[4:36]
        parent_height = self.height_of(parent_hash)
        if parent_height is None:
            return "unknown_parent", ""
        anc = self._ancestors(parent_hash, MEDIAN_TIME_SPAN)
        bits, t = _hdr_bits(hdr), _hdr_time(hdr)
        try:
            expected = self._expected_bits(parent_hash, parent_height, t, anc)
            target = bits_to_target(bits)
        except ValueError:
            return "bad_bits", ""
        if bits != expected:
            return "bad_difficulty_bits", ""
        if target <= 0 or target > bits_to_target(self.net.pow_limit_bits):
            return "target_above_pow_limit", ""
        if int.from_bytes(h, "little") > target:
            return "insufficient_pow", ""
        times = sorted(_hdr_time(a) for a in anc)
        if t <= times[len(times) // 2]:
            return "time_too_old", ""
        if t > (now if now is not None else time.time()) + MAX_FUTURE_BLOCK_TIME:
            return "time_too_far_in_future", ""
        new_height, work = parent_height + 1, block_work(bits)
        if parent_hash == self._tip_hash:
            self._hdr += hdr
            self._wb.append(self._wb_value(new_height, bits, self._wb[parent_height]))
            self._idx[h] = new_height
            self._tip_hash = h
            self._tip_work += work
            return None, "extended"
        self._forks[h] = (hdr, new_height)
        while len(self._forks) > MAX_FORK_HEADERS:
            self._forks.popitem(last=False)
        path, cur, fork_work = [h], parent_hash, work
        while cur not in self._idx:
            f = self._forks.get(cur)
            if f is None:                      # سلف فرع قُصّ من الذاكرة
                self._forks.pop(h, None)
                return "unknown_parent", ""
            path.append(cur)
            fork_work += block_work(_hdr_bits(f[0]))
            cur = f[0][4:36]
        fork_point = self._idx[cur]
        total = self._tip_work - self._work_between(fork_point, self.height) + fork_work
        if total > self._tip_work:
            self._reorganize(list(reversed(path)), fork_point, total)
            return None, "reorg"
        return None, "fork"

    # --- الحفظ والتحميل ----------------------------------------------------
    _FILE_MAGIC = b"NSMHDR1\n"

    def _file_prefix(self) -> bytes:
        return self._FILE_MAGIC + self.net.name.encode() + b"\n"

    def save(self, path: str) -> int:
        """حفظ كامل ذرّي (ملف مؤقت + fsync + replace). يعيد الارتفاع المحفوظ."""
        height = self.height
        blob = bytes(self._hdr[80:(height + 1) * 80])
        tmp = f"{path}.tmp{os.getpid()}"
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(tmp, "wb") as f:
            f.write(self._file_prefix() + blob)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        self._dirty_from = None
        return height

    def prepare_increment(self, saved_height: int) -> Optional[Tuple[int, bytes, int]]:
        """لقطة سريعة (في خيط الحلقة) لما يلزم إلحاقه: (أول ارتفاع، بايتات، الارتفاع الجديد) أو None إن لا جديد.
        إن أعيد تنظيم السلسلة تحت الارتفاع المحفوظ يبدأ الإلحاق من أدنى ارتفاع تغيّر (يُقتطع الملف عنده)."""
        height = self.height
        start = saved_height + 1
        if self._dirty_from is not None:
            start = min(start, max(1, self._dirty_from))
        if start > height and self._dirty_from is None:
            return None
        self._dirty_from = None
        return start, bytes(self._hdr[start * 80:(height + 1) * 80]), height

    def write_increment(self, path: str, plan: Tuple[int, bytes, int]) -> int:
        """يكتب لقطة prepare_increment (يصلح للتشغيل في خيط منفصل). ملف غائب/أقصر من اللازم → خطأ OSError
        ليعيد المستدعي الحفظ الكاملَ. انقطاع منتصف الكتابة آمن: load يُبقي البادئة الصالحة ويتجاهل الذيل الناقص."""
        start, chunk, height = plan
        prefix = self._file_prefix()
        keep = len(prefix) + (start - 1) * 80
        with open(path, "r+b") as f:
            if f.read(len(prefix)) != prefix or os.fstat(f.fileno()).st_size < keep:
                raise OSError("headers_file_mismatch")
            f.truncate(keep)
            f.seek(keep)
            f.write(chunk)
            f.flush()
            os.fsync(f.fileno())
        return height

    def load(self, path: str, now: Optional[float] = None, progress: Optional[Callable[[int, int], None]] = None) -> int:
        """يحمّل ترويسات محفوظة مع إعادة تحقق كاملة من كل واحدة (لا ثقة بالملف). يتوقف عند أول ترويسة
        غير صالحة ويُبقي البادئة الصالحة. يعيد عدد الترويسات المضافة؛ ملف غائب/تالف/لشبكة أخرى → 0."""
        try:
            with open(path, "rb") as f:
                data = f.read()
        except OSError:
            return 0
        if not data.startswith(self._FILE_MAGIC):
            return 0
        nl = data.find(b"\n", len(self._FILE_MAGIC))
        if nl < 0 or data[len(self._FILE_MAGIC):nl].decode(errors="replace") != self.net.name:
            return 0
        body = data[nl + 1:]
        added = 0
        for i in range(0, len(body) - len(body) % 80, 80):
            err, status = self.add_header(body[i:i + 80], now=now)
            if err or status != "extended":
                break
            added += 1
            if progress is not None and added % 100_000 == 0:
                progress(added, len(body) // 80)
        return added

    def _reorganize(self, path: List[bytes], fork_point: int, new_work: int) -> None:
        depth = self.height - fork_point
        for height in range(fork_point + 1, self.height + 1):
            hdr = self.header_at(height)
            hsh = sha256d(hdr)
            self._idx.pop(hsh, None)
            self._forks[hsh] = (hdr, height)
        del self._hdr[(fork_point + 1) * 80:]
        del self._wb[fork_point + 1:]
        for hsh in path:
            hdr, _ = self._forks.pop(hsh)
            self._hdr += hdr
            nh = len(self._hdr) // 80 - 1
            self._wb.append(self._wb_value(nh, _hdr_bits(hdr), self._wb[-1]))
            self._idx[hsh] = nh
        self._tip_hash = path[-1]
        self._tip_work = new_work
        lo = fork_point + 1
        self._dirty_from = lo if self._dirty_from is None else min(self._dirty_from, lo)
        self.stats["reorgs"] += 1
        self.stats["max_reorg_depth"] = max(self.stats["max_reorg_depth"], depth)


# ---------------------------------------------------------------------------
# مخزن المعاملات الخفيف
# ---------------------------------------------------------------------------
class TxPool:
    """mempool خفيف محدود (عدد وبايتات) — بلا تحقق UTXO، هدفه تسليم المعاملات الواردة لبقية NSM."""

    def __init__(self, max_txs: int = 5_000, max_bytes: int = 50_000_000):
        self.max_txs, self.max_bytes = max_txs, max_bytes
        self._txs: "OrderedDict[bytes, Tx]" = OrderedDict()
        self._bytes = 0

    def __len__(self) -> int:
        return len(self._txs)

    def __contains__(self, txid: bytes) -> bool:
        return txid in self._txs

    def get(self, txid: bytes) -> Optional[Tx]:
        return self._txs.get(txid)

    def add(self, tx: Tx) -> bool:
        if tx.txid in self._txs:
            return False
        self._txs[tx.txid] = tx
        self._bytes += len(tx.raw)
        while len(self._txs) > self.max_txs or self._bytes > self.max_bytes:
            _, old = self._txs.popitem(last=False)
            self._bytes -= len(old.raw)
        return tx.txid in self._txs

    @property
    def size_bytes(self) -> int:
        return self._bytes


class _Seen:
    """ذاكرة محدودة للمعرّفات التي سبق طلبها/رؤيتها."""

    def __init__(self, cap: int = 100_000):
        self.cap = cap
        self._d: "OrderedDict[bytes, None]" = OrderedDict()

    def add(self, k: bytes) -> bool:
        if k in self._d:
            return False
        self._d[k] = None
        if len(self._d) > self.cap:
            self._d.popitem(last=False)
        return True

    def discard(self, k: bytes) -> None:
        self._d.pop(k, None)

    def __contains__(self, k: bytes) -> bool:
        return k in self._d


# ---------------------------------------------------------------------------
# القرين
# ---------------------------------------------------------------------------
class PeerConnection:
    def __init__(self, gateway: "BitcoinGateway", reader: asyncio.StreamReader,
                 writer: asyncio.StreamWriter, *, inbound: bool, addr: str):
        self.gw = gateway
        self.reader, self.writer = reader, writer
        self.inbound, self.addr = inbound, addr
        self.info: Dict[str, Any] = {}
        self.ready = False
        self.wants_headers = False
        self.relay_txs = True
        self.sent_verack = False
        self.got_verack = False
        self.got_version = False
        self.connected_at = time.time()
        self.last_recv = time.time()
        self._write_lock = asyncio.Lock()
        self._inv_window_start = time.monotonic()
        self._inv_window_count = 0
        self.misbehavior = 0
        self.inflight: set = set()          # (MSG_TX|MSG_BLOCK, hash) طُلبت من هذا القرين ولم تصل بعد

    async def send(self, command: str, payload: bytes = b"") -> None:
        async with self._write_lock:
            self.writer.write(encode_message(self.gw.net.magic, command, payload))
            await self.writer.drain()

    async def _recv(self, timeout: Optional[float]) -> Tuple[str, bytes]:
        header = await asyncio.wait_for(self.reader.readexactly(24), timeout)
        command, length, checksum = decode_header(header, self.gw.net.magic)
        payload = await asyncio.wait_for(self.reader.readexactly(length), 60.0) if length else b""
        if sha256d(payload)[:4] != checksum:
            raise ParseError("bad_checksum")
        self.last_recv = time.time()
        return command, payload

    def penalize(self, points: int, why: str) -> None:
        self.misbehavior += points
        logger.debug("btc peer %s misbehavior +%d (%s)", self.addr, points, why)
        if self.misbehavior >= 100:
            raise ParseError(f"banned:{why}")

    async def run(self) -> None:
        try:
            await self._handshake()
            self.gw._on_ready(self)
            await self._announce_pending()
            if self.gw.chain is not None and self.info.get("start_height", 0) > self.gw.chain.height:
                await self.request_headers()
            ping_task = asyncio.create_task(self._ping_loop())
            try:
                while True:
                    command, payload = await self._recv(IDLE_TIMEOUT)
                    await self._dispatch(command, payload)
            finally:
                ping_task.cancel()
        except (asyncio.IncompleteReadError, asyncio.TimeoutError, ConnectionError, OSError):
            pass
        except ParseError as exc:
            self.gw.stats["protocol_errors"] += 1
            logger.info("btc peer %s dropped: %s", self.addr, exc)
        except asyncio.CancelledError:
            raise
        except Exception:
            self.gw.stats["internal_errors"] += 1
            logger.exception("btc peer %s error", self.addr)
        finally:
            self.ready = False
            try:
                self.writer.close()
            except Exception:
                pass
            lost, self.inflight = self.inflight, set()
            await self.gw._release_requests(self, lost)

    async def _announce_pending(self) -> None:
        """يعلن للقرين الجديد ما بُثّ محلياً ولم يسحبه أي قرين بعد (مثلاً بثّ قبل جاهزية أي اتصال)."""
        gw = self.gw
        items = [(MSG_TX, h) for h in gw._outbound_tx if h not in gw._served_tx] if self.relay_txs else []
        items += [(MSG_BLOCK, h) for h in gw._outbound_blocks if h not in gw._served_block]
        if items:
            await self.send("inv", build_inv(items))

    async def _handshake(self) -> None:
        deadline = time.monotonic() + HANDSHAKE_TIMEOUT
        if not self.inbound:
            await self._send_version()
        while not (self.got_version and self.got_verack):
            command, payload = await self._recv(max(0.1, deadline - time.monotonic()))
            if command == "version":
                if self.got_version:
                    raise ParseError("duplicate_version")
                info = parse_version(payload)
                if info["nonce"] in self.gw._my_nonces:
                    raise ParseError("connected_to_self")
                if info["version"] < 70015:
                    raise ParseError("version_too_old")
                self.info, self.got_version = info, True
                self.relay_txs = info["relay"]
                if self.inbound:
                    await self._send_version()
                await self.send("verack")
                self.sent_verack = True
            elif command == "verack":
                self.got_verack = True
            elif command in ("wtxidrelay", "sendaddrv2", "sendcmpct", "feefilter", "sendheaders"):
                continue          # ميزات اختيارية لا نعلنها؛ نتجاهل
            else:
                raise ParseError(f"unexpected_before_handshake:{command}")
        self.ready = True
        await self.send("sendheaders")

    async def _send_version(self) -> None:
        nonce = random.getrandbits(64)
        self.gw._my_nonces.add(nonce)
        host, port = self.addr.rsplit(":", 1)
        await self.send("version", build_version(nonce=nonce, start_height=self.gw.current_height(),
                                                 peer_ip=host if host.count(".") == 3 else "0.0.0.0",
                                                 peer_port=int(port) if port.isdigit() else 0))

    async def _ping_loop(self) -> None:
        while True:
            await asyncio.sleep(PING_INTERVAL)
            await self.send("ping", struct.pack("<Q", random.getrandbits(64)))

    async def _dispatch(self, command: str, payload: bytes) -> None:
        gw = self.gw
        if command == "ping":
            await self.send("pong", payload[:8] if len(payload) >= 8 else payload)
        elif command == "sendheaders":
            self.wants_headers = True
        elif command == "inv":
            await self._on_inv(parse_inv(payload))
        elif command == "tx":
            await self._on_tx(payload)
        elif command == "block":
            await self._on_block(payload)
        elif command == "getdata":
            await self._on_getdata(parse_inv(payload))
        elif command == "getheaders":
            await self._on_getheaders(payload)
        elif command == "headers":
            await self._on_headers(payload)
        elif command == "getblocks":
            pass
        elif command in ("addr", "addrv2"):
            gw._on_addr(payload, command)
        elif command == "notfound":
            gone = {(t & ~MSG_WITNESS_FLAG, h) for t, h in parse_inv(payload)} & self.inflight
            self.inflight -= gone
            await gw._release_requests(self, gone)
        elif command == "getaddr":
            await self.send("addr", encode_varint(0))
        elif command in ("pong", "reject", "feefilter", "sendcmpct",
                         "wtxidrelay", "sendaddrv2", "mempool", "cmpctblock", "blocktxn", "getblocktxn"):
            pass
        else:
            gw.stats["ignored_messages"] += 1

    async def request_headers(self) -> None:
        chain = self.gw.chain
        if chain is None:
            return
        loc = chain.locator()
        self.gw.stats["getheaders_sent"] += 1
        await self.send("getheaders", struct.pack("<I", PROTOCOL_VERSION) + encode_varint(len(loc))
                        + b"".join(loc) + _ZERO32)

    async def _on_getheaders(self, payload: bytes) -> None:
        gw = self.gw
        if gw.chain is None:
            await self.send("headers", encode_varint(0))
            return
        try:
            r = Reader(payload)
            r.u32()
            loc = [r.read(32) for _ in range(r.count(101))]
            stop = r.read(32)
        except ParseError:
            self.penalize(20, "bad_getheaders")
            return
        hdrs = gw.chain.headers_after(loc, stop)
        gw.stats["headers_served"] += len(hdrs)
        await self.send("headers", encode_varint(len(hdrs)) + b"".join(h + b"\x00" for h in hdrs))

    async def _on_headers(self, payload: bytes) -> None:
        gw = self.gw
        chain = gw.chain
        if chain is None:
            return
        try:
            r = Reader(payload)
            n = r.count(MAX_HEADERS)
            items = []
            for _ in range(n):
                items.append(r.read(80))
                if r.varint() != 0:
                    raise ParseError("headers_with_txs")
            if r.remaining():
                raise ParseError("trailing_bytes")
        except ParseError as exc:
            self.penalize(30, f"bad_headers:{exc}")
            return
        if not items:
            return
        tip_before, added = chain.tip_hash, []
        for hdr in items:
            err, status = chain.add_header(hdr)
            if err == "unknown_parent":
                gw.stats["headers_orphan"] += 1
                self.penalize(5, "orphan_headers")
                if not added:
                    await self.request_headers()
                break
            if err:
                gw.stats["headers_rejected"] += 1
                self.penalize(100, f"bad_header:{err}")
            if status != "known":
                added.append(hdr)
        gw.stats["headers_received"] += len(added)
        if n >= MAX_HEADERS and added:
            await self.request_headers()                       # دفعة كاملة: ما زال هناك المزيد
            return
        if chain.tip_hash != tip_before:
            await gw._emit("tip", {"height": chain.height, "hash": chain.tip_hash[::-1].hex(),
                                   "chainwork": f"{chain.chainwork:064x}", "from": self.addr,
                                   "verification": "header_chain"})
        if gw.collect_blocks and 0 < len(added) <= 8:           # إعلان كتل جديدة قرب القمة: اطلب الكتل نفسها
            want = []
            for hdr in added:
                hsh = sha256d(hdr)
                if gw._seen_block.add(hsh):
                    want.append((MSG_WITNESS_BLOCK, hsh))
            if want:
                self.inflight.update((MSG_BLOCK, h) for _, h in want)
                gw.stats["getdata_sent"] += len(want)
                await self.send("getdata", build_inv(want))

    async def _on_inv(self, items: List[Tuple[int, bytes]]) -> None:
        gw = self.gw
        now = time.monotonic()
        if now - self._inv_window_start > 60:
            self._inv_window_start, self._inv_window_count = now, 0
        self._inv_window_count += len(items)
        if self._inv_window_count > 20_000:
            self.penalize(50, "inv_flood")
            return
        want: List[Tuple[int, bytes]] = []
        for typ, h in items:
            base = typ & ~MSG_WITNESS_FLAG
            if base == MSG_TX and gw.collect_txs and self.relay_txs:
                if h not in gw.pool and gw._seen_tx.add(h):
                    want.append((MSG_WITNESS_TX, h))
            elif base == MSG_BLOCK and gw.collect_blocks:
                if gw._seen_block.add(h):
                    want.append((MSG_WITNESS_BLOCK, h))
        if want:
            self.inflight.update((t & ~MSG_WITNESS_FLAG, h) for t, h in want[:MAX_INV_ITEMS])
            gw.stats["getdata_sent"] += len(want)
            await self.send("getdata", build_inv(want[:MAX_INV_ITEMS]))

    async def _on_tx(self, payload: bytes) -> None:
        gw = self.gw
        try:
            tx = parse_tx(payload)
        except ParseError as exc:
            self.penalize(20, f"bad_tx:{exc}")
            return
        self.inflight.discard((MSG_TX, tx.txid))
        why = check_tx_structure(tx)
        if why:
            gw.stats["tx_rejected"] += 1
            self.penalize(10, why)
            return
        gw.stats["tx_received"] += 1
        if gw.pool.add(tx):
            await gw._emit("tx", tx.summary() | {"hex": tx.raw.hex(), "from": self.addr,
                                                   "verification": "structure_only"})

    async def _on_block(self, payload: bytes) -> None:
        gw = self.gw
        try:
            block = parse_block(payload)
        except ParseError as exc:
            self.penalize(30, f"bad_block:{exc}")
            return
        why = check_block(block, gw.net)
        if why:
            gw.stats["block_rejected"] += 1
            self.penalize(50, why)
            return
        self.inflight.discard((MSG_BLOCK, block.hash()))
        extra: Dict[str, Any] = {"verification": "header_pow+merkle"}
        if gw.chain is not None:
            err, _ = gw.chain.add_header(block.header)
            if err == "unknown_parent":
                gw.stats["block_orphans"] += 1             # لا نعرف سلفها بعد: ليست مخالفة؛ اطلب الترويسات الناقصة
                gw._seen_block.discard(block.hash())       # كي تُطلَب الكتلة ثانيةً حين تصل ترويستها (وإلا تضيع)
                await self.request_headers()
                return
            if err:
                gw.stats["block_rejected"] += 1
                self.penalize(50, f"header_chain:{err}")
                return
            extra = {"verification": "header_chain+pow+merkle", "height": gw.chain.height_of(block.hash()),
                     "on_best_chain": gw.chain.is_main(block.hash())}
        gw.stats["block_received"] += 1
        gw._block_tried.pop(block.hash(), None)
        for tx in block.txs[1:]:
            gw.pool._txs.pop(tx.txid, None)
        await gw._emit("block", block.summary() | {"from": self.addr} | extra)

    async def _on_getdata(self, items: List[Tuple[int, bytes]]) -> None:
        gw = self.gw
        missing: List[Tuple[int, bytes]] = []
        for typ, h in items[:MAX_INV_ITEMS]:
            base = typ & ~MSG_WITNESS_FLAG
            if base == MSG_TX and h in gw._outbound_tx:
                tx = gw._outbound_tx[h]
                data = tx.raw if typ & MSG_WITNESS_FLAG else _strip_witness(tx)
                await self.send("tx", data)
                gw.stats["tx_served"] += 1
                gw._served_tx.setdefault(h, set()).add(self.addr)
            elif base == MSG_BLOCK and h in gw._outbound_blocks:
                await self.send("block", gw._outbound_blocks[h].raw)
                gw.stats["blocks_served"] += 1
                gw._served_block.setdefault(h, set()).add(self.addr)
            else:
                missing.append((typ, h))
        if missing:
            await self.send("notfound", build_inv(missing))


def _strip_witness(tx: Tx) -> bytes:
    if not tx.has_witness:
        return tx.raw
    out = [struct.pack("<i", tx.version), encode_varint(len(tx.vin))]
    for i in tx.vin:
        out += [i.prev_txid, struct.pack("<I", i.prev_index), encode_varint(len(i.script_sig)),
                i.script_sig, struct.pack("<I", i.sequence)]
    out.append(encode_varint(len(tx.vout)))
    for o in tx.vout:
        out += [struct.pack("<q", o.value), encode_varint(len(o.script_pubkey)), o.script_pubkey]
    out.append(struct.pack("<I", tx.locktime))
    return b"".join(out)


# ---------------------------------------------------------------------------
# البوابة
# ---------------------------------------------------------------------------
EventCallback = Callable[[str, Dict[str, Any]], Awaitable[None] | None]


class BitcoinGateway:
    def __init__(self, network: str = "mainnet", *, max_outbound: int = 8, max_inbound: int = 8,
                 peers: Optional[List[str]] = None, listen_host: str = "0.0.0.0",
                 listen_port: Optional[int] = None, on_event: Optional[EventCallback] = None,
                 collect_txs: bool = True, collect_blocks: bool = True, start_height: int = 0,
                 connect_timeout: float = 10.0, track_headers: bool = False,
                 headers_file: Optional[str] = None):
        self.net = get_network(network)
        self.chain: Optional[HeaderChain] = HeaderChain(self.net) if track_headers else None
        self.headers_file = headers_file if self.chain is not None else None
        self._saved_height = 0
        self._saver: Optional[asyncio.Task] = None
        self._save_lock = asyncio.Lock()
        self.headers_loaded = 0
        self.headers_loading: Optional[Dict[str, int]] = None
        self.max_outbound, self.max_inbound = max(0, max_outbound), max(0, max_inbound)
        self.fixed_peers = list(peers or [])
        self.listen_host, self.listen_port = listen_host, listen_port
        self.on_event = on_event
        self.collect_txs, self.collect_blocks = collect_txs, collect_blocks
        self.start_height = start_height
        self.connect_timeout = connect_timeout
        self.pool = TxPool()
        self.stats: Dict[str, int] = {k: 0 for k in (
            "connections_out", "connections_in", "connect_failures", "protocol_errors", "internal_errors",
            "tx_received", "tx_rejected", "block_received", "block_rejected", "getdata_sent",
            "tx_served", "blocks_served", "tx_broadcast", "blocks_submitted", "ignored_messages",
            "addr_learned", "getheaders_sent", "headers_received", "headers_rejected", "headers_orphan",
            "headers_served", "block_orphans")}
        self._peers: Dict[str, PeerConnection] = {}
        self._known_addrs: List[Tuple[str, int]] = []
        self._banned: Dict[str, float] = {}
        self._tasks: set = set()
        self._server: Optional[asyncio.AbstractServer] = None
        self._manager: Optional[asyncio.Task] = None
        self._stop = asyncio.Event()
        self._my_nonces: set = set()
        self._seen_tx, self._seen_block = _Seen(), _Seen(10_000)
        self._outbound_tx: "OrderedDict[bytes, Tx]" = OrderedDict()
        self._outbound_blocks: "OrderedDict[bytes, BtcBlock]" = OrderedDict()
        self._served_tx: Dict[bytes, set] = {}
        self._served_block: Dict[bytes, set] = {}
        self._block_tried: Dict[bytes, set] = {}      # أقران تعذّر عليهم تسليم الكتلة (يمنع الدوران)

    def current_height(self) -> int:
        return self.chain.height if self.chain is not None else self.start_height

    # --- دورة الحياة ------------------------------------------------------
    async def _persist_headers(self) -> None:
        """حفظ إلحاقي خارج حلقة الشبكة (to_thread)؛ عند فشله (ملف مفقود/غير متطابق) حفظ كامل ذرّي."""
        if self.chain is None or not self.headers_file:
            return
        async with self._save_lock:
            try:
                plan = self.chain.prepare_increment(self._saved_height)
                if plan is None:
                    return
                try:
                    self._saved_height = await asyncio.to_thread(self.chain.write_increment, self.headers_file, plan)
                except OSError:
                    self._saved_height = await asyncio.to_thread(self.chain.save, self.headers_file)
            except Exception as e:                  # الحفظ لا يُسقط البوابة
                self.stats["internal_errors"] += 1
                logger.warning("headers save failed: %s", e)

    async def _saver_loop(self) -> None:
        while not self._stop.is_set():
            await asyncio.sleep(30)
            await self._persist_headers()

    async def start(self) -> None:
        self._stop.clear()
        if self.chain is not None and self.headers_file:
            def _prog(done: int, total: int) -> None:
                self.headers_loading = {"done": done, "total": total}
                logger.info("headers load: %d/%d re-verified", done, total)
            self.headers_loaded = await asyncio.to_thread(self.chain.load, self.headers_file, None, _prog)
            self._saved_height = self.chain.height
            self.headers_loading = None
            logger.info("headers loaded from disk: %d (height %d)", self.headers_loaded, self.chain.height)
            self._saver = asyncio.create_task(self._saver_loop())
        if self.listen_port is not None and self.max_inbound > 0:
            self._server = await asyncio.start_server(self._accept, self.listen_host, self.listen_port)
            sock = self._server.sockets[0].getsockname()
            self.listen_port = sock[1]
        self._manager = asyncio.create_task(self._manage())

    async def stop(self) -> None:
        self._stop.set()
        if self._saver:
            self._saver.cancel()
            await asyncio.gather(self._saver, return_exceptions=True)
            self._saver = None
        await self._persist_headers()
        if self._server:
            self._server.close()
            await self._server.wait_closed()
        if self._manager:
            self._manager.cancel()
        for t in list(self._tasks):
            t.cancel()
        await asyncio.gather(*self._tasks, *( [self._manager] if self._manager else []), return_exceptions=True)
        self._peers.clear()

    def _spawn(self, coro) -> asyncio.Task:
        t = asyncio.create_task(coro)
        self._tasks.add(t)
        t.add_done_callback(self._tasks.discard)
        return t

    async def _manage(self) -> None:
        backoff = 2.0
        while not self._stop.is_set():
            try:
                outbound = [p for p in self._peers.values() if not p.inbound]
                need = self.max_outbound - len(outbound)
                if need > 0:
                    candidates = await self._candidates(need * 3)
                    started = 0
                    for host, port in candidates:
                        key = f"{host}:{port}"
                        if key in self._peers or self._banned.get(host, 0) > time.time():
                            continue
                        self._spawn(self._connect(host, port))
                        started += 1
                        if started >= need:
                            break
                    backoff = 2.0 if started else min(backoff * 2, 60.0)
                await asyncio.wait_for(self._stop.wait(), timeout=max(5.0, backoff))
            except asyncio.TimeoutError:
                continue
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("btc manager error")
                await asyncio.sleep(5)

    async def _candidates(self, n: int) -> List[Tuple[int, int] | Tuple[str, int]]:
        out: List[Tuple[str, int]] = []
        for p in self.fixed_peers:
            host, _, port = p.rpartition(":")
            out.append((host or p, int(port) if host and port.isdigit() else self.net.port))
        pool = list(self._known_addrs)
        random.shuffle(pool)
        out += pool[:n]
        if len(out) < n and self.net.seeds:
            loop = asyncio.get_running_loop()
            for seed in random.sample(self.net.seeds, min(3, len(self.net.seeds))):
                try:
                    infos = await asyncio.wait_for(
                        loop.getaddrinfo(seed, self.net.port, family=2, type=1), 10.0)
                except Exception:
                    continue
                ips = list({i[4][0] for i in infos})
                random.shuffle(ips)
                out += [(ip, self.net.port) for ip in ips[:n]]
        return out

    async def _connect(self, host: str, port: int) -> None:
        key = f"{host}:{port}"
        try:
            reader, writer = await asyncio.wait_for(asyncio.open_connection(host, port), self.connect_timeout)
        except Exception:
            self.stats["connect_failures"] += 1
            self._banned[host] = time.time() + 120
            return
        peer = PeerConnection(self, reader, writer, inbound=False, addr=key)
        self._peers[key] = peer
        self.stats["connections_out"] += 1
        try:
            await peer.run()
        finally:
            self._peers.pop(key, None)
            if peer.misbehavior >= 100:
                self._banned[host] = time.time() + 24 * 3600
            elif not peer.ready and not peer.got_verack:
                self._banned[host] = time.time() + 300

    async def _accept(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        sock = writer.get_extra_info("peername") or ("?", 0)
        key = f"{sock[0]}:{sock[1]}"
        if sum(1 for p in self._peers.values() if p.inbound) >= self.max_inbound \
                or self._banned.get(sock[0], 0) > time.time():
            writer.close()
            return
        peer = PeerConnection(self, reader, writer, inbound=True, addr=key)
        self._peers[key] = peer
        self.stats["connections_in"] += 1
        try:
            await peer.run()
        finally:
            self._peers.pop(key, None)

    def _on_ready(self, peer: PeerConnection) -> None:
        logger.info("btc peer ready %s (%s, height=%s)", peer.addr,
                    peer.info.get("user_agent"), peer.info.get("start_height"))

    def _on_addr(self, payload: bytes, command: str) -> None:
        if command != "addr":
            return                         # addrv2 غير مُعلَن عنه من طرفنا
        try:
            r = Reader(payload)
            n = r.count(MAX_ADDR_ITEMS)
            for _ in range(n):
                r.read(4)
                r.read(8)
                ip = r.read(16)
                port = struct.unpack(">H", r.read(2))[0]
                if ip[:12] == b"\x00" * 10 + b"\xff\xff" and port and len(self._known_addrs) < 2_000:
                    a = ".".join(str(b) for b in ip[12:])
                    if (a, port) not in self._known_addrs and not a.startswith(("0.", "127.", "10.", "192.168.")):
                        self._known_addrs.append((a, port))
                        self.stats["addr_learned"] += 1
        except ParseError:
            pass

    async def _emit(self, kind: str, data: Dict[str, Any]) -> None:
        if not self.on_event:
            return
        try:
            res = self.on_event(kind, data)
            if asyncio.iscoroutine(res):
                await res
        except Exception:
            logger.exception("btc on_event callback failed")

    async def _release_requests(self, peer: PeerConnection, items) -> None:
        """طلبات لم يلبّها القرين (notfound أو انقطاع): تُلغى علامة «شوهد»، والكتلة تُطلب من قرين آخر."""
        if self._stop.is_set():
            return
        for base, h in items:
            if base == MSG_TX:
                self._seen_tx.discard(h)
                continue
            if base != MSG_BLOCK:
                continue
            self._seen_block.discard(h)
            tried = self._block_tried.setdefault(h, set())
            tried.add(peer.addr)
            other = next((p for p in self._ready_peers() if p.addr not in tried), None)
            if other is None:
                self._block_tried.pop(h, None)        # ينتظر إعلاناً جديداً
                continue
            self._seen_block.add(h)
            other.inflight.add((MSG_BLOCK, h))
            self.stats["getdata_sent"] += 1
            try:
                await other.send("getdata", build_inv([(MSG_WITNESS_BLOCK, h)]))
            except (ConnectionError, OSError):
                pass                                  # انقطاعه سيعيد تحرير الطلب

    # --- البث ----------------------------------------------------------------
    def _ready_peers(self) -> List[PeerConnection]:
        return [p for p in self._peers.values() if p.ready]

    async def broadcast_tx(self, raw_hex: str) -> Dict[str, Any]:
        """يتحقق بنيوياً من معاملة خام ثم يعلن عنها (inv) لكل الأقران الجاهزين. لا يتحقق من Script/UTXO."""
        try:
            tx = parse_tx(bytes.fromhex(raw_hex.strip()))
        except (ValueError, ParseError) as exc:
            return {"ok": False, "error": f"invalid_tx:{exc}"}
        why = check_tx_structure(tx)
        if why:
            return {"ok": False, "error": f"invalid_tx:{why}"}
        self._outbound_tx[tx.txid] = tx
        while len(self._outbound_tx) > 1_000:
            self._outbound_tx.popitem(last=False)
        self._seen_tx.add(tx.txid)
        peers = [p for p in self._ready_peers() if p.relay_txs]
        inv = build_inv([(MSG_TX, tx.txid)])
        sent = await self._send_all(peers, "inv", inv)
        self.stats["tx_broadcast"] += 1
        return {"ok": True, "txid": tx.txid_hex, "announced_to": sent, "ready_peers": len(peers),
                "note": "announced_not_confirmed; peers fetch via getdata, see tx_served in status()"}

    async def submit_block(self, raw_hex: str) -> Dict[str, Any]:
        """يتحقق (PoW + Merkle + بنية) من كتلة خام ثم يعلن عنها: headers لمن طلبها وإلا inv. لا مسح UTXO/Script."""
        try:
            block = parse_block(bytes.fromhex(raw_hex.strip()))
        except (ValueError, ParseError) as exc:
            return {"ok": False, "error": f"invalid_block:{exc}"}
        why = check_block(block, self.net)
        if why:
            return {"ok": False, "error": f"invalid_block:{why}", "hash": block.hash_hex()}
        chain_info: Dict[str, Any] = {}
        if self.chain is not None:
            err, status = self.chain.add_header(block.header)
            if err:
                return {"ok": False, "error": f"invalid_block:{err}", "hash": block.hash_hex()}
            chain_info = {"chain_status": status, "chain_height": self.chain.height_of(block.hash())}
        h = block.hash()
        self._outbound_blocks[h] = block
        while len(self._outbound_blocks) > 8:
            self._outbound_blocks.popitem(last=False)
        self._seen_block.add(h)
        peers = self._ready_peers()
        hdr_msg = encode_varint(1) + block.header + b"\x00"
        sent = 0
        for p in peers:
            try:
                if p.wants_headers:
                    await p.send("headers", hdr_msg)
                else:
                    await p.send("inv", build_inv([(MSG_BLOCK, h)]))
                sent += 1
            except Exception:
                continue
        self.stats["blocks_submitted"] += 1
        return {"ok": True, "hash": block.hash_hex(), "announced_to": sent, "ready_peers": len(peers), **chain_info,
                "note": "announced_not_accepted; a peer must fetch it and fully validate (real PoW at network difficulty)"}

    @staticmethod
    async def _send_all(peers: List[PeerConnection], command: str, payload: bytes) -> int:
        results = await asyncio.gather(*(p.send(command, payload) for p in peers), return_exceptions=True)
        return sum(1 for r in results if not isinstance(r, BaseException))

    # --- الحالة ---------------------------------------------------------------
    def status(self) -> Dict[str, Any]:
        peers = [{"addr": p.addr, "inbound": p.inbound, "ready": p.ready,
                  "user_agent": p.info.get("user_agent"), "start_height": p.info.get("start_height")}
                 for p in self._peers.values()]
        return {"network": self.net.name, "listen_port": self.listen_port,
                "peers_ready": sum(1 for p in peers if p["ready"]), "peers": peers,
                "mempool_txs": len(self.pool), "mempool_bytes": self.pool.size_bytes,
                "served_tx": {h[::-1].hex(): len(v) for h, v in self._served_tx.items()},
                "served_blocks": {h[::-1].hex(): len(v) for h, v in self._served_block.items()},
                "stats": dict(self.stats),
                "header_chain": None if self.chain is None else {
                    "height": self.chain.height, "tip": self.chain.tip_hash[::-1].hex(),
                    "chainwork": f"{self.chain.chainwork:064x}", "loaded_from_disk": self.headers_loaded, "loading": self.headers_loading,
                    "persisted_height": self._saved_height if self.headers_file else None, **self.chain.stats},
                "verification_level": ("header_chain+pow+merkle (no Script/UTXO; not a full validating node)"
                                       if self.chain is not None else
                                       "structure+pow_only (not a full validating node)")}


def btc_p2p_enabled(cli_override: Optional[bool] = None, env_value: Optional[str] = None) -> bool:
    """معطّلة افتراضياً: الاتصال بشبكة Bitcoin الحقيقية قرار صريح."""
    if cli_override is not None:
        return bool(cli_override)
    return str(env_value or "").strip().lower() in {"1", "true", "yes", "on"}


def gateway_from_env(on_event: Optional[EventCallback] = None) -> BitcoinGateway:
    peers = [p.strip() for p in os.getenv("NSM_BTC_PEERS", "").split(",") if p.strip()]
    listen = os.getenv("NSM_BTC_LISTEN_PORT", "").strip()
    return BitcoinGateway(
        os.getenv("NSM_BTC_NETWORK", "mainnet"),
        max_outbound=int(os.getenv("NSM_BTC_MAX_OUTBOUND", "8")),
        peers=peers, listen_port=int(listen) if listen.isdigit() else None, on_event=on_event,
        track_headers=os.getenv("NSM_BTC_HEADERS", "").strip().lower() in {"1", "true", "yes", "on"},
        headers_file=os.getenv("NSM_BTC_HEADERS_FILE", "").strip() or None)
