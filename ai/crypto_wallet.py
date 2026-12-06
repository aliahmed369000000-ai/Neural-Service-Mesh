# -*- coding: utf-8 -*-
"""
ai/crypto_wallet.py — محفظة متعددة الشبكات للعقدة (EVM + Bitcoin)
================================================================
يشغّلها **المالك** (CLI أو واجهة محلية محمية بتوكن)، ولا تُربط بمحرّك الاستقلالية الذاتية
(ai/apex_autonomy.py يُبقي real_crypto_wallets=False لمحاكاة DAO وهذه الوحدة لا تمسّه) ولا
بمسار مهام الشبكة بين العقد (peer-to-peer): لا مهمة عن بُعد تستطيع تحريك أموال.

الشبكات (قابلة للتوسعة بمحوّل جديد):
  • EVM: Ethereum / Polygon / BSC / Base / Arbitrum / Optimism / Avalanche + شبكاتها التجريبية —
    العملة الأصلية وتوكنات ERC-20 (عنوان العقد صريح ويُتحقق من symbol/decimals على السلسلة).
  • Bitcoin (P2WPKH / BIP84): mainnet وtestnet عبر واجهة mempool.space.
  لا Solana/XRP/swap بعد؛ كلٌ منها محوّل مستقل يُضاف لاحقاً.

حواجز الأمان (كلها قبل أي بث):
  • الافتراضي dry_run=True: يبني الخطة (الرسوم، الرصيد، الحدود) دون توقيع أو بث.
  • mainnet مغلق افتراضياً: NSM_WALLET_ALLOW_MAINNET=1 + العنوان ضمن NSM_WALLET_ALLOWLIST +
    عبارة تأكيد حرفية: «CONFIRM <net> <amount> <symbol> TO <address>» (تظهر في نتيجة dry-run).
  • حد لكل معاملة وحد يومي وسقف رسوم (قابلة للضبط بالبيئة)، ودفتر محلي وسجل تدقيق بلا مفاتيح.
  • المفتاح من NSM_WALLET_MNEMONIC أو ملف NSM_WALLET_KEY_FILE (بصلاحية 600)؛ لا يُطبع ولا يُسجَّل.
  • EVM: يُتحقق أن chain_id للـRPC يطابق المتوقع (يمنع RPC خاطئ/خبيث)، والمبالغ Decimal لا float.
  • العناوين تُتحقق (checksum لـEVM، شبكة/صيغة لـBitcoin)، والعنوان الصفري مرفوض.
التأكيد النصي حاجز ضد الخطأ والإرسال الآلي، وليس مصادقة؛ المصادقة هي حيازة المفتاح والتوكن المحلي.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

logger = logging.getLogger("CryptoWallet")

ZERO_ADDR = "0x" + "0" * 40
_HEX_KEY = re.compile(r"^(0x)?[0-9a-fA-F]{64}$")
_LOCK = threading.Lock()

# عنوان استلام العقدة (عام، للاستلام فقط): لا يمنح المحفظة صلاحية إنفاق منه ولا يدخل في قائمة السماح
# NSM_WALLET_ALLOWLIST ولا يغيّر أي حاجز إرسال. يُتجاوز لكل شبكة بـNSM_RECEIVE_ADDRESS_<NET>
# (مثل NSM_RECEIVE_ADDRESS_BITCOIN)؛ قيمة تجاوز غير صالحة تُرفض ولا يُرجَع بصمت إلى الافتراضي.
DEFAULT_RECEIVE_ADDRESSES: Dict[str, str] = {
    "bitcoin": "bc1q07a4jkdkx3k0af2z58htv3tml6cvh4c5cjtc8x",
}


class WalletError(Exception):
    """خطأ متوقع بمعنى واضح للمستخدم (لا تحوي رسالته أسراراً أبداً)."""


@dataclass(frozen=True)
class Network:
    id: str
    kind: str                      # "evm" | "btc"
    name: str
    symbol: str
    decimals: int
    testnet: bool
    chain_id: int = 0              # EVM
    rpc: str = ""                  # RPC عام افتراضي — يُستبدل بـNSM_RPC_<ID> (ويُنصح بمزوّد خاص للإنتاج)
    explorer_tx: str = ""
    btc_net: str = ""              # "main" | "test" (مفاتيح embit)
    api: str = ""                  # قاعدة واجهة mempool.space


def _evm(id_, name, sym, chain_id, rpc, explorer, testnet):
    return Network(id_, "evm", name, sym, 18, testnet, chain_id=chain_id, rpc=rpc, explorer_tx=explorer)


# عناوين RPC عامة معروفة وقت الكتابة ولم تُختبر من بيئة التطوير (محجوبة): يُتحقق من chain_id عند أول اتصال،
# وتُستبدل بـNSM_RPC_<ID> عند الحاجة. الشبكات التجريبية أولاً لأنها الافتراضية في كل أمر.
NETWORKS: Dict[str, Network] = {n.id: n for n in (
    _evm("sepolia", "Ethereum Sepolia", "ETH", 11155111, "https://ethereum-sepolia-rpc.publicnode.com",
         "https://sepolia.etherscan.io/tx/", True),
    _evm("polygon-amoy", "Polygon Amoy", "POL", 80002, "https://rpc-amoy.polygon.technology",
         "https://amoy.polygonscan.com/tx/", True),
    _evm("bsc-testnet", "BSC Testnet", "tBNB", 97, "https://data-seed-prebsc-1-s1.binance.org:8545",
         "https://testnet.bscscan.com/tx/", True),
    _evm("base-sepolia", "Base Sepolia", "ETH", 84532, "https://sepolia.base.org",
         "https://sepolia.basescan.org/tx/", True),
    _evm("arbitrum-sepolia", "Arbitrum Sepolia", "ETH", 421614, "https://sepolia-rollup.arbitrum.io/rpc",
         "https://sepolia.arbiscan.io/tx/", True),
    Network("bitcoin-testnet", "btc", "Bitcoin Testnet", "tBTC", 8, True, btc_net="test",
            api="https://mempool.space/testnet4/api", explorer_tx="https://mempool.space/testnet4/tx/"),
    _evm("ethereum", "Ethereum", "ETH", 1, "https://ethereum-rpc.publicnode.com", "https://etherscan.io/tx/", False),
    _evm("polygon", "Polygon", "POL", 137, "https://polygon-bor-rpc.publicnode.com", "https://polygonscan.com/tx/", False),
    _evm("bsc", "BNB Smart Chain", "BNB", 56, "https://bsc-dataseed.binance.org", "https://bscscan.com/tx/", False),
    _evm("base", "Base", "ETH", 8453, "https://mainnet.base.org", "https://basescan.org/tx/", False),
    _evm("arbitrum", "Arbitrum One", "ETH", 42161, "https://arb1.arbitrum.io/rpc", "https://arbiscan.io/tx/", False),
    _evm("optimism", "Optimism", "ETH", 10, "https://mainnet.optimism.io", "https://optimistic.etherscan.io/tx/", False),
    _evm("avalanche", "Avalanche C-Chain", "AVAX", 43114, "https://api.avax.network/ext/bc/C/rpc",
         "https://snowtrace.io/tx/", False),
    Network("bitcoin", "btc", "Bitcoin", "BTC", 8, False, btc_net="main", api="https://mempool.space/api",
            explorer_tx="https://mempool.space/tx/"),
)}

ERC20_ABI = [
    {"constant": True, "inputs": [{"name": "o", "type": "address"}], "name": "balanceOf",
     "outputs": [{"name": "", "type": "uint256"}], "type": "function"},
    {"constant": True, "inputs": [], "name": "decimals", "outputs": [{"name": "", "type": "uint8"}], "type": "function"},
    {"constant": True, "inputs": [], "name": "symbol", "outputs": [{"name": "", "type": "string"}], "type": "function"},
    {"constant": False, "inputs": [{"name": "to", "type": "address"}, {"name": "v", "type": "uint256"}],
     "name": "transfer", "outputs": [{"name": "", "type": "bool"}], "type": "function"},
]


# ───────────────────────── أدوات عامة ─────────────────────────
def parse_amount(value: Any, decimals: int) -> Decimal:
    """مبلغ موجب بدقة لا تتجاوز decimals؛ يرفض float والأس العلمي والصفر."""
    if isinstance(value, float):
        raise WalletError("amount_must_be_string_or_decimal")
    text = str(value).strip()
    if not re.fullmatch(r"[0-9]+(\.[0-9]+)?", text):      # لا أس علمي ولا إشارة ولا أرقام غير لاتينية
        raise WalletError("invalid_amount")
    try:
        d = Decimal(text)
    except (InvalidOperation, ValueError):
        raise WalletError("invalid_amount")
    if not d.is_finite() or d <= 0:
        raise WalletError("amount_must_be_positive")
    if d.as_tuple().exponent < -decimals:
        raise WalletError(f"amount_has_more_than_{decimals}_decimals")
    return d


def to_units(amount: Decimal, decimals: int) -> int:
    """تحويل دقيق بالأعداد الصحيحة (لا يعتمد على دقة سياق Decimal العامة ولا يقرّب أبداً)."""
    sign, digits, exp = amount.as_tuple()
    if sign or exp + decimals < 0:
        raise WalletError("amount_not_representable")
    return int("".join(map(str, digits)) or "0") * 10 ** (exp + decimals)


def from_units(units: int, decimals: int) -> Decimal:
    return Decimal((0, tuple(int(c) for c in str(int(units))), -decimals))


def fmt(d: Decimal) -> str:
    s = format(d, "f")
    return s.rstrip("0").rstrip(".") if "." in s else s


def confirm_phrase(net: Network, amount: Decimal, symbol: str, to: str) -> str:
    return f"CONFIRM {net.id} {fmt(amount)} {symbol} TO {to.lower()}"


def _env_decimal(name: str, default: str) -> Decimal:
    raw = os.getenv(name, "").strip()
    try:
        return Decimal(raw) if raw else Decimal(default)
    except InvalidOperation:
        raise WalletError(f"invalid_env_{name}")


def policy(net: Network, symbol: str, is_token: bool) -> Dict[str, Decimal]:
    """حد المعاملة والحد اليومي وسقف الرسوم (بوحدات العملة)؛ المتغيرات NSM_WALLET_*_<NET> تتجاوز الافتراضي."""
    key = net.id.upper().replace("-", "_")
    # الوحدات مختلفة: سقف العملة الأصلية بوحدتها وسقف التوكن بوحدة التوكن. مفتاح واحد للاثنين كان يجعل رفع
    # NSM_WALLET_MAX_PER_TX_ETHEREUM=100 لإرسال 100 USDC يسمح أيضاً بـ100 ETH؛ فمفتاح التوكن يحمل رمزه.
    amt_key = f"{key}_{re.sub(r'[^A-Z0-9]', '_', str(symbol).upper())}" if is_token else key
    if net.testnet:
        per_tx, fee = ("1000" if is_token else ("0.1" if net.kind == "btc" else "10")), ("0.01" if net.kind == "btc" else "1")
        mult = 10
    else:
        per_tx, fee = ("25" if is_token else ("0.0005" if net.kind == "btc" else "0.01")), ("0.0005" if net.kind == "btc" else "0.01")
        mult = 3
    per = _env_decimal(f"NSM_WALLET_MAX_PER_TX_{amt_key}", per_tx)
    daily = _env_decimal(f"NSM_WALLET_DAILY_MAX_{amt_key}", str(per * mult))
    return {"per_tx": per, "daily": daily, "max_fee": _env_decimal(f"NSM_WALLET_MAX_FEE_{key}", fee)}


def load_secret() -> Tuple[str, str]:
    """('mnemonic'|'evm_key', القيمة) من ملف NSM_WALLET_KEY_FILE (600) أو NSM_WALLET_MNEMONIC."""
    path = os.getenv("NSM_WALLET_KEY_FILE", "").strip()
    if path:
        p = Path(path).expanduser()
        if not p.is_file():
            raise WalletError("key_file_not_found")
        if os.name == "posix" and (p.stat().st_mode & 0o077):
            raise WalletError("key_file_permissions_too_open (chmod 600)")
        raw = p.read_text(encoding="utf-8").strip()
    else:
        raw = os.getenv("NSM_WALLET_MNEMONIC", "").strip()
    if not raw:
        raise WalletError("no_wallet_secret (NSM_WALLET_KEY_FILE أو NSM_WALLET_MNEMONIC)")
    if _HEX_KEY.match(raw):
        return "evm_key", raw if raw.startswith("0x") else "0x" + raw
    words = raw.split()
    if len(words) in (12, 15, 18, 21, 24):
        from embit import bip39
        if not bip39.mnemonic_is_valid(" ".join(words)):
            raise WalletError("invalid_mnemonic_checksum")
        return "mnemonic", " ".join(words)
    raise WalletError("unrecognized_secret_format")


def new_mnemonic() -> str:
    from embit import bip39
    import secrets
    return bip39.mnemonic_from_bytes(secrets.token_bytes(32))   # 24 كلمة


def _write_secret_file(path: str, mnemonic: str) -> None:
    p = Path(path).expanduser()
    if p.exists():
        raise WalletError("refusing_to_overwrite_existing_file")
    p.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(p), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(mnemonic + "\n")


# ───────────────────────── الدفتر والتدقيق ─────────────────────────
class _State:
    def __init__(self, directory: Optional[str] = None):
        d = directory or os.getenv("NSM_WALLET_DIR", "") or str(Path.home() / ".nsm_wallet")
        self.dir = Path(d).expanduser()
        self.dir.mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(self.dir, 0o700)
        except OSError:
            pass
        self.ledger_path = self.dir / "ledger.json"
        self.audit_path = self.dir / "audit.jsonl"

    def _rows(self) -> List[Dict[str, Any]]:
        """غياب الملف = لا سجلات. وجوده وتعذّر قراءته يرفض الإرسال: القراءة كـ«فارغ» كانت تصفّر الحد اليومي
        وتمحو التاريخ عند أول تلف (فشل مفتوح)."""
        if not self.ledger_path.exists():
            return []
        try:
            rows = json.loads(self.ledger_path.read_text(encoding="utf-8"))
            if not isinstance(rows, list):
                raise ValueError("not a list")
            return rows
        except Exception:
            raise WalletError("ledger_unreadable (أصلح أو انقل ledger.json يدوياً؛ لن يُرسَل شيء قبل ذلك)")

    def spent_24h(self, net_id: str, symbol: str) -> Decimal:
        rows = self._rows()
        cutoff = time.time() - 86400
        return sum((Decimal(r["amount"]) for r in rows
                    if r["net"] == net_id and r["symbol"] == symbol and r["ts"] >= cutoff), Decimal(0))

    def record(self, net_id: str, symbol: str, amount: Decimal) -> None:
        rows = self._rows()
        cutoff = time.time() - 7 * 86400
        rows = [r for r in rows if r["ts"] >= cutoff]
        rows.append({"ts": time.time(), "net": net_id, "symbol": symbol, "amount": fmt(amount)})
        tmp = self.ledger_path.with_name(self.ledger_path.name + ".tmp")
        tmp.write_text(json.dumps(rows), encoding="utf-8")
        os.replace(tmp, self.ledger_path)     # ذرّي: انقطاع أثناء الكتابة لا يترك دفتراً نصف مكتوب

    def audit(self, event: Dict[str, Any]) -> None:
        event = {"ts": time.time(), **event}
        with self.audit_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(event, ensure_ascii=False) + "\n")


# ───────────────────────── محوّل EVM ─────────────────────────
class EvmAdapter:
    def __init__(self, net: Network, w3: Any = None):
        self.net = net
        self._w3 = w3
        self._verified = False          # chain_id يُتحقق عند أول استخدام حتى مع w3 مُمرَّر

    @property
    def w3(self) -> Any:
        if self._w3 is None:
            from web3 import Web3
            url = os.getenv(f"NSM_RPC_{self.net.id.upper().replace('-', '_')}", "").strip() or self.net.rpc
            self._w3 = Web3(Web3.HTTPProvider(url, request_kwargs={"timeout": 20}))
        if not self._verified:
            try:
                got = int(self._w3.eth.chain_id)
            except Exception as exc:
                raise WalletError(f"rpc_unreachable:{type(exc).__name__}")
            if got != self.net.chain_id:
                raise WalletError(f"rpc_chain_id_mismatch (expected {self.net.chain_id}, got {got})")
            self._verified = True
        return self._w3

    def validate_address(self, addr: str) -> str:
        from web3 import Web3
        if not isinstance(addr, str) or not Web3.is_address(addr):
            raise WalletError("invalid_evm_address")
        if addr != addr.lower() and addr != addr.upper().replace("0X", "0x") and not Web3.is_checksum_address(addr):
            raise WalletError("bad_address_checksum")
        if addr.lower() == ZERO_ADDR:
            raise WalletError("zero_address_refused")
        return Web3.to_checksum_address(addr)

    def derive(self, secret: Tuple[str, str]) -> Tuple[str, bytes]:
        from eth_account import Account
        kind, value = secret
        if kind == "mnemonic":
            Account.enable_unaudited_hdwallet_features()
            acct = Account.from_mnemonic(value, account_path="m/44'/60'/0'/0/0")
        else:
            acct = Account.from_key(value)
        return acct.address, bytes(acct.key)

    def _token(self, token_addr: str) -> Tuple[Any, str, int]:
        contract = self.w3.eth.contract(address=self.validate_address(token_addr), abi=ERC20_ABI)
        try:
            return contract, str(contract.functions.symbol().call()), int(contract.functions.decimals().call())
        except Exception as exc:
            raise WalletError(f"not_an_erc20_contract:{type(exc).__name__}")

    def balance(self, address: str, token: Optional[str] = None) -> Dict[str, Any]:
        if token:
            contract, sym, dec = self._token(token)
            raw = int(contract.functions.balanceOf(address).call())
            return {"symbol": sym, "decimals": dec, "raw": raw, "balance": fmt(from_units(raw, dec)), "token": token}
        raw = int(self.w3.eth.get_balance(address))
        return {"symbol": self.net.symbol, "decimals": 18, "raw": raw, "balance": fmt(from_units(raw, 18))}

    def build(self, sender: str, to: str, amount: Decimal, token: Optional[str]) -> Dict[str, Any]:
        w3 = self.w3
        to = self.validate_address(to)
        tx: Dict[str, Any]
        if token:
            contract, sym, dec = self._token(token)
            if -amount.as_tuple().exponent > dec:
                raise WalletError(f"amount_has_more_than_{dec}_decimals")
            units = to_units(amount, dec)
            have = int(contract.functions.balanceOf(sender).call())
            if have < units:
                raise WalletError(f"insufficient_token_balance (have {fmt(from_units(have, dec))} {sym})")
            tx_base = {"from": sender, "chainId": self.net.chain_id, "nonce": w3.eth.get_transaction_count(sender, "pending")}
            symbol, decimals = sym, dec
            token_ok = True
            try:
                tx = contract.functions.transfer(to, units).build_transaction(tx_base)
            except Exception as exc:
                raise WalletError(f"token_transfer_would_revert:{type(exc).__name__}")
            tx.pop("gas", None)
            tx_value_units = 0
        else:
            units, symbol, decimals, token_ok = to_units(amount, 18), self.net.symbol, 18, True
            tx = {"to": to, "value": units, "chainId": self.net.chain_id,
                  "nonce": w3.eth.get_transaction_count(sender, "pending")}
            tx_value_units = units
        base = w3.eth.get_block("latest").get("baseFeePerGas")
        if base is not None:
            try:
                prio = int(w3.eth.max_priority_fee)
            except Exception:
                prio = 10 ** 9
            tx.update({"type": 2, "maxPriorityFeePerGas": prio, "maxFeePerGas": 2 * int(base) + prio})
            tx.pop("gasPrice", None)
        else:
            tx.update({"gasPrice": int(w3.eth.gas_price)})
        native = int(w3.eth.get_balance(sender))
        if not token and native < tx_value_units:
            est = 21000                    # الرصيد دون المبلغ: لا معنى لتقدير العقدة؛ تُعاد خطة بمشكلة رصيد
        else:
            # تقدير بلا حقول الرسوم، وإلا فرضت العقدة تغطية value+gas*fee فتنهار الخطة بدل أن تُبلِّغ الرصيد
            probe = {k: v for k, v in tx.items() if k in ("to", "value", "data")} | {"from": sender}
            try:
                est = int(w3.eth.estimate_gas(probe))
            except Exception as exc:
                raise WalletError(f"gas_estimation_failed:{type(exc).__name__} (المعاملة ستفشل على السلسلة)")
        tx["gas"] = max(21000, int(est * 1.2))
        tx.pop("from", None)
        fee_units = tx["gas"] * int(tx.get("maxFeePerGas") or tx["gasPrice"])
        return {"tx": tx, "units": units, "symbol": symbol, "decimals": decimals, "to": to,
                "fee": from_units(fee_units, 18), "fee_symbol": self.net.symbol,
                "balance_ok": token_ok and native >= tx_value_units + fee_units,
                "token_balance_ok": token_ok, "native_for_fee_ok": native >= tx_value_units + fee_units}

    def sign_and_send(self, plan: Dict[str, Any], key: bytes) -> str:
        from eth_account import Account
        signed = Account.sign_transaction(plan["tx"], key)
        return "0x" + bytes(self.w3.eth.send_raw_transaction(signed.raw_transaction)).hex().removeprefix("0x")


# ───────────────────────── محوّل Bitcoin (P2WPKH) ─────────────────────────
DUST_SATS = 546
VBYTES_IN, VBYTES_OUT, VBYTES_OVERHEAD = 68, 31, 11


def _http(url: str, data: Optional[bytes] = None, timeout: int = 20) -> bytes:
    req = urllib.request.Request(url, data=data, headers={"User-Agent": "nsm-wallet/1"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:      # noqa: S310 (واجهات https ثابتة)
            return r.read()
    except urllib.error.HTTPError as exc:
        raise WalletError(f"api_http_{exc.code}:{exc.read()[:120].decode('utf-8', 'replace')}")
    except Exception as exc:
        raise WalletError(f"api_unreachable:{type(exc).__name__}")


class BtcAdapter:
    def __init__(self, net: Network, http: Optional[Callable[..., bytes]] = None):
        self.net = net
        self.http = http or _http
        self.api = os.getenv(f"NSM_API_{net.id.upper().replace('-', '_')}", "").strip() or net.api

    def _embit_net(self) -> Dict[str, Any]:
        from embit.networks import NETWORKS as EN
        return EN[self.net.btc_net]

    def _key(self, secret: Tuple[str, str]) -> Any:
        if secret[0] != "mnemonic":
            raise WalletError("bitcoin_requires_mnemonic_secret")
        from embit import bip32, bip39
        root = bip32.HDKey.from_seed(bip39.mnemonic_to_seed(secret[1]), version=self._embit_net()["xprv"])
        coin = "0h" if self.net.btc_net == "main" else "1h"
        return root.derive(f"m/84h/{coin}/0h/0/0")

    def derive(self, secret: Tuple[str, str]) -> Tuple[str, Any]:
        from embit import script
        k = self._key(secret)
        return script.p2wpkh(k.key.get_public_key()).address(self._embit_net()), k

    def validate_address(self, addr: str) -> str:
        from embit import script
        if not isinstance(addr, str):
            raise WalletError("invalid_btc_address")
        main = self.net.btc_net == "main"
        ok_prefix = addr.startswith(("bc1", "1", "3")) if main else addr.startswith(("tb1", "m", "n", "2"))
        if not ok_prefix:
            raise WalletError("btc_address_wrong_network")
        try:
            script.address_to_scriptpubkey(addr)
        except Exception:
            raise WalletError("invalid_btc_address")
        return addr

    def utxos(self, address: str) -> List[Dict[str, Any]]:
        rows = json.loads(self.http(f"{self.api}/address/{address}/utxo"))
        return [u for u in rows if (u.get("status") or {}).get("confirmed")]

    def balance(self, address: str, token: Optional[str] = None) -> Dict[str, Any]:
        if token:
            raise WalletError("bitcoin_has_no_tokens")
        raw = sum(int(u["value"]) for u in self.utxos(address))
        return {"symbol": self.net.symbol, "decimals": 8, "raw": raw, "balance": fmt(from_units(raw, 8))}

    def feerate(self) -> int:
        try:
            return max(1, int(json.loads(self.http(f"{self.api}/v1/fees/recommended"))["halfHourFee"]))
        except WalletError:
            raise
        except Exception:
            raise WalletError("fee_estimation_failed")

    def build(self, sender: str, to: str, amount: Decimal, token: Optional[str],
              feerate: Optional[int] = None) -> Dict[str, Any]:
        if token:
            raise WalletError("bitcoin_has_no_tokens")
        to = self.validate_address(to)
        sats = to_units(amount, 8)
        if sats < DUST_SATS:
            raise WalletError(f"amount_below_dust_limit_{DUST_SATS}_sats")
        rate = feerate or self.feerate()
        pool = sorted(self.utxos(sender), key=lambda u: -int(u["value"]))
        chosen: List[Dict[str, Any]] = []
        total = 0
        fee = 0
        for u in pool:
            chosen.append(u)
            total += int(u["value"])
            fee = (VBYTES_OVERHEAD + VBYTES_IN * len(chosen) + VBYTES_OUT * 2) * rate
            if total >= sats + fee:
                break
        change = total - sats - fee
        if change < 0:
            return {"units": sats, "symbol": self.net.symbol, "decimals": 8, "to": to, "inputs": chosen,
                    "fee": from_units(fee, 8), "fee_symbol": self.net.symbol, "balance_ok": False,
                    "feerate": rate, "change": 0}
        outputs = [(to, sats)]
        if change >= DUST_SATS:
            outputs.append((sender, change))
        else:                                   # غبار: يُضاف للرسوم بدل ناتج غير قابل للإنفاق
            fee += change
            change = 0
        return {"units": sats, "symbol": self.net.symbol, "decimals": 8, "to": to, "inputs": chosen,
                "outputs": outputs, "fee": from_units(fee, 8), "fee_symbol": self.net.symbol,
                "balance_ok": True, "feerate": rate, "change": change}

    def sign_and_send(self, plan: Dict[str, Any], hd_key: Any) -> str:
        from embit import script
        from embit.script import Witness
        from embit.transaction import Transaction, TransactionInput, TransactionOutput
        pub = hd_key.key.get_public_key()
        own = script.p2wpkh(pub)
        code = script.p2pkh_from_p2wpkh(own)
        vin = [TransactionInput(bytes.fromhex(u["txid"]), int(u["vout"]), sequence=0xFFFFFFFD) for u in plan["inputs"]]
        vout = [TransactionOutput(int(v), script.address_to_scriptpubkey(a)) for a, v in plan["outputs"]]
        tx = Transaction(vin=vin, vout=vout)
        for i, u in enumerate(plan["inputs"]):
            sig = hd_key.key.sign(tx.sighash_segwit(i, code, int(u["value"])))
            tx.vin[i].witness = Witness([sig.serialize() + b"\x01", pub.sec()])
        raw = tx.serialize().hex()
        txid = self.http(f"{self.api}/tx", data=raw.encode()).decode().strip()
        if not re.fullmatch(r"[0-9a-f]{64}", txid):
            raise WalletError("broadcast_rejected")
        return txid


# ───────────────────────── المحفظة ─────────────────────────
class Wallet:
    def __init__(self, secret: Optional[Tuple[str, str]] = None, *, state_dir: Optional[str] = None,
                 adapters: Optional[Dict[str, Any]] = None, networks: Optional[Dict[str, Network]] = None):
        self._secret = secret
        self.state = _State(state_dir)
        self.networks = networks or NETWORKS
        self._adapters: Dict[str, Any] = dict(adapters or {})

    def __repr__(self) -> str:                      # لا أسرار في أي تمثيل نصي
        return "<Wallet secret=redacted>"

    def _sec(self) -> Tuple[str, str]:
        if self._secret is None:
            self._secret = load_secret()
        return self._secret

    def _net(self, net_id: str) -> Network:
        if net_id not in self.networks:
            raise WalletError(f"unknown_network (المتاح: {', '.join(self.networks)})")
        return self.networks[net_id]

    def adapter(self, net_id: str) -> Any:
        net = self._net(net_id)
        if net_id not in self._adapters:
            self._adapters[net_id] = EvmAdapter(net) if net.kind == "evm" else BtcAdapter(net)
        return self._adapters[net_id]

    def address(self, net_id: str) -> str:
        return self.adapter(net_id).derive(self._sec())[0]

    def receive_address(self, net_id: str) -> Dict[str, Any]:
        """عنوان استلام العقدة على هذه الشبكة، دون أي مفتاح (يعمل على عقدة استلام فقط).

        الأولوية: NSM_RECEIVE_ADDRESS_<NET> ← الافتراضي في DEFAULT_RECEIVE_ADDRESSES ← عنوان المحفظة
        المشتق (يحتاج سرّاً). العنوان المضبوط يُتحقق (checksum/شبكة) ويفشل مغلقاً إن كان تالفاً أو من
        شبكة أخرى. spendable_by_wallet: هل يطابق عنوان المحفظة المشتق (True/False)، أو None إن لم يتوفر
        سر للمقارنة؛ False يعني أن المحفظة تستلم فقط ولا تستطيع الإنفاق منه.
        """
        net = self._net(net_id)
        ad = self.adapter(net_id)
        env_name = f"NSM_RECEIVE_ADDRESS_{net.id.upper().replace('-', '_')}"
        configured = os.getenv(env_name, "").strip()
        raw, source = (configured, "env") if configured else (DEFAULT_RECEIVE_ADDRESSES.get(net_id, ""), "default")
        if not raw:
            return {"network": net_id, "address": self.address(net_id), "source": "derived",
                    "spendable_by_wallet": True}
        try:
            addr = ad.validate_address(raw)
        except WalletError:
            raise WalletError(f"invalid_receive_address ({env_name if configured else 'DEFAULT_RECEIVE_ADDRESSES'})")
        try:
            spendable: Optional[bool] = self.address(net_id) == addr
        except Exception:                                  # لا سر مضبوط: استلام فقط، لا مقارنة
            spendable = None
        return {"network": net_id, "address": addr, "source": source, "spendable_by_wallet": spendable}

    def receive_balance(self, net_id: str, token: Optional[str] = None) -> Dict[str, Any]:
        """رصيد عنوان الاستلام (قراءة فقط، بلا مفتاح)."""
        info = self.receive_address(net_id)
        out = self.adapter(net_id).balance(info["address"], token)
        return {**info, **{k: v for k, v in out.items() if k != "raw"}}

    def balance(self, net_id: str, token: Optional[str] = None) -> Dict[str, Any]:
        out = self.adapter(net_id).balance(self.address(net_id), token)
        return {"network": net_id, "address": self.address(net_id), **{k: v for k, v in out.items() if k != "raw"}}

    def transfer(self, net_id: str, to: str, amount: Any, token: Optional[str] = None, *,
                 dry_run: bool = True, confirm: str = "", wait: int = 0) -> Dict[str, Any]:
        if dry_run:
            return self._transfer(net_id, to, amount, token, dry_run=True, confirm=confirm, wait=wait)
        # الإرسال الفعلي يُسلسَل كاملاً (nonce ← فحص الحدود ← بث ← تسجيل): الواجهة تنفّذ كل طلب في خيط
        # (asyncio.to_thread)، وفحص الحد اليومي خارج القفل كان يسمح لمعاملتين متزامنتين بتجاوزه معاً.
        with _LOCK:
            return self._transfer(net_id, to, amount, token, dry_run=False, confirm=confirm, wait=wait)

    def _transfer(self, net_id: str, to: str, amount: Any, token: Optional[str], *,
                  dry_run: bool, confirm: str, wait: int) -> Dict[str, Any]:
        net = self._net(net_id)
        ad = self.adapter(net_id)
        sender, key = ad.derive(self._sec())
        to = ad.validate_address(to)
        decimals_hint = 8 if net.kind == "btc" else 18
        amt = parse_amount(amount, decimals_hint if not token else 36)   # دقة التوكن تُفحص بعد قراءة decimals
        plan = ad.build(sender, to, amt, token)
        if token and plan["decimals"] < (-amt.as_tuple().exponent):
            raise WalletError(f"amount_has_more_than_{plan['decimals']}_decimals")
        symbol = plan["symbol"]
        pol = policy(net, symbol, bool(token))
        spent = self.state.spent_24h(net_id, symbol)
        problems: List[str] = []
        if amt > pol["per_tx"]:
            problems.append(f"exceeds_per_tx_limit ({fmt(pol['per_tx'])} {symbol})")
        if spent + amt > pol["daily"]:
            problems.append(f"exceeds_daily_limit ({fmt(pol['daily'])} {symbol}; spent_24h={fmt(spent)})")
        if plan["fee"] > pol["max_fee"]:
            problems.append(f"fee_above_cap ({fmt(plan['fee'])} > {fmt(pol['max_fee'])} {plan['fee_symbol']})")
        if not plan["balance_ok"]:
            problems.append("insufficient_balance_for_amount_plus_fee")
        phrase = confirm_phrase(net, amt, symbol, to)
        if not net.testnet:
            if os.getenv("NSM_WALLET_ALLOW_MAINNET", "").strip() != "1":
                problems.append("mainnet_disabled (NSM_WALLET_ALLOW_MAINNET=1)")
            allow = {a.strip().lower() for a in os.getenv("NSM_WALLET_ALLOWLIST", "").split(",") if a.strip()}
            if to.lower() not in allow:
                problems.append("destination_not_in_allowlist (NSM_WALLET_ALLOWLIST)")
        result = {"network": net_id, "mainnet": not net.testnet, "from": sender, "to": to, "symbol": symbol,
                  "amount": fmt(amt), "fee": fmt(plan["fee"]), "fee_symbol": plan["fee_symbol"],
                  "problems": problems, "dry_run": dry_run, "broadcast": False}
        if not net.testnet:
            result["confirm_phrase"] = phrase
        if dry_run or problems:
            self.state.audit({"event": "transfer_plan", **{k: result[k] for k in ("network", "to", "amount", "symbol", "problems", "dry_run")}})
            return result
        if not net.testnet and confirm.strip() != phrase:
            result["problems"] = ["confirmation_phrase_mismatch"]
            self.state.audit({"event": "transfer_refused", "network": net_id, "reason": "confirmation_phrase_mismatch"})
            return result
        txid = ad.sign_and_send(plan, key)
        result.update({"broadcast": True, "txid": txid, "explorer": net.explorer_tx + txid.removeprefix("0x")
                       if net.kind == "btc" else net.explorer_tx + txid})
        try:
            self.state.record(net_id, symbol, amt)
        except Exception as exc:    # المعاملة خرجت فعلاً: لا نرمي استثناءً يوهم بالفشل فيُعاد الإرسال
            result["warning"] = "ledger_write_failed"
            logger.error("wallet ledger write failed after broadcast (%s): سجّل %s %s يدوياً", type(exc).__name__,
                         fmt(amt), symbol)
        if wait and net.kind == "evm":
            try:
                rc = ad.w3.eth.wait_for_transaction_receipt(txid, timeout=wait)
                result["status"] = "confirmed" if rc.get("status") == 1 else "failed"
            except Exception:
                result["status"] = "pending"
        self.state.audit({"event": "transfer_sent", "network": net_id, "to": to, "amount": fmt(amt),
                          "symbol": symbol, "txid": txid})
        return result


# ───────────────────────── CLI ─────────────────────────
def _cli(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m ai.crypto_wallet", description="NSM multi-chain wallet (testnet أولاً)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("networks")
    n = sub.add_parser("new", help="ينشئ عبارة استرداد 24 كلمة في ملف بصلاحية 600 ولا يطبعها")
    n.add_argument("--out", required=True)
    for name in ("address", "balance", "receive", "receive-balance"):
        s = sub.add_parser(name)
        s.add_argument("network")
        if name in ("balance", "receive-balance"):
            s.add_argument("--token", default=None)
    t = sub.add_parser("send", help="dry-run افتراضياً؛ --broadcast للبث الفعلي")
    t.add_argument("network"), t.add_argument("to"), t.add_argument("amount")
    t.add_argument("--token", default=None)
    t.add_argument("--broadcast", action="store_true")
    t.add_argument("--confirm", default="")
    t.add_argument("--wait", type=int, default=0)
    a = ap.parse_args(argv)
    try:
        if a.cmd == "networks":
            out: Any = [{"id": x.id, "name": x.name, "symbol": x.symbol, "kind": x.kind, "testnet": x.testnet}
                        for x in NETWORKS.values()]
        elif a.cmd == "new":
            _write_secret_file(a.out, new_mnemonic())
            os.environ["NSM_WALLET_KEY_FILE"] = a.out
            w = Wallet()
            out = {"file": a.out, "addresses": {i: w.address(i) for i in ("sepolia", "bitcoin-testnet")},
                   "note": "انسخ الملف احتياطياً خارج الجهاز؛ فقدانه = فقدان الأموال. لا يُطبع المحتوى."}
        else:
            w = Wallet()
            if a.cmd == "address":
                out = {"network": a.network, "address": w.address(a.network)}
            elif a.cmd == "balance":
                out = w.balance(a.network, a.token)
            elif a.cmd == "receive":
                out = w.receive_address(a.network)
            elif a.cmd == "receive-balance":
                out = w.receive_balance(a.network, a.token)
            else:
                out = w.transfer(a.network, a.to, a.amount, a.token, dry_run=not a.broadcast,
                                 confirm=a.confirm, wait=a.wait)
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return 1 if isinstance(out, dict) and out.get("problems") else 0
    except WalletError as exc:
        print(json.dumps({"error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(_cli())
