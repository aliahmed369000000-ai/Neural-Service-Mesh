# -*- coding: utf-8 -*-
"""حواجز أمان المحفظة بمحوّل وهمي (لا تحتاج web3/eth-tester فتعمل في الـCI العادي): سباق الحد اليومي،
فصل وحدات سقف التوكن عن العملة الأصلية، ودفتر الحدود الذي يجب ألا يفشل مفتوحاً."""
import threading
from decimal import Decimal

import pytest

from ai import crypto_wallet as cw
from ai.crypto_wallet import Network, Wallet, WalletError

LOCAL = Network("local", "evm", "Local", "ETH", 18, True, chain_id=1, explorer_tx="x/")
LOCALMAIN = Network("localmain", "evm", "LocalMain", "ETH", 18, False, chain_id=1, explorer_tx="x/")
DEST = "0x" + "ab" * 20


class FakeAdapter:
    def __init__(self, build_barrier=None, send_barrier=None):
        self.sent, self.build_barrier, self.send_barrier = [], build_barrier, send_barrier

    @staticmethod
    def _meet(barrier):
        if barrier is not None:
            try:
                barrier.wait(timeout=0.5)
            except threading.BrokenBarrierError:
                pass

    def derive(self, secret):
        return "0xSENDER", b"k"

    def validate_address(self, addr):
        return addr

    def build(self, sender, to, amount, token):
        self._meet(self.build_barrier)     # المعاملتان تنهيان build معاً قبل أي فحص
        return {"decimals": 18, "symbol": "TKN" if token else "ETH", "fee": Decimal("0.0001"),
                "fee_symbol": "ETH", "balance_ok": True}

    def sign_and_send(self, plan, key):
        self._meet(self.send_barrier)      # أول خيط يبقى هنا بعد اجتياز فحصه فيمرّ فحص الثاني قبل تسجيل الأول
        self.sent.append(plan)
        return f"0x{len(self.sent):064x}"


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    import os
    for k in list(os.environ):
        if k.startswith("NSM_WALLET_"):
            monkeypatch.delenv(k, raising=False)


def _wallet(tmp_path, net=LOCAL, adapter=None):
    ad = adapter or FakeAdapter()
    return Wallet(("mnemonic", "x"), state_dir=str(tmp_path), adapters={net.id: ad}, networks={net.id: net}), ad


def test_concurrent_transfers_cannot_exceed_daily_limit(tmp_path, monkeypatch):
    monkeypatch.setenv("NSM_WALLET_MAX_PER_TX_LOCAL", "10")
    monkeypatch.setenv("NSM_WALLET_DAILY_MAX_LOCAL", "10")
    w, ad = _wallet(tmp_path, adapter=FakeAdapter(threading.Barrier(2), threading.Barrier(2)))
    results, errs = [], []

    def go():
        try:
            results.append(w.transfer("local", DEST, "6", dry_run=False))
        except Exception as exc:       # noqa: BLE001
            errs.append(exc)

    ts = [threading.Thread(target=go) for _ in range(2)]
    [t.start() for t in ts]
    [t.join(10) for t in ts]
    assert not errs and len(results) == 2
    assert len(ad.sent) == 1                                   # 6+6 > 10: واحدة فقط تُبَثّ
    assert sum(r["broadcast"] for r in results) == 1
    assert any("exceeds_daily_limit" in " ".join(r["problems"]) for r in results)


def test_token_caps_are_not_shared_with_native_cap(tmp_path, monkeypatch):
    monkeypatch.setenv("NSM_WALLET_MAX_PER_TX_LOCALMAIN", "100")        # يعني 100 ETH أصلية، لا 100 توكن
    w, _ = _wallet(tmp_path, net=LOCALMAIN)
    tok = "0x" + "cd" * 20
    r = w.transfer("localmain", DEST, "50", tok, dry_run=True)
    assert any("exceeds_per_tx_limit" in p for p in r["problems"])      # الافتراضي للتوكن 25 ولم يتأثر بسقف الأصلية
    assert not any("exceeds_per_tx_limit" in p for p in w.transfer("localmain", DEST, "50", dry_run=True)["problems"])
    monkeypatch.setenv("NSM_WALLET_MAX_PER_TX_LOCALMAIN_TKN", "100")    # سقف التوكن بمفتاح رمزه
    assert not any("exceeds_per_tx_limit" in p for p in w.transfer("localmain", DEST, "50", tok, dry_run=True)["problems"])
    monkeypatch.setenv("NSM_WALLET_MAX_PER_TX_LOCALMAIN", "0.01")       # وتشديد الأصلية لا يُرخّي ولا يُشدّد التوكن
    assert any("exceeds_per_tx_limit" in p for p in w.transfer("localmain", DEST, "1", dry_run=True)["problems"])
    assert not any("exceeds_per_tx_limit" in p for p in w.transfer("localmain", DEST, "50", tok, dry_run=True)["problems"])


def test_corrupt_ledger_fails_closed_and_is_not_overwritten(tmp_path):
    w, ad = _wallet(tmp_path)
    (tmp_path / "ledger.json").write_text("{not json", encoding="utf-8")
    with pytest.raises(WalletError, match="ledger_unreadable"):
        w.transfer("local", DEST, "1", dry_run=False)
    assert ad.sent == []                                                # لم يُبَث شيء
    assert (tmp_path / "ledger.json").read_text(encoding="utf-8") == "{not json"   # ولم يُمحَ للتخمين


def test_ledger_write_is_atomic(tmp_path, monkeypatch):
    st = cw._State(str(tmp_path))
    st.record("local", "ETH", Decimal("1"))
    before = st.ledger_path.read_text(encoding="utf-8")
    monkeypatch.setattr(cw.os, "replace", lambda *a, **k: (_ for _ in ()).throw(OSError("disk")))
    with pytest.raises(OSError):
        st.record("local", "ETH", Decimal("2"))
    assert st.ledger_path.read_text(encoding="utf-8") == before        # الدفتر الأصلي سليم، لا ملف نصف مكتوب
    assert st.spent_24h("local", "ETH") == Decimal("1")


def test_ledger_failure_after_broadcast_does_not_hide_the_sent_tx(tmp_path, monkeypatch):
    w, ad = _wallet(tmp_path)
    monkeypatch.setattr(w.state, "record", lambda *a, **k: (_ for _ in ()).throw(OSError("disk full")))
    r = w.transfer("local", DEST, "1", dry_run=False)                  # لا استثناء: المعاملة خرجت فعلاً
    assert r["broadcast"] is True and r["txid"] and len(ad.sent) == 1
    assert r["warning"] == "ledger_write_failed"                        # والتحذير يمنع الإعادة الطائشة
