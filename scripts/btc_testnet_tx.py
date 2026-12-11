# -*- coding: utf-8 -*-
"""اختبار بثّ جاهز على testnet3: محفظة تجريبية، توقيع، ثم بثّ عبر بوابة العقدة المحلية.

لا يعمل على mainnet إطلاقاً. المفتاح لعملات اختبار بلا قيمة، ويُحفظ في ملف خارج المستودع.
الاستعمال (في Colab بعد الخلية 4):  run("http://127.0.0.1:7860", BTC_API_TOKEN)
"""
from __future__ import annotations

import dataclasses
import json
import os
import time
import urllib.request

from ai import crypto_wallet as cw
from ai.btc_p2p import parse_tx

API = "https://blockstream.info/testnet/api"      # testnet3: نفس شبكة البوابة (لا testnet4)
FEERATE = 2                                       # sat/vB
SEED_FILE = "/content/btc_testnet_seed.txt"


def _secret(path: str):
    if not os.path.exists(path):
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w") as f:
            f.write(cw.new_mnemonic())
    with open(path) as f:
        return ("mnemonic", f.read().strip())


def make_tx(seed_file: str = SEED_FILE, http=None):
    """يعيد (العنوان، hex موقّع أو None إن لم يوجد رصيد مؤكَّد). المعاملة تُرسل لعنوان المحفظة نفسه."""
    captured = {}
    fetch = http or cw._http

    def _no_broadcast(url, data=None):
        if data is None:
            return fetch(url)
        captured["hex"] = data.decode()          # نلتقط الموقَّع ولا نرسله لأي واجهة
        return b"0" * 64

    adapter = cw.BtcAdapter(cw.NETWORKS["bitcoin-testnet"], http=_no_broadcast)
    adapter.api = API
    secret = _secret(seed_file)
    address, key = adapter.derive(secret)
    coins = adapter.utxos(address)
    if not coins:
        return address, None
    fee = (cw.VBYTES_OVERHEAD + cw.VBYTES_IN * len(coins) + cw.VBYTES_OUT * 2) * FEERATE
    sats = sum(int(u["value"]) for u in coins) - fee
    plan = adapter.build(address, address, cw.from_units(sats, 8), None, feerate=FEERATE)
    adapter.sign_and_send(plan, key)
    return address, captured["hex"]


def _local(url: str, token: str = "", body=None):
    headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
    req = urllib.request.Request(url, data=None if body is None else json.dumps(body).encode(), headers=headers)
    with urllib.request.urlopen(req, timeout=30) as r:      # noqa: S310 (البوابة المحلية)
        return json.loads(r.read())


def run(base: str, token: str, seed_file: str = SEED_FILE, *, http=None, local=_local, wait: int = 90):
    status = local(f"{base}/v2/btc/status")
    if status.get("network") != "testnet":
        print("❌ هذه الأداة لـ testnet فقط؛ شبكة البوابة:", status.get("network"))
        return False
    address, raw = make_tx(seed_file, http)
    print("عنوان محفظة الاختبار:", address)
    if raw is None:
        print("⏳ لا رصيد مؤكَّد. اطلب عملات testnet3 لهذا العنوان من faucet، وانتظر التأكيد، ثم أعد تشغيل الخلية.")
        return False
    txid = parse_tx(bytes.fromhex(raw)).txid_hex
    rep = local(f"{base}/v2/btc/broadcast_tx", token, {"hex": raw})
    print(f"📣 أُعلنت لـ {rep.get('announced_to')} قرناً | txid={txid}")
    for _ in range(max(1, wait // 5)):
        served = local(f"{base}/v2/btc/status").get("served_tx", {}).get(txid, 0)
        if served:
            print(f"✅ سحبها {served} من الأقران. القبول: https://blockstream.info/testnet/tx/{txid}")
            return True
        time.sleep(5)
    print("⚠️ لم يطلبها أي قرين خلال المهلة؛ الإعلان لا يعني القبول.")
    return False
