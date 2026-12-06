# -*- coding: utf-8 -*-
"""
ai/wallet_api.py — واجهة المحفظة على العقدة: POST /v2/wallet/{networks|address|balance|receive|receive_balance|transfer}
=======================================================================================
معطّلة افتراضياً (NSM_WALLET_ENABLED=1 لتفعيلها) وكل طلب يتطلب X-NSM-Control-Token (NSM_CONTROL_TOKEN).
التحويل (transfer) إضافةً لذلك:
  • محلي فقط: يُرفض إن كان العميل غير loopback أو حمل أي ترويسة وكيل (CF-Connecting-IP وX-Forwarded-For…).
    الطلب القادم عبر نفق Cloudflare يصل من 127.0.0.1 فلا يكفي فحص العنوان وحده — لذلك نفحص الترويسات.
  • dry-run افتراضياً: لا بث إلا بـ"broadcast": true صريحة (boolean)، والمبلغ نص لا رقم JSON.
  • mainnet بعبارة تأكيد وقائمة سماح وعلم بيئة (انظر ai/crypto_wallet.py).
لا تُرسَل المفاتيح عبر هذه الواجهة أبداً، ولا مهمة من عقدة أخرى تصل إليها (ليست جزءاً من بروتوكول المهام).
"""
from __future__ import annotations

import asyncio
import hmac
import logging
import os
from typing import Any, Optional

from aiohttp import web

from ai import crypto_wallet as cw

logger = logging.getLogger("WalletAPI")

ACTIONS = ("networks", "address", "balance", "receive", "receive_balance", "transfer")
PROXY_HEADERS = ("CF-Connecting-IP", "CF-Ray", "X-Forwarded-For", "X-Forwarded-Host", "X-Forwarded-Proto",
                 "Forwarded", "X-Real-IP", "True-Client-IP")
LOOPBACK = {"127.0.0.1", "::1", "::ffff:127.0.0.1"}
_wallet: Optional[cw.Wallet] = None


def get_wallet() -> cw.Wallet:
    global _wallet
    if _wallet is None:
        _wallet = cw.Wallet()
    return _wallet


def _token_ok(request: web.Request) -> bool:
    expected = os.getenv("NSM_CONTROL_TOKEN", "")
    provided = request.headers.get("X-NSM-Control-Token", "")
    return bool(expected and provided and hmac.compare_digest(provided.encode(), expected.encode()))


def _is_local(request: web.Request) -> bool:
    return (request.remote or "") in LOOPBACK and not any(h in request.headers for h in PROXY_HEADERS)


def _err(status: int, code: str) -> web.Response:
    return web.json_response({"ok": False, "error": code}, status=status)


async def handle_wallet(request: web.Request) -> web.Response:
    if os.getenv("NSM_WALLET_ENABLED", "").strip() != "1":
        return _err(403, "wallet_disabled")
    if not _token_ok(request):
        return _err(401, "control_token_required")
    action = request.match_info.get("action", "")
    if action not in ACTIONS:
        return _err(404, "unknown_wallet_action")
    try:
        body: Any = await request.json() if request.can_read_body else {}
    except Exception:
        return _err(400, "invalid_json")
    if not isinstance(body, dict) or len(str(body)) > 4096:
        return _err(400, "invalid_body")
    try:
        if action == "networks":
            data: Any = [{"id": n.id, "name": n.name, "symbol": n.symbol, "kind": n.kind, "testnet": n.testnet}
                         for n in cw.NETWORKS.values()]
        elif action == "address":
            data = {"network": body.get("network"),
                    "address": await asyncio.to_thread(get_wallet().address, str(body.get("network", "")))}
        elif action == "balance":
            data = await asyncio.to_thread(get_wallet().balance, str(body.get("network", "")), body.get("token") or None)
        elif action == "receive":          # عنوان استلام العقدة (عام): قراءة فقط، بلا مفتاح ولا إنفاق
            data = await asyncio.to_thread(get_wallet().receive_address, str(body.get("network", "")))
        elif action == "receive_balance":
            data = await asyncio.to_thread(get_wallet().receive_balance, str(body.get("network", "")), body.get("token") or None)
        else:
            if not _is_local(request):
                return _err(403, "wallet_transfer_local_only")
            amount = body.get("amount")
            if not isinstance(amount, str) or not isinstance(body.get("to"), str):
                return _err(400, "amount_and_to_must_be_strings")
            data = await asyncio.to_thread(
                lambda: get_wallet().transfer(str(body.get("network", "")), body["to"], amount, body.get("token") or None,
                                              dry_run=body.get("broadcast") is not True,
                                              confirm=str(body.get("confirm", ""))))
    except cw.WalletError as exc:
        return _err(400, str(exc))
    except Exception as exc:   # لا نسرّب تفاصيل داخلية (قد تحوي مسارات)
        logger.warning("wallet internal error: %s", type(exc).__name__)
        return _err(500, f"wallet_internal_error:{type(exc).__name__}")
    return web.json_response({"ok": True, "result": data})
