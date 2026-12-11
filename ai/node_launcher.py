#!/usr/bin/env python3
"""
NSM Distributed Node Launcher — مشغل العقد الموزعة لمشروع NSM
==========================================================
يدعم هذا المشغل تشغيل العقد كخدمات هجينة (HTTP + WebSocket) متوافقة مع Hugging Face.
"""
import argparse
import asyncio
import collections
import logging
import random
import re
import shutil
import sys
import time
import os
from typing import List, Optional
import json
from pathlib import Path
from aiohttp import web

# إضافة مسار المشروع لـ sys.path
sys.path.append(str(Path(__file__).resolve().parent.parent))

from ai.living_mesh import LivingMeshNode
from ai.node_health_layer import NodeHealthLayer
from ai.pow_network import PowNetworkService, pow_mining_enabled
from ai.btc_p2p import btc_p2p_enabled, gateway_from_env
from ai.btc_mesh_bridge import BtcMeshBridge
from ai.mesh_network_config import public_url
from ai.wallet_api import handle_wallet

# إعداد السجلات
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("node_activity.log")
    ]
)
logger = logging.getLogger("NodeLauncher")

async def handle_status(request):
    """حالة العقدة الحية — من network_state وليس من قائمة peers الفارغة."""
    node = request.app['node']
    state = node._load_state()
    nodes = state.get("nodes") or {}
    online = [
        {"id": nid, "host": info.get("host"), "port": info.get("port"), "last_seen": info.get("last_seen")}
        for nid, info in nodes.items()
        if info.get("status") == "online"
    ]
    status = {
        "node_id": node.node_id,
        "status": "Running",
        "host": node.host,
        "port": node.port,
        "data_dir": str(getattr(node, "data_dir", "")),
        "surah_awareness": getattr(node, "surah_awareness", {"status": "unknown"}),
        "peers_count": len(online),
        "online_nodes": online,
        "known_nodes": len(nodes),
        "active_connections": len(getattr(node, "active_connections", set()) or set()),
        "public_address": public_url("PUBLIC_WS_URL"),
        "ws_path": "/ws",
    }
    return web.json_response(status, dumps=lambda x: json.dumps(x, indent=2, ensure_ascii=False))


async def handle_health(request):
    """Endpoint صحة الشبكة — عبر NodeHealthLayer إن وُجدت."""
    health = request.app.get('health')
    if health is not None:
        return web.json_response(health.health())
    node = request.app['node']
    snap = node.network_health_snapshot()
    snap["status"] = "healthy" if snap.get("node_id") else "degraded"
    return web.json_response(snap)

async def handle_v2_status(request):
    node = request.app['node']
    snap = node.network_health_snapshot()
    snap["reputation_ledger"] = node.get_reputation()
    state = node._load_state()
    snap["federated_rounds"] = list((state.get("federated_rounds") or {}).keys())[-5:]
    return web.json_response(snap)

async def handle_pow_status(request):
    """حالة سلسلة إثبات العمل الداخلية والتعدين والبثّ بين أقران LivingMesh."""
    service = request.app.get("pow_network")
    if service is None:
        return web.json_response({"ok": False, "error": "pow_service_unavailable"}, status=503)
    return web.json_response(service.status())

def _btc_auth_error(request):
    """POST إلى شبكة Bitcoin الحقيقية يتطلب NSM_BTC_API_TOKEN (ترويسة Authorization: Bearer ...)."""
    import hmac
    token = os.getenv("NSM_BTC_API_TOKEN", "")
    if not token:
        return web.json_response({"ok": False, "error": "btc_api_token_not_configured"}, status=503)
    got = request.headers.get("Authorization", "")
    if not hmac.compare_digest(got.encode(), f"Bearer {token}".encode()):
        return web.json_response({"ok": False, "error": "unauthorized"}, status=401)
    return None

async def handle_btc_status(request):
    """حالة بوابة Bitcoin P2P (أقران، mempool، عدّادات) + آخر الأحداث المستقبلة."""
    gw = request.app.get("btc_gateway")
    if gw is None:
        return web.json_response({"ok": False, "error": "btc_gateway_disabled"}, status=503)
    bridge = request.app.get("btc_bridge")
    return web.json_response({"ok": True, **gw.status(), "recent": list(request.app["btc_recent"]),
                              "mesh_bridge": bridge.status() if bridge else None})

async def handle_btc_broadcast_tx(request):
    """بث معاملة خام موقّعة مسبقاً: {"hex": "..."}. لا مفاتيح ولا توقيع هنا."""
    gw = request.app.get("btc_gateway")
    if gw is None:
        return web.json_response({"ok": False, "error": "btc_gateway_disabled"}, status=503)
    denied = _btc_auth_error(request)
    if denied is not None:
        return denied
    try:
        body = await request.json()
    except Exception:
        return web.json_response({"ok": False, "error": "bad_json"}, status=400)
    rep = await gw.broadcast_tx(str((body or {}).get("hex", "")))
    return web.json_response(rep, status=200 if rep.get("ok") else 400)

async def handle_btc_submit_block(request):
    """بث كتلة خام: {"hex": "..."} — تُقبل فقط إن حملت PoW حقيقياً؛ الشبكة هي الحَكَم النهائي."""
    gw = request.app.get("btc_gateway")
    if gw is None:
        return web.json_response({"ok": False, "error": "btc_gateway_disabled"}, status=503)
    denied = _btc_auth_error(request)
    if denied is not None:
        return denied
    try:
        body = await request.json()
    except Exception:
        return web.json_response({"ok": False, "error": "bad_json"}, status=400)
    rep = await gw.submit_block(str((body or {}).get("hex", "")))
    return web.json_response(rep, status=200 if rep.get("ok") else 400)

async def handle_dashboard(request):
    """لوحة حالة + آخر المهام/القرارات (jobs/decisions) مع تحديث دوري."""
    node = request.app["node"]
    health = request.app.get("health")
    snap = node.network_health_snapshot()
    jobs, decisions = [], []
    try:
        if health is not None:
            orch = health.orchestrator()
            jobs = orch.list_jobs(limit=12)
            decisions = orch.list_decisions(limit=12)
    except Exception:
        pass
    # إن لم توجد في الذاكرة، اعرض قرارات الحالة المستمرة
    if not decisions:
        try:
            state = node._load_state()
            decisions = list((state.get("job_decisions") or {}).values())
            decisions.sort(key=lambda x: x.get("ts") or "", reverse=True)
            decisions = decisions[:12]
        except Exception:
            decisions = []

    def _esc(s):
        return (
            str(s if s is not None else "")
            .replace("&", "&amp;")
            .replace("<", "&lt;")
            .replace(">", "&gt;")
            .replace('"', "&quot;")
        )

    def _job_rows(items):
        if not items:
            return "<tr><td colspan='6' class='muted'>لا مهام بعد</td></tr>"
        rows = []
        for j in items:
            jid = _esc((j.get("job_id") or "")[:18])
            kind = _esc(j.get("kind") or "—")
            ok = j.get("ok")
            ok_s = "✓" if ok else "✗"
            ok_c = "#3dd68c" if ok else "#f07178"
            qm = j.get("quorum_met")
            if qm is None and isinstance(j.get("selection"), dict):
                qm = j.get("selection", {}).get("agreement")
            qm_s = _esc(qm if qm is not None else "—")
            sc = _esc(j.get("success_count") if j.get("success_count") is not None else j.get("hit_count") if j.get("hit_count") is not None else j.get("sources_ok") if j.get("sources_ok") is not None else "—")
            ts = _esc((j.get("ts") or "")[:19].replace("T", " "))
            rows.append(
                f"<tr><td><code>{jid}</code></td><td>{kind}</td>"
                f"<td style='color:{ok_c}'>{ok_s}</td><td>{qm_s}</td><td>{sc}</td><td class='muted'>{ts}</td></tr>"
            )
        return "".join(rows)

    def _dec_rows(items):
        if not items:
            return "<tr><td colspan='5' class='muted'>لا قرارات بعد</td></tr>"
        rows = []
        for d in items:
            jid = _esc((d.get("job_id") or "")[:18])
            kind = _esc(d.get("kind") or "—")
            ok = d.get("ok")
            ok_s = "✓" if ok else "✗"
            ok_c = "#3dd68c" if ok else "#f07178"
            q = f"{_esc(d.get('quorum_met'))}/{_esc(d.get('quorum_required'))}"
            ts = _esc((d.get("ts") or "")[:19].replace("T", " "))
            rows.append(
                f"<tr><td><code>{jid}</code></td><td>{kind}</td>"
                f"<td style='color:{ok_c}'>{ok_s}</td><td>{q}</td><td class='muted'>{ts}</td></tr>"
            )
        return "".join(rows)

    jobs_html = _job_rows(jobs)
    dec_html = _dec_rows(decisions)
    html = f"""<!DOCTYPE html>
<html lang="ar" dir="rtl"><head><meta charset="utf-8"/>
<meta http-equiv="refresh" content="15"/>
<title>NSM Mesh Dashboard — {_esc(snap.get('node_id'))}</title>
<style>
body{{font-family:system-ui,sans-serif;background:#0b1220;color:#e8eefc;margin:0;padding:24px}}
.card{{background:#151c2e;border-radius:12px;padding:16px 20px;margin-bottom:12px;border:1px solid #24304d}}
h1{{margin:0 0 8px;font-size:1.4rem}} h2{{margin:0 0 12px;font-size:1.05rem;color:#9db7e8}}
.muted{{color:#8b9bb8;font-size:.9rem}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(140px,1fr));gap:10px;margin-bottom:16px}}
.metric{{background:#0f1626;border-radius:8px;padding:12px;text-align:center}}
.metric b{{display:block;font-size:1.3rem;color:#6ea8fe}}
table{{width:100%;border-collapse:collapse;font-size:.9rem}}
th,td{{text-align:right;padding:8px 10px;border-bottom:1px solid #24304d}}
th{{color:#8b9bb8;font-weight:600}}
code{{font-size:.8rem;color:#c4d4f5}}
.ok{{color:#3dd68c}} .bad{{color:#f07178}}
a{{color:#6ea8fe}}
.btn{{background:#1a2744;color:#e8eefc;border:1px solid #3d5a8a;border-radius:8px;padding:10px 14px;margin:4px 6px 4px 0;cursor:pointer;font-size:.9rem}}
.btn:hover{{background:#243556}}
.btn:disabled{{opacity:.5;cursor:wait}}
#trial-out{{margin-top:10px;white-space:pre-wrap;font-size:.85rem;color:#b8c7e6}}
</style></head><body>
<h1>NSM Mesh Dashboard</h1>
<p class="muted">{_esc(snap.get('node_id'))} · {_esc(snap.get('host'))}:{_esc(snap.get('port'))} · {_esc(snap.get('ts'))} · تحديث كل 15ث</p>
<div class="grid">
<div class="metric"><b>{_esc(snap.get('online_peers'))}</b>أقران متصلون</div>
<div class="metric"><b>{_esc(snap.get('known_nodes'))}</b>عقد معروفة</div>
<div class="metric"><b>{_esc(snap.get('reputation_self'))}</b>السمعة</div>
<div class="metric"><b>{_esc(snap.get('receipts'))}</b>إيصالات</div>
<div class="metric"><b>{len(jobs)}</b>مهام في الذاكرة</div>
<div class="metric"><b>{len(decisions)}</b>قرارات</div>
</div>
<div class="card">
<h2>تجربة سريعة (محلية — بلا إنترنت)</h2>
<p class="muted">نصوص تجريبية مضمّنة تُرسل إلى واجهات البحث/التلخيص على هذه العقدة.</p>
<button class="btn" id="btn-search" onclick="runSearch()">بحث جماعي تجريبي</button>
<button class="btn" id="btn-summary" onclick="runSummary()">تلخيص جماعي تجريبي</button>
<button class="btn" id="btn-search-sum" onclick="runSearchThenSummary()">بحث + تلخيص</button>
<button class="btn" id="btn-web" onclick="runWebTask()">مهمة ويب (example.com)</button>
<pre id="trial-out" class="muted">اضغط زرّاً لعرض النتيجة هنا وتحديث الجداول.</pre>
</div>
<div class="card">
<h2>آخر المهام (jobs)</h2>
<table>
<thead><tr><th>job_id</th><th>النوع</th><th>ok</th><th>نصاب/اتفاق</th><th>نجاح</th><th>الوقت</th></tr></thead>
<tbody id="jobs-body">{jobs_html}</tbody>
</table>
</div>
<div class="card">
<h2>قرارات قابلة للتدقيق (decisions)</h2>
<table>
<thead><tr><th>job_id</th><th>النوع</th><th>ok</th><th>نصاب</th><th>الوقت</th></tr></thead>
<tbody id="dec-body">{dec_html}</tbody>
</table>
</div>
<div class="card muted">
API:
<a href="/status">/status</a> ·
<a href="/health">/health</a> ·
<a href="/v2/status">/v2/status</a> ·
<a href="/v2/jobs">/v2/jobs</a> ·
<a href="/pricing">/pricing</a> ·
POST /v2/job · /v2/collective-search · /v2/collective-summary · /ws
</div>
<script>
async function refreshTables(){{
  try {{
    const r = await fetch('/v2/jobs?limit=12');
    const d = await r.json();
    const jobs = d.jobs || [];
    const dec = d.decisions || [];
    const esc = (s) => String(s ?? '').replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
    const jobRows = jobs.length ? jobs.map(j => {{
      const ok = j.ok; const c = ok ? '#3dd68c' : '#f07178';
      const qm = j.quorum_met ?? (j.selection && j.selection.agreement) ?? '—';
      const sc = j.success_count ?? j.hit_count ?? j.sources_ok ?? '—';
      const ts = (j.ts || '').slice(0,19).replace('T',' ');
      return `<tr><td><code>${{esc((j.job_id||'').slice(0,18))}}</code></td><td>${{esc(j.kind||'—')}}</td>`+
        `<td style="color:${{c}}">${{ok?'✓':'✗'}}</td><td>${{esc(qm)}}</td><td>${{esc(sc)}}</td><td class="muted">${{esc(ts)}}</td></tr>`;
    }}).join('') : '<tr><td colspan="6" class="muted">لا مهام بعد</td></tr>';
    const decRows = dec.length ? dec.map(x => {{
      const ok = x.ok; const c = ok ? '#3dd68c' : '#f07178';
      const q = `${{esc(x.quorum_met)}}/${{esc(x.quorum_required)}}`;
      const ts = (x.ts || '').slice(0,19).replace('T',' ');
      return `<tr><td><code>${{esc((x.job_id||'').slice(0,18))}}</code></td><td>${{esc(x.kind||'—')}}</td>`+
        `<td style="color:${{c}}">${{ok?'✓':'✗'}}</td><td>${{q}}</td><td class="muted">${{esc(ts)}}</td></tr>`;
    }}).join('') : '<tr><td colspan="5" class="muted">لا قرارات بعد</td></tr>';
    document.getElementById('jobs-body').innerHTML = jobRows;
    document.getElementById('dec-body').innerHTML = decRows;
  }} catch (e) {{ console.warn(e); }}
}}
setInterval(refreshTables, 5000);

const DEMO_CORPUS = [
  {{source_id: "edu", text: "الذكاء الاصطناعي في التعليم يحسّن التخصيص والجودة. التقييم المستمر يدعم المعلم."}},
  {{source_id: "mesh", text: "الشبكات الموزعة والنصاب يرفعان موثوقية النتائج. الإيصالات الموقّعة تمنع التزوير."}},
  {{source_id: "ops", text: "مراقبة الصحة وإعادة المحاولة الذكية تقلّلان توقف الخدمة في الأنظمة الموزعة."}}
];

function setBusy(busy) {{
  ["btn-search","btn-summary","btn-search-sum","btn-web"].forEach(id => {{
    const el = document.getElementById(id);
    if (el) el.disabled = !!busy;
  }});
}}

function showOut(obj) {{
  const el = document.getElementById("trial-out");
  if (!el) return;
  el.textContent = typeof obj === "string" ? obj : JSON.stringify(obj, null, 2);
}}

async function runSearch() {{
  setBusy(true);
  showOut("جاري البحث الجماعي…");
  try {{
    const r = await fetch("/v2/collective-search", {{
      method: "POST",
      headers: {{"Content-Type": "application/json"}},
      body: JSON.stringify({{
        query: "نصاب شبكات",
        corpus: DEMO_CORPUS,
        top_k: 3,
        n_workers: 1,
        quorum: 1,
        then_summarize: false
      }})
    }});
    const d = await r.json();
    showOut({{
      ok: d.ok,
      job_id: d.job_id,
      hit_count: d.hit_count,
      hits: (d.hits || []).map(h => ({{id: h.source_id, score: h.score, hash: (h.source_hash||"").slice(0,12)}})),
      error: d.error
    }});
    await refreshTables();
  }} catch (e) {{ showOut("خطأ: " + e); }}
  setBusy(false);
}}

async function runSummary() {{
  setBusy(true);
  showOut("جاري التلخيص الجماعي…");
  try {{
    const r = await fetch("/v2/collective-summary", {{
      method: "POST",
      headers: {{"Content-Type": "application/json"}},
      body: JSON.stringify({{
        query: "موثوقية",
        sources: DEMO_CORPUS,
        n_workers: 1,
        redundancy: 1,
        quorum: 1
      }})
    }});
    const d = await r.json();
    showOut({{
      ok: d.ok,
      job_id: d.job_id,
      sources_ok: d.sources_ok,
      combined_summary: d.combined_summary,
      provenance: d.provenance,
      error: d.error
    }});
    await refreshTables();
  }} catch (e) {{ showOut("خطأ: " + e); }}
  setBusy(false);
}}


async function runWebTask() {{
  setBusy(true);
  showOut("جاري تكليف مهمة ويب آمنة…");
  try {{
    const r = await fetch("/v2/web-task", {{
      method: "POST",
      headers: {{"Content-Type": "application/json"}},
      body: JSON.stringify({{
        url: "https://example.com/",
        n_workers: 1,
        quorum: 1,
        max_chars: 3000
      }})
    }});
    const d = await r.json();
    const w = d.winner || {{}};
    const res = (w.result) || {{}};
    showOut({{
      ok: d.ok,
      job_id: d.job_id,
      url: d.url,
      winner: w.worker,
      content_hash: res.content_hash,
      preview: (res.output || res.text || "").slice(0, 200),
      error: d.error || res.error
    }});
    await refreshTables();
  }} catch (e) {{ showOut("خطأ: " + e); }}
  setBusy(false);
}}

async function runSearchThenSummary() {{
  setBusy(true);
  showOut("جاري البحث ثم التلخيص…");
  try {{
    const r = await fetch("/v2/collective-search", {{
      method: "POST",
      headers: {{"Content-Type": "application/json"}},
      body: JSON.stringify({{
        query: "نصاب شبكات",
        corpus: DEMO_CORPUS,
        top_k: 2,
        n_workers: 1,
        quorum: 1,
        then_summarize: true
      }})
    }});
    const d = await r.json();
    showOut({{
      ok: d.ok,
      job_id: d.job_id,
      hit_count: d.hit_count,
      hits: (d.hits || []).map(h => ({{id: h.source_id, score: h.score}})),
      summary_ok: d.summary && d.summary.ok,
      combined_summary: d.summary && d.summary.combined_summary,
      error: d.error
    }});
    await refreshTables();
  }} catch (e) {{ showOut("خطأ: " + e); }}
  setBusy(false);
}}
</script>
</body></html>"""
    return web.Response(text=html, content_type="text/html")


async def handle_routes(request):
    health = request.app.get("health")
    if health is None:
        return web.json_response({"error": "health_layer_missing"}, status=500)
    return web.json_response(health.routes_table())

async def handle_tasks(request):
    health = request.app.get("health")
    if health is None:
        return web.json_response({"error": "health_layer_missing"}, status=500)
    return web.json_response({"tasks": health.recent_tasks()})

async def handle_submit_task(request):
    """POST JSON: {kind, payload, local?} — مهمة قابلة للتحقق."""
    health = request.app.get("health")
    if health is None:
        return web.json_response({"error": "health_layer_missing"}, status=500)
    try:
        body = await request.json()
    except Exception:
        return web.json_response({"error": "invalid_json"}, status=400)
    kind = body.get("kind")
    payload = body.get("payload") or {}
    local = bool(body.get("local", True))
    if not kind:
        return web.json_response({"error": "kind_required"}, status=400)
    result = await health.submit_verifiable_task(kind, payload, local=local)
    if result.get("receipt") and result.get("result"):
        result["verification"] = health.verify_receipt(result["receipt"], result["result"])
    return web.json_response(result)


async def handle_submit_job(request):
    """POST JSON: {kind, payload, n_workers?, strategy?, require_capabilities?, timeout_per_task?, retry_failed?}"""
    health = request.app.get("health")
    if health is None:
        return web.json_response({"error": "health_layer_missing"}, status=500)
    try:
        body = await request.json()
    except Exception:
        return web.json_response({"error": "invalid_json"}, status=400)
    from ai.task_timeouts import remote_task_timeout
    kind = body.get("kind")
    if not kind:
        return web.json_response({"error": "kind_required"}, status=400)
    payload = body.get("payload") or {}
    report = await health.submit_job(
        kind,
        payload,
        n_workers=int(body.get("n_workers") or 3),
        strategy=body.get("strategy") or "majority",
        require_capabilities=body.get("require_capabilities"),
        timeout_per_task=float(body.get("timeout_per_task") or remote_task_timeout(kind, 12.0)),
        retry_failed=body.get("retry_failed", 1),  # 0 يعطّل الإعادة، و"auto" مدعوم؛ التطبيع داخل المُنسِّق
        quorum=int(body.get("quorum") or 2),
    )
    return web.json_response(report)


async def handle_list_jobs(request):
    health = request.app.get("health")
    if health is None:
        return web.json_response({"error": "health_layer_missing"}, status=500)
    orch = health.orchestrator()
    limit = int(request.query.get("limit") or 20)
    return web.json_response({
        "jobs": orch.list_jobs(limit=limit),
        "decisions": orch.list_decisions(limit=limit),
    })





async def handle_predict_task(request):
    """POST JSON: {series:[numbers], horizon?, n_workers?, quorum?} — تنبّؤ موزّع."""
    health = request.app.get("health")
    if health is None:
        return web.json_response({"error": "health_layer_missing"}, status=500)
    try:
        body = await request.json()
    except Exception:
        return web.json_response({"error": "invalid_json"}, status=400)
    series = body.get("series") or body.get("values")
    if not series:
        return web.json_response({"error": "series_required"}, status=400)
    from ai import mesh_task_protocol as mt
    orch = health.orchestrator()
    report = await orch.submit_job(
        mt.KIND_PREDICT,
        {"series": series, "horizon": int(body.get("horizon") or 1)},
        n_workers=int(body.get("n_workers") or 2),
        strategy=body.get("strategy") or "majority",
        quorum=int(body.get("quorum") or 2),
        timeout_per_task=float(body.get("timeout_per_task") or 12.0),
    )
    return web.json_response(report)


async def handle_pricing(request):
    """صفحة تسعير HTML للعرض الواحد القابل للبيع."""
    from ai.product_api import public_catalog, PRODUCT
    cat = public_catalog()["product"]
    plans = cat["plans"]
    plan_cards = []
    for pl in plans:
        feats = "".join(f"<li>{f}</li>" for f in pl.get("features") or [])
        plan_cards.append(
            f"<div class='plan'><h3>{pl['name_ar']}</h3>"
            f"<div class='price'>{pl['price_note_ar']}</div>"
            f"<ul>{feats}</ul></div>"
        )
    gets = "".join(f"<li>{x}</li>" for x in cat["what_you_get"])
    html = f"""<!DOCTYPE html>
<html lang="ar" dir="rtl"><head><meta charset="utf-8"/>
<title>NSM — {cat['name_ar']}</title>
<style>
body{{font-family:system-ui,sans-serif;background:#0b1220;color:#e8eefc;margin:0;padding:28px;max-width:960px;margin-inline:auto}}
h1{{margin:0 0 8px}} .muted{{color:#8b9bb8}}
.hero{{background:#151c2e;border:1px solid #24304d;border-radius:14px;padding:22px;margin-bottom:18px}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:12px}}
.plan{{background:#121a2b;border:1px solid #2a3a5c;border-radius:12px;padding:16px}}
.price{{font-size:1.15rem;color:#6ea8fe;margin:8px 0}}
code,pre{{background:#0f1626;padding:2px 6px;border-radius:6px}}
pre{{padding:12px;overflow:auto;direction:ltr;text-align:left}}
a{{color:#6ea8fe}} ul{{line-height:1.6}}
.btn{{display:inline-block;margin-top:10px;background:#1a2744;border:1px solid #3d5a8a;color:#e8eefc;padding:10px 14px;border-radius:8px;text-decoration:none}}
</style></head><body>
<div class="hero">
<h1>{cat['name_ar']}</h1>
<p class="muted">{cat['name_en']} · {cat['tagline_ar']}</p>
<p><strong>الواجهة:</strong> <code>{cat['endpoint']}</code></p>
<ul>{gets}</ul>
<p class="muted">{cat['payment_ar']}</p>
<p class="muted">{cat['contact_ar']}</p>
<a class="btn" href="/dashboard">لوحة التحكم</a>
<a class="btn" href="/v2/product">JSON العرض</a>
</div>
<h2>الخطط</h2>
<div class="grid">{''.join(plan_cards)}</div>
<h2>تجربة سريعة</h2>
<pre>curl -s -X POST "$HOST/v2/product/summarize" \
  -H "Content-Type: application/json" \
  -H "X-API-Key: YOUR_KEY_OPTIONAL" \
  -d '{{"query":"الموثوقية","sources":[{{"source_id":"a","text":"النصاب يزيد الثقة في الشبكات الموزعة."}}]}}'</pre>
<p class="muted">بدون مفتاح = خطة التجربة (حد يومي). مع مفتاح من NSM_PRODUCT_API_KEYS = Starter.</p>
</body></html>"""
    return web.Response(text=html, content_type="text/html")


async def handle_product_catalog(request):
    from ai.product_api import public_catalog
    return web.json_response(public_catalog())


async def handle_product_summarize(request):
    """عرض تجاري: تلخيص متعدد المصادر مع إثبات — تجربة أو بمفتاح API."""
    from ai.product_api import resolve_plan, check_rate_limit
    health = request.app.get("health")
    if health is None:
        return web.json_response({"error": "health_layer_missing"}, status=500)
    try:
        body = await request.json()
    except Exception:
        return web.json_response({"error": "invalid_json"}, status=400)
    sources = body.get("sources") or []
    if not sources:
        return web.json_response({"error": "sources_required"}, status=400)
    api_key = request.headers.get("X-API-Key") or body.get("api_key")
    plan_id, plan = resolve_plan(api_key)
    client_id = api_key or (request.remote or "anon")
    limited = check_rate_limit(f"{plan_id}:{client_id}", plan)
    if limited:
        return web.json_response({"ok": False, "error": limited, "plan": plan_id}, status=429)
    max_sources = int(plan.get("max_sources") or 5)
    cleaned = []
    for i, s in enumerate(sources[:max_sources]):
        text = (s.get("text") or s.get("content") or "").strip()
        if not text:
            continue
        cleaned.append({
            "source_id": s.get("source_id") or s.get("id") or f"src_{i}",
            "text": text[:20000],
        })
    if not cleaned:
        return web.json_response({"error": "sources_texts_required"}, status=400)
    orch = health.orchestrator()
    report = await orch.submit_collective_summary(
        body.get("query") or "",
        cleaned,
        n_workers=int(body.get("n_workers") or 1),
        redundancy=int(body.get("redundancy") or 1),
        strategy=body.get("strategy") or "majority",
        quorum=int(body.get("quorum") or 1),
        timeout_per_task=float(body.get("timeout_per_task") or 12.0),
        retry_failed=body.get("retry_failed", 1),
    )
    return web.json_response({
        "ok": report.get("ok"),
        "product": "nsm_verified_summary",
        "plan": plan_id,
        "job_id": report.get("job_id"),
        "query": report.get("query"),
        "combined_summary": report.get("combined_summary"),
        "sources_ok": report.get("sources_ok"),
        "sources_total": report.get("sources_total"),
        "provenance": report.get("provenance"),
        "elapsed_ms": report.get("elapsed_ms"),
        "error": report.get("error"),
        "billing_note": "trial_or_key_gated_no_card_charge",
    })

async def handle_web_task(request):
    """POST JSON: {url, n_workers?, strategy?, quorum?, max_chars?, allowlist?}
    مهمة إنترنت آمنة: HTTPS فقط + حماية SSRF.
    """
    health = request.app.get("health")
    if health is None:
        return web.json_response({"error": "health_layer_missing"}, status=500)
    try:
        body = await request.json()
    except Exception:
        return web.json_response({"error": "invalid_json"}, status=400)
    url = (body.get("url") or "").strip()
    if not url:
        return web.json_response({"error": "url_required"}, status=400)
    orch = health.orchestrator()
    report = await orch.submit_web_task(
        url,
        n_workers=int(body.get("n_workers") or 1),
        strategy=body.get("strategy") or "first_success",
        quorum=int(body.get("quorum") or 1),
        max_chars=int(body.get("max_chars") or 6000),
        timeout_per_task=float(body.get("timeout_per_task") or 20.0),
        allowlist=body.get("allowlist"),
        retry_failed=body.get("retry_failed", 1),
    )
    return web.json_response(report)

async def handle_collective_search(request):
    """POST JSON: {query, corpus:[{source_id,text}], top_k?, n_workers?, then_summarize?}
    corpus إلزامي — لا جلب من الإنترنت.
    """
    health = request.app.get("health")
    if health is None:
        return web.json_response({"error": "health_layer_missing"}, status=500)
    try:
        body = await request.json()
    except Exception:
        return web.json_response({"error": "invalid_json"}, status=400)
    query = body.get("query")
    corpus = body.get("corpus") or body.get("sources") or []
    if not query:
        return web.json_response({"error": "query_required"}, status=400)
    if not corpus:
        return web.json_response({"error": "corpus_required"}, status=400)
    # رفض أي محاولة لتمرير روابط كمصدر وحيد بلا نص
    cleaned = []
    for d in corpus:
        text = (d.get("text") or d.get("content") or "").strip()
        if not text:
            continue
        cleaned.append({
            "source_id": d.get("source_id") or d.get("id") or f"doc_{len(cleaned)}",
            "text": text,
        })
    if not cleaned:
        return web.json_response({"error": "corpus_texts_required"}, status=400)
    orch = health.orchestrator()
    report = await orch.submit_collective_search(
        query,
        cleaned,
        top_k=int(body.get("top_k") or 5),
        n_workers=int(body.get("n_workers") or 3),
        strategy=body.get("strategy") or "majority",
        quorum=int(body.get("quorum") or 1),
        timeout_per_task=float(body.get("timeout_per_task") or 12.0),
        then_summarize=bool(body.get("then_summarize") or False),
        retry_failed=body.get("retry_failed", 1),
    )
    return web.json_response(report)

async def handle_collective_summary(request):
    """POST JSON: {query, sources:[{source_id,text}], n_workers?, redundancy?, quorum?, strategy?}"""
    health = request.app.get("health")
    if health is None:
        return web.json_response({"error": "health_layer_missing"}, status=500)
    try:
        body = await request.json()
    except Exception:
        return web.json_response({"error": "invalid_json"}, status=400)
    sources = body.get("sources") or []
    if not sources:
        return web.json_response({"error": "sources_required"}, status=400)
    orch = health.orchestrator()
    report = await orch.submit_collective_summary(
        body.get("query") or "",
        sources,
        n_workers=int(body.get("n_workers") or 3),
        redundancy=int(body.get("redundancy") or 1),
        strategy=body.get("strategy") or "majority",
        quorum=int(body.get("quorum") or 2),
        timeout_per_task=float(body.get("timeout_per_task") or 12.0),
        retry_failed=body.get("retry_failed", 1),
    )
    return web.json_response(report)


async def handle_join_info(request):
    """معلومات عامة لانضمام عقدة خارجية — بلا أسرار."""
    node = request.app["node"]
    health = request.app.get("health")
    snap = health.health() if health else node.network_health_snapshot()
    return web.json_response({
        "ok": True,
        "protocol": "nsm-join-v1",
        "seed_node_id": node.node_id,
        "ws_url": f"ws://{node.host}:{node.port}/ws",
        "http_base": f"http://{node.host}:{node.port}",
        "public_key": node._pub_pem(),
        "identity_fp": snap.get("identity_fp") or snap.get("identity_pub_fingerprint"),
        "endpoints": {
            "join_info": "GET /v2/join-info",
            "join": "POST /v2/join",
            "accept_peer_key": "POST /v2/accept-peer-key",
            "dispatch_task": "POST /v2/dispatch-task",
            "health": "GET /health",
            "task": "POST /v2/task",
            "tasks": "GET /v2/tasks",
            "learn_status": "GET /v2/learn/status",
            "learn_cycle": "POST /v2/learn/cycle",
            "ws": "GET /ws",
        },
        "first_task_example": {
            "kind": "map_reduce_map",
            "payload": {"lines": ["hello federation", "nsm join path"], "op": "wordcount"},
            "local": True,
        },
    })


async def handle_join(request):
    """
    تسجيل عقدة خارجية لدى البذرة.
    JSON: {node_id, host, port, public_key, capabilities?}
    """
    node = request.app["node"]
    try:
        body = await request.json()
    except Exception:
        return web.json_response({"ok": False, "error": "invalid_json"}, status=400)

    peer_id = body.get("node_id") or body.get("id")
    pub = body.get("public_key")
    host = body.get("host")
    port = body.get("port")
    if not peer_id or not pub:
        return web.json_response(
            {"ok": False, "error": "node_id_and_public_key_required"}, status=400
        )
    if peer_id == node.node_id:
        return web.json_response({"ok": False, "error": "cannot_join_as_self"}, status=400)

    # احفظ المفتاح العام
    try:
        key_path = node.keys_dir / f"{peer_id}.pub"
        key_path.write_text(pub if isinstance(pub, str) else pub.decode())
    except Exception as e:
        return web.json_response({"ok": False, "error": f"key_store_failed:{e}"}, status=500)

    # سجّل في حالة الشبكة
    state = node._load_state()
    info = {
        "id": peer_id,
        "host": host or "unknown",
        "port": port,
        "status": "online",
        "capabilities": body.get("capabilities") or ["text", "storage"],
        "public_key": pub if isinstance(pub, str) else None,
        "joined_via": "api_v2_join",
        "last_seen": __import__("datetime").datetime.now(
            __import__("datetime").timezone.utc
        ).isoformat(),
    }
    state.setdefault("nodes", {})[peer_id] = info
    node._save_state(state)

    return web.json_response({
        "ok": True,
        "protocol": "nsm-join-v1",
        "registered_as": peer_id,
        "seed_node_id": node.node_id,
        "seed_public_key": node._pub_pem(),
        "ws_url": f"ws://{node.host}:{node.port}/ws",
        "next_steps": [
            "Store seed_public_key via POST /v2/accept-peer-key on your node",
            "POST /v2/first-task on YOUR node HTTP for worker-signed receipt",
            "Optional: seed verifies worker receipt using stored public_key",
            "Open WS /ws for P2P discovery and signed messaging",
        ],
        "peer_record": {k: v for k, v in info.items() if k != "public_key"},
    })



async def handle_accept_peer_key(request):
    """
    تبادل مفاتيح ثنائي: تحفظ هذه العقدة مفتاح نظير معروف.
    JSON: {node_id, public_key}
    """
    node = request.app["node"]
    try:
        body = await request.json()
    except Exception:
        return web.json_response({"ok": False, "error": "invalid_json"}, status=400)
    peer_id = body.get("node_id") or body.get("id")
    pub = body.get("public_key")
    if not peer_id or not pub:
        return web.json_response({"ok": False, "error": "node_id_and_public_key_required"}, status=400)
    try:
        (node.keys_dir / f"{peer_id}.pub").write_text(pub if isinstance(pub, str) else pub.decode())
    except Exception as e:
        return web.json_response({"ok": False, "error": str(e)}, status=500)
    return web.json_response({
        "ok": True,
        "stored_peer": peer_id,
        "self_node_id": node.node_id,
        "self_public_key": node._pub_pem(),
    })

async def handle_first_verified_task(request):
    """
    مسار موثّق: ينفّذ أول مهمة محلية قابلة للتحقق على هذه العقدة.
    لا يحتاج جسماً — أو JSON اختياري {lines?, kind?}.
    """
    health = request.app.get("health")
    if health is None:
        return web.json_response({"ok": False, "error": "health_layer_missing"}, status=500)
    try:
        body = await request.json()
    except Exception:
        body = {}
    kind = body.get("kind") or "map_reduce_map"
    payload = body.get("payload") or {
        "lines": body.get("lines") or [
            "nsm external join",
            "first verified task",
            "federation wordcount",
        ],
        "op": "wordcount",
    }
    result = await health.submit_verifiable_task(kind, payload, local=True)
    if result.get("receipt") and result.get("result"):
        result["verification"] = health.verify_receipt(result["receipt"], result["result"])
    result["documented_path"] = "POST /v2/first-task"
    result["ok"] = bool(result.get("ok")) and bool(
        (result.get("verification") or {}).get("ok", result.get("ok"))
    )
    return web.json_response(result)


CONTROL_TASK_KINDS = {
    "encrypted_rpc_roundtrip",
    "latency_benchmark",
    "capability_report",
    "mesh_health_report",
    "forecast_consensus_benchmark",
    "neural_train_benchmark",
    "reasoning_benchmark",
}
CONTROL_MAX_TARGETS = 28


def _control_token_ok(request) -> bool:
    """لا تفتح نقطة التحكم افتراضياً؛ يتطلبها متغير بيئة صريح."""
    expected = os.getenv("NSM_CONTROL_TOKEN")
    provided = request.headers.get("X-NSM-Control-Token", "")
    return bool(expected and provided and __import__("hmac").compare_digest(provided, expected))


def _control_targets(node, body):
    targets = body.get("targets")
    if targets is None and body.get("target_node_id"):
        targets = [body["target_node_id"]]
    if not isinstance(targets, list) or not targets or len(targets) > CONTROL_MAX_TARGETS:
        return None, "targets_must_be_non_empty_list_max_28"
    if len(set(targets)) != len(targets) or any(not isinstance(x, str) or not x.strip() for x in targets):
        return None, "targets_must_be_unique_node_ids"
    state = node._load_state()
    resolved = []
    for node_id in targets:
        info = dict((state.get("nodes") or {}).get(node_id) or {})
        if not info.get("host") or not info.get("port"):
            return None, f"target_not_resolvable:{node_id}"
        resolved.append({"id": node_id, "host": info["host"], "port": int(info["port"]), "status": info.get("status"), "has_public_key": bool(info.get("public_key") or node._public_key_for_id(node_id))})
    return resolved, None


def _validate_neural_train_parameters(params):
    """تحقق من جهة المُنسِّق قبل إرسال بيانات التدريب للعُقد (الحدود نفسها التي
    تفرضها العقدة المستقبِلة، فلا تُرسَل حمولات ضخمة أو غير صالحة أصلاً)."""
    from ai import mesh_task_protocol as mt
    try:
        X = mt._neural_matrix(params.get("x"), "x", mt._NEURAL_MAX_ROWS, 8)
        y = params.get("y")
        if not isinstance(y, list) or len(y) != len(X):
            return "y_length_mismatch"
        mt._neural_matrix([[v] for v in y], "y", mt._NEURAL_MAX_ROWS, 8)
        if params.get("predict") is not None:
            P = mt._neural_matrix(params["predict"], "predict", mt._NEURAL_MAX_PREDICT_ROWS)
            if P.shape[1] != X.shape[1]:
                return "predict_width_mismatch"
    except ValueError as exc:
        return str(exc)
    if str(params.get("task") or "regression").lower() not in ("regression", "classification"):
        return "task_must_be_regression_or_classification"
    hidden = params.get("hidden")
    if hidden is not None and (
        not isinstance(hidden, list) or not 1 <= len(hidden) <= mt._NEURAL_MAX_HIDDEN_LAYERS
        or any(isinstance(h, bool) or not isinstance(h, int)
               or not 1 <= h <= mt._NEURAL_MAX_HIDDEN_UNITS for h in hidden)
    ):
        return "hidden_out_of_range"
    try:
        epochs = int(params.get("epochs", 30))
        timeout_s = float(params.get("timeout_s", 30))
        int(params.get("seed", 0))
        float(params.get("lr", 0.01))
        float(params.get("val_split", 0.2))
    except (TypeError, ValueError):
        return "numeric_parameters_invalid"
    if not 1 <= epochs <= mt._NEURAL_MAX_EPOCHS:
        return "epochs_must_be_between_1_and_100"
    if not 1 <= timeout_s <= 60:
        return "timeout_s_must_be_between_1_and_60"
    return None


def _validate_control_parameters(kind, params):
    if kind == "neural_train_benchmark":
        return _validate_neural_train_parameters(params)
    if kind == "reasoning_benchmark":
        prompt = params.get("prompt")
        context = params.get("context") or ""
        if not isinstance(prompt, str) or not 1 <= len(prompt.strip()) <= 4000:
            return "prompt_must_be_1_to_4000_characters"
        if not isinstance(context, str) or len(context) > 4000:
            return "context_max_4000_characters"
        if params.get("require_live", True) not in (True, False):
            return "require_live_must_be_boolean"
        try:
            timeout_s = float(params.get("timeout_s", 90))
        except (TypeError, ValueError):
            return "timeout_s_must_be_numeric"
        if not 1 <= timeout_s <= 180:
            return "timeout_s_must_be_between_1_and_180"
        return None
    if kind != "forecast_consensus_benchmark":
        return None
    series = params.get("series") or params.get("values")
    if not isinstance(series, list) or not 2 <= len(series) <= 256:
        return "series_must_be_list_with_2_to_256_values"
    try:
        [float(value) for value in series]
    except (TypeError, ValueError):
        return "series_values_must_be_numeric"
    try:
        horizon = int(params.get("horizon", 1))
        timeout_s = float(params.get("timeout_s", 15))
    except (TypeError, ValueError):
        return "horizon_and_timeout_must_be_numeric"
    if not 1 <= horizon <= 10:
        return "horizon_must_be_between_1_and_10"
    if not 1 <= timeout_s <= 60:
        return "timeout_s_must_be_between_1_and_60"
    return None


async def handle_control_task(request):
    """نقطة تكليف آمنة: مصادقة صريحة، allowlist، target IDs فقط، وdry_run افتراضي."""
    if not _control_token_ok(request):
        return web.json_response({"ok": False, "error": "control_auth_required"}, status=401)
    try:
        body = await request.json()
    except Exception:
        return web.json_response({"ok": False, "error": "invalid_json"}, status=400)
    if not isinstance(body, dict):
        return web.json_response({"ok": False, "error": "json_object_required"}, status=400)
    kind = body.get("kind")
    if kind not in CONTROL_TASK_KINDS:
        return web.json_response({"ok": False, "error": "unsupported_control_task", "allowed": sorted(CONTROL_TASK_KINDS)}, status=400)
    node = request.app["node"]
    targets, error = _control_targets(node, body)
    if error:
        return web.json_response({"ok": False, "error": error}, status=400)
    task_id = body.get("task_id") or f"control_{__import__('uuid').uuid4().hex[:12]}"
    params = body.get("parameters") or {}
    if not isinstance(params, dict):
        return web.json_response({"ok": False, "error": "parameters_must_be_object"}, status=400)
    parameter_error = _validate_control_parameters(kind, params)
    if parameter_error:
        return web.json_response({"ok": False, "error": parameter_error}, status=400)
    dry_run = body.get("dry_run", True) is True
    if body.get("dry_run") not in (None, True, False):
        return web.json_response({"ok": False, "error": "dry_run_must_be_boolean"}, status=400)
    if kind in {"encrypted_rpc_roundtrip", "mesh_health_report", "forecast_consensus_benchmark", "neural_train_benchmark", "reasoning_benchmark"} and any(not t["has_public_key"] for t in targets):
        return web.json_response({"ok": False, "error": "peer_public_key_required_for_encrypted_task"}, status=409)
    plan = {
        "task_id": task_id, "kind": kind, "dry_run": dry_run,
        "targets": targets, "parameters": params,
        "safety": {"allowlist": True, "arbitrary_code": False, "external_url_input": False},
    }
    if dry_run:
        return web.json_response({"ok": True, "mode": "dry_run", "plan": plan})

    target_index = {t["id"]: i for i, t in enumerate(targets)}

    async def run_one(target):
        try:
            default_timeout = 30.0 if kind == "neural_train_benchmark" else 15.0
            if kind == "reasoning_benchmark":
                from ai.task_timeouts import remote_task_timeout
                default_timeout = remote_task_timeout("reasoning_request", default_timeout)
            timeout_s = float(params.get("timeout_s", default_timeout))
            if kind == "latency_benchmark":
                result = await node.ping_peer(target["host"], target["port"], timeout=timeout_s)
            elif kind == "capability_report":
                result = {"ok": True, "node_id": target["id"], "capabilities": (node._load_state().get("nodes", {}).get(target["id"], {}).get("capabilities") or [])}
            elif kind == "mesh_health_report":
                from ai import mesh_task_protocol as mt
                result = await node.dispatch_mesh_task(target["host"], target["port"], mt.KIND_HEALTH_REPORT, {"task_id": task_id}, target_id=target["id"], timeout=timeout_s)
            elif kind == "neural_train_benchmark":
                from ai import mesh_task_protocol as mt
                payload = {
                    "task_id": task_id, "x": params["x"], "y": params["y"],
                    "task": params.get("task", "regression"),
                    "hidden": params.get("hidden") or [16, 8],
                    "epochs": int(params.get("epochs", 30)),
                    "lr": float(params.get("lr", 0.01)),
                    "val_split": float(params.get("val_split", 0.2)),
                    "seed": int(params.get("seed", 0)) + target_index[target["id"]],
                }
                if params.get("predict") is not None:
                    payload["predict"] = params["predict"]
                result = await node.dispatch_mesh_task(target["host"], target["port"], mt.KIND_NEURAL_TRAIN, payload, target_id=target["id"], timeout=timeout_s)
            elif kind == "forecast_consensus_benchmark":
                from ai import mesh_task_protocol as mt
                payload = {"task_id": task_id, "series": params.get("series") or params.get("values"), "horizon": int(params.get("horizon", 1))}
                result = await node.dispatch_mesh_task(target["host"], target["port"], mt.KIND_PREDICT, payload, target_id=target["id"], timeout=timeout_s)
            elif kind == "reasoning_benchmark":
                from ai import mesh_task_protocol as mt
                payload = {
                    "task_id": task_id,
                    "prompt": params["prompt"],
                    "context": params.get("context") or "",
                    "require_live": params.get("require_live", True),
                }
                result = await node.dispatch_mesh_task(target["host"], target["port"], mt.KIND_REASONING, payload, target_id=target["id"], timeout=timeout_s)
            else:
                payload = {"task_id": task_id, "text": str(params.get("text") or "NSM encrypted control probe"), "mode": "control_probe"}
                result = await node.dispatch_mesh_task(target["host"], target["port"], "inference_request", payload, target_id=target["id"], timeout=timeout_s)
            return {"target": target["id"], "result": result}
        except Exception as exc:
            return {"target": target["id"], "ok": False, "error": f"{type(exc).__name__}: {exc}"}

    results = await asyncio.gather(*(run_one(t) for t in targets))
    response = {"ok": all(bool(r.get("result", r).get("ok")) for r in results), "mode": "executed", "plan": plan, "results": results}
    if kind == "neural_train_benchmark":
        from ai import mesh_task_protocol as mt
        trained = []
        for item in results:
            rpc = item.get("result") or {}
            inner = rpc.get("result") if isinstance(rpc, dict) else None
            if isinstance(inner, dict):
                trained.append(inner)
        response["aggregate"] = {"method": "neural_ensemble_mean", **mt.merge_neural_results(trained)}
    if kind == "reasoning_benchmark":
        from ai import mesh_task_protocol as mt
        reasoned, failed, no_result = [], [], []
        for item in results:
            rpc = item.get("result") or {}
            inner = rpc.get("result") if isinstance(rpc, dict) else None
            ok_inner = isinstance(inner, dict) and bool(inner.get("ok"))
            if isinstance(inner, dict):
                reasoned.append({**inner, "target": item["target"], "node_id": item["target"]})
            if not ok_inner:
                err = (inner or {}).get("error") or (rpc.get("error") if isinstance(rpc, dict) else None) or item.get("error") or "no_result"
                failed.append({"node": item["target"], "error": err})
                if not isinstance(inner, dict):
                    no_result.append({"ok": False, "node_id": item["target"], "error": str(err)})
        live = [r for r in reasoned if r.get("live_llm")]
        consensus = mt.merge_reasoning_results(reasoned + no_result)
        rep_updates = {}
        for nid, delta in mt.reputation_deltas_from_consensus(consensus).items():
            try:
                node.update_reputation(nid, delta=delta, reason="reasoning_consensus")
                rep_updates[nid] = delta
            except Exception as exc:
                logger.warning("reputation update failed for %s: %s", nid, exc)
        response["aggregate"] = {
            "method": "independent_reasoning_reports",
            "reputation_updates": rep_updates,
            "consensus": consensus,
            "nodes_ok": sum(bool(r.get("ok")) for r in reasoned),
            "nodes_live_llm": len(live),
            "providers": sorted({str(r.get("provider")) for r in reasoned if r.get("provider")}),
            "failed": failed,
            "reports": [{"node": r.get("target"), "provider": r.get("provider"), "model": r.get("model"), "live_llm": r.get("live_llm"), "answer": r.get("answer")} for r in reasoned],
        }

    if kind == "forecast_consensus_benchmark":
        forecasts = []
        for item in results:
            rpc = item.get("result") or {}
            forecast = rpc.get("result") if isinstance(rpc, dict) else None
            predictions = forecast.get("predictions") if isinstance(forecast, dict) else None
            if isinstance(predictions, list) and predictions:
                forecasts.append([float(value) for value in predictions])
        if forecasts:
            width = min(len(row) for row in forecasts)
            response["aggregate"] = {"method": "mean_by_horizon", "contributors": len(forecasts), "predictions": [round(sum(row[i] for row in forecasts) / len(forecasts), 6) for i in range(width)]}
        else:
            response["aggregate"] = {"method": "mean_by_horizon", "contributors": 0, "predictions": []}
    return web.json_response(response)


async def handle_dispatch_task(request):
    """
    البذرة تطلب · العامل ينفّذ · البذرة تتحقق.
    JSON:
      {
        "target_url": "http://worker:19901",   # أو
        "target_node_id": "external_live_1",  # يُستنتج من network_state
        "kind": "map_reduce_map",
        "payload": {...},
        "path": "/v2/first-task" | "/v2/task"
      }
    """
    import aiohttp
    node = request.app["node"]
    health = request.app.get("health")
    try:
        body = await request.json()
    except Exception:
        return web.json_response({"ok": False, "error": "invalid_json"}, status=400)

    target_url = (body.get("target_url") or "").rstrip("/")
    target_node_id = body.get("target_node_id")
    if not target_url and target_node_id:
        state = node._load_state()
        peer = (state.get("nodes") or {}).get(target_node_id) or {}
        host = peer.get("host")
        port = peer.get("port")
        if host and port:
            target_url = f"http://{host}:{port}"
    if not target_url:
        return web.json_response(
            {"ok": False, "error": "target_url_or_resolvable_target_node_id_required"},
            status=400,
        )

    path = body.get("path") or "/v2/first-task"
    if not path.startswith("/"):
        path = "/" + path
    kind = body.get("kind") or "map_reduce_map"
    payload = body.get("payload")
    if path.endswith("first-task"):
        req_body = body.get("task_body") or {
            "lines": (payload or {}).get("lines")
            or ["dispatch from seed", "worker executes", "seed verifies"],
            "kind": kind,
            "payload": payload or {},
        }
    else:
        req_body = {
            "kind": kind,
            "payload": payload or {"lines": ["dispatch", "task"], "op": "wordcount"},
            "local": True,
        }

    url = target_url + path
    try:
        timeout = aiohttp.ClientTimeout(total=float(body.get("timeout_s") or 30))
        async with aiohttp.ClientSession(timeout=timeout) as session:
            async with session.post(url, json=req_body) as resp:
                raw = await resp.text()
                try:
                    worker_result = json.loads(raw) if raw else {}
                except Exception:
                    return web.json_response({
                        "ok": False,
                        "error": "worker_non_json",
                        "status": resp.status,
                        "raw": raw[:500],
                    }, status=502)
                if resp.status >= 400:
                    return web.json_response({
                        "ok": False,
                        "error": "worker_http_error",
                        "status": resp.status,
                        "worker_result": worker_result,
                    }, status=502)
    except Exception as e:
        return web.json_response({"ok": False, "error": f"dispatch_failed:{e}"}, status=502)

    receipt = worker_result.get("receipt")
    result = worker_result.get("result")
    verification = None
    if health is not None and receipt and result is not None:
        verification = health.verify_receipt(receipt, result)
    elif receipt and result is not None:
        # تحقق مبسّط عبر مفتاح العامل المخزّن
        signer = receipt.get("node_id")
        key_path = node.keys_dir / f"{signer}.pub"
        verification = {"ok": False, "error": "no_health_layer"}
        if key_path.exists() and hasattr(node, "verify_signature"):
            digest = receipt.get("result_digest")
            # الاعتماد على health إن وُجدت فقط
            verification = {"ok": False, "error": "install_health_for_full_verify", "signer": signer}

    ok = bool(worker_result.get("ok")) and bool((verification or {}).get("ok"))
    return web.json_response({
        "ok": ok,
        "protocol": "nsm-dispatch-v1",
        "dispatcher_node_id": node.node_id,
        "target_url": target_url,
        "target_node_id": target_node_id or (receipt or {}).get("node_id"),
        "path": path,
        "worker_result": {
            "ok": worker_result.get("ok"),
            "task_id": worker_result.get("task_id"),
            "receipt": receipt,
            "result": result,
            "verification_on_worker": worker_result.get("verification"),
        },
        "verification_on_seed": verification,
        "loop": "seed_requests · worker_executes · seed_verifies",
    })


async def handle_learn_status(request):
    """مهارات العقدة + مؤشر القوة + آخر معرفة مستخلصة."""
    health = request.app.get("health")
    if health is None or getattr(health, "learning", None) is None:
        return web.json_response({"ok": False, "error": "learning_engine_unavailable"}, status=503)
    snap = health.learning.skills_snapshot()
    return web.json_response({
        "ok": True,
        "engine": "mesh_learning_v1",
        "node_id": request.app["node"].node_id,
        **snap,
        "recent_knowledge": health.learning.recent_knowledge(12),
    })


async def handle_learn_cycle(request):
    """يمر على سجل المهام ويعلّم الدروس الجديدة (تقوية ذاتية)."""
    health = request.app.get("health")
    if health is None or getattr(health, "learning", None) is None:
        return web.json_response({"ok": False, "error": "learning_engine_unavailable"}, status=503)
    log = health.recent_tasks(200)
    out = health.learning.consolidate(log)
    return web.json_response({"ok": True, "engine": "mesh_learning_v1", **out})

async def handle_ws(request):
    """معالج WebSocket موحّد عبر مسار الرسائل الموقّعة في LivingMeshNode.
    أُزيل مسار التجميع المركزي القديم (gradient_buffer / All-Reduce المحلي).
    كل الرسائل — بما فيها gradient_push — تمر عبر _handle_aiohttp_ws_msg.
    """
    ws = web.WebSocketResponse()
    await ws.prepare(request)
    node = request.app['node']

    # تتبع الاتصالات النشطة (للمراقبة فقط — ليس للتجميع المركزي)
    if not hasattr(node, 'active_connections') or node.active_connections is None:
        node.active_connections = set()
    node.active_connections.add(ws)

    try:
        async for msg in ws:
            if msg.type == web.WSMsgType.TEXT:
                try:
                    data = json.loads(msg.data)
                except Exception as e:
                    logger.warning(f"⚠️ Invalid WS JSON: {e}")
                    continue
                # مسار موحّد موقّع — يشمل peer_discovery و gradient_push و Gossip
                await node._handle_aiohttp_ws_msg(ws, data)
            elif msg.type == web.WSMsgType.ERROR:
                logger.error(f"WS connection closed with exception {ws.exception()}")
    finally:
        node.active_connections.discard(ws)

    return ws

def _parse_seed_url(url: str) -> dict:
    """يفسّر SEED_NODE_URL بصيغ: host:port | http(s)://host:port | ws(s)://host:port/path"""
    raw = (url or "").strip()
    if not raw:
        return {}
    cleaned = raw.replace("https://", "").replace("http://", "").replace("wss://", "").replace("ws://", "")
    cleaned = cleaned.split("/")[0]  # drop path
    host, port = cleaned, None
    if ":" in cleaned:
        host, port_s = cleaned.rsplit(":", 1)
        try:
            port = int(port_s)
        except ValueError:
            host, port = cleaned, None
    if port is None:
        port = 443 if ".hf.space" in host else 7860
    return {"id": "seed_node", "host": host, "port": port}


async def _wait_port_ready(host: str, port: int, timeout: float = 15.0) -> bool:
    import socket
    deadline = asyncio.get_event_loop().time() + timeout
    probe_host = "127.0.0.1" if host in ("0.0.0.0", "::") else host
    while asyncio.get_event_loop().time() < deadline:
        try:
            with socket.create_connection((probe_host, port), timeout=0.4):
                return True
        except OSError:
            await asyncio.sleep(0.15)
    return False


async def _start_cloudflare_tunnel(port: int, timeout: Optional[float] = None):
    """يشغّل Cloudflare Quick Tunnel (cloudflared) محلياً ويعيد (process, public_host).

    بدون بطاقة/حساب/تسجيل دخول — يحتاج فقط ثنائي cloudflared مثبتاً على الجهاز:
    https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/downloads/
    يُرجع (None, None) إن لم يوجد الثنائي أو فشل التشغيل، و(process, None) إن شُغّل
    لكن لم يظهر الرابط خلال المهلة.
    """
    if timeout is None:                       # 20ث كانت قصيرة على Colab المثقَل (نموذج + عدة عمليات)؛ قابلة للضبط
        try:
            timeout = float(os.getenv("NSM_TUNNEL_TIMEOUT", "60"))
        except ValueError:
            timeout = 60.0
    binary = shutil.which("cloudflared")
    if not binary:
        logger.warning(
            "⚠️ لم يتم العثور على cloudflared — تخطّي Cloudflare Tunnel. ثبّته من: "
            "https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/downloads/"
        )
        return None, None

    try:
        # --protocol http2: يفرض النقل عبر TCP:443 بدل QUIC/UDP الافتراضي.
        # شبكات الحاويات المقيّدة (Kaggle، Colab، وبعض شبكات الجوال) تُسقط UDP
        # الصادر صامتاً، فيعلّق cloudflared بلا أي رابط ولا خطأ واضح لمهلات
        # طويلة (راجع: cloudflare/cloudflared#758، وإصلاح run_mesh_seed_kaggle.py).
        proc = await asyncio.create_subprocess_exec(
            binary, "tunnel", "--protocol", "http2",
            "--url", f"http://127.0.0.1:{port}", "--no-autoupdate",
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
        )
    except Exception as e:
        logger.warning(f"⚠️ فشل تشغيل cloudflared: {e}")
        return None, None

    url_pattern = re.compile(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com")
    public_host = None
    tail: List[str] = []                      # آخر أسطر خرج cloudflared لتشخيص الفشل

    async def _read_until_url():
        nonlocal public_host
        while True:
            line = await proc.stdout.readline()
            if not line:
                break
            text = line.decode(errors="ignore")
            tail.append(text.rstrip())
            del tail[:-8]
            match = url_pattern.search(text)
            if match:
                public_host = match.group(0)
                break

    try:
        await asyncio.wait_for(_read_until_url(), timeout=timeout)
    except asyncio.TimeoutError:
        logger.warning(f"⚠️ لم يظهر رابط trycloudflare.com خلال {timeout:.0f}ث — آخر خرج cloudflared: "
                       + (" | ".join(tail) if tail else "(لا شيء؛ غالباً الاتصال الصادر محجوب أو بطيء)"))
    if public_host is None and proc.returncode is not None:
        logger.warning(f"⚠️ خرج cloudflared برمز {proc.returncode}: " + " | ".join(tail))

    if public_host:
        host_only = public_host.replace("https://", "").replace("http://", "")
        logger.info(f"🌍 Cloudflare Tunnel جاهز: {public_host}")
        return proc, host_only

    return proc, None


async def main():
    parser = argparse.ArgumentParser(description="NSM Distributed Node Launcher")
    parser.add_argument("--id", type=str, help="Node ID (default: mesh_seed or NODE_ID)")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Host IP to bind")
    parser.add_argument("--port", type=int, default=7860, help="Port to listen on")
    parser.add_argument("--seed-host", type=str, help="Seed node host IP")
    parser.add_argument("--seed-port", type=int, help="Seed node port")
    parser.add_argument("--data-dir", type=str, help="Isolated data directory for this node")
    parser.add_argument("--pow-mine", dest="pow_mine", action="store_true", default=None,
                        help="فعّل تعدين سلسلة NSM الداخلية (مفعّل افتراضياً)")
    parser.add_argument("--no-pow-mine", dest="pow_mine", action="store_false",
                        help="أوقف التعدين المحلي مع استمرار ترحيل والتحقق من كتل الأقران")
    parser.set_defaults(pow_mine=None)
    parser.add_argument("--btc-p2p", dest="btc_p2p", action="store_true", default=None,
                        help="اتصل بشبكة Bitcoin P2P الحقيقية (استقبال معاملات/كتل وبثها). معطّل افتراضياً؛ أو NSM_BTC_P2P=1")
    parser.add_argument("--no-btc-p2p", dest="btc_p2p", action="store_false")
    parser.add_argument(
        "--tunnel", action="store_true",
        help="شغّل Cloudflare Quick Tunnel تلقائياً وأعلن رابطه العام كـ seed حقيقي (بدون بطاقة/حساب)",
    )
    args = parser.parse_args()
    mining_enabled = pow_mining_enabled(args.pow_mine, os.getenv("NSM_POW_MINING"))

    node_id = args.id or os.getenv("NODE_ID", "mesh_seed")
    bind_host = args.host
    port = int(os.getenv("PORT", args.port))

    # مجلد بيانات معزول لكل عقدة (هوية + network_state مستقلان)
    root = Path(__file__).resolve().parent.parent
    default_data = root / "artifacts" / "living_mesh" / "nodes" / node_id
    data_dir = args.data_dir or os.getenv("NSM_NODE_DATA_DIR") or str(default_data)

    hf_space_id = os.getenv("SPACE_ID")
    if hf_space_id:
        space_user, space_name = hf_space_id.split("/")
        node_host = f"{space_user}-{space_name}.hf.space".replace("_", "-").lower()
    else:
        node_host = bind_host if bind_host != "0.0.0.0" else "127.0.0.1"

    tunnel_proc = None
    tunnel_host = None
    use_tunnel = args.tunnel or os.getenv("NSM_CLOUDFLARE_TUNNEL") == "1"
    if use_tunnel and not hf_space_id:
        tunnel_proc, tunnel_host = await _start_cloudflare_tunnel(port)
        if tunnel_host:
            node_host = tunnel_host

    logger.info(f"🔮 Initializing node id={node_id} data_dir={data_dir}")
    node = LivingMeshNode(node_id=node_id, host=node_host, port=port, data_dir=data_dir)
    pow_network = PowNetworkService(node, asyncio.get_running_loop())
    if tunnel_host:
        # Cloudflare Tunnel يعرض 443 فقط للخارج؛ الاستماع المحلي يبقى على port الأصلي
        node.port = 443
        logger.info(f"🔗 seed حقيقي جاهز — لعقدة أخرى: --seed-host {node_host} --seed-port 443")

    seed_nodes = []
    env_seed_url = os.getenv("SEED_NODE_URL")
    if env_seed_url:
        parsed = _parse_seed_url(env_seed_url)
        if parsed:
            seed_nodes.append(parsed)
            logger.info(f"🌐 Seed via SEED_NODE_URL: {parsed['host']}:{parsed['port']}")
    elif args.seed_host:
        seed_nodes.append({
            "id": "seed_node",
            "host": args.seed_host,
            "port": int(args.seed_port or 7860),
        })

    app = web.Application()
    app["node"] = node
    app["health"] = NodeHealthLayer(node)
    app["pow_network"] = pow_network
    btc_gateway = None
    app["btc_recent"] = collections.deque(maxlen=20)
    if btc_p2p_enabled(args.btc_p2p, os.getenv("NSM_BTC_P2P")):
        async def _on_btc_event(kind, data):
            item = {k: v for k, v in data.items() if k != "hex"}
            app["btc_recent"].append({"kind": kind, "ts": time.time(), **item})
            logger.info("₿ btc %s %s", kind, item.get("txid") or item.get("hash"))
            await btc_bridge.publish_event(kind, data)
        btc_gateway = gateway_from_env(on_event=_on_btc_event)
        btc_bridge = BtcMeshBridge(node, btc_gateway)
        app["btc_gateway"] = btc_gateway
        app["btc_bridge"] = btc_bridge
    app.add_routes([
        web.get("/v2/btc/status", handle_btc_status),
        web.post("/v2/btc/broadcast_tx", handle_btc_broadcast_tx),
        web.post("/v2/btc/submit_block", handle_btc_submit_block),
        web.get("/status", handle_status),
        web.get("/health", handle_health),
        web.get("/v2/status", handle_v2_status),
        web.get("/v2/pow/status", handle_pow_status),
        web.get("/v2/join-info", handle_join_info),
        web.post("/v2/join", handle_join),
        web.post("/v2/accept-peer-key", handle_accept_peer_key),
        web.get("/v2/routes", handle_routes),
        web.get("/v2/tasks", handle_tasks),
        web.get("/v2/learn/status", handle_learn_status),
        web.post("/v2/learn/cycle", handle_learn_cycle),
        web.post("/v2/task", handle_submit_task),
        web.post("/v2/job", handle_submit_job),
        web.get("/v2/jobs", handle_list_jobs),
        web.post("/v2/collective-summary", handle_collective_summary),
        web.post("/v2/collective-search", handle_collective_search),
        web.post("/v2/web-task", handle_web_task),
        web.post("/v2/predict", handle_predict_task),
        web.post("/v2/first-task", handle_first_verified_task),
        web.post("/v2/dispatch-task", handle_dispatch_task),
        web.post("/v2/control/task", handle_control_task),
        web.post("/v2/wallet/{action}", handle_wallet),   # معطّلة افتراضياً (NSM_WALLET_ENABLED=1) + توكن + تحويل محلي فقط
        web.get("/dashboard", handle_dashboard),
        web.get("/pricing", handle_pricing),
        web.get("/v2/product", handle_product_catalog),
        web.post("/v2/product/summarize", handle_product_summarize),
        web.get("/ws", handle_ws),
        web.get("/", handle_status),
    ])

    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, bind_host, port)
    await site.start()

    ready = await _wait_port_ready(bind_host, port, timeout=15.0)
    if not ready:
        logger.error(f"❌ Port {port} not ready — node will still attempt to run")
    else:
        logger.info(f"✅ Readiness OK — port {port} accepting connections")

    node.join_network(seed_nodes=seed_nodes)
    # إن وُجدت بذرة: اطلب الأقران فعلياً عبر الشبكة
    for s in seed_nodes:
        try:
            ok = await node.request_peers(s["host"], int(s["port"]))
            logger.info(f"🔎 request_peers → {s['host']}:{s['port']} ok={ok}")
        except Exception as e:
            logger.warning(f"⚠️ request_peers failed: {e}")

    sync_report = await pow_network.sync_from_peers()
    if sync_report.get("peer_count"):
        logger.info("⛓️ Initial PoW chain sync: %s blocks accepted from %s peers",
                    sync_report.get("blocks_accepted"), sync_report.get("synced_peers"))

    if btc_gateway is not None:
        await btc_gateway.start()
        logger.info("₿ Bitcoin P2P gateway started on %s (verification: structure+PoW only)", btc_gateway.net.name)

    if mining_enabled:
        pow_network.start_mining()
        logger.info("⛏️ NSM PoW mining active on this node; peers verify and ACK each block (target: 1s)")
    else:
        logger.info("NSM PoW mining disabled; relay and peer verification remain active")
    logger.info(f"🚀 NSM Node '{node.node_id}' LIVE on {bind_host}:{port} (advertise {node_host}:{node.port})")

    stop_event = asyncio.Event()

    async def pow_sync_loop():
        while not stop_event.is_set():
            try:
                await asyncio.wait_for(stop_event.wait(), timeout=15.0)
            except asyncio.TimeoutError:
                try:
                    report = await pow_network.sync_from_peers()
                    if report.get("blocks_accepted"):
                        logger.info("⛓️ PoW anti-entropy: accepted %s missing blocks",
                                    report["blocks_accepted"])
                except Exception as exc:
                    logger.warning("PoW chain sync failed: %s", exc)

    pow_sync_task = asyncio.create_task(pow_sync_loop())

    async def heartbeat_loop():
        tick = 0
        while not stop_event.is_set():
            try:
                node.send_heartbeat()
                stale_sec = int(os.getenv("NSM_PEER_STALE_SEC", "45"))
                # فحص نشط للمشتبه بهم أولاً (انظر probe_stale_peers): بدونه كانت
                # العقد الحيّة تُعلَن ميتة خطأً كل دورة لأن عتبة الخمول < دورة التحديث.
                try:
                    await node.probe_stale_peers(
                        stale_after=stale_sec * 0.8,
                        max_probes=int(os.getenv("NSM_STALE_PROBES_PER_TICK", "10")),
                    )
                except Exception as e:
                    logger.debug(f"probe_stale_peers skipped: {e}")
                # علّم العقد المتوقفة stale/offline عبر last_seen
                dead = node.check_network_health(timeout_seconds=stale_sec)
                if dead:
                    logger.info(f"📴 Marked stale/offline: {dead}")
                tick += 1
                # إعادة اكتشاف الأقران الدورية (بذور + عيّنة gossip + قرين offline) صارت
                # مسؤولية مراقب node.resync_peers() الذي يبدأه join_network — حلقة موازية
                # هنا كانت تضاعف الطلبات لكل بذرة. الفاصل: NSM_PEER_SYNC_INTERVAL_SEC.
                if tick % 4 == 0:
                    try:
                        health = await node.measure_peers_health(timeout=4.0)
                        reachable = sum(1 for h in health if h.get("ok"))
                        logger.info(f"📶 Peer health: {reachable}/{len(health)} reachable")
                    except Exception as e:
                        logger.warning(f"⚠️ Peer health check failed: {e}")
            except Exception as e:
                logger.error(f"❌ heartbeat error: {e}")
            try:
                await asyncio.wait_for(stop_event.wait(), timeout=15.0)
            except asyncio.TimeoutError:
                pass

    hb_task = asyncio.create_task(heartbeat_loop())

    try:
        await asyncio.Future()
    finally:
        stop_event.set()
        hb_task.cancel()
        pow_sync_task.cancel()
        pow_network.stop_mining()
        if btc_gateway is not None:
            await btc_gateway.stop()
        try:
            node.mark_offline()
        except Exception:
            pass
        await runner.cleanup()
        if tunnel_proc is not None:
            try:
                tunnel_proc.terminate()
            except Exception:
                pass
        logger.info("👋 Node shutdown complete")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        logger.info("👋 Node shutting down gracefully (KeyboardInterrupt)...")
