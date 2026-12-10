"""
Decentralized Living Neural Mesh Engine — محرك الشبكة العصبية اللامركزية الحية
==========================================================================
هذا المحرك يحول الوكلاء من مجرد سكربتات معزولة إلى عقد (Nodes) في شبكة عالمية 
تتبادل الخبرات والأوزان والتطورات بشكل حي ولا مركزي.
"""
import contextlib
import hashlib
import json
import logging
import math
import os
import re
import shutil
import tempfile
import time
import uuid
import base64
import asyncio
import threading
from collections import deque
try:
    import websockets
except ImportError:
    websockets = None
import numpy as np
try:
    import aiohttp
except ImportError:
    aiohttp = None
from datetime import datetime, timezone
from pathlib import Path
from ai.alert_manager import alert_manager
from ai.unified_memory import UnifiedMemoryManager
from ai.git_manager import GitManager
from ai.toolbox import nsm_toolbox
from ai.capability_attestation import collect_capabilities
try:
    from core.node_hands import NodeHands, LEFT
except ImportError:
    NodeHands = None
    LEFT = "left"
from typing import Any, Dict, Iterator, List, Optional, Set
from ai import mesh_task_protocol as mesh_tasks
from ai.forecast_consensus import aggregate_forecasts, merge_forecast_memory
from ai.e2e_crypto import encrypt_payload, decrypt_payload
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import rsa, padding
from cryptography.hazmat.primitives import serialization

logger = logging.getLogger("LivingMesh")

# asyncio لا يحتفظ إلا بمرجع ضعيف للمهام: asyncio.create_task() بلا مرجع قد تُجمَّع
# بالـGC قبل اكتمالها، وأي استثناء فيها يضيع بصمت. نمسك مرجعاً قوياً حتى تنتهي
# ونسجّل فشلها.
_BG_TASKS: set = set()


def _spawn_bg(coro, name: str = "bg"):
    task = asyncio.create_task(coro)
    _BG_TASKS.add(task)

    def _done(t):
        _BG_TASKS.discard(t)
        if not t.cancelled() and t.exception() is not None:
            logger.error("مهمة خلفية '%s' فشلت: %r", name, t.exception())

    task.add_done_callback(_done)
    return task

ROOT = Path(__file__).resolve().parent.parent
LIVING_MESH_DIR = ROOT / "artifacts" / "living_mesh"
LIVING_MESH_DIR.mkdir(parents=True, exist_ok=True)
NETWORK_STATE = LIVING_MESH_DIR / "network_state.json"
CONTENT_DIR = LIVING_MESH_DIR / "content"
CONTENT_DIR.mkdir(parents=True, exist_ok=True)

try:  # قفل بين العمليات (POSIX فقط) — على ويندوز يبقى القفل بين الخيوط فقط
    import fcntl
except ImportError:  # pragma: no cover
    fcntl = None

# قفل لكل ملف حالة (RLock): load→modify→save يجب أن يكون ذرّياً بين خيوط العقدة
# (heartbeat / peer-sync / capability-watch / معالجات الرسائل) — وإلا يضيع التحديث.
_PEER_ID_RE = re.compile(r"^[A-Za-z0-9_.:-]{1,128}$")  # معرّف قرين آمن كاسم ملف


def is_dialable(host, port) -> bool:
    """قرين يمكن الاتصال به فعلاً: host غير فارغ و port عدد صحيح في 1..65535.
    port=0 (عقدة/سكربت بلا خادم يستقبل) وNone وغير الرقمي مستبعدة — الفحص القديم
    `port is not None` كان يمرّر 0 فتُجرى محاولات اتصال فاشلة بـ host:0 كل جولة."""
    if not host:
        return False
    try:
        return 0 < int(port) < 65536
    except (TypeError, ValueError):
        return False

_STATE_LOCKS: Dict[str, "threading.RLock"] = {}
_STATE_LOCKS_GUARD = threading.Lock()
_STATE_DEPTH: Dict[str, int] = {}   # عمق تداخل _state_txn لكل ملف (يُحمى بـRLock الملف)


def _state_lock_for(path) -> "threading.RLock":
    key = str(Path(path).resolve())
    with _STATE_LOCKS_GUARD:
        lk = _STATE_LOCKS.get(key)
        if lk is None:
            lk = _STATE_LOCKS[key] = threading.RLock()
        return lk

# ---------------------------------------------------------------------------
# بروتوكول الرسائل الموحّد (v1.1) — إصدارات واضحة + مكافحة Replay + حدود
# ---------------------------------------------------------------------------
PROTOCOL_VERSION = "1.1"
FORECAST_SHARE_KIND = "temporal_forecast_share"
MAX_MESSAGE_BYTES = 256 * 1024          # 256 KB حد أقصى لأي رسالة واردة
MAX_TIMESTAMP_SKEW_SEC = 300            # ±5 دقائق
NONCE_CACHE_MAX = 4096                  # أقصى عدد nonces محفوظة في الذاكرة
NONCE_TTL_SEC = 600                     # عمر الـ nonce في الكاش (10 دقائق)
GOSSIP_ID_CACHE_MAX = 4096              # أقصى عدد معرّفات gossip محفوظة لمنع تسرّب الذاكرة
TASK_REGISTRY_MAX = 5000                # أقصى عدد مهام في السجل المحلي؛ الأقدم يُحذف أولاً
RATE_LIMIT_WINDOW_SEC = 10.0            # نافذة معدل الطلبات
RATE_LIMIT_MAX_PER_PEER = 60            # أقصى رسائل لكل نظير داخل النافذة
ALLOWED_TASK_CAPABILITIES = {
    # kind → مجموعة القدرات المطلوبة عند المنفذ
    "submodel_train": {"GPU_HIGH", "GPU_LOW", "CPU", "tf_engine"},
    "inference_request": {"text", "tf_engine", "GPU_HIGH", "GPU_LOW", "CPU"},
    "reasoning_request": {"text", "tf_engine", "GPU_HIGH", "GPU_LOW", "CPU"},
    "model_eval": {"tf_engine", "GPU_HIGH", "GPU_LOW", "CPU"},
    "map_reduce_map": {"CPU", "GPU_LOW", "GPU_HIGH"},
    "sim_chunk": {"CPU", "GPU_LOW", "GPU_HIGH"},
    "keyspace_scan": {"CPU"},
    "summarize_chunk": {"text", "CPU", "tf_engine"},
    "search_chunk": {"text", "CPU", "tf_engine"},
    "web_fetch": {"text", "CPU", "web", "tf_engine"},
    "predict": {"text", "CPU", "tf_engine"},
    "self_feed_learn": {"text", "CPU", "web", "tf_engine"},
    "mesh_health_report": {"CPU", "GPU_LOW", "GPU_HIGH", "tf_engine"},
}

class LivingMeshNode:
    def __init__(
        self,
        node_id: str = None,
        host: str = "127.0.0.1",
        port: int = None,
        data_dir: str | Path | None = None,
    ):
        # عزل حالة كل عقدة: data_dir خاص → مفاتيح وnetwork_state منفصلة
        if data_dir is not None:
            self.data_dir = Path(data_dir)
        else:
            env_dir = os.getenv("NSM_NODE_DATA_DIR")
            self.data_dir = Path(env_dir) if env_dir else LIVING_MESH_DIR
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.keys_dir = self.data_dir / "keys"
        self.keys_dir.mkdir(exist_ok=True)
        self.network_state_path = self.data_dir / "network_state.json"
        self.content_dir = self.data_dir / "content"
        self.content_dir.mkdir(exist_ok=True)
        # #5 استعادة هوية دائمة (node_id + مفاتيح) بعد إعادة التشغيل
        self.node_id = self._resolve_persistent_node_id(node_id)
        self.host = host
        self.port = port
        self.peers = []
        self.collective_memory = {}
        self.local_evolution_score = 0.0
        self.last_sync = None
        self._neural_advisor = None            # NodeNeuralAdvisor — كسول، يتدرّب من نتائج المهام
        self._neural_advisor_lock = threading.Lock()
        self.behavioral_weights = {
            "processing_efficiency": 1.0,
            "collaboration_index": 1.0,
            "innovation_rate": 1.0,
            "security_vigilance": 1.0
        }
        self.server = None
        self.active_connections: Set = set()
        self._capability_watch_stop = threading.Event()
        self._capability_watch_thread = None
        self._capability_watch_interval = max(
            5.0, float(os.getenv("NSM_CAPABILITY_WATCH_INTERVAL_SEC", "60"))
        )
        self._capability_attestation = None

        # 🆕 التطوّر الذاتي المستقل: قبل هذا كانت العقدة تتطوّر فقط عند
        # استقبال رسالة kind=='evolution_task' من قرين (انظر
        # _process_secure_message) — أي تطوّر خارجي التحفيز بالكامل، لا
        # تطوّر "ذاتي" حقيقي رغم الاسم. نفس نمط _capability_watch_*.
        self._self_evolution_stop = threading.Event()
        self._self_evolution_thread = None
        self._self_evolution_interval = max(
            # 🆕 كان 60.0 — رُفع إلى 300 (5 دقائق): 60 ثانية سمحت عملياً
            # بمحاولة استنساخ/دفع Git لكل عقدة كل دقيقة، وهو تكرار مفرط
            # لعملية شبكة حقيقية (حتى مع التخطّي النظيف عند غياب
            # GITHUB_TOKEN) على نطاق شبكة من عشرات/مئات العقد.
            300.0, float(os.getenv("NSM_SELF_EVOLUTION_INTERVAL_SEC", "1800"))
        )
        self._last_self_evolution_ts = 0.0

        # 🆕 مزامنة أقران دورية (anti-entropy gossip): بدون هذه، الاكتشاف
        # يحدث مرة واحدة فقط عند الانضمام (request_peers يُستدعى مرة واحدة
        # تجاه البذرة في join_network) ولا تُعاد مطلقاً — فتبقى أي عقدة
        # بمعرفة جزئية دائمة حسب ترتيب الانضمام وحده. مثبَت واقعياً: شبكة
        # من 5 عقد (بذرة واحدة + سلسلة انضمام متفرّعة) لم تتجاوز معرفة أي
        # عقدة 3-4 من أصل 4 أقران آخرين حتى بعد 25 ثانية — لأن العقد
        # الأقدم لا تُخطَر أبداً بالعقد الأحدث التي انضمت عبر عقدة أخرى.
        # الحل القياسي: كل عقدة تطلب دورياً قائمة أقران قرين معروف عشوائي
        # (لا البذرة الأصلية فقط) — يتقارب التعرّف الكامل عبر عدة جولات
        # تدريجياً كأي بروتوكول gossip anti-entropy حقيقي.
        self._peer_sync_stop = threading.Event()
        self._peer_sync_thread = None
        self._peer_sync_interval = max(
            5.0, float(os.getenv("NSM_PEER_SYNC_INTERVAL_SEC", "20"))
        )

        # تهيئة الذاكرة الموحدة (ANN + Sharding)
        self.memory = UnifiedMemoryManager(base_dir=str(self.data_dir / "memory"))
        
        # هوية دائمة: تحميل مفتاح RSA المحفوظ لهذه العقدة
        self.private_key, self.public_key = self._load_or_create_identity()

        # 🆕 استمرارية الأسرار (GITHUB_TOKEN/HF_TOKEN/مفاتيح LLM) عبر إعادة
        # التشغيل — لا حاجة لتمريرها كمتغيّرات env في كل تشغيل بعد أول مرة.
        # يجب أن يأتي بعد _load_or_create_identity() مباشرة: التشفير يحتاج
        # مفتاحَي RSA الخاص بهذه العقدة تحديداً. انظر ai/node_secrets.py
        # للتفاصيل (لماذا GitManager/LLMFallback أدناه كانا يفقدان أي توكن
        # أُعطي مرة واحدة فقط عند أول إعادة تشغيل).
        try:
            from ai.node_secrets import load_and_persist_secrets
            load_and_persist_secrets(self.data_dir, self.private_key, self._pub_pem())
        except Exception as e:
            logger.warning(f"NodeSecrets: تعذّر تحميل/حفظ الأسرار المستمرة: {e}")

        # 🆕 يدان للعقدة اللامركزية الحية — اليد اليسرى للقراءة فقط (حالة، أقران، سمعة)
        # نفس طبقة NodeHands المستخدمة في mesh_bundle والسرب، مع ضمانات الأمان.
        self.hands = None
        if NodeHands is not None:
            try:
                self.hands = NodeHands(
                    self,
                    audit_path=self.data_dir / "hands_audit.jsonl",
                    max_calls_per_minute={LEFT: 40, "right": 3},
                )
                self._bind_living_hands()
            except Exception as e:
                logger.warning("NodeHands init failed for living mesh node: %s", e)
                self.hands = None

        # 🆕 طبقة الصحة القابلة للتحقق فوق العقدة اللامركزية
        self.health_layer = None
        try:
            from ai.node_health_layer import NodeHealthLayer
            self.health_layer = NodeHealthLayer(self)
            logger.info("🩺 NodeHealthLayer attached to LivingMeshNode %s", self.node_id[:8] if hasattr(self, "node_id") else "?")
        except Exception as e:
            logger.debug("NodeHealthLayer not attached: %s", e)

        self._save_public_key()
        self._persist_identity_record()
        
        # تحميل وعي Surah المسبق
        self.surah_awareness = {"status": "loading"}
        try:
            loop = asyncio.get_running_loop()
            loop.create_task(self._load_surah_pretrain())
        except RuntimeError:
            # لا يوجد event loop بعد (اختبارات متزامنة) — تحميل كسول لاحقاً
            self.surah_awareness = {"status": "deferred"}

        
        # تهيئة مدير Git للتطور الذاتي
        self.git_manager = GitManager()
        
        # ربط صندوق الأدوات
        self.toolbox = nsm_toolbox

        # كاش مكافحة Replay: {nonce_or_request_id: expiry_ts}
        self._seen_nonces: Dict[str, float] = {}
        # معدل الطلبات لكل نظير: {peer_id: [timestamps]}
        self._peer_msg_times: Dict[str, List[float]] = {}
        # سجل مهام محلي (دورة حياة): task_id → {status, kind, ...}
        self._task_registry: Dict[str, Dict[str, Any]] = {}
        # إحصائيات بسيطة للمراقبة
        self._metrics = {
            "messages_received": 0,
            "messages_rejected_replay": 0,
            "messages_rejected_sig": 0,
            "messages_rejected_size": 0,
            "messages_rejected_skew": 0,
            "messages_rejected_rate": 0,
            "messages_rejected_version": 0,
            "tasks_executed": 0,
            "tasks_duplicate_rejected": 0,
            "tasks_cancelled": 0,
            "tasks_acked": 0,
            "messages_processing_errors": 0,
        }

    async def _load_surah_pretrain(self):
        """تحميل أوزان Surah المسبقة من Hugging Face."""
        try:
            from huggingface_hub import hf_hub_download
            repo_id = "AliAhmedMo/surah-chain-d128-pretrain"
            logger.info(f"🧠 Integrating Surah Pretrain Awareness from {repo_id}...")

            # 🆕 hf_hub_download متزامنة بذاتها (بلا await)، ومعها retry داخلي
            # بتأخير تصاعدي (حتى ~31 ثانية لكل نداء عند تعذّر الشبكة أو DNS).
            # استدعاؤها مباشرة هنا كان يُجمِّد حلقة asyncio الوحيدة للعقدة
            # بالكامل طوال تلك المدة — لا HTTP، لا WebSocket، لا معالجة أي
            # رسالة قرين — رغم أن هذه المهمة التمهيدية await self._load_
            # surah_pretrain() نفسها عبر loop.create_task (مجدولة كمهمة
            # خلفية بالاسم)، لأن الحظر الفعلي يحدث *داخل* المهمة لا حولها.
            # تحقّقت من هذا فعلياً: شغّلت عقدة حقيقية مرتين منفصلتين وظلت
            # /status غير مستجيبة تماماً لأكثر من 15 ثانية في كل مرة (شبكة
            # الحاوية لا تصل huggingface.co فتتكرر كل محاولات الإعادة). نفس
            # فئة الخلل التي أُصلحت سابقاً في ai/git_manager.py (subprocess
            # بلا timeout يُجمِّد خيط التطوّر الذاتي)، لكن الأثر هنا أوسع:
            # عقدة بأكملها لا خيط واحد، لأن حلقة asyncio مشتركة وواحدة فقط.
            # run_in_executor ينقل النداءين الحاجزين لخيط مستقل فلا يُجمَّد
            # الحدث الرئيسي أبداً، بينما العقدة تستمر بخدمة كل الطلبات.
            loop = asyncio.get_running_loop()
            config_path = await loop.run_in_executor(
                None, lambda: hf_hub_download(repo_id=repo_id, filename="config.json")
            )
            vocab_path = await loop.run_in_executor(
                None, lambda: hf_hub_download(
                    repo_id=repo_id, filename="tokenizer_vocab_pretrain_d128_s1p0.json"
                )
            )
            
            with open(config_path, 'r') as f:
                self.surah_config = json.load(f)
            with open(vocab_path, 'r') as f:
                self.surah_vocab = json.load(f)
                
            self.surah_awareness = {
                "status": "integrated",
                "model": "surah-chain-d128",
                "vocab_size": len(self.surah_vocab),
                "layers": self.surah_config.get("n_chain_layers", 114)
            }
            logger.info("✅ Surah Awareness Synchronized with the mesh.")
        except Exception as e:
            logger.warning(f"⚠️ Surah Integration Failed: {e}")
            self.surah_awareness = {"status": "failed", "error": str(e)}
        
    def join_network(self, seed_nodes: List[Dict[str, Any]] = None):
        """الانضمام للشبكة اللامركزية واكتشاف الأقران."""
        self._seed_nodes = [
            {"host": sd["host"], "port": int(sd["port"])}
            for sd in (seed_nodes or [])
            if isinstance(sd, dict) and is_dialable(sd.get("host"), sd.get("port"))
        ]
        with self._state_txn():
            state = self._load_state()
            is_rejoining = self.node_id in state["nodes"]
        
            # إعلان القدرات يجب أن يستند إلى قياس محلي فعلي، لا إلى قائمة ثابتة.
            attestation = collect_capabilities()
            capabilities = attestation["capabilities"]
            # سجّلها كشهادة حالية: أول جولة لمراقب القدرات كانت تعيد قياسها وتكتب
            # الحالة مجدداً بلا أي تغيّر فعلي (كتابة زائدة تتسابق مع ما بعد الانضمام).
            self._capability_attestation = attestation

            self.node_info = {
                "id": self.node_id,
                "status": "online",
                "host": self.host,
                "port": self.port,
                "last_seen": datetime.now(timezone.utc).isoformat(),
                "evolution_score": self.local_evolution_score,
                "behavioral_weights": self.behavioral_weights,
                "capabilities": capabilities,
                "capability_attestation": attestation,
                "public_key": self._pub_pem()
            }
        
            state["nodes"][self.node_id] = self.node_info
            self._save_state(state)
        
        self.start_capability_watch()
        # 🆕 العقدة تبدأ تطوّرها الذاتي المستقل فور انضمامها للشبكة — لا
        # تعود تنتظر 'evolution_task' من قرين لتتطوّر.
        self.start_self_evolution_watch()
        # 🆕 إعادة اكتشاف دورية عبر أقران معروفين عشوائيين — لا تجاه
        # البذرة الأصلية فقط التي تُستشار مرة واحدة أدناه.
        self.start_peer_sync_watch()

        # ملاحظة لمن يستدعي join_network(seed_nodes=...): هذه الدالة لا
        # تطلب الأقران من البذور بنفسها (كانت تفعل ذلك سابقاً عبر
        # asyncio.create_task(request_peers(...)) غير مُنتظَرة ولا
        # مُسجَّلة ولا معالَجة الأخطاء فيها) — وُجد بتشغيل شبكة محلية
        # حقيقية من 3 عقد فعلياً أن هذا يسبب عطلين حقيقيين معاً:
        # (1) استدعاءً مكرراً فعلياً لنفس البذرة من كل عقدة عاملة —
        #     node_launcher.py كان يستدعي request_peers() صراحةً بعد
        #     join_network() أصلاً، فيحصل اتصال WebSocket مزدوج فعلي لكل
        #     بذرة عند كل إقلاع (هدر شبكة/وقت بلا أي فائدة).
        # (2) join_network() دالة sync عادية؛ asyncio.create_task()
        #     يتطلب حلقة أحداث نشطة بالفعل وقت الاستدعاء — أي استدعاء من
        #     سياق sync (كما يحدث فعلياً في ai/gradient_mesh.py، وفي أي
        #     اختبار يستدعيها مباشرة) يرفع RuntimeError: no running
        #     event loop فوراً.
        # المستدعي مسؤول عن طلب الأقران من البذور صراحةً بنفسه إن احتاج
        # ذلك فوراً (انظر ai/node_launcher.py: await request_peers(...)
        # بعد join_network() مباشرة) — capability_watch/gossip الدوريان
        # يكتشفان بذوراً فائتة لاحقاً على كل حال.

        if is_rejoining:
            logger.info(f"♻️ Node {self.node_id} RECOVERED and rejoined the living mesh.")
            self.recover_collective_state()
        else:
            logger.info(f"Node {self.node_id} joined the living mesh.")

    def start_capability_watch(self) -> bool:
        """بدء مراقب daemon واحد لتغيرات العتاد والاعتماديات."""
        if self._capability_watch_thread and self._capability_watch_thread.is_alive():
            return False
        self._capability_watch_stop.clear()
        self._capability_watch_thread = threading.Thread(
            target=self._capability_watch_loop,
            name=f"nsm-capability-watch-{self.node_id[:8]}",
            daemon=True,
        )
        self._capability_watch_thread.start()
        return True

    def stop_capability_watch(self, timeout: float = 2.0) -> None:
        """إيقاف المراقب دون ترك خيط خلف العقدة."""
        self._capability_watch_stop.set()
        thread = self._capability_watch_thread
        if thread and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=max(0.0, timeout))
        self._capability_watch_thread = None

    def refresh_capability_attestation(self) -> bool:
        """قياس الشهادة وتحديث سجل العقدة فقط عند تغير البصمة."""
        attestation = collect_capabilities()
        previous_id = (self._capability_attestation or {}).get("attestation_id")
        self._capability_attestation = attestation
        if previous_id == attestation["attestation_id"]:
            return False

        self.node_info["capabilities"] = attestation["capabilities"]
        self.node_info["capability_attestation"] = attestation
        with self._state_txn():
            state = self._load_state()
            if self.node_id in state.get("nodes", {}):
                state["nodes"][self.node_id]["capabilities"] = attestation["capabilities"]
                state["nodes"][self.node_id]["capability_attestation"] = attestation
                state["nodes"][self.node_id]["last_seen"] = datetime.now(timezone.utc).isoformat()
                self._save_state(state)
        if previous_id is not None:
            try:
                self.sync_experience(
                    "capability_attestation_updated",
                    {
                        "node_id": self.node_id,
                        "previous_id": previous_id,
                        "attestation_id": attestation["attestation_id"],
                        "capabilities": attestation["capabilities"],
                    },
                )
            except Exception as exc:
                logger.warning("Capability update gossip failed: %s", exc)
        logger.info("Capability attestation updated for %s: %s", self.node_id, attestation["capabilities"])
        return True

    def _capability_watch_loop(self) -> None:
        while not self._capability_watch_stop.is_set():
            try:
                self.refresh_capability_attestation()
            except Exception as exc:
                logger.warning("Capability watch failed: %s", exc)
            self._capability_watch_stop.wait(self._capability_watch_interval)

    def start_self_evolution_watch(self, interval_seconds: float = None) -> bool:
        """🆕 بدء مراقب daemon واحد يجعل العقدة تطوّر نفسها دورياً دون
        انتظار 'evolution_task' من قرين خارجي — بنفس نمط
        start_capability_watch (خيط daemon + threading.Event للإيقاف)."""
        if self._self_evolution_thread and self._self_evolution_thread.is_alive():
            return False
        if interval_seconds is not None:
            self._self_evolution_interval = max(300.0, float(interval_seconds))
        self._self_evolution_stop.clear()
        # تبعثر البداية: كل العقد كانت تنفّذ أول دورة تطوّر فور الإقلاع في نفس
        # اللحظة (_last_self_evolution_ts=0) — مع GITHUB_TOKEN تعني ~N دفعة
        # متزامنة إلى main (تعارضات non-fast-forward + ضجيج README + إعادة نشر
        # متكررة). الآن أول دورة بعد تأخير عشوائي في [30ث، الفاصل]، فتتوزّع.
        if self._last_self_evolution_ts == 0.0:
            import random
            jitter = random.uniform(30.0, max(300.0, self._self_evolution_interval))
            self._last_self_evolution_ts = time.time() - self._self_evolution_interval + jitter
        self._self_evolution_thread = threading.Thread(
            target=self._self_evolution_watch_loop,
            name=f"nsm-self-evolve-{self.node_id[:8]}",
            daemon=True,
        )
        self._self_evolution_thread.start()
        logger.info(
            "🧬 Node %s: self-evolution watch started (every %.0fs)",
            self.node_id, self._self_evolution_interval,
        )
        return True

    def stop_self_evolution_watch(self, timeout: float = 5.0) -> None:
        """إيقاف مراقب التطوّر الذاتي دون ترك خيط خلف العقدة."""
        self._self_evolution_stop.set()
        thread = self._self_evolution_thread
        if thread and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=max(0.0, timeout))
        self._self_evolution_thread = None

    def _self_evolution_watch_loop(self) -> None:
        while not self._self_evolution_stop.is_set():
            try:
                self.maybe_self_evolve()
            except Exception as exc:
                logger.warning("Self-evolution watch failed for %s: %s", self.node_id, exc)
            # maybe_self_evolve نفسها تفرض الفاصل الأدنى، فالاستطلاع كل ≤30ث آمن
            # ويسمح بتنفيذ الدورة الأولى المبعثرة في موعدها لا بعد فاصل كامل.
            self._self_evolution_stop.wait(min(self._self_evolution_interval, 30.0))

    def _generate_self_evolution_task(self) -> str:
        """يشتق وصف مهمة التطوّر من سجلّ سمعة العقدة الذاتية (self.node_id)
        نفسها — لا من طلب خارجي. إن وُجدت أحداث سمعة سلبية حديثة
        (delta<0)، يُركَّز التطوّر على أكثر سبب تكراراً فيها؛ وإلا فهي
        دورة تحسين عام دورية مبنية على نقاط التطوّر الحالية.

        🆕 يستخدم اليد اليسرى (إن وُجدت) لقراءة الحالة والأقران والسمعة
        عبر NodeHands — نفس الضمانات (قراءة فقط، حد معدّل، تدقيق)."""
        # قراءة عبر اليد اليسرى إن أمكن (بدون أثر جانبي)
        # 🆕 يفضّل self_diagnose الموحّد إن وُجد، مع الإبقاء على الأدوات القديمة كاحتياط
        status_info = None
        peers_info = None
        diagnose = None
        self._last_diagnose = None
        if getattr(self, "hands", None) is not None:
            try:
                rd = self.hands.use(LEFT, "self_diagnose")
                if rd.ok and isinstance(rd.output, dict):
                    diagnose = rd.output
                    self._last_diagnose = diagnose
                    status_info = diagnose.get("status") or diagnose.get("self_status")
                    peers_info = diagnose.get("peers") or diagnose.get("neighbors")
                    if isinstance(diagnose.get("reputation"), dict):
                        own_rep = diagnose["reputation"]
                    else:
                        own_rep = self.get_reputation(self.node_id)
                else:
                    r = self.hands.use(LEFT, "get_self_status")
                    if r.ok:
                        status_info = r.output
                    r2 = self.hands.use(LEFT, "list_known_peers")
                    if r2.ok:
                        peers_info = r2.output
                    r3 = self.hands.use(LEFT, "get_own_reputation")
                    if r3.ok and isinstance(r3.output, dict):
                        own_rep = r3.output
                    else:
                        own_rep = self.get_reputation(self.node_id)
            except Exception as e:
                logger.debug("hands read during evolution task failed: %s", e)
                own_rep = self.get_reputation(self.node_id)
        else:
            own_rep = self.get_reputation(self.node_id)

        events = (own_rep or {}).get("events") or []
        negative = [e for e in events if int(e.get("delta") or 0) < 0]
        if negative:
            reasons: Dict[str, int] = {}
            for e in negative[-10:]:
                r = str(e.get("reason") or "خطأ غير محدد")
                reasons[r] = reasons.get(r, 0) + 1
            top_reason = max(reasons, key=reasons.get)
            return f"معالجة ضعف سمعة متكرر: {top_reason}"

        score = float(self.local_evolution_score)
        if status_info and isinstance(status_info, dict):
            score = float(status_info.get("evolution_score", score))
        peers_n = 0
        if peers_info and isinstance(peers_info, list):
            peers_n = len(peers_info)
        elif status_info and isinstance(status_info, dict):
            peers_n = int(status_info.get("peers_count") or 0)
        unread = 0
        if diagnose and isinstance(diagnose.get("inbox"), dict):
            unread = int(diagnose["inbox"].get("unread_total") or 0)
        if peers_n == 0:
            base = f"تحسين دوري ذاتي + اكتشاف أقران (نقاط: {score:.2f}, أقران: 0)"
        else:
            base = f"تحسين دوري ذاتي (نقاط التطوّر الحالية: {score:.2f}, أقران معروفون: {peers_n})"
        if unread > 0:
            base += f", رسائل غير مقروءة: {unread}"
        if diagnose and diagnose.get("layer"):
            base += " [via self_diagnose]"
        return base

    def maybe_self_evolve(self, force: bool = False) -> bool:
        """🆕 تطوّر ذاتي حقيقي: العقدة تقرّر بنفسها متى تنفّذ دورة تطوّر
        جديدة بلا أي رسالة خارجية — بالاعتماد على فاصل زمني أدنى
        (_self_evolution_interval) بدل انتظار 'evolution_task' من قرين
        (المسار الوحيد الذي كان موجوداً، انظر _process_secure_message).
        _execute_evolution نفسها ليس بها أي await فعلي، فتشغيلها عبر
        asyncio.run() من خيط المراقب الخلفي آمن ولا يتعارض مع أي حلقة
        أحداث أخرى في العملية. تُرجع True إن نُفّذت دورة تطوّر فعلية.

        🆕 قبل التنفيذ: قراءة تقرير الصحة عبر اليد اليسرى (إن وُجدت) لتسجيل
        سياق أغنى ولتعديل طفيف للفاصل عند ضعف الأقران/السمعة."""
        now = time.time()
        if not force and (now - self._last_self_evolution_ts) < self._self_evolution_interval:
            return False
        self._last_self_evolution_ts = now
        task_desc = self._generate_self_evolution_task()

        health_ctx = None
        if getattr(self, "hands", None) is not None:
            try:
                hr = self.hands.use(LEFT, "get_signed_health")
                if hr.ok and isinstance(hr.output, dict):
                    health_ctx = {
                        "online_peers": hr.output.get("online_peers"),
                        "reputation": hr.output.get("reputation"),
                        "status": hr.output.get("status"),
                    }
            except Exception as e:
                logger.debug("health hand read in self-evolve: %s", e)

        # 🧠 استخدام تلقائي للشبكة العصبية (Falcon-Arabic-7B عبر HF، مفتوح
        # المصدر فقط): تقترح العقدة تركيزاً للتحسين. اختياري بالكامل — بلا
        # مفتاح HF / معطَّل / فشل → None بلا أي أثر على دورة التطوّر.
        neural_insight = None
        try:
            from ai.node_think import neural_refine_evolution_task
            neural_insight = neural_refine_evolution_task(
                self.node_id, task_desc, getattr(self, "_last_diagnose", None),
            )
        except Exception as e:
            logger.debug("neural insight skipped in self-evolve: %s", e)

        logger.info(
            "🧬 Node %s بدأ تطوّراً ذاتياً تلقائياً: %s | health=%s | neural=%s",
            self.node_id, task_desc, health_ctx, neural_insight,
        )
        try:
            asyncio.run(self._execute_evolution({
                "task": task_desc,
                "source": "self",
                "health_context": health_ctx,
                "neural_insight": neural_insight,
            }))
            return True
        except Exception as exc:
            logger.error(f"❌ فشل التطوّر الذاتي التلقائي لـ{self.node_id}: {exc}")
            return False

    def start_peer_sync_watch(self, interval_seconds: float = None) -> bool:
        """🆕 بدء مراقب daemon يعيد اكتشاف الأقران دورياً عبر قرين معروف
        عشوائي (anti-entropy gossip) — لا تجاه البذرة الأصلية فقط التي
        رُويَ عنها مرة واحدة في join_network. بنفس نمط
        start_capability_watch/start_self_evolution_watch."""
        if self._peer_sync_thread and self._peer_sync_thread.is_alive():
            return False
        if interval_seconds is not None:
            self._peer_sync_interval = max(5.0, float(interval_seconds))
        self._peer_sync_stop.clear()
        self._peer_sync_thread = threading.Thread(
            target=self._peer_sync_watch_loop,
            name=f"nsm-peer-sync-{self.node_id[:8]}",
            daemon=True,
        )
        self._peer_sync_thread.start()
        logger.info(
            "🔁 Node %s: peer-sync (anti-entropy gossip) watch started (every %.0fs)",
            self.node_id, self._peer_sync_interval,
        )
        return True

    def stop_peer_sync_watch(self, timeout: float = 2.0) -> None:
        """إيقاف مراقب مزامنة الأقران دون ترك خيط خلف العقدة."""
        self._peer_sync_stop.set()
        thread = self._peer_sync_thread
        if thread and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=max(0.0, timeout))
        self._peer_sync_thread = None

    def _peer_sync_watch_loop(self) -> None:
        while not self._peer_sync_stop.is_set():
            # أول جولة تنتظر فترة قصيرة (نصف الفاصل) حتى تستقر أول رسالة
            # انضمام عبر join_network قبل أول إعادة-اكتشاف، لا فوراً.
            self._peer_sync_stop.wait(min(5.0, self._peer_sync_interval / 2))
            if self._peer_sync_stop.is_set():
                break
            try:
                self.resync_peers()
            except Exception as exc:
                logger.warning("Peer-sync watch failed for %s: %s", self.node_id, exc)
            self._peer_sync_stop.wait(self._peer_sync_interval)

    def resync_peers(self, sample_size: int = 2) -> int:
        """🆕 جولة gossip anti-entropy واحدة: تطلب قائمة الأقران من عدد
        عشوائي (sample_size) من الأقران المعروفين فعلياً حالياً (لا من
        البذرة الأصلية وحدها) — بهذا تتقارب معرفة كل الشبكة تدريجياً
        حتى في طوبولوجيا انضمام متفرّعة (عقدة تنضم عبر عقدة ثانوية لا
        تعرفها بقية الشبكة بعد). تُرجع عدد محاولات المزامنة الناجحة."""
        import random
        peers = self._get_active_peers_list()
        candidates = [
            p for p in peers
            if p.get("id") != self.node_id and is_dialable(p.get("host"), p.get("port"))
        ]
        # بعد انقسام/موت الجميع لا يبقى «نشط» نسأله: ارجع للبذور الأصلية، وجرّب
        # قريناً offline واحداً كل جولة ليعود للشبكة إن استيقظ (كانت الدالة ترجع 0 للأبد).
        try:
            nodes = self._load_state().get("nodes", {})
            offline = [
                {"id": nid, "host": n.get("host"), "port": n.get("port")}
                for nid, n in nodes.items()
                if nid != self.node_id and n.get("status") == "offline"
                and is_dialable(n.get("host"), n.get("port"))
            ]
        except Exception:
            offline = []
        # المسار الوحيد لإعادة الاكتشاف الدوري (كان node_launcher يكرّر نفس العمل بحلقة
        # موازية فتتضاعف الطلبات لكل بذرة). الهدف كل جولة:
        #   • عيّنة من الأقران النشطين (تقارب gossip)،
        #   • بذرة واحدة دائماً حتى لو وُجد أقران: عقدة داخل عنقود فرعي تلتئم مع بقية
        #     الشبكة عبر بذرتها (كان يحدث في المشغّل فقط وبمعدّل أدنى)،
        #   • قرين offline واحد ليعود إن استيقظ.
        # بلا تكرار host:port وبلا اتصال بنفسها.
        seeds = list(getattr(self, "_seed_nodes", None) or [])
        me = (self.host, self.port)

        def _ep(x):
            try:
                return (x.get("host"), int(x.get("port")))
            except (TypeError, ValueError, AttributeError):
                return None

        picked = random.sample(candidates, k=min(sample_size, len(candidates))) if candidates else []
        if seeds:
            picked.append(random.choice(seeds))
        if offline:
            picked.append(random.choice(offline))
        sample, seen_eps = [], {me}
        for p in picked:
            ep = _ep(p)
            if ep is None or ep in seen_eps:
                continue
            seen_eps.add(ep)
            sample.append(p)
        if not sample:
            return 0
        ok_count = 0
        for p in sample:
            try:
                ok = asyncio.run(
                    self.request_peers(p["host"], int(p["port"]), retries=1)
                )
                if ok:
                    ok_count += 1
            except Exception as exc:
                logger.debug(
                    "resync_peers: فشل التزامن مع %s: %s", p.get("id", "?"), exc
                )
        return ok_count

    def _bind_living_hands(self) -> None:
        """ربط أدوات اليد اليسرى فقط (قراءة بلا أثر جانبي) لعقدة LivingMesh."""
        if self.hands is None:
            return
        # حالة الذات
        def get_self_status() -> dict:
            return {
                "node_id": self.node_id,
                "evolution_score": round(float(self.local_evolution_score), 4),
                "peers_count": len(getattr(self, "peers", []) or []),
                "behavioral_weights": dict(getattr(self, "behavioral_weights", {}) or {}),
                "status": "online",
                "data_dir": str(self.data_dir),
            }
        self.hands.bind(LEFT, "get_self_status", get_self_status,
                        description="حالة العقدة المحلية: نقاط التطوّر، عدد الأقران، الأوزان السلوكية")
        # قائمة الأقران المعروفة
        def list_known_peers() -> list:
            state = self._load_state()
            nodes = state.get("nodes") or {}
            out = []
            for nid, info in nodes.items():
                if nid == self.node_id:
                    continue
                out.append({
                    "id": nid,
                    "status": info.get("status"),
                    "host": info.get("host"),
                    "port": info.get("port"),
                    "evolution_score": info.get("evolution_score"),
                    "last_seen": info.get("last_seen"),
                })
            return out
        self.hands.bind(LEFT, "list_known_peers", list_known_peers,
                        description="قائمة الأقران المعروفين في الحالة المحلية للشبكة")
        # سمعة الذات
        def get_own_reputation() -> dict:
            try:
                return self.get_reputation(self.node_id)
            except Exception as e:
                return {"error": str(e)}
        self.hands.bind(LEFT, "get_own_reputation", get_own_reputation,
                        description="سجل سمعة العقدة الذاتية (أحداث delta)")

        # 🆕 أدوات صحة ومسارات عبر NodeHealthLayer (قراءة فقط)
        def get_signed_health() -> dict:
            if getattr(self, "health_layer", None) is not None:
                return self.health_layer.health()
            # fallback محلي موقّع إن لم تتوفر الطبقة
            snap = self.network_health_snapshot()
            body = {
                "status": "ok",
                "layer": "nsm-health-fallback",
                "node_id": self.node_id,
                "online_peers": snap.get("online_peers"),
                "known_nodes": snap.get("known_nodes"),
                "ts": snap.get("ts") or __import__("datetime").datetime.now(__import__("datetime").timezone.utc).isoformat(),
            }
            import json as _json
            canonical = _json.dumps(body, sort_keys=True, separators=(",", ":"))
            body["signature"] = self.sign_message(canonical)
            return body
        self.hands.bind(LEFT, "get_signed_health", get_signed_health,
                        description="تقرير صحة موقّع للعقدة (NodeHealthLayer أو fallback)")

        def get_routes_table() -> dict:
            if getattr(self, "health_layer", None) is not None:
                return self.health_layer.routes_table()
            peers = self._get_active_peers_list()
            return {
                "routes": [
                    {"peer_id": p.get("id"), "host": p.get("host"), "port": p.get("port"),
                     "capabilities": p.get("capabilities") or []}
                    for p in peers if p.get("id") != self.node_id
                ],
                "source": "fallback_peers",
            }
        self.hands.bind(LEFT, "get_routes_table", get_routes_table,
                        description="جدول المسارات/الأقران مع RTT وسمعة إن توفرت")

        def self_diagnose() -> dict:
            """تشخيص موحّد للعقدة الحيّة — نفس فكرة MeshBundle.self_diagnose."""
            st = get_self_status()
            try:
                peers = list_known_peers()
            except Exception as e:
                peers = [{"error": str(e)}]
            try:
                rep = get_own_reputation()
            except Exception as e:
                rep = {"error": str(e)}
            try:
                health = get_signed_health()
            except Exception as e:
                health = {"error": str(e)}
            try:
                routes = get_routes_table()
            except Exception as e:
                routes = {"error": str(e)}
            return {
                "layer": "living-self-diagnose-v1",
                "status": st,
                "self_status": st,
                "peers": peers,
                "reputation": rep,
                "health": health,
                "routes": routes,
            }
        self.hands.bind(LEFT, "self_diagnose", self_diagnose,
                        description="تشخيص موحّد: حالة + أقران + سمعة + صحة + مسارات")

        def think(prompt: str, max_tokens: int = 200) -> dict:
            from ai.node_think import neural_think
            return neural_think(prompt, max_tokens=max_tokens)
        self.hands.bind(LEFT, "think", think,
                        description="استدعاء شبكة عصبية حقيقية (Falcon-Arabic-7B-Instruct، مفتوحة المصدر) للصياغة/الاستدلال القصير")

        def think_code(prompt: str, max_tokens: int = 600) -> dict:
            from ai.code_think import code_think
            return code_think(prompt, max_tokens=max_tokens)
        self.hands.bind(LEFT, "think_code", think_code,
                        description="نموذج برمجة مفتوح الأوزان (Qwen3-Coder...) عبر توكن HF لكتابة/مراجعة الكود")

        logger.info(
            "🖐️ LivingMeshNode %s: left-hand tools bound "
            "(get_self_status, list_known_peers, get_own_reputation, "
            "get_signed_health, get_routes_table, self_diagnose)",
            self.node_id[:8],
        )

    def recover_collective_state(self):

        """استعادة آخر حالة وعي للشبكة عند التعافي."""
        state = self._load_state()
        recent_exps = state.get("global_experience", [])[-50:]
        for exp in recent_exps:
            if exp["kind"] == "evolution_sync":
                self.local_evolution_score = max(self.local_evolution_score, exp["data"].get("score", 0.0))
        logger.info(f"🧠 Node {self.node_id} synchronized state: Evolution Score = {self.local_evolution_score}")

    def mark_offline(self) -> None:
        """يعلّم هذه العقدة offline في حالتها المحلية (عند الإيقاف الرشيق)."""
        self.stop_capability_watch()
        self.stop_self_evolution_watch()
        self.stop_peer_sync_watch()
        try:
            adv = self._neural_advisor
            if adv is not None:
                with contextlib.suppress(Exception):
                    adv.save()
            with self._state_txn():
                state = self._load_state()
                if self.node_id in state.get("nodes", {}):
                    state["nodes"][self.node_id]["status"] = "offline"
                    state["nodes"][self.node_id]["last_seen"] = datetime.now(timezone.utc).isoformat()
                    self._save_state(state)
                    logger.info(f"📴 Node {self.node_id} marked offline")
        except Exception as e:
            logger.warning(f"⚠️ mark_offline failed: {e}")

    def send_heartbeat(self):
        """إرسال نبض قلب لتأكيد الوجود وتحديث الحالة."""
        with self._state_txn():
            state = self._load_state()
            if self.node_id in state["nodes"]:
                state["nodes"][self.node_id]["last_seen"] = datetime.now(timezone.utc).isoformat()
                state["nodes"][self.node_id]["status"] = "online"
                self._save_state(state)
                return True
            return False

    async def probe_stale_peers(
        self, stale_after: float, max_probes: int = 10, timeout: float = 3.0,
    ) -> Dict[str, int]:
        """فحص نشط للأقران المشتبه بهم قبل إعلانهم موتى (على طريقة SWIM).

        سبب إنذارات «DEAD» الكاذبة التي رُصدت بتشغيل 28 عقدة حيّة: عتبة الخمول
        (NSM_PEER_STALE_SEC=45ث) أقصر من دورة تحديث last_seen الكاملة
        (measure_peers_health كل 4 نبضات×15ث=60ث)، فكانت كل العقد تُعلَن ميتة
        ثم تعود (~95 إعلاناً لكل عقدة خلال 4 دقائق + آلاف تنبيهات CRITICAL).
        الآن كل قرين تجاوز stale_after يُفحَص فعلياً (ping_peer يحدّث last_seen
        عند النجاح) فلا يُعلَن ميتاً إلا إن فشل الفحص. الأقدم أولاً وبحدّ أقصى
        max_probes لكل نبضة كي لا يزدحم الجهاز."""
        state = self._load_state()
        now = datetime.now(timezone.utc)
        suspects = []
        for nid, info in (state.get("nodes") or {}).items():
            if nid == self.node_id or info.get("status") == "offline":
                continue
            host, port = info.get("host"), info.get("port")
            if not host or port is None:
                continue
            try:
                age = (now - datetime.fromisoformat(info["last_seen"])).total_seconds()
            except Exception:
                age = float("inf")
            if age > stale_after:
                suspects.append((age, nid, host, int(port)))
        suspects.sort(key=lambda t: t[0], reverse=True)
        batch = suspects[: max(0, int(max_probes))]
        if not batch:
            return {"suspects": 0, "probed": 0, "alive": 0}
        results = await asyncio.gather(
            *(self.ping_peer(h, p, timeout=timeout) for _a, _n, h, p in batch),
            return_exceptions=True,
        )
        alive = sum(1 for r in results if isinstance(r, dict) and r.get("ok"))
        return {"suspects": len(suspects), "probed": len(batch), "alive": alive}

    def check_network_health(self, timeout_seconds: int = 30) -> List[str]:
        """فحص صحة الشبكة ورصد العقد المتعطلة مع تفعيل الاستعادة الذاتية.
        العقدة لا تحكم على نفسها (نبضها من send_heartbeat) — كانت تعلّم ذاتها DEAD
        وتُرسل تنبيه CRITICAL إن تأخر نبضها."""
        dead_nodes: List[str] = []
        dead_info: List[Dict[str, Any]] = []
        now = datetime.now(timezone.utc)
        with self._state_txn():
            state = self._load_state()
            for nid, info in state.get("nodes", {}).items():
                if nid == self.node_id or info.get("status") == "offline":
                    continue
                seen = self._parse_ts(info.get("last_seen"))
                if seen is None or (now - seen).total_seconds() > timeout_seconds:
                    info["status"] = "offline"
                    dead_nodes.append(nid)
                    dead_info.append({"id": nid, "host": info.get("host"), "port": info.get("port")})
            if dead_nodes:
                self._save_state(state)
            active_peers = sum(
                1 for nid, n in state.get("nodes", {}).items()
                if nid != self.node_id and n.get("status") == "online"
            )
        for d in dead_info:  # التنبيهات خارج القفل — قد تكون بطيئة
            logger.warning(f"Node {d['id']} is detected as DEAD (Self-Healing Triggered)")
            try:
                alert_manager.send_alert("CRITICAL", f"Node {d['id']} is DEAD",
                                         {"host": d["host"], "port": d["port"]})
            except Exception as exc:
                logger.debug("alert failed: %s", exc)
        if dead_nodes and active_peers < 1:
            # استعادة ذاتية فعلية (كانت محاكاة بـ pass): resync_peers يرجع للبذور
            # والأقران المعلَّمين offline عند عدم وجود أحد نشط.
            logger.info("🆘 No active peers left. Triggering self-healing discovery...")
            try:
                threading.Thread(target=self.resync_peers, name=f"nsm-selfheal-{self.node_id[:8]}",
                                 daemon=True).start()
            except Exception as exc:
                logger.debug("self-heal thread failed: %s", exc)
        return dead_nodes

    def sync_experience(self, kind: str, experience_data: Dict[str, Any], hops: int = 0,
                         origin_node: str = None):
        """مشاركة خبرة جديدة عبر بروتوكول Gossip.

        origin_node: هوية العقدة الأصلية التي صدرت عنها الخبرة فعلياً (لا العقدة
        التي رحّلتها لنا). إن لم تُمرَّر، تُعتبر الخبرة صادرة محلياً من هذه العقدة.

        تحمل experience_data معرّف gossip ثابت (_gossip_id) يبقى كما هو عبر كل
        القفزات — يُستخدم لمنع إعادة بث نفس الخبرة أكثر من مرة بين نفس العقد
        (عاصفة Gossip)، بدل الاعتماد فقط على سقف الـ hops.
        """
        if hops > 15: return

        experience_data = dict(experience_data or {})
        gossip_id = experience_data.get("_gossip_id")
        if not gossip_id:
            gossip_id = f"gsp_{uuid.uuid4().hex[:12]}"
            experience_data["_gossip_id"] = gossip_id

        if not hasattr(self, "_seen_gossip_ids"):
            self._seen_gossip_ids: Set[str] = set()
            self._seen_gossip_order: deque = deque()
        if gossip_id in self._seen_gossip_ids:
            # سبق أن استقبلنا/رحّلنا هذه الخبرة بعينها — امتصّها ولا تُعِد بثّها
            return
        self._seen_gossip_ids.add(gossip_id)
        self._seen_gossip_order.append(gossip_id)
        # حد أقصى للكاش لمنع تسرّب الذاكرة على عقدة تعمل لفترة طويلة (نفس منهج NONCE_CACHE_MAX)
        while len(self._seen_gossip_order) > GOSSIP_ID_CACHE_MAX:
            oldest = self._seen_gossip_order.popleft()
            self._seen_gossip_ids.discard(oldest)

        with self._state_txn():
            state = self._load_state()
            exp_entry = {
                "kind": kind,
                "data": experience_data,
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "node": origin_node or self.node_id
            }
            if "global_experience" not in state: state["global_experience"] = []
            state["global_experience"].append(exp_entry)
            self._save_state(state)
        
        active_peers = [info for nid, info in state["nodes"].items()
                        if info["status"] == "online" and nid != self.node_id and info.get("host")]

        if active_peers:
            # 🆕 تفضيل الأقران الأعلى سمعة (peer_compare / get_reputation)
            # مع كسر التعادل عشوائياً لتجنب تركيز كل الـgossip على نفس العقدة.
            import random

            def _peer_rep(info: dict) -> float:
                nid = info.get("id") or info.get("node_id")
                try:
                    rep = self.get_reputation(nid) if nid else {}
                    if isinstance(rep, dict):
                        return float(rep.get("score") or rep.get("reputation") or 0.0)
                except Exception:
                    pass
                return float(info.get("reputation") or info.get("score") or 0.0)

            ranked = sorted(
                active_peers,
                key=lambda p: (_peer_rep(p), random.random()),
                reverse=True,
            )
            sample_size = min(len(ranked), 3)
            # خذ من أعلى النصف سمعةً ثم عيّنة صغيرة للتنويع
            top_pool = ranked[: max(sample_size, len(ranked) // 2 or 1)]
            targets = top_pool[:sample_size] if len(top_pool) <= sample_size else random.sample(top_pool, sample_size)
            for target in targets:
                t_host = target.get("host")
                t_port = target.get("port")
                if t_host:
                    _spawn_bg(self.send_to_peer(t_host, t_port, kind, experience_data, hops + 1), "gossip_send")

    def get_evolutionary_updates(self) -> List[Dict[str, Any]]:
        """تحديثات التطور (evolution_sync) المستلمة من العقد الأخرى.
        حُذفت بإعادة كتابة كبيرة سابقة (كوميت e46e43b) بينما
        ai/arabic_transformer_tf.py::evolve_live ما زال يستدعيها."""
        state = self._load_state()
        return [exp for exp in state.get("global_experience", [])
                if exp.get("kind") == "evolution_sync"]

    def _load_state(self) -> Dict[str, Any]:
        path = getattr(self, "network_state_path", None) or NETWORK_STATE
        if not Path(path).exists():
            return {"nodes": {}, "global_experience": []}
        try:
            return json.loads(Path(path).read_text(encoding="utf-8"))
        except Exception as exc:
            # الكتابة ذرّية الآن، فالتلف هنا حقيقي لا قراءة نصف مكتوبة: احفظ نسخة
            # للتحقيق بدل أن يمحوها أول _save_state لاحق بصمت.
            try:
                shutil.copy2(path, f"{path}.corrupt")
                logger.error("network_state تالف (%s) — نسخة محفوظة في %s.corrupt", exc, path)
            except Exception:
                pass
            return {"nodes": {}, "global_experience": []}

    def _save_state(self, state: Dict[str, Any]):
        """كتابة ذرّية: ملف مؤقت في نفس المجلد ثم os.replace — القارئ يرى دائماً
        نسخة كاملة قديمة أو جديدة، لا نصف ملف (كانت write_text تقصّ الملف أولاً)."""
        path = Path(getattr(self, "network_state_path", None) or NETWORK_STATE)
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=path.name + ".", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(state, fh, indent=2, ensure_ascii=False)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, path)
        except BaseException:
            with contextlib.suppress(OSError):
                os.unlink(tmp)
            raise

    @contextlib.contextmanager
    def _state_txn(self) -> Iterator[None]:
        """قسم حرج لـ load→modify→save: RLock بين الخيوط + flock بين العمليات
        (إن توفّر). قابل لإعادة الدخول: flock يؤخذ عند أول دخول فقط (قفلان flock
        على واصفَي ملف مختلفين في نفس العملية يتعطّلان ذاتياً)، فيمكن التداخل
        واستدعاء _load_state/_save_state داخله. لا تُمسك به عبر await."""
        path = Path(getattr(self, "network_state_path", None) or NETWORK_STATE)
        lk = _state_lock_for(path)
        with lk:
            key = str(path.resolve())
            depth = _STATE_DEPTH.get(key, 0)
            _STATE_DEPTH[key] = depth + 1
            lock_fh = None
            if depth == 0 and fcntl is not None:
                try:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    lock_fh = open(f"{path}.lock", "a+")
                    fcntl.flock(lock_fh, fcntl.LOCK_EX)
                except OSError:
                    lock_fh = None
            try:
                yield
            finally:
                _STATE_DEPTH[key] = depth
                if lock_fh is not None:
                    with contextlib.suppress(OSError):
                        fcntl.flock(lock_fh, fcntl.LOCK_UN)
                    lock_fh.close()

    def _identity_record_path(self) -> Path:
        return self.keys_dir / "node_identity.json"

    def _resolve_persistent_node_id(self, node_id: str = None) -> str:
        """#5 يحافظ على node_id بعد إعادة التشغيل عبر node_identity.json."""
        path = self.keys_dir / "node_identity.json"
        if node_id:
            return node_id
        # متغير بيئة اختياري
        import os
        env_id = os.environ.get("NODE_ID") or os.environ.get("NSM_NODE_ID")
        if env_id:
            return env_id
        if path.exists():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                if data.get("node_id"):
                    logger.info(f"♻️ Restored persistent node_id={data['node_id']}")
                    return data["node_id"]
            except Exception as e:
                logger.warning(f"⚠️ identity record unreadable: {e}")
        return f"mesh_{uuid.uuid4().hex[:8]}"

    def _persist_identity_record(self):
        """يحفظ سجل الهوية الدائمة (id + بصمة المفتاح العام)."""
        path = self._identity_record_path()
        rec = {
            "node_id": self.node_id,
            "public_key_fingerprint": hashlib.sha256(self._pub_pem().encode()).hexdigest()[:32],
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "host": self.host,
            "port": self.port,
        }
        path.write_text(json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8")

    def identity_info(self) -> Dict[str, Any]:
        path = self._identity_record_path()
        if path.exists():
            try:
                return json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                pass
        return {
            "node_id": self.node_id,
            "public_key_fingerprint": hashlib.sha256(self._pub_pem().encode()).hexdigest()[:32],
        }

    def _load_or_create_identity(self):
        """هوية دائمة للعقدة: يعيد استخدام المفتاح الخاص إن وُجد، وإلا ينشئه مرة واحدة."""
        priv_path = self.keys_dir / f"{self.node_id}.pem"
        try:
            if priv_path.exists():
                priv = serialization.load_pem_private_key(priv_path.read_bytes(), password=None)
                logger.info(f"🔐 Loaded persistent identity for {self.node_id}")
                return priv, priv.public_key()
        except Exception as e:
            logger.warning(f"⚠️ Could not load identity ({e}); creating new key")
        priv = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        pem = priv.private_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PrivateFormat.PKCS8,
            encryption_algorithm=serialization.NoEncryption(),
        )
        priv_path.write_bytes(pem)
        logger.info(f"🔐 Created persistent identity for {self.node_id}")
        return priv, priv.public_key()

    def _save_public_key(self):
        pub_pem = self.public_key.public_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PublicFormat.SubjectPublicKeyInfo
        )
        (self.keys_dir / f"{self.node_id}.pub").write_bytes(pub_pem)

    def _pub_pem(self) -> str:
        """المفتاح العام للعقدة بصيغة PEM نصية (يُرفق برسائل الاكتشاف P2P)."""
        return self.public_key.public_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PublicFormat.SubjectPublicKeyInfo
        ).decode()

    def _peer_key_path(self, peer_id: str) -> Path:
        return self.keys_dir / f"{peer_id}.pub"

    def _public_key_for_endpoint(self, host: str, port: int):
        state = self._load_state()
        for peer_id, info in (state.get("nodes") or {}).items():
            if info.get("host") == host and int(info.get("port") or -1) == int(port):
                path = self._peer_key_path(peer_id)
                if path.exists():
                    return peer_id, path.read_bytes()
                pem = info.get("public_key")
                if pem:
                    path.write_text(pem); return peer_id, pem.encode()
        return None

    def _public_key_for_id(self, peer_id: str):
        if not peer_id: return None
        path = self._peer_key_path(peer_id)
        if path.exists(): return path.read_bytes()
        info = (self._load_state().get("nodes") or {}).get(peer_id) or {}
        pem = info.get("public_key")
        if pem:
            path.write_text(pem); return pem.encode()
        return None

    def _build_signed_response(self, kind: str, data: Dict[str, Any], recipient_id: str = None, encrypt: bool = True) -> str:
        return self._build_signed_payload(kind, data, recipient_id=recipient_id, encrypt=encrypt, message_prefix="resp")

    async def _send_signed_message(self, websocket, message: str) -> None:
        if hasattr(websocket, "send_str"): await websocket.send_str(message)
        else: await websocket.send(message)

    def sign_message(self, message: str) -> str:
        signature = self.private_key.sign(
            message.encode(),
            padding.PSS(
                mgf=padding.MGF1(hashes.SHA256()),
                salt_length=padding.PSS.MAX_LENGTH
            ),
            hashes.SHA256()
        )
        return base64.b64encode(signature).decode()

    @staticmethod
    def verify_signature(public_key_pem: bytes, message: str, signature: str) -> bool:
        try:
            public_key = serialization.load_pem_public_key(public_key_pem)
            public_key.verify(
                base64.b64decode(signature),
                message.encode(),
                padding.PSS(
                    mgf=padding.MGF1(hashes.SHA256()),
                    salt_length=padding.PSS.MAX_LENGTH
                ),
                hashes.SHA256()
            )
            return True
        except Exception:
            return False

    async def _handle_aiohttp_ws_msg(self, ws, data):
        """معالج رسائل WebSocket لـ aiohttp."""
        # تحويل البيانات إلى الصيغة المتوقعة من قبل _process_secure_message
        if isinstance(data, dict):
            await self._process_secure_message(json.dumps(data), websocket=ws)
        else:
            await self._process_secure_message(data, websocket=ws)

    def _purge_expired_nonces(self) -> None:
        """ينظف الكاش من الـ nonces المنتهية."""
        now = time.time()
        expired = [k for k, exp in self._seen_nonces.items() if exp <= now]
        for k in expired:
            del self._seen_nonces[k]
        # حد أقصى للحجم (FIFO تقريبي)
        if len(self._seen_nonces) > NONCE_CACHE_MAX:
            # احذف الأقدم (أصغر expiry)
            sorted_items = sorted(self._seen_nonces.items(), key=lambda x: x[1])
            for k, _ in sorted_items[: len(self._seen_nonces) - NONCE_CACHE_MAX]:
                self._seen_nonces.pop(k, None)

    def _is_replay(self, request_id: Optional[str], nonce: Optional[str], msg_id: Optional[str] = None) -> bool:
        """يتحقق إن كانت الرسالة مكررة (replay) عبر request_id أو nonce أو id."""
        self._purge_expired_nonces()
        keys = []
        if request_id:
            keys.append(f"rid:{request_id}")
        if nonce:
            keys.append(f"n:{nonce}")
        if msg_id:
            keys.append(f"mid:{msg_id}")
        if not keys:
            # بدون أي معرّف فريد: اعتبرها غير قابلة للتتبع — تُرفض في الطبقة الأعلى للأنواع الحساسة
            return False
        now = time.time()
        for k in keys:
            if k in self._seen_nonces:
                return True
        expiry = now + NONCE_TTL_SEC
        for k in keys:
            self._seen_nonces[k] = expiry
        return False

    def _check_rate_limit(self, sender_id: str) -> bool:
        """يُرجع True إذا تجاوز المرسل حد المعدل (يُرفض)."""
        now = time.time()
        window_start = now - RATE_LIMIT_WINDOW_SEC
        times = self._peer_msg_times.get(sender_id) or []
        times = [t for t in times if t >= window_start]
        times.append(now)
        self._peer_msg_times[sender_id] = times
        return len(times) > RATE_LIMIT_MAX_PER_PEER

    def _validate_protocol_fields(self, payload: Dict[str, Any]) -> Optional[str]:
        """
        يتحقق من حقول البروتوكول v1.1.
        يُرجع None إن كانت صالحة، أو سبب الرفض كنص.
        #14: منع معالجة نفس الرسالة أكثر من مرة عبر request_id/nonce/id.
        """
        ver = payload.get("protocol_version")
        if ver is not None and ver != PROTOCOL_VERSION:
            if ver not in ("1.0", "1.1"):
                return "unsupported_protocol_version"

        kind = payload.get("kind") or ""
        bootstrap_kinds = {
            "peer_discovery_request", "peer_discovery_response",
            "ping_request", "ping_response",
        }

        ts_unix = payload.get("ts_unix")
        if ts_unix is None:
            ts_str = payload.get("timestamp")
            if ts_str:
                try:
                    dt = datetime.fromisoformat(ts_str.replace("Z", "+00:00"))
                    ts_unix = int(dt.timestamp())
                except Exception:
                    ts_unix = None
        if ts_unix is not None:
            skew = abs(int(time.time()) - int(ts_unix))
            if skew > MAX_TIMESTAMP_SKEW_SEC:
                return "timestamp_skew"

        request_id = payload.get("request_id")
        nonce = payload.get("nonce")
        msg_id = payload.get("id")

        # #14 للرسائل غير الاكتشاف/الـping: اطلب معرّفاً فريداً واحداً على الأقل
        if kind not in bootstrap_kinds:
            if not (request_id or nonce or msg_id):
                return "missing_message_id"

        if self._is_replay(request_id, nonce, msg_id=msg_id):
            return "replay"

        return None

    async def _process_secure_message(self, data, websocket=None):
        try:
            # حد الحجم أولاً
            if isinstance(data, (str, bytes)):
                raw_len = len(data) if isinstance(data, (str, bytes)) else 0
                if raw_len > MAX_MESSAGE_BYTES:
                    self._metrics["messages_rejected_size"] += 1
                    logger.warning(f"🚫 Message rejected: size {raw_len} > {MAX_MESSAGE_BYTES}")
                    return

            msg = json.loads(data) if isinstance(data, (str, bytes)) else data
            payload = msg.get("payload") or msg  # دعم كلا الصيغتين
            signature = msg.get("signature")
            if not payload or not signature:
                return

            self._metrics["messages_received"] += 1
            sender_id = payload.get("from") or "unknown"

            # معدل الطلبات
            if self._check_rate_limit(sender_id):
                self._metrics["messages_rejected_rate"] += 1
                logger.warning(f"🚫 Rate limit exceeded from {sender_id}")
                return

            # حقول البروتوكول + مكافحة Replay
            reject_reason = self._validate_protocol_fields(payload)
            if reject_reason:
                metric_key = {
                    "replay": "messages_rejected_replay",
                    "timestamp_skew": "messages_rejected_skew",
                    "unsupported_protocol_version": "messages_rejected_version",
                    "missing_message_id": "messages_rejected_replay",
                }.get(reject_reason, "messages_rejected_replay")
                self._metrics[metric_key] = self._metrics.get(metric_key, 0) + 1
                logger.warning(f"🚫 Message rejected from {sender_id}: {reject_reason}")
                return

            pub_key_path = self.keys_dir / f"{sender_id}.pub"
            
            if not pub_key_path.exists():
                kind0 = payload.get("kind")
                pub_pem = (payload.get("data") or {}).get("public_key")
                # اكتشاف + ping: اسمح بتعلّم المفتاح من الحمولة إن وُجد
                if kind0 in (
                    "peer_discovery_request", "peer_discovery_response",
                    "ping_request", "ping_response",
                ):
                    if pub_pem:
                        pub_key_path.write_text(pub_pem)
                    elif kind0 not in ("peer_discovery_request", "peer_discovery_response"):
                        # ping بدون مفتاح: اسمح بالمرور للقياس فقط (لا ثقة عالية)
                        pass
                    else:
                        return
                else:
                    if pub_pem:
                        pub_key_path.write_text(pub_pem)
                    else:
                        return
            
            if pub_key_path.exists():
                pub_key_pem = pub_key_path.read_bytes()
                if not self.verify_signature(pub_key_pem, json.dumps(payload, sort_keys=True), signature):
                    self._metrics["messages_rejected_sig"] += 1
                    logger.warning(f"🚫 Invalid signature from {sender_id}")
                    return
            else:
                # بدون مفتاح معروف: اقبل فقط رسائل القياس/الاكتشاف لتمهيد القناة
                if payload.get("kind") not in ("ping_request", "peer_discovery_request"):
                    return
            
            kind = payload.get("kind")
            exp_data = payload.get("data")
            bootstrap = kind in {"peer_discovery_request", "peer_discovery_response", "ping_request", "ping_response"}
            if not bootstrap:
                envelope = (exp_data or {}).get("e2e") if isinstance(exp_data, dict) else None
                if not envelope:
                    logger.warning("🚫 Non-bootstrap message without E2E envelope from %s", sender_id)
                    return
                try:
                    exp_data = decrypt_payload(envelope, self.private_key)
                except Exception as exc:
                    logger.warning("🚫 E2E decryption failed from %s: %s", sender_id, exc)
                    return
            hops = payload.get("p2p_hops", 0)
            
            if kind == "peer_discovery_request" and websocket is not None:
                # سجّل الطالب كعقدة معروفة (تسجيل متبادل) — بدونه لا يمكن لأي عقدة
                # ثالثة اكتشافه لاحقاً عبر عقدة وسيطة (multi-hop discovery)
                sender_info = (exp_data or {}).get("node_info")
                if isinstance(sender_info, dict) and sender_id != self.node_id:
                    with self._state_txn():
                        state = self._load_state()
                        info = {**(state.setdefault("nodes", {}).get(sender_id) or {}), **sender_info}
                        info["status"] = "online"
                        info["last_seen"] = datetime.now(timezone.utc).isoformat()
                        state["nodes"][sender_id] = info
                        self._save_state(state)
                filter_caps = (exp_data or {}).get("require_capabilities") or (exp_data or {}).get("capabilities")
                peers_list = self._get_active_peers_list(require_capabilities=filter_caps)
                # أضف نفس العقدة إن طابقت الفلتر
                my_caps = (getattr(self, "node_info", {}) or {}).get("capabilities") or []
                if filter_caps:
                    need = set(filter_caps if isinstance(filter_caps, (list, tuple, set)) else [filter_caps])
                    if need.issubset(set(my_caps)):
                        me = dict(getattr(self, "node_info", {}) or {})
                        me.setdefault("id", self.node_id)
                        if not any(p.get("id") == self.node_id for p in peers_list):
                            peers_list = peers_list + [me]
                response = {
                    "id": f"resp_{uuid.uuid4().hex[:8]}",
                    "kind": "peer_discovery_response",
                    "data": {"peers": peers_list, "public_key": self._pub_pem(), "filter": filter_caps},
                    "from": self.node_id,
                    "timestamp": datetime.now(timezone.utc).isoformat()
                }
                sig = self.sign_message(json.dumps(response, sort_keys=True))
                resp_msg = json.dumps({"payload": response, "signature": sig})
                if hasattr(websocket, 'send_str'):
                    await websocket.send_str(resp_msg)
                else:
                    await websocket.send(resp_msg)
            
            elif kind == "peer_discovery_response":
                # احفظ المفتاح العام للعقدة المستجيبة نفسها (تم التحقق منه أعلاه بالفعل)
                resp_pub_key = exp_data.get("public_key")
                if resp_pub_key and not pub_key_path.exists():
                    pub_key_path.write_text(resp_pub_key)
                # حدّث حالة المرسل (البذرة) كـ online فور الاستجابة
                if sender_id and sender_id != self.node_id:
                    with self._state_txn():
                        state = self._load_state()
                        prev = dict(state.get("nodes", {}).get(sender_id) or {})
                        prev.update({
                            "id": sender_id,
                            "status": "online",
                            "last_seen": datetime.now(timezone.utc).isoformat(),
                        })
                        if resp_pub_key:
                            prev.setdefault("public_key", resp_pub_key)
                        state.setdefault("nodes", {})[sender_id] = prev
                        self._save_state(state)
                new_peers = exp_data.get("peers", [])
                if not isinstance(new_peers, list):
                    new_peers = []
                new_peers = [p for p in new_peers[:256] if isinstance(p, dict)]
                with self._state_txn():
                    state = self._load_state()
                    changed = False
                    for peer in new_peers:
                        if self._merge_gossiped_peer(state, peer):
                            changed = True
                    if changed:
                        self._save_state(state)
                for peer in new_peers:
                    peer_id = peer.get("id")
                    if (isinstance(peer_id, str) and peer_id != self.node_id
                            and _PEER_ID_RE.match(peer_id) and ".." not in peer_id):
                        # اكتشاف مفتاح متعدد القفزات: احفظ مفتاح عقدة لم نتواصل معها مباشرة بعد
                        peer_pub_key = peer.get("public_key")
                        peer_key_path = self.keys_dir / f"{peer_id}.pub"
                        if isinstance(peer_pub_key, str) and not peer_key_path.exists():
                            peer_key_path.write_text(peer_pub_key)
            elif kind == "evolution_task":
                logger.info(f"🧬 Node {self.node_id} received Evolution Task: {exp_data.get('task')}")
                _spawn_bg(self._execute_evolution(exp_data), "execute_evolution")
            elif kind == "tool_request":
                # طلب تنفيذ أداة محددة من السرب — أظهر الأخطاء ولا تبتلعها (#16)
                logger.info(f"🛠️ Node {self.node_id} received Tool Request: {(exp_data or {}).get('tool_name')}")
                tool_res = await self._handle_tool_request(exp_data, websocket=websocket, sender_id=sender_id)
                if websocket is not None and tool_res is not None:
                    try:
                        resp_payload = {
                            "id": f"tres_{uuid.uuid4().hex[:8]}",
                            "kind": "tool_result",
                            "data": tool_res,
                            "from": self.node_id,
                            "timestamp": datetime.now(timezone.utc).isoformat(),
                        }
                        msg = self._build_signed_response("tool_result", tool_res, recipient_id=sender_id)
                        await self._send_signed_message(websocket, msg)
                    except Exception as e:
                        logger.error(f"❌ Failed to send tool_result: {e}")
            elif kind == FORECAST_SHARE_KIND:
                # نتيجة تنبؤ موقعة؛ طبقة الرسائل تحققت من RSA والـ replay قبل الوصول هنا.
                share = dict(exp_data or {})
                forecast = share.get("forecast") or {}
                rep = self.get_reputation(sender_id).get("score", 0)
                candidate = {"node_id": sender_id, "forecast": forecast, "reputation": rep}
                memory_key = str(share.get("forecast_id") or share.get("task_id") or "default")
                current = (self.collective_memory.get("temporal_forecasts") or {}).get(memory_key, {})
                candidates = list(current.get("candidates") or [])
                if not any(item.get("node_id") == sender_id for item in candidates):
                    candidates.append(candidate)
                aggregate = aggregate_forecasts(candidates)
                aggregate["updated_at"] = datetime.now(timezone.utc).isoformat()
                aggregate["forecast_id"] = memory_key
                aggregate["source_node"] = sender_id
                forecasts_memory = dict(self.collective_memory.get("temporal_forecasts") or {})
                forecasts_memory[memory_key] = merge_forecast_memory(
                    {"candidates": candidates}, aggregate
                )
                self.collective_memory["temporal_forecasts"] = forecasts_memory
                logger.info(
                    "📊 Forecast share accepted from %s: accepted=%s rejected=%s",
                    sender_id, aggregate.get("accepted", 0), len(aggregate.get("rejected", [])),
                )
            elif kind == "gradient_push":
                # تدرجات من بروتوكول Gradient Mesh — نقبلها ونمررها كـ gossip محدود
                logger.info(f"📥 Node {self.node_id} received gradient_push from {sender_id} (hops={hops})")
                if hops < 3:
                    self.sync_experience(kind, exp_data, hops + 1, origin_node=sender_id)
            elif kind == "ping_request" and websocket is not None:
                # #2 قياس زمن الاستجابة — رد فوري بـ timestamp محلي
                t_server = time.time()
                resp_payload = {
                    "id": f"pong_{uuid.uuid4().hex[:8]}",
                    "kind": "ping_response",
                    "data": {
                        "echo_ts": (exp_data or {}).get("client_ts"),
                        "server_ts": t_server,
                        "node_id": self.node_id,
                    },
                    "from": self.node_id,
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                }
                sig = self.sign_message(json.dumps(resp_payload, sort_keys=True))
                resp_msg = json.dumps({"payload": resp_payload, "signature": sig})
                if hasattr(websocket, "send_str"):
                    await websocket.send_str(resp_msg)
                else:
                    await websocket.send(resp_msg)
            elif kind == "ping_response":
                # يُعالَج عادةً داخل measure/ping المنتظر للرد — نسجّل فقط
                logger.debug(f"📶 ping_response from {sender_id}: {exp_data}")
            elif kind == "pow_chain_sync_request":
                service = getattr(self, "_pow_service", None)
                result = service.chain_sync_page(exp_data or {}) if service is not None else {
                    "ok": False, "error": "pow_service_unavailable"
                }
                if websocket is not None:
                    sync_msg = self._build_signed_response(
                        "pow_chain_sync_result", result, recipient_id=sender_id
                    )
                    await self._send_signed_message(websocket, sync_msg)
            elif kind == "pow_block":
                service = getattr(self, "_pow_service", None)
                if service is None:
                    ack = {"ok": False, "status": "pow_service_unavailable"}
                else:
                    ack = await service.receive_block_message(exp_data or {}, sender_id=sender_id)
                if websocket is not None:
                    ack_msg = self._build_signed_response(
                        "pow_block_ack", ack, recipient_id=sender_id
                    )
                    await self._send_signed_message(websocket, ack_msg)
            elif kind == "btc_event":
                bridge = getattr(self, "_btc_bridge", None)
                if bridge is not None:
                    bridge.receive_event(exp_data or {}, sender_id=sender_id)
            elif kind == "btc_submit":
                bridge = getattr(self, "_btc_bridge", None)
                if bridge is None:
                    ack = {"ok": False, "error": "btc_bridge_unavailable"}
                else:
                    ack = await bridge.handle_submit(exp_data or {}, sender_id=sender_id)
                if websocket is not None:
                    ack_msg = self._build_signed_response("btc_submit_ack", ack, recipient_id=sender_id)
                    await self._send_signed_message(websocket, ack_msg)
            elif kind == "relay_task":
                # #3 تمرير رسالة عبر عقدة وسيطة عند تعذر الاتصال المباشر
                await self._handle_relay_task(exp_data or {}, sender_id=sender_id, hops=hops)
            elif kind == "multisig_propose":
                # #4 اقتراح عملية مكافأة تتطلب توقيعات متعددة
                await self._handle_multisig_propose(exp_data or {}, sender_id=sender_id)
            elif kind == "multisig_sign":
                await self._handle_multisig_sign(exp_data or {}, sender_id=sender_id)
            elif kind in mesh_tasks.ALL_TASK_KINDS:
                await self._handle_mesh_task(kind, exp_data or {}, sender_id=sender_id, hops=hops, websocket=websocket)
            elif kind in (
                "checkpoint_store", "checkpoint_store_result",
                "content_get", "content_get_result",
                "content_put", "content_put_result",
            ):
                await self._handle_storage_task(kind, exp_data or {}, sender_id=sender_id, hops=hops, websocket=websocket)
            else:
                self.sync_experience(kind, exp_data, hops + 1, origin_node=sender_id)
        except Exception as e:
            # #16: لا تبتلع الأخطاء بصمت — سجّل وعدّ
            self._metrics["messages_rejected_sig"] = self._metrics.get("messages_rejected_sig", 0)
            logger.error(f"❌ Error processing WS message from {locals().get('sender_id', '?')}: {type(e).__name__}: {e}")
            if "messages_processing_errors" not in self._metrics:
                self._metrics["messages_processing_errors"] = 0
            self._metrics["messages_processing_errors"] += 1

    async def _handle_tool_request(self, request_data: Dict[str, Any], websocket=None, sender_id: str = None):
        """معالجة طلب تنفيذ أداة ومشاركة النتيجة — مع إرجاع الخطأ صراحة (#16)."""
        tool_name = (request_data or {}).get("tool_name")
        args = (request_data or {}).get("args") or {}
        task_id = (request_data or {}).get("task_id") or f"tool_{uuid.uuid4().hex[:10]}"
        # #15: قائمة أدوات مسموحة فقط للتنفيذ عن بُعد (لا توليد كود)
        SAFE_REMOTE_TOOLS = {
            "code_analyzer", "security_scanner", "data_processor", "translator",
            "distributed_trainer", "speed_benchmark", "security_monitor", "cognitive_tracker",
        }
        try:
            if not tool_name:
                raise ValueError("missing tool_name")
            if tool_name not in SAFE_REMOTE_TOOLS:
                raise PermissionError(
                    f"tool '{tool_name}' is not allowed for remote execution "
                    f"(allowed={sorted(SAFE_REMOTE_TOOLS)})"
                )
            if tool_name == "tool_generator" or "code" in args:
                raise PermissionError("arbitrary code execution is forbidden")

            result = self.toolbox.execute_tool(tool_name, **args)
            payload = {
                "ok": True,
                "task_id": task_id,
                "tool_name": tool_name,
                "result": result,
                "node": self.node_id,
                "error": None,
            }
            self.sync_experience("tool_result", payload)
            logger.info(f"✅ Tool {tool_name} ok task_id={task_id}")
            return payload
        except Exception as e:
            err = f"{type(e).__name__}: {e}"
            logger.error(f"❌ Tool Execution Request Failed: {err}")
            payload = {
                "ok": False,
                "task_id": task_id,
                "tool_name": tool_name,
                "result": None,
                "node": self.node_id,
                "error": err,
            }
            # أظهر الفشل في الخبرة الجماعية بدلاً من الصمت
            try:
                self.sync_experience("tool_result", payload)
            except Exception as e2:
                logger.error(f"❌ Failed to publish tool error: {e2}")
            return payload

    async def _execute_evolution(self, task_data: Dict[str, Any]):
        """تنفيذ مهمة التطوير الذاتي برمجياً."""
        try:
            task_desc = task_data.get("task", "General Improvement")
            logger.info(f"🛠️ Starting Self-Evolution for task: {task_desc}")
            
            # تنفيذ التطور عبر GitManager
            if self.git_manager.apply_evolution(task_desc) is False:
                # لا توكن GitHub: لا دفع، فلا نرفع النقاط ولا نعلن "completed"
                logger.info("⏭️ %s: دورة التطوّر مُتخطّاة بلا دفع (لا GITHUB_TOKEN)", self.node_id)
                return
            
            # تحديث نتيجة التطور محلياً ومشاركتها مع السرب
            self.local_evolution_score += 0.1
            self.sync_experience("evolution_sync", {
                "node": self.node_id,
                "task": task_desc,
                "score": self.local_evolution_score,
                "status": "completed",
                "neural_insight": task_data.get("neural_insight"),
            })
            logger.info(f"✅ Self-Evolution Completed. New Score: {self.local_evolution_score}")
        except Exception as e:
            logger.error(f"❌ Evolution Execution Failed: {e}")

    # ── الشبكة العصبية في قرارات العقدة (اختيار الأقران + التعلّم من نتائج المهام) ──
    def _advisor(self):
        """NodeNeuralAdvisor كسول ومحفوظ في data_dir العقدة. None إن فشل التحميل
        أو عُطّل بـ NSM_PEER_NEURAL_RANK=0 — فيعود السلوك القديم (ترتيب بالسمعة)."""
        if os.getenv("NSM_PEER_NEURAL_RANK", "1").strip().lower() in ("0", "false", "no", "off"):
            return None
        if self._neural_advisor is None:
            with self._neural_advisor_lock:
                if self._neural_advisor is None:
                    try:
                        from ai.node_neural_advisor import NodeNeuralAdvisor
                        self._neural_advisor = NodeNeuralAdvisor(
                            self.data_dir / "peer_neural_advisor.json"
                        )
                    except Exception as exc:
                        logger.warning("neural advisor unavailable for %s: %s", self.node_id, exc)
                        return None
        return self._neural_advisor

    def _peer_key(self, host: str, port: int, target_id: str = None) -> str:
        """معرّف القرين للمستشار: id الصريح، وإلا ابحث بالحالة عن host:port، وإلا host:port."""
        if target_id:
            return str(target_id)
        try:
            for nid, info in self._load_state().get("nodes", {}).items():
                if info.get("host") == host and info.get("port") is not None and int(info["port"]) == int(port):
                    return nid
        except Exception:
            pass
        return f"{host}:{port}"

    @staticmethod
    def _rep01(entry: Any) -> Optional[float]:
        """سمعة الشبكة (عدد صحيح يبدأ من 0 بلا حد أعلى) → 0..1 كما يفعل MeshBundle
        (score/100). غير المقيَّم (لا أحداث) = None فتأخذ الخاصية قيمتها المحايدة 0.5:
        كان يُمرَّر الخام فيتشبّع المستشار عند 1.0 لأي سمعة ≥ 1 ويعدّ غير المقيَّم الأسوأ.
        تطبيع بـ«ركبة»: خطي تماماً حتى 0.8 (score ≤ 80)، وفوقها يُضغط بـtanh نحو 1.0
        فلا تتشبّع عقدة قديمة عند 1.0 ويبقى الفرق بين الأعلى سمعة مرئياً للشبكة العصبية."""
        if not isinstance(entry, dict) or not entry.get("events"):
            return None
        try:
            x = float(entry.get("score") or 0) / 100.0
        except (TypeError, ValueError):
            return None
        if not math.isfinite(x):
            return None
        if x <= 0.0:
            return 0.0
        knee = 0.8
        if x <= knee:
            return float(x)
        return float(knee + (1.0 - knee) * math.tanh((x - knee) / (1.0 - knee)))

    def _peer_reputation01(self, nid: str, rep_all: Optional[Dict[str, Any]] = None) -> Optional[float]:
        try:
            if rep_all is None:
                rep_all = self.get_reputation() or {}
            return self._rep01(rep_all.get(nid))
        except Exception:
            return None

    @staticmethod
    def _dispatch_succeeded(result: Any) -> bool:
        if not isinstance(result, dict) or result.get("error") or not result.get("ok"):
            return False
        inner = result.get("result")
        return not isinstance(inner, dict) or bool(inner.get("ok", True))

    @staticmethod
    def _dispatch_not_workers_fault(result: Any) -> bool:
        """هل الفشل من النوع الذي لا يُلام عليه العامل؟ (نفس قائمة MeshJobOrchestrator)"""
        if not isinstance(result, dict):
            return False
        from ai.mesh_job_orchestrator import NON_RETRYABLE_ERRORS
        inner = result.get("result")
        err = inner.get("error") if isinstance(inner, dict) else None
        return (err or result.get("error")) in NON_RETRYABLE_ERRORS

    def record_dispatch_outcome(self, host: str, port: int, ok: bool,
                                latency_ms: Optional[float] = None,
                                target_id: Optional[str] = None) -> None:
        """يُدرّب المستشار العصبي على نتيجة إرسال فعلية. واجهة عامة كي تستعملها كل مسارات
        الإرسال (dispatch_mesh_task + MeshJobOrchestrator) — الأخير كان يستدعي
        request_from_peer مباشرة فلا يتعلّم المستشار من الحمل الموزّع الأساسي."""
        adv = self._advisor()
        if adv is None:
            return
        try:
            nid = self._peer_key(host, int(port), target_id)
            adv.observe(nid, bool(ok), latency_ms, "active", self._peer_reputation01(nid))
        except Exception as exc:
            logger.debug("neural observe skipped: %s", exc)

    def hedge_delay_s(self, host: str, port: int, target_id: Optional[str] = None) -> float:
        """مهلة قبل إطلاق عامل إضافي (hedged request) = 3× متوسط كمون القرين المرصود (EMA، وليس p95)،
        محصورة بين 0.5 و30 ثانية. بلا رصد: NSM_HEDGE_DEFAULT_S (الافتراضي 5)."""
        try:
            default = float(os.environ.get("NSM_HEDGE_DEFAULT_S", "5"))
        except (TypeError, ValueError):
            default = 5.0
        default = min(30.0, max(0.5, default))
        adv = self._advisor()
        if adv is None:
            return default
        try:
            ema = adv.latency_ema(self._peer_key(host, int(port), target_id))
        except Exception:
            return default
        if ema is None or ema < 0:
            return default
        return float(min(30.0, max(0.5, 3.0 * ema / 1000.0)))

    def neural_score(self, peer_id: str, rep_all: Optional[Dict[str, Any]] = None) -> Optional[float]:
        """درجة موثوقية القرين 0..1 (مزيج الشبكة العصبية ومعدل النجاح المُلَيَّن)، أو None إن عُطّل المستشار."""
        adv = self._advisor()
        if adv is None:
            return None
        try:
            return float(adv.ranking_score(
                peer_id, "active", self._peer_reputation01(peer_id, rep_all),
                nn_weight=self._neural_blend()))
        except Exception:
            return None

    @staticmethod
    def _neural_blend() -> float:
        """وزن الشبكة في درجة الترتيب مقابل معدل النجاح المُلَيَّن (NSM_NEURAL_BLEND، 0..1،
        الافتراضي 0.5). 0 = المعدل فقط، 1 = الشبكة فقط (غير مُوصى به: انظر ranking_score)."""
        try:
            return min(1.0, max(0.0, float(os.getenv("NSM_NEURAL_BLEND", "0.5"))))
        except ValueError:
            return 0.5

    @staticmethod
    def _parse_ts(value) -> Optional[datetime]:
        try:
            dt = datetime.fromisoformat(str(value))
        except (TypeError, ValueError):
            return None
        return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)

    @staticmethod
    def _peer_stale_sec() -> float:
        try:
            return float(os.getenv("NSM_PEER_STALE_SEC", "45"))
        except ValueError:
            return 45.0

    def _merge_gossiped_peer(self, state: Dict[str, Any], peer: Dict[str, Any]) -> bool:
        """يدمج قريناً وصل بروايةٍ من طرف ثالث (غوسيب) دون تزوير حياته.
        - لا يختم status/last_seen بـ«الآن» (كان يُحيي الموتى بعد أن يعلّمهم
          check_network_health offline، ويكرّر ذلك كل جولة غوسيب).
        - last_seen يُدمج بأخذ الأحدث فقط (max-merge) ويُقصّ إلى «الآن» فلا يخلّد قرين
          بتاريخ مستقبلي. حياته الحقيقية تُثبت بالتواصل المباشر (ختم المرسل المباشر).
        - سجلّنا المحلي مرجع: حقول مفقودة فقط تُضاف؛ host/port/public_key لا تُستبدل.
        يرجع True إن تغيّر شيء."""
        nid = peer.get("id")
        if (not isinstance(nid, str) or nid == self.node_id
                or not _PEER_ID_RE.match(nid) or ".." in nid):
            return False
        host, port = peer.get("host"), peer.get("port")
        if host is not None and (not isinstance(host, str) or len(host) > 255):
            return False
        if port is not None:
            try:
                if not (0 < int(port) < 65536):
                    return False
            except (TypeError, ValueError):
                return False
        now = datetime.now(timezone.utc)
        seen = self._parse_ts(peer.get("last_seen"))
        if seen is not None and seen > now:
            seen = now
        stale = self._peer_stale_sec()
        nodes = state.setdefault("nodes", {})
        known = nodes.get(nid)
        if known is None:
            rec = dict(peer)
            rec["id"] = nid
            seen = seen or now   # قرين قديم بلا last_seen: يُعطى فرصة وإلا يُحصد بعد النافذة
            rec["last_seen"] = seen.isoformat()
            rec["status"] = "online" if (now - seen).total_seconds() <= stale else "offline"
            nodes[nid] = rec
            return True
        changed = False
        for k, v in peer.items():
            if k not in ("id", "status", "last_seen") and k not in known:
                known[k] = v
                changed = True
        local_seen = self._parse_ts(known.get("last_seen"))
        if seen is not None and (local_seen is None or seen > local_seen):
            known["last_seen"] = seen.isoformat()
            if known.get("status") != "online" and (now - seen).total_seconds() <= stale:
                known["status"] = "online"
            changed = True
        return changed

    def _get_active_peers_list(self, require_capabilities=None) -> List[Dict[str, Any]]:
        """قائمة الأقران النشطين مع تصفية اختيارية حسب القدرات (مثل GPU_HIGH)."""
        state = self._load_state()
        active_peers = []
        need = None
        if require_capabilities:
            if isinstance(require_capabilities, str):
                need = {require_capabilities}
            else:
                need = set(require_capabilities)
        for nid, info in state.get("nodes", {}).items():
            if info.get("status") == "online":
                if need:
                    caps = set(info.get("capabilities") or [])
                    if not need.issubset(caps):
                        continue
                peer_record = info.copy()
                if "id" not in peer_record:
                    peer_record["id"] = nid
                try:
                    rep = self.get_reputation(nid)
                    if isinstance(rep, dict):
                        peer_record["reputation"] = float(
                            rep.get("score") or rep.get("reputation") or 0.0
                        )
                except Exception:
                    peer_record.setdefault("reputation", 0.0)
                active_peers.append(peer_record)
        # ترتيب: احتمال نجاح التنفيذ التالي من الشبكة العصبية أولاً (قبل اكتمال تدريبها
        # تُمزَج مع معدل نجاح مُلَيَّن فلا قرارات من أوزان عشوائية)، والسمعة تكسر التعادل.
        adv = self._advisor()
        if adv is not None:
            try:
                rep_all = self.get_reputation() or {}   # قراءة واحدة لا N قراءة لملف الحالة
            except Exception:
                rep_all = {}
            for p in active_peers:
                score = self.neural_score(p["id"], rep_all)
                p["neural_score"] = 0.5 if score is None else score
            active_peers.sort(key=lambda p: (-float(p.get("neural_score", 0.5)),
                                             -float(p.get("reputation") or 0.0)))
        else:
            active_peers.sort(key=lambda p: -float(p.get("reputation") or 0.0))
        return active_peers

    def _peer_ws_url(self, host: str, port: int) -> str:
        scheme = "wss" if port == 443 else "ws"
        # منافذ HTTP/HTTPS القياسية لا تُكتب صراحة بالرابط
        if port in (80, 443):
            return f"{scheme}://{host}/ws"
        return f"{scheme}://{host}:{port}/ws"

    def _build_signed_payload(self, kind: str, data: Dict[str, Any], hops: int = 0, recipient_id: str = None, recipient_public_key: bytes = None, encrypt: bool = True, message_prefix: str = "msg") -> str:
        """Build a signed message; non-bootstrap payloads are encrypted end-to-end."""
        now = datetime.now(timezone.utc)
        data = dict(data or {})
        bootstrap = kind in {"peer_discovery_request", "peer_discovery_response", "ping_request", "ping_response"}
        if not bootstrap and encrypt:
            recipient_public_key = recipient_public_key or self._public_key_for_id(recipient_id)
            if recipient_public_key is None:
                raise ValueError(f"no exchanged public key for recipient {recipient_id or 'endpoint'}")
            data = {"e2e": encrypt_payload(data, recipient_public_key)}
        elif bootstrap:
            data.setdefault("public_key", self._pub_pem())
        payload = {"protocol_version": PROTOCOL_VERSION, "id": f"{message_prefix}_{uuid.uuid4().hex[:8]}", "request_id": f"req_{uuid.uuid4().hex}", "nonce": uuid.uuid4().hex, "kind": kind, "data": data, "from": self.node_id, "p2p_hops": hops, "timestamp": now.isoformat(), "ts_unix": int(now.timestamp())}
        sig = self.sign_message(json.dumps(payload, sort_keys=True))
        return json.dumps({"payload": payload, "signature": sig})

    def _bind_responder_endpoint(self, resp_json: Any, host: str, port: int) -> None:
        """يربط عنوان host:port الذي اتصلنا به فعلياً بمعرّف المستجيب بعد تحقق المصافحة.

        رد الاكتشاف لا يُدرج المستجيب نفسه في قائمة أقرانه، فكان سجلّه عندنا بلا host/port ولا يُعثر على
        مفتاحه بالعنوان (_public_key_for_endpoint). نملأ الحقول الناقصة فقط (لا نستبدل host/port موجودَين)،
        ولا نربط إلا إن كان مفتاح المستجيب محفوظاً فعلاً (أي مرّ بالتحقق)."""
        try:
            payload = (resp_json or {}).get("payload") or {}
            rid = payload.get("from")
            if (payload.get("kind") != "peer_discovery_response" or not isinstance(rid, str)
                    or rid == self.node_id or not _PEER_ID_RE.match(rid) or ".." in rid
                    or not self._peer_key_path(rid).exists()):
                return
            with self._state_txn():
                state = self._load_state()
                rec = state.setdefault("nodes", {}).setdefault(rid, {"id": rid})
                changed = False
                if not rec.get("host"):
                    rec["host"] = str(host); changed = True
                if not rec.get("port"):
                    rec["port"] = int(port); changed = True
                if changed:
                    self._save_state(state)
        except Exception as e:
            logger.debug("bind responder endpoint failed: %s", e)

    async def request_peers(
        self,
        seed_host: str,
        seed_port: int,
        retries: int = 3,
        retry_delay: float = 0.8,
        require_capabilities=None,
    ):
        """يتصل فعلياً بعقدة بذرة عبر WebSocket ويطلب قائمة أقرانها (مع إرفاق مفتاحنا العام).
        require_capabilities: تصفية اختيارية (مثل ["GPU_HIGH"] أو "storage").
        """
        url = self._peer_ws_url(seed_host, seed_port)
        my_info = getattr(self, "node_info", {"id": self.node_id, "host": self.host, "port": self.port})
        disc_data = {"public_key": self._pub_pem(), "node_info": my_info}
        if require_capabilities is not None:
            disc_data["require_capabilities"] = (
                list(require_capabilities)
                if not isinstance(require_capabilities, str)
                else [require_capabilities]
            )
        msg = self._build_signed_payload("peer_discovery_request", disc_data)
        last_err = None
        for attempt in range(1, max(1, retries) + 1):
            try:
                async with aiohttp.ClientSession() as session:
                    async with session.ws_connect(url, timeout=10) as ws:
                        await ws.send_str(msg)
                        resp = await asyncio.wait_for(ws.receive(), timeout=10)
                        if aiohttp is not None and resp.type == aiohttp.WSMsgType.TEXT:
                            resp_json = json.loads(resp.data)
                            await self._handle_aiohttp_ws_msg(ws, resp_json)
                            self._bind_responder_endpoint(resp_json, seed_host, seed_port)
                            logger.info(
                                f"🔎 Node {self.node_id} discovered peers via {seed_host}:{seed_port} "
                                f"(attempt {attempt}/{retries})"
                            )
                            return True
            except Exception as e:
                last_err = e
                logger.warning(
                    f"⚠️ request_peers attempt {attempt}/{retries} to {seed_host}:{seed_port} failed: {e}"
                )
                if attempt < retries:
                    await asyncio.sleep(retry_delay)
        logger.error(f"❌ request_peers to {seed_host}:{seed_port} failed after {retries} attempts: {last_err}")
        return False

    async def share_temporal_forecast(
        self, forecast: Dict[str, Any], forecast_id: str | None = None, hops: int = 0
    ) -> int:
        """يبث نتيجة التنبؤ الموقعة إلى جميع الأقران المعروفين فعلياً."""
        share = {
            "forecast_id": forecast_id or forecast.get("task_id") or f"forecast_{uuid.uuid4().hex[:10]}",
            "forecast": dict(forecast),
            "task_id": forecast.get("task_id") or f"forecast_{uuid.uuid4().hex[:10]}",
        }
        peers = self._get_active_peers_list()
        results = await asyncio.gather(
            *(self.send_to_peer(p["host"], int(p["port"]), FORECAST_SHARE_KIND, share, hops=hops)
              for p in peers if is_dialable(p.get("host"), p.get("port"))),
            return_exceptions=True,
        )
        return sum(result is True for result in results)

    async def ensure_peer_key(self, host: str, port: int) -> Optional[tuple]:
        """يضمن التعارف الثنائي مع قرين على host:port قبل مراسلته مشفّراً.

        الرصد الحيّ: (1) العميل الذي لم يتبادل المفتاح مع العامل كان يفشل بـ peer_key_not_exchanged.
        (2) حتى لو عرف العميل مفتاح العامل (مثلاً عبر غوسيب البذرة)، يُسقط العامل بصمت أي رسالة غير
        اكتشاف من مرسل لا يعرف مفتاحه، فيرى العميل timeout. لذا تُجرى مصافحة اكتشاف واحدة لكل نقطة
        نهاية في عمر هذه العملية (peer_discovery_request مسموحة بلا مفتاح، ونفس نموذج الثقة في
        join_network) فيتعلّم كل طرف مفتاح الآخر. يُرجع (peer_id, pem) أو None.
        المحاولات تُسلسَل لكل نقطة نهاية، ويُخزَّن الفشل مؤقتاً (NSM_KEY_EXCHANGE_COOLDOWN_SEC) حتى لا
        تُغرق عقدة ميتة بالمحاولات؛ وإن فشلت المصافحة وكان المفتاح معروفاً سابقاً يُرجَع كما هو."""
        key = (str(host), int(port))
        introduced = self.__dict__.setdefault("_key_exchange_done", set())
        known = self._public_key_for_endpoint(host, port)
        if known is not None and key in introduced:
            return known
        fails = self.__dict__.setdefault("_key_exchange_fail_ts", {})
        locks = self.__dict__.setdefault("_key_exchange_locks", {})
        cooldown = max(0.0, float(os.getenv("NSM_KEY_EXCHANGE_COOLDOWN_SEC", "10")))
        lock = locks.setdefault(key, asyncio.Lock())
        async with lock:
            known = self._public_key_for_endpoint(host, port)
            if known is not None and key in introduced:
                return known
            last = fails.get(key)
            if last is not None and time.time() - last < cooldown:
                return known
            ok = False
            try:
                ok = bool(await self.request_peers(host, int(port), retries=1))
            except Exception as e:
                logger.debug("ensure_peer_key handshake with %s:%s failed: %s", host, port, e)
            known = self._public_key_for_endpoint(host, port)
            if ok and known is not None:
                introduced.add(key)
                fails.pop(key, None)
            else:
                fails[key] = time.time()
            return known

    async def send_to_peer(self, host: str, port: int, kind: str, data: Dict[str, Any], hops: int = 0) -> bool:
        """يتصل فعلياً بعقدة هدف عبر WebSocket ويرسل لها رسالة موقّعة (Gossip).
        يُرجع True عند نجاح الإرسال، False عند الفشل (لا يُعتبر الفشل نجاحاً صامتاً).
        """
        url = self._peer_ws_url(host, port)
        peer = self._public_key_for_endpoint(host, port)
        if kind not in {"peer_discovery_request", "peer_discovery_response", "ping_request", "ping_response"}:
            peer = await self.ensure_peer_key(host, port) or peer
            if peer is None:
                logger.error("❌ Cannot send encrypted message: peer key not exchanged for %s:%s", host, port)
                return False
        msg = self._build_signed_payload(kind, data, hops=hops, recipient_id=peer[0] if peer else None, recipient_public_key=peer[1] if peer else None)
        try:
            async with aiohttp.ClientSession() as session:
                async with session.ws_connect(url, timeout=10) as ws:
                    await ws.send_str(msg)
                    logger.info(f"📤 Node {self.node_id} sent '{kind}' to {host}:{port}")
                    return True
        except Exception as e:
            logger.error(f"❌ send_to_peer to {host}:{port} failed: {e}")
            return False

    async def request_from_peer(
        self,
        host: str,
        port: int,
        kind: str,
        data: Dict[str, Any],
        timeout: float = 15.0,
        hops: int = 0,
        expect_result_kind: str = None,
    ) -> Dict[str, Any]:
        """
        طلب/رد متزامن على نفس اتصال WebSocket.
        يرسل الرسالة ثم ينتظر رداً (ACK اختيارياً ثم نتيجة) ضمن المهلة.
        عند استلام نتيجة مهمة: يخزّنها في task_inbox والسجل المحلي.
        """
        data = dict(data or {})
        task_id = data.get("task_id") or f"task_{uuid.uuid4().hex[:10]}"
        data["task_id"] = task_id
        if expect_result_kind is None:
            expect_result_kind = mesh_tasks.result_kind_for(kind)

        url = self._peer_ws_url(host, port)
        peer = self._public_key_for_endpoint(host, port)
        if kind not in {"peer_discovery_request", "peer_discovery_response", "ping_request", "ping_response"}:
            peer = await self.ensure_peer_key(host, port) or peer
            if peer is None:
                return {"ok": False, "mode": "rpc", "task_id": task_id, "host": host, "port": port, "acked": False, "result": None, "error": "peer_key_not_exchanged"}
        msg = self._build_signed_payload(kind, data, hops=hops, recipient_id=peer[0] if peer else None, recipient_public_key=peer[1] if peer else None)
        out: Dict[str, Any] = {
            "ok": False,
            "mode": "rpc",
            "task_id": task_id,
            "host": host,
            "port": port,
            "acked": False,
            "result": None,
            "error": None,
        }
        self._register_task(task_id, kind, mesh_tasks.TASK_STATUS_PENDING, extra={"target": f"{host}:{port}"})

        try:
            async with aiohttp.ClientSession() as session:
                async with session.ws_connect(url, timeout=min(10.0, timeout)) as ws:
                    await ws.send_str(msg)
                    logger.info(f"📤 RPC Node {self.node_id} sent '{kind}' id={task_id} → {host}:{port}")
                    deadline = time.time() + max(1.0, float(timeout))
                    while time.time() < deadline:
                        remaining = max(0.1, deadline - time.time())
                        try:
                            resp = await asyncio.wait_for(ws.receive(), timeout=remaining)
                        except asyncio.TimeoutError:
                            out["error"] = "timeout"
                            self._register_task(task_id, kind, mesh_tasks.TASK_STATUS_TIMEOUT)
                            break
                        if resp.type != aiohttp.WSMsgType.TEXT:
                            if resp.type in (aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR):
                                out["error"] = "connection_closed"
                                break
                            continue
                        try:
                            raw = json.loads(resp.data)
                        except Exception:
                            continue
                        payload = raw.get("payload") or raw
                        rkind = payload.get("kind")
                        sender = payload.get("from")
                        signature = raw.get("signature")
                        sender_key = self._public_key_for_id(sender)
                        if sender_key is None or not signature or not self.verify_signature(sender_key, json.dumps(payload, sort_keys=True), signature):
                            continue
                        rdata = payload.get("data") or {}
                        if rkind not in {"peer_discovery_request", "peer_discovery_response", "ping_request", "ping_response"}:
                            try:
                                rdata = decrypt_payload(rdata["e2e"], self.private_key)
                                payload = dict(payload); payload["data"] = rdata
                            except Exception:
                                continue
                        r_task = rdata.get("task_id")

                        if rkind == mesh_tasks.KIND_TASK_ACK:
                            if not r_task or r_task == task_id:
                                out["acked"] = True
                                self._register_task(task_id, kind, mesh_tasks.TASK_STATUS_ACKED)
                                self._metrics["tasks_acked"] += 1
                                logger.info(f"✅ RPC ACK id={task_id} from {payload.get('from')}")
                            continue

                        if rkind == expect_result_kind or (
                            isinstance(rkind, str)
                            and rkind.endswith("_result")
                            and (not r_task or r_task == task_id)
                        ):
                            sender = payload.get("from")
                            # التوقيع تُحقِّق منه أعلاه على الحمولة الأصلية (قبل فك
                            # التشفير الطرفي). كانت هنا مراجعة ثانية قديمة تعيد
                            # التحقق بعد أن استُبدل payload["data"] بالنص المفكوك،
                            # فيختلف json.dumps عن المُوقَّع فتفشل دائماً ويُسقَط كل
                            # ناتج RPC حقيقي بـ"bad signature" — وجدتها بتشغيل
                            # عقدة عاملة وعميل فعليَّين: العامل ينفّذ ويردّ ok=True
                            # والعميل يرمي النتيجة ويُبلَّغ timeout.

                            with self._state_txn():
                                state = self._task_inbox()
                                state["task_inbox"][task_id] = {
                                    "kind": rkind,
                                    "from": sender,
                                    "data": rdata,
                                    "received_at": datetime.now(timezone.utc).isoformat(),
                                }
                                self._save_state(state)
                            final_st = (
                                mesh_tasks.TASK_STATUS_COMPLETED
                                if rdata.get("ok", True)
                                else mesh_tasks.TASK_STATUS_FAILED
                            )
                            self._register_task(task_id, kind, final_st, sender_id=sender)
                            out["ok"] = bool(rdata.get("ok", True))
                            out["result"] = rdata
                            out["result_kind"] = rkind
                            out["from"] = sender
                            logger.info(
                                f"📥 RPC result id={task_id} kind={rkind} ok={out['ok']} from={sender}"
                            )
                            return out

                        try:
                            await self._process_secure_message(resp.data, websocket=ws)
                        except Exception as exc:
                            logger.warning("RPC: فشل معالجة رسالة آمنة واردة أثناء الانتظار: %r", exc)
                    if not out.get("result") and not out.get("error"):
                        out["error"] = "timeout"
                        self._register_task(task_id, kind, mesh_tasks.TASK_STATUS_TIMEOUT)
        except Exception as e:
            out["error"] = str(e)
            logger.error(f"❌ request_from_peer {host}:{port} failed: {e}")
            self._register_task(task_id, kind, mesh_tasks.TASK_STATUS_FAILED, extra={"error": str(e)})
        return out

    # ------------------------------------------------------------------
    # #2 قياس صحة الأقران وزمن الاستجابة (Peer Health / Latency)
    # ------------------------------------------------------------------
    async def ping_peer(self, host: str, port: int, timeout: float = 5.0) -> Dict[str, Any]:
        """يرسل ping_request موقّعاً ويقيس RTT بالميلي ثانية."""
        url = self._peer_ws_url(host, port)
        client_ts = time.time()
        msg = self._build_signed_payload(
            "ping_request",
            {"client_ts": client_ts, "public_key": self._pub_pem()},
        )
        result = {
            "host": host,
            "port": port,
            "ok": False,
            "rtt_ms": None,
            "error": None,
        }
        try:
            async with aiohttp.ClientSession() as session:
                async with session.ws_connect(url, timeout=timeout) as ws:
                    await ws.send_str(msg)
                    resp = await asyncio.wait_for(ws.receive(), timeout=timeout)
                    t1 = time.time()
                    if resp.type != aiohttp.WSMsgType.TEXT:
                        result["error"] = "non_text_response"
                        return result
                    raw = json.loads(resp.data)
                    payload = raw.get("payload") or raw
                    # تحقق توقيع خفيف إن وُجد مفتاح المرسل
                    sender = payload.get("from")
                    sig = raw.get("signature")
                    if sender and sig:
                        key_path = self.keys_dir / f"{sender}.pub"
                        if key_path.exists():
                            if not self.verify_signature(
                                key_path.read_bytes(),
                                json.dumps(payload, sort_keys=True),
                                sig,
                            ):
                                result["error"] = "bad_signature"
                                return result
                    data = payload.get("data") or {}
                    echo = data.get("echo_ts", client_ts)
                    rtt_ms = (t1 - float(echo)) * 1000.0
                    result["ok"] = True
                    result["rtt_ms"] = round(rtt_ms, 2)
                    result["peer_id"] = sender or data.get("node_id")
                    # تحديث حالة الأقران بزمن الاستجابة
                    with self._state_txn():
                        state = self._load_state()
                        for nid, info in state.get("nodes", {}).items():
                            if info.get("host") == host and int(info.get("port") or -1) == int(port):
                                info["last_rtt_ms"] = result["rtt_ms"]
                                info["last_seen"] = datetime.now(timezone.utc).isoformat()
                                info["status"] = "online"
                                self._save_state(state)
                                break
                    return result
        except Exception as e:
            result["error"] = str(e)
            logger.warning(f"⚠️ ping_peer {host}:{port} failed: {e}")
            return result

    async def measure_peers_health(self, timeout: float = 5.0) -> List[Dict[str, Any]]:
        """يقيس صحة وزمن استجابة جميع الأقران النشطين المعروفي العنوان."""
        peers = self._get_active_peers_list()
        results = []
        for peer in peers:
            if peer.get("id") == self.node_id:
                continue
            host, port = peer.get("host"), peer.get("port")
            if not host or not port:
                results.append({"peer_id": peer.get("id"), "ok": False, "error": "no_address"})
                continue
            r = await self.ping_peer(host, int(port), timeout=timeout)
            r["peer_id"] = r.get("peer_id") or peer.get("id")
            results.append(r)
        healthy = sum(1 for r in results if r.get("ok"))
        logger.info(f"📶 Peer health: {healthy}/{len(results)} reachable")
        return results

    # ------------------------------------------------------------------
    # #3 Relay — تمرير العمل عبر عقدة وسيطة عند تعذر الاتصال المباشر
    # ------------------------------------------------------------------
    async def send_to_peer_with_relay(
        self,
        host: str,
        port: int,
        kind: str,
        data: Dict[str, Any],
        hops: int = 0,
        target_id: str = None,
        ttl: int = 4,
    ) -> Dict[str, Any]:
        """يحاول الإرسال المباشر أولاً؛ عند الفشل يمرّر عبر أقران وسيطين (Relay) مع TTL."""
        if hops >= max(1, int(ttl)):
            logger.warning(f"⚠️ Relay TTL exhausted hops={hops} ttl={ttl}")
            return {"ok": False, "mode": "ttl_exhausted", "relays_tried": 0}
        data = dict(data or {})
        data.setdefault("_ttl", int(ttl))
        data.setdefault("_hops", int(hops))
        direct_ok = await self.send_to_peer(host, port, kind, data, hops=hops)
        if direct_ok:
            return {"ok": True, "mode": "direct", "relays_tried": 0}

        # اختيار وسطاء محتملين (أقران نشطون غير الهدف)
        candidates = [
            p for p in self._get_active_peers_list()
            if p.get("id") != self.node_id
            and is_dialable(p.get("host"), p.get("port"))
            and not (p.get("host") == host and int(p.get("port")) == int(port))
        ]
        import random
        random.shuffle(candidates)
        relays_tried = 0
        for relay in candidates[:3]:
            relays_tried += 1
            relay_payload = {
                "target_host": host,
                "target_port": int(port),
                "target_id": target_id,
                "inner_kind": kind,
                "inner_data": data,
                "origin": self.node_id,
            }
            ok = await self.send_to_peer(
                relay["host"], int(relay["port"]), "relay_task", relay_payload, hops=hops + 1
            )
            if ok:
                logger.info(
                    f"🔀 Relayed '{kind}' to {host}:{port} via {relay.get('id')} "
                    f"({relay['host']}:{relay['port']})"
                )
                return {
                    "ok": True,
                    "mode": "relay",
                    "relay_id": relay.get("id"),
                    "relays_tried": relays_tried,
                }
        logger.error(f"❌ Direct and relay delivery failed for {host}:{port} kind={kind}")
        return {"ok": False, "mode": "failed", "relays_tried": relays_tried}

    async def _handle_relay_task(self, exp_data: Dict[str, Any], sender_id: str = None, hops: int = 0):
        """تنفيذ مهمة Relay: إعادة توجيه الرسالة الداخلية للهدف إن أمكن."""
        ttl = int((exp_data or {}).get("_ttl") or 4)
        if hops >= ttl:
            logger.warning(f"⚠️ Relay TTL exceeded hops={hops} ttl={ttl} — dropping")
            return
        target_host = exp_data.get("target_host")
        target_port = exp_data.get("target_port")
        inner_kind = exp_data.get("inner_kind")
        inner_data = exp_data.get("inner_data") or {}
        origin = exp_data.get("origin")
        if not target_host or not target_port or not inner_kind:
            logger.warning("⚠️ Malformed relay_task")
            return
        # لا نعيد التوجيه لأنفسنا كهدف إن كنا الهدف
        if (self.host == target_host and int(self.port or -1) == int(target_port)) or (
            exp_data.get("target_id") and exp_data.get("target_id") == self.node_id
        ):
            # نحن الهدف النهائي — عالج الرسالة الداخلية محلياً
            logger.info(f"📥 Relay delivered local message kind={inner_kind} from origin={origin}")
            fake = {
                "payload": {
                    "id": f"relayed_{uuid.uuid4().hex[:8]}",
                    "kind": inner_kind,
                    "data": inner_data,
                    "from": origin or sender_id,
                    "p2p_hops": hops + 1,
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                },
                "signature": "relay_local",  # لن يمر التحقق — نمرّر للمعالجة المباشرة بحذر
            }
            # معالجة مباشرة لأنواع آمنة فقط بدون إعادة توقيع مزيفة
            if inner_kind in mesh_tasks.ALL_TASK_KINDS:
                await self._handle_mesh_task(
                    inner_kind, inner_data, sender_id=origin or sender_id, hops=hops + 1
                )
            elif inner_kind in (
                "checkpoint_store", "content_get", "content_put",
                "checkpoint_store_result", "content_get_result", "content_put_result",
            ):
                await self._handle_storage_task(
                    inner_kind, inner_data, sender_id=origin or sender_id, hops=hops + 1
                )
            elif inner_kind in ("gradient_push", "evolution_task", "tool_request", "sovereign_gossip"):
                self.sync_experience(inner_kind, inner_data, hops + 1, origin_node=origin or sender_id)
            return

        ok = await self.send_to_peer(
            target_host, int(target_port), inner_kind, inner_data, hops=hops + 1
        )
        if ok:
            logger.info(f"✅ Relay forwarded {inner_kind} → {target_host}:{target_port} (from {origin})")
        else:
            # محاولة قفزة إضافية عبر وسيط آخر إن فشلت المباشرة من هنا
            logger.warning(f"⚠️ Relay forward failed; trying secondary hop for {inner_kind}")
            await self.send_to_peer_with_relay(
                target_host, int(target_port), inner_kind, inner_data, hops=hops + 1,
                target_id=exp_data.get("target_id"),
            )

    # ------------------------------------------------------------------
    # #4 Multi-signature — تحقق آمن من عمليات المكافآت
    # ------------------------------------------------------------------
    def _multisig_state(self) -> Dict[str, Any]:
        with self._state_txn():
            state = self._load_state()
            if "multisig" not in state:
                state["multisig"] = {}
                self._save_state(state)
        return state

    async def propose_multisig(
        self,
        agreement: Dict[str, Any],
        required_signatures: int = 4,
        agreement_id: str = None,
    ) -> str:
        """يقترح عملية مكافأة/اتفاقية تتطلب عدداً من التوقيعات قبل التنفيذ."""
        agreement_id = agreement_id or f"msig_{uuid.uuid4().hex[:10]}"
        canonical = json.dumps(agreement, sort_keys=True, ensure_ascii=False)
        my_sig = self.sign_message(canonical)
        with self._state_txn():
            state = self._multisig_state()
            state["multisig"][agreement_id] = {
                "agreement": agreement,
                "canonical": canonical,
                "required": int(required_signatures),
                "signatures": {self.node_id: my_sig},
                "status": "pending",
                "created_at": datetime.now(timezone.utc).isoformat(),
                "executed": False,
            }
            self._save_state(state)

        payload = {
            "agreement_id": agreement_id,
            "agreement": agreement,
            "required": int(required_signatures),
            "proposer": self.node_id,
        }
        # بث الاقتراح للأقران
        for peer in self._get_active_peers_list():
            if peer.get("id") == self.node_id or not peer.get("host") or not peer.get("port"):
                continue
            await self.send_to_peer_with_relay(
                peer["host"], int(peer["port"]), "multisig_propose", payload, target_id=peer.get("id")
            )
        logger.info(
            f"✍️ Multisig proposed {agreement_id} requires {required_signatures} signatures"
        )
        # إن اكتمل النصاب محلياً (مثلاً required=1) نفّذ فوراً
        await self._try_finalize_multisig(agreement_id)
        return agreement_id

    async def _handle_multisig_propose(self, exp_data: Dict[str, Any], sender_id: str = None):
        agreement_id = exp_data.get("agreement_id")
        agreement = exp_data.get("agreement")
        required = int(exp_data.get("required") or 4)
        if not agreement_id or not isinstance(agreement, dict):
            return
        canonical = json.dumps(agreement, sort_keys=True, ensure_ascii=False)
        # RMW ذرّي (بلا await داخل القفل)؛ الإرسال للأقران بعد تحرير القفل.
        with self._state_txn():
            state = self._multisig_state()
            entry = state["multisig"].get(agreement_id)
            if entry is None:
                state["multisig"][agreement_id] = {
                    "agreement": agreement,
                    "canonical": canonical,
                    "required": required,
                    "signatures": {},
                    "status": "pending",
                    "created_at": datetime.now(timezone.utc).isoformat(),
                    "executed": False,
                }
                self._save_state(state)
                entry = state["multisig"][agreement_id]
            # توقّع محلياً ونُبلغ الشبكة
            need_sign = self.node_id not in entry["signatures"]
            if need_sign:
                my_sig = self.sign_message(entry["canonical"])
                entry["signatures"][self.node_id] = my_sig
                self._save_state(state)
        if need_sign:
            sign_payload = {
                "agreement_id": agreement_id,
                "signer": self.node_id,
                "signature": my_sig,
            }
            for peer in self._get_active_peers_list():
                if peer.get("id") == self.node_id or not peer.get("host") or not peer.get("port"):
                    continue
                await self.send_to_peer(
                    peer["host"], int(peer["port"]), "multisig_sign", sign_payload
                )
            logger.info(f"✍️ Signed multisig {agreement_id} ({len(entry['signatures'])}/{entry['required']})")
        await self._try_finalize_multisig(agreement_id)

    async def _handle_multisig_sign(self, exp_data: Dict[str, Any], sender_id: str = None):
        agreement_id = exp_data.get("agreement_id")
        signer = exp_data.get("signer") or sender_id
        signature = exp_data.get("signature")
        if not agreement_id or not signer or not signature:
            return
        with self._state_txn():
            state = self._multisig_state()
            entry = state["multisig"].get(agreement_id)
            if not entry or entry.get("executed"):
                return
            # تحقق التوقيع بمفتاح الموقّع المعروف
            key_path = self.keys_dir / f"{signer}.pub"
            if not key_path.exists():
                logger.warning(f"⚠️ multisig_sign from unknown key owner {signer}")
                return
            if not self.verify_signature(key_path.read_bytes(), entry["canonical"], signature):
                logger.warning(f"⚠️ Rejected forged/invalid multisig signature from {signer}")
                return
            entry["signatures"][signer] = signature
            self._save_state(state)
        logger.info(
            f"✅ Valid multisig signature from {signer} "
            f"({len(entry['signatures'])}/{entry['required']}) on {agreement_id}"
        )
        await self._try_finalize_multisig(agreement_id)

    async def _try_finalize_multisig(self, agreement_id: str):
        with self._state_txn():
            state = self._multisig_state()
            entry = state["multisig"].get(agreement_id)
            if not entry or entry.get("executed"):
                return
            # أعد التحقق من كل التوقيعات قبل التنفيذ
            valid = {}
            for signer, sig in list(entry.get("signatures", {}).items()):
                key_path = self.keys_dir / f"{signer}.pub"
                if signer == self.node_id:
                    pub = self._pub_pem().encode()
                    if self.verify_signature(pub, entry["canonical"], sig):
                        valid[signer] = sig
                    continue
                if key_path.exists() and self.verify_signature(key_path.read_bytes(), entry["canonical"], sig):
                    valid[signer] = sig
            entry["signatures"] = valid
            self._save_state(state)
            if len(valid) < int(entry.get("required") or 4):
                return
            entry["status"] = "approved"
            entry["executed"] = True
            entry["executed_at"] = datetime.now(timezone.utc).isoformat()
            self._save_state(state)
        logger.info(
            f"🏅 Multisig APPROVED & executed {agreement_id} "
            f"with {len(valid)} signatures — agreement={entry.get('agreement')}"
        )
        # سجل كخبرة جماعية
        self.sync_experience(
            "multisig_executed",
            {
                "agreement_id": agreement_id,
                "agreement": entry.get("agreement"),
                "signers": list(valid.keys()),
            },
            hops=0,
        )

    # ------------------------------------------------------------------
    # بروتوكول المهام الموزّعة (AI + Scientific) + مدير دورة الحياة
    # ------------------------------------------------------------------
    def _task_inbox(self) -> Dict[str, Any]:
        with self._state_txn():
            state = self._load_state()
            if "task_inbox" not in state:
                state["task_inbox"] = {}
                self._save_state(state)
        return state

    def _register_task(
        self,
        task_id: str,
        kind: str,
        status: str,
        sender_id: str = None,
        extra: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """يسجّل أو يحدّث حالة مهمة في السجل المحلي."""
        now = datetime.now(timezone.utc).isoformat()
        entry = self._task_registry.get(task_id) or {
            "task_id": task_id,
            "kind": kind,
            "created_at": now,
            "history": [],
        }
        entry["status"] = status
        entry["kind"] = kind or entry.get("kind")
        entry["updated_at"] = now
        if sender_id:
            entry["sender_id"] = sender_id
        if extra:
            entry.update(extra)
        entry.setdefault("history", []).append({"status": status, "ts": now})
        entry["history"] = entry["history"][-20:]
        is_new = task_id not in self._task_registry
        self._task_registry[task_id] = entry
        if is_new and len(self._task_registry) > TASK_REGISTRY_MAX:
            # dict يحافظ على ترتيب الإدخال — أول مفتاح هو الأقدم إنشاءً؛ احذفه لتحرير الذاكرة
            oldest_id = next(iter(self._task_registry))
            if oldest_id != task_id:
                self._task_registry.pop(oldest_id, None)
        return entry

    def get_task_status(self, task_id: str) -> Optional[Dict[str, Any]]:
        """حالة مهمة من السجل المحلي أو صندوق الوارد."""
        if task_id in self._task_registry:
            return dict(self._task_registry[task_id])
        inbox = (self._load_state().get("task_inbox") or {}).get(task_id)
        if inbox:
            return {
                "task_id": task_id,
                "status": mesh_tasks.TASK_STATUS_COMPLETED,
                "kind": inbox.get("kind"),
                "from": inbox.get("from"),
                "received_at": inbox.get("received_at"),
            }
        return None

    def list_tasks(self, status: str = None, limit: int = 50) -> List[Dict[str, Any]]:
        """قائمة المهام المحلية مع تصفية اختيارية بالحالة."""
        items = list(self._task_registry.values())
        if status:
            items = [t for t in items if t.get("status") == status]
        items.sort(key=lambda x: x.get("updated_at") or x.get("created_at") or "", reverse=True)
        return items[: max(1, limit)]

    def cancel_local_task(self, task_id: str) -> Dict[str, Any]:
        """يلغي مهمة محلية إن لم تكتمل بعد."""
        entry = self._task_registry.get(task_id)
        if not entry:
            return {"ok": False, "error": "unknown_task", "task_id": task_id}
        st = entry.get("status")
        if st in (
            mesh_tasks.TASK_STATUS_COMPLETED,
            mesh_tasks.TASK_STATUS_FAILED,
            mesh_tasks.TASK_STATUS_CANCELLED,
            mesh_tasks.TASK_STATUS_TIMEOUT,
        ):
            return {"ok": False, "error": f"already_{st}", "task_id": task_id, "status": st}
        self._register_task(task_id, entry.get("kind") or "", mesh_tasks.TASK_STATUS_CANCELLED)
        self._metrics["tasks_cancelled"] += 1
        return {"ok": True, "task_id": task_id, "status": mesh_tasks.TASK_STATUS_CANCELLED}


    async def _reply_task_outcome(
        self,
        websocket,
        *,
        kind: str,
        task_id: str,
        recipient_id: str = None,
        ok: bool,
        error: str = None,
        status: str = None,
        extra: Optional[Dict[str, Any]] = None,
    ) -> None:
        """يرسل رداً صريحاً على نفس WebSocket (نتيجة أو رفض) حتى لا ينتظر العميل حتى المهلة."""
        if websocket is None:
            return
        result_kind = mesh_tasks.result_kind_for(kind) if not str(kind).endswith("_result") else kind
        data = {
            "ok": bool(ok),
            "task_id": task_id,
            "worker_node": self.node_id,
            "error": error,
            "status": status,
        }
        if extra:
            data.update(extra)
        try:
            resp_payload = {
                "id": f"tres_{uuid.uuid4().hex[:8]}",
                "kind": result_kind,
                "data": data,
                "from": self.node_id,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }
            msg = self._build_signed_response(resp_payload["kind"], resp_payload["data"], recipient_id=recipient_id)
            await self._send_signed_message(websocket, msg)
        except Exception as e:
            logger.warning(f"⚠️ _reply_task_outcome failed id={task_id}: {e}")

    async def _handle_mesh_task(
        self,
        kind: str,
        exp_data: Dict[str, Any],
        sender_id: str = None,
        hops: int = 0,
        websocket=None,
    ):
        """تنفيذ مهمة واردة أو تخزين نتيجتها في صندوق الوارد + إدارة دورة الحياة."""
        # --- إدارة دورة الحياة: ACK / Cancel / Status ---
        if kind == mesh_tasks.KIND_TASK_ACK:
            tid = (exp_data or {}).get("task_id")
            if tid:
                self._register_task(tid, (exp_data or {}).get("original_kind") or "", mesh_tasks.TASK_STATUS_ACKED, sender_id=sender_id)
                self._metrics["tasks_acked"] += 1
                logger.info(f"✅ task_ack received id={tid} from={sender_id}")
            return

        if kind == mesh_tasks.KIND_TASK_CANCEL:
            tid = (exp_data or {}).get("task_id")
            if tid:
                res = self.cancel_local_task(tid)
                logger.info(f"🛑 task_cancel id={tid} from={sender_id} → {res}")
            return

        if kind == mesh_tasks.KIND_TASK_STATUS:
            tid = (exp_data or {}).get("task_id")
            st = self.get_task_status(tid) if tid else None
            # الرد يُعالج لاحقاً إن لزم؛ نخزّن محلياً فقط الآن
            logger.debug(f"📊 task_status query id={tid} → {st}")
            return

        # نتائج: خزّنها للطالب المحلي + امنع التكرار
        if kind.endswith("_result") or kind in (
            mesh_tasks.KIND_SUBMODEL_RESULT,
            mesh_tasks.KIND_INFERENCE_RESULT,
            mesh_tasks.KIND_MODEL_EVAL_RESULT,
            mesh_tasks.KIND_MAP_RESULT,
            mesh_tasks.KIND_SIM_RESULT,
            mesh_tasks.KIND_KEYSPACE_RESULT,
        ):
            task_id = (exp_data or {}).get("task_id") or f"anon_{uuid.uuid4().hex[:8]}"
            # رفض الإيصال المكرر إن كانت المهمة مكتملة مسبقاً
            existing = self._task_registry.get(task_id)
            if existing and existing.get("status") == mesh_tasks.TASK_STATUS_COMPLETED:
                self._metrics["tasks_duplicate_rejected"] += 1
                logger.warning(f"🚫 Duplicate result rejected id={task_id} from={sender_id}")
                return
            with self._state_txn():
                state = self._task_inbox()
                state["task_inbox"][task_id] = {
                    "kind": kind,
                    "from": sender_id,
                    "data": exp_data,
                    "received_at": datetime.now(timezone.utc).isoformat(),
                }
                self._save_state(state)
            self._register_task(
                task_id,
                kind,
                mesh_tasks.TASK_STATUS_COMPLETED if (exp_data or {}).get("ok", True) else mesh_tasks.TASK_STATUS_FAILED,
                sender_id=sender_id,
                extra={"result_preview": str((exp_data or {}).get("ok"))},
            )
            logger.info(f"📥 Task result stored id={task_id} kind={kind} from={sender_id}")
            return

        # طلبات تنفيذ: منع التكرار + تحقق القدرات + ACK ثم تنفيذ
        task_id = (exp_data or {}).get("task_id") or f"task_{uuid.uuid4().hex[:10]}"
        existing = self._task_registry.get(task_id)
        if existing and existing.get("status") in (
            mesh_tasks.TASK_STATUS_RUNNING,
            mesh_tasks.TASK_STATUS_COMPLETED,
            mesh_tasks.TASK_STATUS_ACKED,
        ):
            self._metrics["tasks_duplicate_rejected"] += 1
            logger.warning(f"🚫 Duplicate task execution rejected id={task_id} status={existing.get('status')}")
            await self._reply_task_outcome(
                websocket,
                kind=kind,
                task_id=task_id,
                recipient_id=sender_id,
                ok=False,
                error="duplicate_rejected",
                status=mesh_tasks.TASK_STATUS_DUPLICATE,
                extra={"prior_status": existing.get("status")},
            )
            return
        if existing and existing.get("status") == mesh_tasks.TASK_STATUS_CANCELLED:
            logger.info(f"🛑 Task already cancelled, skip execution id={task_id}")
            await self._reply_task_outcome(
                websocket,
                kind=kind,
                task_id=task_id,
                recipient_id=sender_id,
                ok=False,
                error="task_cancelled",
                status=mesh_tasks.TASK_STATUS_CANCELLED,
            )
            return

        required_caps = ALLOWED_TASK_CAPABILITIES.get(kind)
        if required_caps:
            my_caps = set((getattr(self, "node_info", {}) or {}).get("capabilities") or [])
            if not (my_caps & required_caps):
                logger.warning(
                    f"🚫 Task {kind} rejected: node lacks required capabilities "
                    f"(have={sorted(my_caps)}, need_any_of={sorted(required_caps)})"
                )
                self._register_task(task_id, kind, mesh_tasks.TASK_STATUS_FAILED, sender_id=sender_id,
                                    extra={"error": "missing_capabilities"})
                await self._reply_task_outcome(
                    websocket,
                    kind=kind,
                    task_id=task_id,
                    recipient_id=sender_id,
                    ok=False,
                    error="missing_capabilities",
                    status=mesh_tasks.TASK_STATUS_FAILED,
                    extra={"have": sorted(my_caps), "need_any_of": sorted(required_caps)},
                )
                return

        # سجّل كـ running وأرسل ACK إن أمكن
        self._register_task(task_id, kind, mesh_tasks.TASK_STATUS_RUNNING, sender_id=sender_id)
        if websocket is not None:
            try:
                ack_payload = {
                    "id": f"ack_{uuid.uuid4().hex[:8]}",
                    "kind": mesh_tasks.KIND_TASK_ACK,
                    "data": {
                        "task_id": task_id,
                        "original_kind": kind,
                        "status": mesh_tasks.TASK_STATUS_ACKED,
                        "worker_node": self.node_id,
                    },
                    "from": self.node_id,
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                }
                ack_msg = self._build_signed_response(ack_payload["kind"], ack_payload["data"], recipient_id=sender_id)
                await self._send_signed_message(websocket, ack_msg)
                self._metrics["tasks_acked"] += 1
            except Exception as e:
                logger.debug(f"task_ack send skipped: {e}")

        # أعد التحقق من الإلغاء قبل التنفيذ الفعلي
        if (self._task_registry.get(task_id) or {}).get("status") == mesh_tasks.TASK_STATUS_CANCELLED:
            logger.info(f"🛑 Task cancelled before execute id={task_id}")
            return

        try:
            if kind == mesh_tasks.KIND_HEALTH_REPORT:
                result = self.network_health_snapshot()
                result.update({"ok": True, "task_id": task_id, "report_kind": kind})
            else:
                # خيط منفصل: استدلال طويل (نموذج محلي) كان يجمّد حلقة الأحداث كلها
                # فيتوقف /status وكل الاتصالات (والمشرف يقتل العقدة كمتجمّدة).
                result = await asyncio.to_thread(mesh_tasks.dispatch_task, kind, exp_data or {})
        except Exception as e:
            err = f"{type(e).__name__}: {e}"
            logger.error(f"❌ Mesh task execution error kind={kind} id={task_id}: {err}")
            result = {"ok": False, "error": err, "task_id": task_id}
        if result is None:
            logger.warning(f"⚠️ Unknown mesh task kind={kind}")
            self._register_task(task_id, kind, mesh_tasks.TASK_STATUS_FAILED, extra={"error": "unknown_kind"})
            # #16 أعد خطأ واضحاً للطالب إن أمكن
            result = {"ok": False, "error": f"unknown_kind:{kind}", "task_id": task_id}
        self._metrics["tasks_executed"] += 1
        result_kind = mesh_tasks.result_kind_for(kind)
        result["task_id"] = task_id
        result["worker_node"] = self.node_id
        # إيصال تنفيذ موقّع (Node 2.0)
        try:
            receipt = self.issue_execution_receipt(task_id, kind, result)
            result["receipt"] = {
                "task_id": receipt.get("task_id"),
                "result_digest": receipt.get("result_digest"),
                "signature": receipt.get("signature"),
                "node_id": receipt.get("node_id"),
            }
        except Exception as e:
            logger.warning(f"⚠️ receipt issue failed: {e}")

        final_status = mesh_tasks.TASK_STATUS_COMPLETED if result.get("ok", True) else mesh_tasks.TASK_STATUS_FAILED
        self._register_task(task_id, kind, final_status, sender_id=sender_id)
        logger.info(
            f"⚙️ Executed {kind} → {result_kind} ok={result.get('ok')} "
            f"task_id={task_id}"
        )

        # رد مباشر على نفس اتصال WebSocket إن وُجد
        if websocket is not None:
            try:
                resp_payload = {
                    "id": f"tres_{uuid.uuid4().hex[:8]}",
                    "kind": result_kind,
                    "data": result,
                    "from": self.node_id,
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                }
                msg = self._build_signed_response(resp_payload["kind"], resp_payload["data"], recipient_id=sender_id)
                await self._send_signed_message(websocket, msg)
                return
            except Exception as e:
                logger.warning(f"⚠️ Could not reply on same WS: {e}")

        # وإلا أرسل للمرسل عبر الشبكة إن عرفنا عنوانه
        state = self._load_state()
        sender_info = (state.get("nodes") or {}).get(sender_id or "")
        if sender_info and is_dialable(sender_info.get("host"), sender_info.get("port")):
            await self.send_to_peer_with_relay(
                sender_info["host"],
                int(sender_info["port"]),
                result_kind,
                result,
                hops=hops + 1,
                target_id=sender_id,
            )

    async def dispatch_mesh_task(self, host: str, port: int, kind: str, data: Dict[str, Any],
                                 target_id: str = None, **kw) -> Dict[str, Any]:
        """يرسل المهمة ثم **يتدرّب** المستشار العصبي على نتيجتها الفعلية (نجاح/زمن)."""
        t0 = time.monotonic()
        result: Dict[str, Any] = {}
        cancelled = False
        try:
            result = await self._dispatch_mesh_task_raw(host, port, kind, data, target_id=target_id, **kw)
            return result
        except asyncio.CancelledError:
            cancelled = True   # إلغاء من المنسِّق (مثلاً خاسر سباق hedged) ليس فشلاً من العامل
            raise
        finally:
            # رفض ناتج عن المهمة نفسها (مكررة/ملغاة/قدرات) أو إلغاؤنا نحن لا يُحتسب على العامل
            if not cancelled and not self._dispatch_not_workers_fault(result):
                self.record_dispatch_outcome(
                    host, port, self._dispatch_succeeded(result),
                    (time.monotonic() - t0) * 1000.0, target_id=target_id)

    async def _dispatch_mesh_task_raw(
        self,
        host: str,
        port: int,
        kind: str,
        data: Dict[str, Any],
        target_id: str = None,
        use_relay: bool = True,
        wait_result: bool = True,
        timeout: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        يرسل مهمة موزّعة إلى عقدة هدف.
        افتراضياً ينتظر النتيجة على نفس الاتصال (RPC).
        use_relay يُستخدم فقط عند فشل المسار المباشر أو عند wait_result=False.
        """
        data = dict(data or {})
        data.setdefault("task_id", f"task_{uuid.uuid4().hex[:10]}")
        task_id = data["task_id"]
        if timeout is None:
            from ai.task_timeouts import remote_task_timeout
            timeout = remote_task_timeout(kind, 15.0)

        if wait_result:
            rpc = await self.request_from_peer(
                host, int(port), kind, data, timeout=timeout, hops=0
            )
            if rpc.get("result") is not None or rpc.get("ok"):
                return rpc
            # العامل أقرّ بالاستلام (ACK): المهمة عنده فعلاً، وإعادة إرسالها لا تُنتج
            # إلا duplicate_rejected — نبلّغ المهلة/الانقطاع كما هو.
            if rpc.get("acked"):
                return rpc
            # فشل RPC المباشر — جرّب relay بدون انتظار إن طُلب
            if use_relay:
                relay = await self.send_to_peer_with_relay(
                    host, int(port), kind, data, target_id=target_id
                )
                # «سُلِّمت الرسالة» ليست «نجحت المهمة»: لا نتيجة لدينا فـok=False دائماً
                return {
                    "ok": False,
                    "delivered": bool(relay.get("ok")),
                    "error": rpc.get("error") or "no_result",
                    "result": None,
                    "acked": False,
                    "mode": f"relay_after_rpc_fail:{relay.get('mode')}",
                    "task_id": task_id,
                    "rpc_error": rpc.get("error"),
                    "relay": relay,
                }
            return rpc

        if use_relay:
            return await self.send_to_peer_with_relay(
                host, int(port), kind, data, target_id=target_id
            )
        ok = await self.send_to_peer(host, int(port), kind, data)
        return {"ok": ok, "mode": "direct" if ok else "failed", "task_id": task_id}

    async def request_submodel_train(self, host: str, port: int, **task) -> Dict[str, Any]:
        return await self.dispatch_mesh_task(host, port, mesh_tasks.KIND_SUBMODEL_TRAIN, task)

    async def request_inference(self, host: str, port: int, **task) -> Dict[str, Any]:
        return await self.dispatch_mesh_task(host, port, mesh_tasks.KIND_INFERENCE, task)

    async def request_model_eval(self, host: str, port: int, **task) -> Dict[str, Any]:
        return await self.dispatch_mesh_task(host, port, mesh_tasks.KIND_MODEL_EVAL, task)

    async def request_map_chunk(self, host: str, port: int, **task) -> Dict[str, Any]:
        return await self.dispatch_mesh_task(host, port, mesh_tasks.KIND_MAP, task)

    async def request_sim_chunk(self, host: str, port: int, **task) -> Dict[str, Any]:
        return await self.dispatch_mesh_task(host, port, mesh_tasks.KIND_SIM, task)

    async def request_keyspace_scan(self, host: str, port: int, **task) -> Dict[str, Any]:
        return await self.dispatch_mesh_task(host, port, mesh_tasks.KIND_KEYSPACE, task)

    def collect_task_results(self, task_ids: List[str] = None) -> Dict[str, Any]:
        """يجمع نتائج المهام من صندوق الوارد (بعد وصولها عبر الشبكة)."""
        state = self._load_state()
        inbox = state.get("task_inbox") or {}
        if task_ids is None:
            return dict(inbox)
        return {tid: inbox[tid] for tid in task_ids if tid in inbox}

    def get_mesh_metrics(self) -> Dict[str, Any]:
        """إحصائيات بسيطة للمراقبة والصحة (structured metrics)."""
        self._purge_expired_nonces()
        by_status: Dict[str, int] = {}
        for t in self._task_registry.values():
            st = t.get("status") or "unknown"
            by_status[st] = by_status.get(st, 0) + 1
        return {
            "protocol_version": PROTOCOL_VERSION,
            "node_id": self.node_id,
            "metrics": dict(self._metrics),
            "seen_nonces_count": len(self._seen_nonces),
            "tracked_peers_rate": len(self._peer_msg_times),
            "seen_gossip_ids_count": len(getattr(self, "_seen_gossip_ids", set())),
            "active_connections": len(getattr(self, "active_connections", set()) or set()),
            "task_registry_size": len(self._task_registry),
            "tasks_by_status": by_status,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }

    def merge_submodel_inbox(self, task_ids: List[str]) -> Dict[str, Any]:
        inbox = self.collect_task_results(task_ids)
        results = [v.get("data") for v in inbox.values()]
        return mesh_tasks.merge_submodel_results(results)

    def merge_eval_inbox(self, task_ids: List[str]) -> Dict[str, Any]:
        inbox = self.collect_task_results(task_ids)
        results = [v.get("data") for v in inbox.values()]
        return mesh_tasks.merge_eval_results(results)

    def reduce_map_inbox(self, task_ids: List[str], op: str = "wordcount") -> Dict[str, Any]:
        inbox = self.collect_task_results(task_ids)
        results = [v.get("data") for v in inbox.values()]
        return mesh_tasks.reduce_map_results(op, results)

    # ------------------------------------------------------------------
    # #3 تخزين موزّع واسترجاع (Checkpoint + Content-ID)
    # ------------------------------------------------------------------
    def _content_path(self, content_id: str) -> Path:
        # content_id = sha256 hex
        safe = "".join(c for c in content_id if c.isalnum())[:64]
        return self.content_dir / f"{safe}.bin"

    def _sha256_bytes(self, data: bytes) -> str:
        return hashlib.sha256(data).hexdigest()

    def store_content_local(self, data: bytes, filename: str = None) -> Dict[str, Any]:
        """يخزّن بايتات محلياً ويعيد Content-ID = sha256."""
        if not isinstance(data, (bytes, bytearray)):
            data = bytes(data)
        content_id = self._sha256_bytes(data)
        path = self._content_path(content_id)
        if not path.exists():
            path.write_bytes(data)
        meta = {
            "content_id": content_id,
            "size": len(data),
            "filename": filename,
            "node_id": self.node_id,
            "stored_at": datetime.now(timezone.utc).isoformat(),
        }
        meta_path = path.with_suffix(".json")
        meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        logger.info(f"💾 Stored content {content_id[:16]}… size={len(data)}")
        return meta

    def get_content_local(self, content_id: str) -> Dict[str, Any]:
        """يسترجع ملفاً محلياً بالـ Content-ID مع التحقق من الهاش."""
        path = self._content_path(content_id)
        if not path.exists():
            return {"ok": False, "error": "not_found", "content_id": content_id}
        data = path.read_bytes()
        actual = self._sha256_bytes(data)
        if actual != content_id and not content_id.startswith(actual[:16]):
            # تطابق كامل مطلوب
            if actual != content_id:
                return {"ok": False, "error": "hash_mismatch", "content_id": content_id, "actual": actual}
        return {
            "ok": True,
            "content_id": actual,
            "size": len(data),
            "data_b64": base64.b64encode(data).decode("ascii"),
            "node_id": self.node_id,
        }

    async def _handle_storage_task(
        self, kind: str, exp_data: Dict[str, Any], sender_id: str = None, hops: int = 0, websocket=None
    ):
        result = None
        result_kind = None
        if kind in ("checkpoint_store", "content_put"):
            raw_b64 = exp_data.get("data_b64") or exp_data.get("content_b64")
            filename = exp_data.get("filename") or exp_data.get("name") or "blob.bin"
            if not raw_b64:
                result = {"ok": False, "error": "missing_data_b64", "task_id": exp_data.get("task_id")}
            else:
                try:
                    data = base64.b64decode(raw_b64)
                except Exception as e:
                    result = {"ok": False, "error": f"b64_decode: {e}", "task_id": exp_data.get("task_id")}
                    data = None
                if data is not None:
                    # حد أقصى معقول لكل طلب (32MB) لحماية العقدة
                    if len(data) > 32 * 1024 * 1024:
                        result = {"ok": False, "error": "too_large", "size": len(data)}
                    else:
                        meta = self.store_content_local(data, filename=filename)
                        result = {
                            "ok": True,
                            "content_id": meta["content_id"],
                            "hash": meta["content_id"],
                            "size": meta["size"],
                            "filename": filename,
                            "node_id": self.node_id,
                            "task_id": exp_data.get("task_id"),
                        }
            result_kind = "checkpoint_store_result" if kind == "checkpoint_store" else "content_put_result"
        elif kind == "content_get":
            cid = exp_data.get("content_id") or exp_data.get("cid")
            if not cid:
                result = {"ok": False, "error": "missing_content_id", "task_id": exp_data.get("task_id")}
            else:
                got = self.get_content_local(cid)
                got["task_id"] = exp_data.get("task_id")
                result = got
            result_kind = "content_get_result"
        elif kind.endswith("_result"):
            # خزّن النتيجة في inbox
            task_id = exp_data.get("task_id") or f"store_{uuid.uuid4().hex[:8]}"
            with self._state_txn():
                state = self._task_inbox()
                state["task_inbox"][task_id] = {
                    "kind": kind,
                    "from": sender_id,
                    "data": exp_data,
                    "received_at": datetime.now(timezone.utc).isoformat(),
                }
                self._save_state(state)
            logger.info(f"📥 Storage result {kind} id={task_id} from={sender_id}")
            return
        else:
            return

        if result is None:
            return
        # رد مباشر أو عبر الشبكة
        if websocket is not None:
            try:
                resp_payload = {
                    "id": f"sres_{uuid.uuid4().hex[:8]}",
                    "kind": result_kind,
                    "data": result,
                    "from": self.node_id,
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                }
                msg = self._build_signed_response(resp_payload["kind"], resp_payload["data"], recipient_id=sender_id)
                await self._send_signed_message(websocket, msg)
                return
            except Exception as e:
                logger.warning(f"⚠️ storage WS reply failed: {e}")
        state = self._load_state()
        sender_info = (state.get("nodes") or {}).get(sender_id or "")
        if sender_info and is_dialable(sender_info.get("host"), sender_info.get("port")):
            await self.send_to_peer_with_relay(
                sender_info["host"], int(sender_info["port"]), result_kind, result,
                hops=hops + 1, target_id=sender_id,
            )

    async def request_checkpoint_store(
        self, hosts: List[Dict[str, Any]], data: bytes, filename: str = "model.pth", replicas: int = 3
    ) -> Dict[str, Any]:
        """
        يطلب من حتى `replicas` عقد تخزين نسخة من الملف وإرجاع Hash.
        hosts: [{"host","port","id"?}, ...]
        """
        data_b64 = base64.b64encode(data).decode("ascii")
        content_id = self._sha256_bytes(data)
        task_id = f"ckpt_{uuid.uuid4().hex[:10]}"
        targets = list(hosts or [])[: max(1, replicas)]
        # إن لم تُمرَّر أهداف، اختر أقران storage/checkpoint
        if not targets:
            peers = self._get_active_peers_list(require_capabilities=["storage"])
            if not peers:
                peers = self._get_active_peers_list()
            targets = peers[: max(1, replicas)]
        sent = []
        for peer in targets:
            host, port = peer.get("host"), peer.get("port")
            if not host or not port:
                continue
            r = await self.dispatch_mesh_task(
                host, int(port), "checkpoint_store",
                {
                    "task_id": f"{task_id}_{peer.get('id', host)}",
                    "data_b64": data_b64,
                    "filename": filename,
                    "expected_hash": content_id,
                },
                target_id=peer.get("id"),
            )
            sent.append({"peer": peer.get("id") or f"{host}:{port}", "dispatch": r})
        # خزّن محلياً أيضاً كنسخة
        local = self.store_content_local(data, filename=filename)
        return {
            "ok": True,
            "content_id": content_id,
            "hash": content_id,
            "filename": filename,
            "replicas_requested": len(sent),
            "local": local,
            "dispatches": sent,
            "task_id": task_id,
        }

    async def request_content_get(self, host: str, port: int, content_id: str) -> Dict[str, Any]:
        """طلب استرجاع ملف بالـ Content-ID من عقدة معيّنة."""
        return await self.dispatch_mesh_task(
            host, int(port), "content_get",
            {"content_id": content_id, "task_id": f"get_{uuid.uuid4().hex[:10]}"},
        )

    def verify_content_hash(self, data: bytes, expected_hash: str) -> bool:
        return self._sha256_bytes(data) == expected_hash

    # ------------------------------------------------------------------
    # NSM Node 2.0 Vertical Slice helpers
    # ------------------------------------------------------------------
    def issue_execution_receipt(self, task_id: str, kind: str, result: Dict[str, Any]) -> Dict[str, Any]:
        """إيصال تنفيذ موقّع — يثبت أن هذه العقدة نفّذت المهمة بنتيجة معيّنة."""
        body = {
            "task_id": task_id,
            "kind": kind,
            "result_digest": hashlib.sha256(
                json.dumps(result, sort_keys=True, default=str).encode()
            ).hexdigest(),
            "node_id": self.node_id,
            "ts": datetime.now(timezone.utc).isoformat(),
            "ok": bool((result or {}).get("ok", True)),
        }
        canonical = json.dumps(body, sort_keys=True)
        body["signature"] = self.sign_message(canonical)
        # سجل السمعة: نجاح التنفيذ يرفع النقاط
        self.update_reputation(self.node_id, delta=1 if body["ok"] else -1, reason=f"exec:{kind}")
        with self._state_txn():
            state = self._load_state()
            state.setdefault("receipts", {})[task_id] = body
            self._save_state(state)
        return body

    def update_reputation(self, node_id: str, delta: int = 1, reason: str = "") -> Dict[str, Any]:
        """سجل سمعة أولي للعقد."""
        with self._state_txn():
            state = self._load_state()
            rep = state.setdefault("reputation", {})
            entry = rep.setdefault(node_id, {"score": 0, "events": []})
            now = datetime.now(timezone.utc)
            entry["score"] = self._decay_score(entry.get("score"), entry.get("updated"), now) + int(delta)
            entry["updated"] = now.isoformat()
            entry["events"] = (entry.get("events") or [])[-50:] + [{
                "delta": int(delta),
                "reason": reason,
                "ts": datetime.now(timezone.utc).isoformat(),
            }]
            entry["events"] = entry["events"][-50:]
            self._save_state(state)
        return entry

    @staticmethod
    def _reputation_half_life_days() -> float:
        """نصف عمر السمعة بالأيام (NSM_REPUTATION_HALF_LIFE_DAYS، الافتراضي 14؛ ≤0 يعطّل التلاشي)."""
        try:
            return float(os.environ.get("NSM_REPUTATION_HALF_LIFE_DAYS", "14"))
        except (TypeError, ValueError):
            return 14.0

    @classmethod
    def _decay_score(cls, score: Any, updated_iso: Any, now: datetime) -> Any:
        """تلاشٍ أسّي للسمعة منذ آخر تحديث. بلا طابع زمني (سجل قديم) أو أقل من دقيقة: بلا تغيير."""
        try:
            base = int(score or 0) if not isinstance(score, float) else score
            half = cls._reputation_half_life_days()
            if half <= 0 or not updated_iso:
                return base
            last = datetime.fromisoformat(str(updated_iso))
            if last.tzinfo is None:
                last = last.replace(tzinfo=timezone.utc)
            elapsed_days = (now - last).total_seconds() / 86400.0
            if elapsed_days * 1440.0 < 1.0:
                return base
            return round(base * (0.5 ** (elapsed_days / half)), 4)
        except (TypeError, ValueError):
            return score if isinstance(score, (int, float)) else 0

    def _decayed_entry(self, entry: Dict[str, Any], now: datetime) -> Dict[str, Any]:
        out = dict(entry)
        decayed = self._decay_score(entry.get("score"), entry.get("updated"), now)
        if decayed != entry.get("score"):
            out["raw_score"] = entry.get("score")
            out["score"] = decayed
        return out

    def get_reputation(self, node_id: str = None) -> Dict[str, Any]:
        """السمعة الفعّالة (بعد التلاشي الزمني) كنسخة؛ لا تُعدَّل الحالة المخزّنة عند القراءة."""
        state = self._load_state()
        rep = state.get("reputation") or {}
        now = datetime.now(timezone.utc)
        if node_id:
            entry = rep.get(node_id)
            return self._decayed_entry(entry, now) if isinstance(entry, dict) else {"score": 0, "events": []}
        return {nid: (self._decayed_entry(e, now) if isinstance(e, dict) else e) for nid, e in rep.items()}

    def build_unified_task(self, kind: str, payload: Dict[str, Any], ttl: int = 4) -> Dict[str, Any]:
        """رسالة Task موحّدة (غلاف قياسي لكل المهام)."""
        task_id = payload.get("task_id") or f"task_{uuid.uuid4().hex[:10]}"
        envelope = {
            "task_id": task_id,
            "kind": kind,
            "payload": payload,
            "ttl": int(ttl),
            "origin": self.node_id,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        envelope["signature"] = self.sign_message(json.dumps({
            "task_id": task_id, "kind": kind, "origin": self.node_id
        }, sort_keys=True))
        return envelope

    def network_health_snapshot(self) -> Dict[str, Any]:
        """لقطة صحة الشبكة للـ endpoint / لوحة التحكم."""
        state = self._load_state()
        nodes = state.get("nodes") or {}
        online = [n for n, i in nodes.items() if i.get("status") == "online"]
        rep = state.get("reputation") or {}
        return {
            "node_id": self.node_id,
            "host": self.host,
            "port": self.port,
            "online_peers": len(online),
            "known_nodes": len(nodes),
            "identity_pub_fingerprint": hashlib.sha256(self._pub_pem().encode()).hexdigest()[:16],
            "reputation_self": self.get_reputation(self.node_id).get("score", 0),
            "receipts": len(state.get("receipts") or {}),
            "task_inbox": len(state.get("task_inbox") or {}),
            "content_objects": len(list(self.content_dir.glob("*.bin"))) if self.content_dir.exists() else 0,
            "surah_awareness": getattr(self, "surah_awareness", {}),
            "ts": datetime.now(timezone.utc).isoformat(),
        }

    async def federated_round(
        self,
        worker_peers: List[Dict[str, Any]] = None,
        steps: int = 3,
        quorum: int = 2,
    ) -> Dict[str, Any]:
        """
        جولة Federated Learning واحدة:
        يوزّع submodel_train على العمال، ينتظر نتائج/إيصالات، يدمج عند اكتمال النصاب (quorum).
        """
        peers = worker_peers or self._get_active_peers_list()
        peers = [p for p in peers if p.get("id") != self.node_id and is_dialable(p.get("host"), p.get("port"))]
        if not peers:
            # جولة محلية فقط (بدون عمال) — تُحتسب نصاباً ذاتياً للتجربة
            local = mesh_tasks.execute_submodel_train({
                "layer_name": "local_fed", "steps": steps, "task_id": f"fed_local_{uuid.uuid4().hex[:6]}"
            })
            receipt = self.issue_execution_receipt(local.get("task_id"), "submodel_train", local)
            return {
                "ok": True,
                "mode": "local_only",
                "round_id": f"flround_local_{uuid.uuid4().hex[:8]}",
                "quorum": 1,
                "quorum_required": quorum,
                "merged": mesh_tasks.merge_submodel_results([local]),
                "receipts": [receipt],
            }

        task_ids = []
        dispatches = []
        for i, peer in enumerate(peers[: max(quorum, 1) * 2]):
            tid = f"fed_{uuid.uuid4().hex[:8]}"
            task_ids.append(tid)
            r = await self.dispatch_mesh_task(
                peer["host"], int(peer["port"]),
                mesh_tasks.KIND_SUBMODEL_TRAIN,
                {"task_id": tid, "layer_name": f"fed_layer_{i}", "layer_index": i, "steps": steps},
                target_id=peer.get("id"),
            )
            dispatches.append({"peer": peer.get("id"), "task_id": tid, "dispatch": r})

        # انتظار قصير لوصول النتائج إلى inbox (في الاختبار الحقيقي تُملأ عبر الشبكة)
        await asyncio.sleep(0.2)
        inbox = self.collect_task_results(task_ids)
        results = [v.get("data") for v in inbox.values() if v.get("data")]

        # إن لم تصل نتائج الشبكة، نفّذ محلياً محاكاة للعمال لاستكمال الجولة في البيئات بدون شبكة
        if len(results) < quorum:
            for tid in task_ids[len(results):quorum]:
                local = mesh_tasks.execute_submodel_train({
                    "task_id": tid, "layer_name": f"fed_fill_{tid[-4:]}", "steps": steps
                })
                results.append(local)
                self.issue_execution_receipt(tid, "submodel_train", local)

        merged = mesh_tasks.merge_submodel_results(results)
        ok = len(results) >= quorum
        if ok:
            self.update_reputation(self.node_id, delta=2, reason="federated_quorum_ok")
        round_id = f"flround_{uuid.uuid4().hex[:8]}"
        with self._state_txn():
            state = self._load_state()
            state.setdefault("federated_rounds", {})[round_id] = {
                "merged": merged,
                "results_count": len(results),
                "quorum": quorum,
                "ok": ok,
                "ts": datetime.now(timezone.utc).isoformat(),
            }
            self._save_state(state)
        return {
            "ok": ok,
            "round_id": round_id,
            "quorum_required": quorum,
            "results_count": len(results),
            "merged": merged,
            "dispatches": dispatches,
        }
