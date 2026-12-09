# تشغيل وكيل NSM على Google Colab

## الطريقة المدعومة: الوكيل **داخل** Colab

1. افتح: [Google Colab](https://colab.research.google.com/)
2. File → Upload notebook → `NSM_Colab_Training_Agent.ipynb`
   أو من GitHub مباشرة بعد رفع المستودع.
3. Runtime → Change runtime type → **GPU (T4)**
4. نفّذ الخلايا بالترتيب.

الملف: `notebooks/NSM_Colab_Training_Agent.ipynb`  
التهيئة السريعة: `scripts/colab_bootstrap.py`

## متغيرات مهمة
| متغير | المعنى |
|--------|--------|
| `NSM_ALLOW_GPU=1` | فرض استخدام CUDA إن وُجد |
| `MOUNT_DRIVE=True` | ربط Google Drive وحفظ `.pt` |

## غير مدعوم في المستودع
التحكم في واجهة Colab من متصفح خارجي (Playwright/Selenium) — غير مستقر وغالباً مخالف لشروط الخدمة.


## ربط النتائج بخادمك (بدون أتمتة متصفح)

```bash
# على السيرفر
export NSM_REMOTE_WEBHOOK_SECRET=mysecret
uvicorn api_server:app --host 0.0.0.0 --port 5000

# في Colab
export NSM_REMOTE_WEBHOOK_URL=https://YOUR_HOST:5000/training/remote-results
export NSM_REMOTE_WEBHOOK_SECRET=mysecret
python scripts/colab_result_push.py --csv data/samples/classification_demo.csv
```

الواجهة: `POST /training/remote-results` · `GET /training/remote-status`  
الكود: `ai/remote_gpu_provider.py`

## المنسّق الموحّد + تدريب فعّال

من داخل NSM أو بعد bootstrap:

```
مهمة colab
حالة المنصات
خطة كفاءة
```

أو في خلية Colab:

```python
from ai.remote_training_orchestrator import efficient_nn_training_source
exec(compile(efficient_nn_training_source("colab_local"), "t.py", "exec"))
```

لا يوجد تحكم بمتصفح Colab من الخارج (سياسة المشروع + شروط Google).

## SurahChain Pre-training (دفتر مخصص)

الملف: `notebooks/SurahChain_Pretrain_Colab.ipynb`

1. ارفع الدفتر إلى Colab أو افتحه من GitHub
2. Runtime → GPU
3. ضع `GITHUB_TOKEN` في خلية الإعدادات
4. نفّذ الخلايا بالترتيب (تدريب ثم رفع تلقائي)

بديل سكربت واحد بعد clone:

```bash
export GITHUB_TOKEN=ghp_xxx
export SCN_N=30000 SCN_EPOCHS=10 SCN_D_MODEL=128 SCN_BATCH=32
python experiments/surah_chain_network/colab_run_pretrain.py
```

## عقد NSM مع نموذج مفتوح الأوزان (Qwen) — `NSM_Colab_Open_Weights_Nodes.ipynb`

- بوابة واحدة `python -m ai.open_weights_gateway` تحمّل نسخة واحدة من النموذج وتكشفها بواجهة OpenAI (`/v1/chat/completions`) محمية بـBearer (`NSM_LOCAL_LLM_KEY`).
- العقد تستدل عبرها دون تغيير في مسار الاستدلال: `NSM_LOCAL_LLM_URL=http://127.0.0.1:7799/v1` + `NSM_LOCAL_LLM_KEY` + `NSM_LOCAL_MODEL` + `NSM_LLM_PROVIDER_PREF=local`.
- أول تحميل للأوزان يأخذ دقائق؛ حتى اكتماله ترد البوابة 503 `model_loading`، وعند ازدحام الطابور 429 `gateway_busy`.
- الإجماع بين العقد على نموذج واحد يكشف الأعطال لا صحة الجواب.
- **نموذج يفكّر:** الدفتر يختار النموذج تلقائياً حسب ذاكرة الـGPU (`choose_model`: T4 ≈ `Qwen/Qwen3.5-4B`) ويتراجع لأصغر إن فشل التحميل. `THINKING = True` يمنح التفكير ميزانية رموز إضافية (`--thinking-budget`) ويفصل `reasoning_content` عن الجواب فلا يصل للعقد؛ وإن انقطع قبل الجواب خرج `content` فارغاً (فشل نظيف للعقدة). الاختيار تقدير هندسي لم يُقَس على GPU حقيقي.
- **قارن التفكير بعدمه على جهازك:** `NSM_LOCAL_LLM_KEY=<التوكن> python scripts/bench_open_weights.py --thinking on` ثم `--thinking off` (أو `default` لسياسة البوابة)؛ يسجّل `reasoning_chars_median` و`truncated_thinking` وتوكن/ث.

**قياس البوابة على جهازك:** بعد تشغيل البوابة نفّذ `NSM_LOCAL_LLM_KEY=<التوكن> python scripts/bench_open_weights.py --url http://127.0.0.1:7799` لقياس زمن التحميل وتوكن/ث وسلوك الطابور (429)؛ يحفظ إجابات عربية كاملة في `bench_open_weights.json` للمراجعة.
- الدفتر يبني شبكة فعلية: عقدة SEED (`--tunnel` عبر Cloudflare إن توفر) تنضم إليها العقد بـ`--seed-host/--seed-port`، ثم يكلّف SEED العقد بـ`reasoning_benchmark` عبر `/v2/control/task` (محمية بـ`NSM_CONTROL_TOKEN` يُولَّد عشوائياً) فيصل إجماع بإيصالات موقّعة؛ وإن فشلت الأنفاق يتراجع تلقائياً لشبكة محلية. البوابة محلية افتراضياً لعقد الجلسة نفسها؛ الخلية 3ب (`EXPOSE_GATEWAY=True`) تعرضها بنفق Cloudflare لجلسات أخرى، والافتراضي بلا توكن وبلا حد طلبات (`GATEWAY_REQUIRE_TOKEN=False` ⇒ البوابة بـ`--no-auth`؛ حد المعدل اختياري عبر `--anon-rate-per-min`)؛ وعند `True` يكون التوكن إلزامياً ويُتحقق عبر الرابط العام أن بلا توكن = 401 وإلا يُغلق النفق.
- النموذج يُختار تلقائياً حسب ذاكرة GPU (`choose_model`) من الأفضل إلى الأصغر: Qwen3.8-27B (4-bit على L4/A10/A100-40، وbf16 ≥70GB)، ثم Qwen3.5-9B (4-bit على T4)، 4B، 2B، وأخيراً Qwen2.5-0.5B الآمن؛ والتكميم تلقائي (`--quant auto`). كل نموذج يُجرَّب بتوليد حقيقي، وإن فشل تحميله أو كان توليده فارغاً/مكرراً ينتقل الدفتر للتالي.
- العقد تعمل تحت `scripts/node_watchdog.py` (`USE_WATCHDOG=True`): يُعاد تشغيل أي عقدة تموت أو يفشل `/health` (جُرّب بقتل عقدة: عادت خلال ~9ث). وتبادل المفاتيح بين العقد تلقائي. تنبيه: إعادة تشغيل عقدة مع نفق تغيّر رابطها العام. الخلية 7 اختيارية (معطّلة) وتعرض عنوان استلام قراءة فقط.
