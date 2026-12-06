# محفظة العقدة (EVM + Bitcoin)

يشغّلها **المالك** فقط. لا تُربط بمحرّك الاستقلالية الذاتية (`real_crypto_wallets` يبقى `False` لمحاكاة DAO)، ولا يصل إليها أي طلب من عقدة أخرى عبر بروتوكول المهام.

## الشبكات
- **تجريبية (الافتراضية في كل مثال):** `sepolia`, `polygon-amoy`, `bsc-testnet`, `base-sepolia`, `arbitrum-sepolia`, `bitcoin-testnet`
- **حقيقية:** `ethereum`, `polygon`, `bsc`, `base`, `arbitrum`, `optimism`, `avalanche`, `bitcoin`
- العملة الأصلية + توكنات **ERC-20** (تمرّر عنوان العقد؛ يُتحقق من `symbol`/`decimals` على السلسلة قبل أي إرسال).
- غير مدعوم بعد: Solana, XRP, Litecoin, التبديل (swap). كل واحد محوّل مستقل يُضاف لاحقاً.

## الإعداد
```bash
pip install -r requirements-wallet.txt
python -m ai.crypto_wallet new --out ~/.nsm_wallet/key      # 24 كلمة في ملف 600؛ لا تُطبع. انسخه احتياطياً خارج الجهاز
export NSM_WALLET_KEY_FILE=~/.nsm_wallet/key                # أو NSM_WALLET_MNEMONIC (أقل أماناً)
python -m ai.crypto_wallet address sepolia
python -m ai.crypto_wallet balance sepolia
python -m ai.crypto_wallet send sepolia 0xDEST 0.01                  # dry-run: خطة ورسوم وحدود فقط
python -m ai.crypto_wallet send sepolia 0xDEST 0.01 --broadcast      # بث فعلي
```
خذ عملات الاختبار من faucet الرسمي لكل شبكة. عناوين RPC الافتراضية عامة وغير مضمونة؛ للإنتاج عيّن مزوّداً خاصاً: `NSM_RPC_<NET>` (مثل `NSM_RPC_ETHEREUM`) أو `NSM_API_BITCOIN`.

## حواجز الأمان
- **dry-run افتراضي**؛ البث يحتاج `--broadcast` (أو `"broadcast": true` في الواجهة).
- **mainnet مغلق:** يتطلب معاً `NSM_WALLET_ALLOW_MAINNET=1` + عنوان الوجهة في `NSM_WALLET_ALLOWLIST` + `--confirm "CONFIRM <net> <amount> <symbol> TO <address>"` (العبارة تظهر في نتيجة dry-run). هذا حاجز ضد الخطأ والإرسال الآلي لا مصادقة.
- **حدود:** لكل معاملة ويومية وسقف رسوم (`NSM_WALLET_MAX_PER_TX_<NET>` / `NSM_WALLET_DAILY_MAX_<NET>` / `NSM_WALLET_MAX_FEE_<NET>`). الافتراضي في mainnet صغير عمداً (مثلاً 0.01 ETH للمعاملة).
  - **العملة الأصلية بوحدتها، والتوكن بمفتاح برمزه:** `NSM_WALLET_MAX_PER_TX_<NET>_<SYMBOL>` و`NSM_WALLET_DAILY_MAX_<NET>_<SYMBOL>` (مثل `NSM_WALLET_MAX_PER_TX_ETHEREUM_USDC`). المفتاح بالشبكة وحدها لا يسري على التوكنات (وحدات مختلفة: رفعه لإرسال 100 USDC كان سيسمح بـ100 ETH). سقف الرسوم بالعملة الأصلية دائماً. الافتراضي للتوكن في mainnet 25 وحدة بصرف النظر عن سعره (WBTC مثلاً غالٍ جداً) فعيّن سقفاً صريحاً لكل توكن تستخدمه.
  - الإرسال الفعلي يُسلسَل بقفل واحد (nonce ← فحص الحدود ← بث ← تسجيل) فلا تتجاوز معاملتان متزامنتان الحد اليومي.
  - دفتر `ledger.json` الذي يتعذّر قراءته يرفض الإرسال (`ledger_unreadable`) ولا يُعامَل كفارغاً؛ والكتابة ذرّية. وإن فشل التسجيل بعد بثّ المعاملة تعود النتيجة بـ`warning: ledger_write_failed` بدل استثناء يوهم بالفشل.
- يُتحقق أن `chain_id` للـRPC يطابق الشبكة، والعناوين (checksum / الشبكة)، والعنوان الصفري مرفوض، والمبلغ نص `Decimal` لا `float`.
- المفتاح من ملف بصلاحية 600 أو متغير بيئة، ولا يُطبع ولا يدخل سجل التدقيق (`~/.nsm_wallet/audit.jsonl`) ولا الدفتر.

## عنوان استلام العقدة (قراءة فقط)
عنوان البيتكوين الذي تستلم به العقدة: `bc1q07a4jkdkx3k0af2z58htv3tml6cvh4c5cjtc8x` (mainnet، P2WPKH، تحقّقنا من checksum bech32).
```bash
python -m ai.crypto_wallet receive bitcoin            # العنوان + المصدر + هل تستطيع المحفظة الإنفاق منه
python -m ai.crypto_wallet receive-balance bitcoin    # رصيده المؤكَّد (قراءة فقط عبر mempool.space)
export NSM_RECEIVE_ADDRESS_BITCOIN=bc1q...            # تجاوز لكل مشغّل؛ التالف يُرفض ولا يُرجَع للافتراضي بصمت
```
- **للاستلام فقط:** لا يمنح المحفظة صلاحية الإنفاق منه، ولا يدخل `NSM_WALLET_ALLOWLIST`، ولا يغيّر أي حاجز إرسال (تحويل mainnet إليه يبقى مقفلاً مثل أي وجهة). يعمل على عقدة بلا أي مفتاح.
- `spendable_by_wallet`: `True` إن طابق عنوان المحفظة المشتق، `False` إن لم يطابقه (الأموال عند من يملك مفتاح ذلك العنوان لا هذه المحفظة)، `None` إن لم يتوفر سر للمقارنة.
- الافتراضي في المستودع: كل من يشغّل هذا الكود يرى هذا العنوان افتراضياً، فعلى أي مشغّل آخر ضبط `NSM_RECEIVE_ADDRESS_BITCOIN`. لا يُنشر في `/v2/join-info` ولا في تقرير الصحة عمداً (يربط هوية العقدة بحساب على السلسلة).
- الواجهة: `POST /v2/wallet/receive` و`/v2/wallet/receive_balance` (بالتوكن نفسه).

## واجهة العقدة (اختيارية)
`NSM_WALLET_ENABLED=1` + `NSM_CONTROL_TOKEN` ثم `POST /v2/wallet/{networks|address|balance|transfer}` بترويسة `X-NSM-Control-Token`.
التحويل **محلي فقط**: يُرفض عند أي ترويسة وكيل (`CF-Connecting-IP`, `X-Forwarded-For`…) لأن الطلب القادم من نفق Cloudflare يظهر من `127.0.0.1`. لا تُفعّلها في دفاتر Colab المشتركة ولا مع بوابة بلا توكن.
