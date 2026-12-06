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
- يُتحقق أن `chain_id` للـRPC يطابق الشبكة، والعناوين (checksum / الشبكة)، والعنوان الصفري مرفوض، والمبلغ نص `Decimal` لا `float`.
- المفتاح من ملف بصلاحية 600 أو متغير بيئة، ولا يُطبع ولا يدخل سجل التدقيق (`~/.nsm_wallet/audit.jsonl`) ولا الدفتر.

## واجهة العقدة (اختيارية)
`NSM_WALLET_ENABLED=1` + `NSM_CONTROL_TOKEN` ثم `POST /v2/wallet/{networks|address|balance|transfer}` بترويسة `X-NSM-Control-Token`.
التحويل **محلي فقط**: يُرفض عند أي ترويسة وكيل (`CF-Connecting-IP`, `X-Forwarded-For`…) لأن الطلب القادم من نفق Cloudflare يظهر من `127.0.0.1`. لا تُفعّلها في دفاتر Colab المشتركة ولا مع بوابة بلا توكن.
