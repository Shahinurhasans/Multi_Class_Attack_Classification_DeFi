# Multi_Class_Attack_Classification_DeFi

**Multi-label** classification of Ethereum smart-contract attacks (2020–2025) across **8 binary attack labels** (with `benign` represented as the all-zero vector `[0, 0, 0, 0, 0, 0, 0, 0]`), combining on-chain transaction/token histories, runtime and creation bytecode, and optional verified source code.

---

## Class Descriptions and Labeling Rules

All candidates are Ethereum **smart contracts** active between **2020 and 2025** (EOAs and EIP-7702 delegated wallets are excluded).

| ID | Class Name | Description | Labeling Rule / Source | Candidates | Full Target |
|---:|---|---|---|---:|---:|
| 0 | `benign` | Legitimate, widely used smart contracts (DeFi protocols, standard tokens, dApps). | **BigQuery activity rule:** Deployed in 2020–2025, called by **≥ 200 distinct senders** over **≥ 180 days**, not flagged by any attack rule or scam/counterfeit token pattern. | 11,840 | 1,900 |
| 1 | `phishing` | Drainer and phishing contracts designed to steal approved tokens or ETH from victims. | **He et al. (IMC 2025)** DaaS profit-sharing drainer dataset (1,910 contracts) combined with curated phishing contracts from v2 provenance. | 3,710 | 1,850 |
| 2 | `honeypot` | Trap tokens that allow users to buy on a DEX but block or heavily restrict selling. | **BigQuery DEX failed-sell rule:** Uniswap V2 / SushiSwap pool with **≥ 10 buyers** and effective sellers (excluding LP providers and token contract) **≤ max(1, 2% of buyers)**. Upgraded to highest evidence (**A**, 6,189 contracts) when matching a **bytecode clone** of a known honeypot. | 12,000 | 1,700 |
| 3 | `rug_pull` | Short-lived scam tokens whose liquidity is abruptly drained after attracting buyers. | **Cernera et al. (USENIX Security 2023):** 1-day token lifetime (deployment to last `Transfer` **< 24 hours**) paired on Uniswap V2 / SushiSwap with **exactly 1 Mint and 1 Burn**, where **≥ 99%** of minted LP tokens are burned. | 12,000 | 1,870 |
| 4 | `address_poisoning` | Counterfeit tokens and attack contracts used to inject look-alike addresses into victim transaction histories. | **Tsuchiya et al. (USENIX Security 2025):** Look-alike matches **≥ 3 leading + 4 trailing hex chars** of a real USDT/USDC/DAI payee within **100 blocks** via tiny (< $10), zero-value, or counterfeit transfer; high-counterparty victims (`p ≥ 0.999` collision) excluded; counterfeit tokens intersected with the Gao top-100 list. | 12,000 | 1,800 |
| 5 | `malicious_mev` | Sandwich-attack bot contracts that front-run and back-run victim DEX trades for profit. | **Qin, Zhou & Gervais (IEEE S&P 2022):** Five sandwich heuristics (same block & order, 1-to-1 front-run/back-run pairing, reverse direction around a victim trade, same sender or contract, back-run amount within **90–110%** of front-run), capped at **≤ 20 operator EOAs** and excluding token contracts/shared routers. | 3,003 | 1,700 |
| 6 | `flash_loan_attack` | Attacker contracts executing uncollateralized flash-loan-funded exploits or price manipulations. | **BigQuery one-shot flash-loan rule + curated list:** Contract deployed directly by an EOA **≤ 24h** before its first flash loan from a major lender, used in **≤ 3 flash-loan txs** by its deployer (deployer made ≤ 3 borrowers, tokens excluded), plus curated public flash-loan attackers (inherited v1 victim protocols dropped). | 1,454 | 1,454 |
| 7 | `spam_impersonation_token` | Fake ERC-20 tokens copying the name or symbol of established blue-chip tokens to deceive users. | **Gao et al. (POMACS 2020):** Type-1 exact name/symbol match (length ≥ 3) or Type-2 symbol combination (length ≥ 4) against the **CoinGecko top-100 Ethereum tokens**, deployed strictly after the official token. | 12,000 | 1,770 |
| 8 | `exploit_contract` | Smart contracts built to exploit protocol vulnerabilities (reentrancy, access-control bugs, oracle manipulation, etc.). | **Curated incident list:** Verified exploit contracts from v2 provenance. | 543 | 543 |

---

## Multi-Label Formulation & Data Hygiene

* **Composite attacks preserved (13,278 multi-label candidates):** Genuine attack-vs-attack overlaps are kept as multi-hot vectors (`labels`, `num_labels`, `y_phishing` … `y_exploit_contract`) rather than dropped—for example `honeypot|rug_pull` (6,967), `address_poisoning|spam_impersonation_token` (5,122), `rug_pull|spam_impersonation_token` (469), and `honeypot|rug_pull|spam_impersonation_token` (378).
* **Primary sampling bucket (`class_id`):** Each contract appears once in `etherscan_candidates.csv`, assigned a primary sampling bucket by specificity (`exploit_contract` > `flash_loan_attack` > `malicious_mev` > `phishing` > `address_poisoning` > `honeypot` > `rug_pull` > `spam_impersonation_token` > `benign`) so collection stays balanced while preserving all active attack labels.
* **False-positive & `benign` conflict guards:**
  * `benign` cannot co-exist with any attack label (`benign` = all 8 `y_*` flags equal to `0`).
  * Rule-only `malicious_mev` yields to token/benign classes (avoids tax tokens and routers).
  * `spam_impersonation_token` yields to `benign` (avoids long-lived legitimate tokens sharing a ticker).
  * Fabricated/vanity placeholder addresses, victim protocols, and contested v1-vs-v2 attack/benign disagreements are dropped.
* **Year-balanced priority ordering:** Candidates are ordered by evidence tier (**A → B → C**) and interleaved round-robin across years (2020–2025).
* **Anti-leakage controls during collection:**
  * **Contract-only:** EOAs and EIP-7702 delegated wallets (`0xef0100` + 20 bytes) are skipped; self-destructed contracts are retained via creation records.
  * **Clone grouping (`code_group`):** SHA-256 hash of metadata-stripped, PUSH-stripped opcodes (using proxy implementation bytecode when applicable) to keep clones on the same side of train/test splits.
  * **Aligned truncation:** All 5 history streams (`txlist`, `txlistinternal`, `tokentx`, `tokennfttx`, `token1155tx`) are cut at the same `cut_block` when any stream hits `TX_LIMIT = 10,000`.
  * **Non-feature metadata:** `has_source` and `data_is_partial` are recorded for auditing only and must never be used as model features.

---

## Repository Structure

* `DATASET/NOTEBOOKS/` — BigQuery candidate-export scripts, candidate merger (`build_etherscan_candidates.py`), and Kaggle Etherscan collector (`collect_demo_dataset.py`).
* `training/` — Preprocessing, baseline models, neural/ensemble training, and label-audit utilities.
