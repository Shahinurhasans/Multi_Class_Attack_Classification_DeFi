# Every attack class BigQuery can give us on its own, with its exact address count for 2020-2025.
# Paste into one Kaggle notebook cell. Settings: Internet = On. No uploads needed.
# Output: a two-column table (class_name, exact_count) and /kaggle/working/bigquery_classes.csv
#
# Step 0 searches the public Ethereum datasets for any label-like column (label / tag / category / scam ...)
# and prints what it finds. BigQuery publishes no attack labels, so the classes themselves come from
# on-chain rules, each counted over the full window (no sample weeks, no extrapolation).
# Classes that read the same tables share one query, because BigQuery bills per column read, not per class.
# Every query is dry-run first; they run cheapest-first and stop at BUDGET_GB, so nothing is billed by surprise.
# Classes already counted are kept in PREVIOUS and their queries listed in SKIP_QUERIES, so a re-run only pays
# for what is new; the final table always shows every class.
# Event topics and function selectors below were checked against keccak256 of their signatures.

import time
import warnings
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
from google.cloud import bigquery

print("kaggle_bigquery_classes v6 starting", flush=True)   # if you do not see this line, restart the session
warnings.filterwarnings("ignore", message="BigQuery Storage module not found")
client = bigquery.Client()
PUB = "bigquery-public-data"
DS = f"{PUB}.crypto_ethereum"
D1, D2 = "2020-01-01", "2025-12-31"
BUDGET_GB = 2000           # total this run may scan; keep it under what is left of the 30-day quota
LABEL_PEEK_GB = 25         # max scan for peeking at one discovered label column
RUN_STEP0 = False          # label-column search; off because Kaggle's BigQuery proxy hangs on schema queries
STEP0_TIMEOUT = 90         # hard limit per schema lookup when RUN_STEP0 is on
SKIP_QUERIES = [           # labels from the cost table to leave out
    "token name/symbol rules", "DEX scams + address poisoning",     # counted in run 1 (PREVIOUS)
    "approval drainers + airdrop spammers", "Benign pool",
    "flash loans + sandwich MEV",                                   # counted in run 3 (v5 rules)
    "ETH-claim phishing contracts",                                 # ~2.1 TB (transactions.input); run when quota allows
]
# run 2 (v4) gave flash_loan_attack 108,911 and malicious_mev 1,370,443: router traffic and fresh proxies/tokens
# passed those rules, so those numbers are not kept; run 3 (v5 rules below, 1049 GB) gave the counts kept here
PREVIOUS = {               # exact counts from runs 1 and 3 (2020-2025); replaced by any class re-counted here
    "Benign": 214780780, "address_poisoning": 8489708, "approval_drainer": 140044,
    "rug_pull_scammer": 122954, "rug_pull": 121688, "honeypot_scammer": 117650, "honeypot": 58760,
    "scam_airdrop_token": 41396, "counterfeit_token": 28831, "airdrop_spammer": 2999,
    "malicious_mev": 29118, "flash_loan_attack": 6346,
}
DRY_RUN_TIMEOUT = 120      # seconds; a dry run normally answers in 1-5 s
spent = 0.0
skipped = []


def with_timeout(fn, secs):
    """Run fn in a worker thread and give up after secs, even if the call itself never returns."""
    pool = ThreadPoolExecutor(max_workers=1)
    try:
        return pool.submit(fn).result(timeout=secs)
    finally:
        pool.shutdown(wait=False)


def cost(sql):
    """GB this query would scan, or None if it fails to plan or BigQuery does not answer."""
    cfg = bigquery.QueryJobConfig(dry_run=True, use_query_cache=False)
    try:
        job = with_timeout(lambda: client.query(sql, job_config=cfg), DRY_RUN_TIMEOUT)
        return job.total_bytes_processed / 1024**3
    except Exception as e:
        print(f"  dry run failed ({type(e).__name__}): {str(e)[:300]}", flush=True)
        return None


# connection check: one free dry run on a tiny slice, so a dead connection is reported instead of hanging
print("connection check ...", flush=True)
_probe = cost(f"SELECT number FROM `{DS}.blocks` WHERE DATE(timestamp) = '2024-01-01'")
if _probe is None:
    raise SystemExit("BigQuery is not answering. Stop the session (power icon), start it again, re-run this cell.")
print(f"connection OK (probe would scan {_probe * 1024:.1f} MB)", flush=True)


def run(label, sql, gb):
    global spent
    if spent + gb > BUDGET_GB:
        print(f"[{label}] SKIPPED -- needs {gb:.1f} GB, {BUDGET_GB - spent:.1f} GB of budget left")
        skipped.append((label, gb))
        return None
    try:
        cfg = bigquery.QueryJobConfig(maximum_bytes_billed=int((gb + 5) * 1024**3))
        job = client.query(sql, job_config=cfg)
        t0 = time.time()
        while not job.done():          # heartbeat, so a long scan is not mistaken for a hang
            time.sleep(60)
            print(f"  ... {label}: still running, {(time.time() - t0) / 60:.0f} min", flush=True)
        df = job.to_dataframe()
    except Exception as e:
        print(f"[{label}] failed: {str(e)[:300]}")
        return None
    spent += gb
    print(f"[{label}] done, {gb:.1f} GB  (total {spent:.1f} GB)")
    return df


# ---------------------------------------------------------------- 0. label-like columns in public Ethereum data
# fixed list: listing bigquery-public-data hangs behind Kaggle's BigQuery proxy
datasets = ["crypto_ethereum", "goog_blockchain_ethereum_mainnet_us"]
LABEL_RX = r"(label|tag|categor|class|scam|phish|fraud|malicious|exploit|spam|attack|ponzi|honeypot|sanction)"
found = []
if not RUN_STEP0:
    print("STEP 0: skipped (RUN_STEP0 = False) -- every class below is rule-derived", flush=True)
else:
    print("STEP 0: searching public Ethereum datasets for label columns", flush=True)
    for d in datasets:
        sql = f"""SELECT table_name, column_name, data_type FROM `{PUB}.{d}.INFORMATION_SCHEMA.COLUMNS`
                  WHERE REGEXP_CONTAINS(LOWER(column_name), r'{LABEL_RX}')"""
        try:
            df = with_timeout(lambda: client.query(sql).to_dataframe(), STEP0_TIMEOUT)
        except Exception as e:
            print(f"  {d}: no answer within {STEP0_TIMEOUT}s or not readable ({type(e).__name__}), skipped",
                  flush=True)
            continue
        print(f"  {d}: {len(df)} label-like columns", flush=True)
        found += [(d, r.table_name, r.column_name, r.data_type) for r in df.itertuples()]
    if not found:
        print("  no label-like columns found -> every class below is rule-derived", flush=True)
for d, t, c, typ in found:
    if typ not in ("STRING", "BOOL", "INT64"):
        print(f"  {d}.{t}.{c} ({typ}) -- nested type, not peeked")
        continue
    sql = f"""SELECT CAST({c} AS STRING) AS value, COUNT(*) AS n FROM `{PUB}.{d}.{t}`
              WHERE {c} IS NOT NULL GROUP BY 1 ORDER BY n DESC LIMIT 30"""
    gb = cost(sql)
    if gb is None or gb > LABEL_PEEK_GB:
        print(f"  {d}.{t}.{c} ({typ}) -- {'unplannable' if gb is None else f'{gb:.0f} GB'}, not peeked")
        continue
    df = run(f"peek {t}.{c}", sql, gb)
    if df is not None:
        print(f"  {d}.{t}.{c}: " + ", ".join(f"{v}={n}" for v, n in zip(df.value, df.n)))

# ---------------------------------------------------------------- rule-derived classes
OFFICIAL = {  # symbol -> official contract; a counterfeit reuses the symbol at another address
    "USDT": "0xdac17f958d2ee523a2206206994597c13d831ec7", "USDC": "0xa0b86991c6218b36c1d19d4a2e9eb0ce3606eb48",
    "DAI": "0x6b175474e89094c44da98b954eedeac495271d0f", "WETH": "0xc02aaa39b223fe8d0a0e5c4f27ead9083c756cc2",
    "WBTC": "0x2260fac5e5542a773aa44fbcfedf7c193bc2c599", "UNI": "0x1f9840a85d5af5bf1d1762f925bdaddc4201f984",
    "LINK": "0x514910771af9ca656af840dff83e8264ecf986ca", "SHIB": "0x95ad61b0a150d79219dcf64e1e6cc01f0b64c4ce",
    "PEPE": "0x6982508145454ce325ddbe47a25d4ec3d2311933", "MATIC": "0x7d1afa7b718fb893db30a3abc0cfc608aacfebb0",
    "AAVE": "0x7fc66500c84a76ad7e9c93437bfc5ac33e2ddae9", "MKR": "0x9f8f72aa9304c8b593d555f12ef6589cc3a579a2",
    "APE": "0x4d224452801aced8b2f0aebe155379bb5d594381",
}
syms = ",".join(f"'{s}'" for s in OFFICIAL)
offs = ",".join(f"'{a}'" for a in OFFICIAL.values())
STABLES = f"'{OFFICIAL['USDT']}', '{OFFICIAL['USDC']}'"
Z = "0x0000000000000000000000000000000000000000"
DEAD = "0x000000000000000000000000000000000000dead"
BASE = ",".join(f"'{OFFICIAL[s]}'" for s in ("WETH", "USDC", "USDT", "DAI"))
SCAM_RX = r"(https?://|www\\.|\\.(com|io|org|net|xyz|app|site|top|vip|finance)\\b|claim|visit|reward|airdrop|voucher)"
WIN = f"DATE(block_timestamp) BETWEEN '{D1}' AND '{D2}'"

# every query returns rows of (class_name, exact_count, basis)

# ---- tokens table: counterfeit and scam-airdrop token contracts
Q_TOKENS = f"""
WITH t AS (
  SELECT LOWER(address) AS a, UPPER(TRIM(symbol)) AS sym,
         LOWER(CONCAT(IFNULL(name, ''), ' ', IFNULL(symbol, ''))) AS txt
  FROM `{DS}.tokens` WHERE {WIN}
)
SELECT 'counterfeit_token' AS class_name,
       COUNT(DISTINCT IF(sym IN ({syms}) AND a NOT IN ({offs}), a, NULL)) AS exact_count,
       'token reusing a blue-chip symbol (USDT, USDC, WETH ...) at a non-official address' AS basis
FROM t
UNION ALL
SELECT 'scam_airdrop_token', COUNT(DISTINCT IF(REGEXP_CONTAINS(txt, r'{SCAM_RX}'), a, NULL)),
       'token whose name/symbol carries a URL or claim/airdrop bait'
FROM t"""

# ---- token_transfers: honeypot / rug_pull tokens and the wallets that ran them, plus address poisoning
Q_TRANSFERS = f"""
WITH pairs AS (
  SELECT DISTINCT LOWER(address) AS pair FROM `{DS}.tokens` WHERE symbol IN ('UNI-V2', 'SLP')
),
fake_stable AS (                      -- counterfeit USDT / USDC contracts, used by fake-token poisoning
  SELECT DISTINCT LOWER(address) AS a FROM `{DS}.tokens`
  WHERE UPPER(TRIM(symbol)) IN ('USDT', 'USDC') AND LOWER(address) NOT IN ({STABLES})
),
tt AS (
  SELECT token_address AS tok, from_address AS f, to_address AS t, value AS raw,
         SAFE_CAST(value AS FLOAT64) AS v, block_timestamp AS ts
  FROM `{DS}.token_transfers`
  WHERE DATE(block_timestamp) BETWEEN '{D1}' AND '2026-01-31'
),
lp AS (
  SELECT tok AS pair,
         SUM(IF(f = '{Z}' AND t != '{Z}', v, 0)) AS minted,
         SUM(IF(f = tok AND t = '{Z}', v, 0)) AS burned,
         MIN(IF(f = '{Z}' AND t != '{Z}', ts, NULL)) AS first_mint,
         MAX(IF(f = tok AND t = '{Z}', ts, NULL)) AS last_burn,
         COUNT(DISTINCT IF(f = '{Z}' AND t != '{Z}', t, NULL)) AS n_providers
  FROM tt JOIN pairs ON tt.tok = pairs.pair
  GROUP BY tok
),
prov AS (                             -- wallets that received freshly minted LP = whoever seeded the pool
  SELECT DISTINCT tok AS pair, t AS provider
  FROM tt JOIN pairs ON tt.tok = pairs.pair
  WHERE f = '{Z}' AND t NOT IN ('{Z}', '{DEAD}')
),
moves AS (
  SELECT p.pair, tt.tok AS token, tt.t AS who, 'buy' AS dir, tt.ts, tt.f AS src
  FROM tt JOIN pairs p ON tt.f = p.pair
  WHERE tt.tok NOT IN ({BASE}) AND tt.tok != p.pair
  UNION ALL
  SELECT p.pair, tt.tok, tt.f, 'sell', tt.ts, tt.f
  FROM tt JOIN pairs p ON tt.t = p.pair
  WHERE tt.tok NOT IN ({BASE}) AND tt.tok != p.pair
),
flow AS (
  SELECT pair, token,
         COUNT(DISTINCT IF(dir = 'buy', who, NULL)) AS buyers,
         COUNT(DISTINCT IF(dir = 'sell', who, NULL)) AS senders_to_pool,
         LOGICAL_OR(dir = 'sell' AND src = token) AS contract_sells,
         MIN(IF(dir = 'buy', ts, NULL)) AS first_buy
  FROM moves GROUP BY pair, token
),
cls AS (
  SELECT pair, f.token,
         CASE
           WHEN GREATEST(f.senders_to_pool - l.n_providers - IF(f.contract_sells, 1, 0), 0)
                <= GREATEST(1, 0.02 * f.buyers) THEN 'honeypot'
           WHEN l.minted > 0 AND l.burned >= 0.9 * l.minted AND l.last_burn > f.first_buy
                AND TIMESTAMP_DIFF(l.last_burn, l.first_mint, DAY) <= 30 THEN 'rug_pull'
         END AS category
  FROM flow f JOIN lp l USING (pair)
  WHERE l.first_mint BETWEEN '{D1}' AND '{D2} 23:59:59' AND f.buyers >= 10
),
pz AS (                               -- (victim, look-alike) pairs from the three poisoning variants
  SELECT f AS victim, t AS fake FROM tt                     -- zero-value transferFrom of real USDT/USDC
  WHERE tok IN ({STABLES}) AND raw = '0' AND f != t AND DATE(ts) <= '{D2}'
  UNION DISTINCT
  SELECT t, f FROM tt                                       -- dust (< 0.01) of real USDT/USDC sent to victim
  WHERE tok IN ({STABLES}) AND raw != '0' AND LENGTH(raw) <= 4 AND f != t AND DATE(ts) <= '{D2}'
  UNION DISTINCT
  SELECT tt.f, tt.t FROM tt JOIN fake_stable fs ON tt.tok = fs.a   -- counterfeit USDT/USDC, either direction
  WHERE tt.f != tt.t AND DATE(tt.ts) <= '{D2}'
  UNION DISTINCT
  SELECT tt.t, tt.f FROM tt JOIN fake_stable fs ON tt.tok = fs.a
  WHERE tt.f != tt.t AND DATE(tt.ts) <= '{D2}'
),
r AS (                                -- real payments (>= 0.01) by those same victims
  SELECT DISTINCT f AS victim, t AS real FROM tt
  WHERE tok IN ({STABLES}) AND LENGTH(raw) > 4 AND DATE(ts) <= '{D2}'
    AND f IN (SELECT victim FROM pz)
),
poison AS (
  SELECT DISTINCT pz.fake FROM pz JOIN r ON pz.victim = r.victim
  WHERE SUBSTR(pz.fake, 3, 4) = SUBSTR(r.real, 3, 4) AND RIGHT(pz.fake, 4) = RIGHT(r.real, 4)
    AND pz.fake != r.real
)
SELECT 'honeypot' AS class_name, COUNT(DISTINCT IF(category = 'honeypot', token, NULL)) AS exact_count,
       'pool token: >=10 buyers, sellers <= max(1, 2% of buyers)' AS basis FROM cls
UNION ALL
SELECT 'rug_pull', COUNT(DISTINCT IF(category = 'rug_pull', token, NULL)),
       'pool token: >=10 buyers, >=90% liquidity burned within 30 days, selling worked' FROM cls
UNION ALL
SELECT 'honeypot_scammer', COUNT(DISTINCT p.provider),
       'wallet that seeded liquidity for a honeypot pool' FROM cls JOIN prov p USING (pair)
WHERE category = 'honeypot'
UNION ALL
SELECT 'rug_pull_scammer', COUNT(DISTINCT p.provider),
       'wallet that seeded, then pulled, liquidity of a rug-pull pool' FROM cls JOIN prov p USING (pair)
WHERE category = 'rug_pull'
UNION ALL
SELECT 'address_poisoning', COUNT(*),
       'look-alike (same first 4 + last 4 hex as a real payee) via zero-value, dust or counterfeit USDT/USDC'
FROM poison"""

# ---- token_transfers ordered by log_index + transactions: flash-loan attackers and sandwich bots
# (the logs-table version priced at 2.7 TB; transfer order inside a block carries the same signal for less)
Q_FLASH_MEV = f"""
WITH x AS (
  SELECT token_address AS tok, from_address AS f, to_address AS t, SAFE_CAST(value AS FLOAT64) AS v,
         transaction_hash AS h, block_number AS blk, log_index AS li, block_timestamp AS ts
  FROM `{DS}.token_transfers`
  WHERE {WIN} AND from_address != to_address
    AND from_address NOT IN ('{Z}', '{DEAD}') AND to_address NOT IN ('{Z}', '{DEAD}')
),
ca AS (
  SELECT LOWER(address) AS a, MIN(block_timestamp) AS created FROM `{DS}.contracts`
  WHERE address IS NOT NULL GROUP BY 1
),
toks AS (SELECT DISTINCT LOWER(address) AS a FROM `{DS}.tokens`),
etx AS (               -- one day earlier than the window, so contracts deployed just before it are found
  SELECT `hash` AS h, from_address AS eoa, to_address AS dst, receipt_contract_address AS made
  FROM `{DS}.transactions` WHERE DATE(block_timestamp) BETWEEN DATE_SUB('{D1}', INTERVAL 1 DAY) AND '{D2}'
),
loan AS (              -- lender sends a token to a borrower, who returns at least as much later in the same tx
  SELECT DISTINCT o.h, o.f AS lender, o.t AS borrower, o.ts
  FROM x o JOIN x i ON i.h = o.h AND i.tok = o.tok AND i.f = o.t AND i.t = o.f AND i.li > o.li
  WHERE o.v > 0 AND i.v >= o.v AND o.tok != o.t
),
lenders AS (           -- real flash lenders (Aave reserves, dYdX, Balancer, DEX pools) serve many borrowers
  SELECT lender FROM loan GROUP BY lender HAVING COUNT(DISTINCT borrower) >= 100
),
fl AS (
  SELECT loan.* FROM loan JOIN lenders USING (lender)
  WHERE loan.borrower NOT IN (SELECT a FROM toks)
),
fb AS (SELECT borrower, COUNT(DISTINCT h) AS n_tx, MIN(ts) AS first_fl FROM fl GROUP BY borrower),
deploy AS (            -- deployed by an EOA directly, which leaves out factory-made pairs and proxy wallets
  SELECT made AS borrower, eoa AS deployer FROM etx WHERE dst IS NULL AND made IS NOT NULL
),
fl_by AS (SELECT DISTINCT fl.borrower, etx.eoa FROM fl JOIN etx ON etx.h = fl.h),
oneshot AS (           -- deployed <= 24 h before its first flash loan, used in <= 3 flash-loan txs, by its deployer
  SELECT DISTINCT fb.borrower, d.deployer
  FROM fb
  JOIN ca ON ca.a = fb.borrower
  JOIN deploy d ON d.borrower = fb.borrower
  JOIN fl_by s ON s.borrower = fb.borrower AND s.eoa = d.deployer
  WHERE fb.n_tx <= 3 AND TIMESTAMP_DIFF(fb.first_fl, ca.created, HOUR) BETWEEN 0 AND 24
),
sand AS (              -- pool -> bot, pool -> victim, bot -> pool in three txs of one block; both bot legs sent by
  SELECT DISTINCT fa.t AS bot, ef.eoa   -- the same EOA and the victim by another, which rules out shared routers
  FROM x fa
  JOIN x bc ON bc.blk = fa.blk AND bc.tok = fa.tok AND bc.f = fa.t AND bc.t = fa.f
           AND bc.li > fa.li AND bc.h != fa.h
  JOIN x v  ON v.blk = fa.blk AND v.tok = fa.tok AND v.f = fa.f AND v.t != fa.t
           AND v.li > fa.li AND v.li < bc.li AND v.h != fa.h AND v.h != bc.h
  JOIN etx ef ON ef.h = fa.h
  JOIN etx eb ON eb.h = bc.h
  JOIN etx ev ON ev.h = v.h
  WHERE fa.f IN (SELECT a FROM ca) AND ef.eoa = eb.eoa AND ev.eoa != ef.eoa
),
mev AS (SELECT bot AS a FROM sand UNION DISTINCT SELECT eoa FROM sand)
SELECT 'flash_loan_attack' AS class_name,
       (SELECT COUNT(DISTINCT borrower) FROM oneshot) + (SELECT COUNT(DISTINCT deployer) FROM oneshot) AS exact_count,
       CONCAT('one-shot flash-loan borrowers: ', CAST((SELECT COUNT(DISTINCT borrower) FROM oneshot) AS STRING),
              ' contracts + ', CAST((SELECT COUNT(DISTINCT deployer) FROM oneshot) AS STRING), ' deployer EOAs (of ',
              CAST((SELECT COUNT(*) FROM fb) AS STRING), ' borrowers of ',
              CAST((SELECT COUNT(*) FROM lenders) AS STRING), ' flash lenders)') AS basis
UNION ALL
SELECT 'malicious_mev', (SELECT COUNT(*) FROM mev),
       CONCAT('sandwich attackers: ', CAST((SELECT COUNT(DISTINCT bot) FROM sand) AS STRING), ' bot addresses + ',
              CAST((SELECT COUNT(DISTINCT eoa) FROM sand) AS STRING), ' bot EOAs (some bots are the EOA itself)')"""


# ---- token_transfers + transactions: approval drainers (ice phishing) and scam-token spammers
Q_PHISH = f"""
WITH tr AS (
  SELECT token_address AS tok, from_address AS f, to_address AS t, value AS raw,
         transaction_hash AS h, block_timestamp AS ts
  FROM `{DS}.token_transfers` WHERE {WIN}
),
ptx AS (SELECT `hash` AS h, from_address AS s, to_address AS c FROM `{DS}.transactions` WHERE {WIN}),
ca AS (SELECT DISTINCT LOWER(address) AS a FROM `{DS}.contracts` WHERE address IS NOT NULL),
paid AS (SELECT DISTINCT h, t AS who FROM tr),
pulls AS (             -- a third party moves tokens owned by one EOA to another EOA, and the owner gets nothing back
  SELECT ptx.s, ptx.c, tr.tok, tr.f AS owner, tr.t AS receiver, tr.ts
  FROM tr JOIN ptx USING (h)
  LEFT JOIN paid ON paid.h = tr.h AND paid.who = tr.f
  WHERE paid.h IS NULL AND tr.raw != '0' AND tr.f != ptx.s AND tr.t != tr.f
    AND tr.f NOT IN ('{Z}', '{DEAD}') AND tr.t NOT IN ('{Z}', '{DEAD}')
    AND tr.f NOT IN (SELECT a FROM ca) AND tr.t NOT IN (SELECT a FROM ca)
),
ops AS (               -- many victims, funnelled into very few wallets, by a short-lived operator
  SELECT s FROM pulls GROUP BY s
  HAVING COUNT(DISTINCT owner) >= 10 AND COUNT(DISTINCT receiver) <= 3
     AND TIMESTAMP_DIFF(MAX(ts), MIN(ts), DAY) <= 90
),
drain AS (
  SELECT s AS a FROM ops
  UNION DISTINCT SELECT p.receiver FROM pulls p JOIN ops USING (s)
  UNION DISTINCT SELECT p.c FROM pulls p JOIN ops USING (s) WHERE p.c != p.tok
),
spam_tok AS (
  SELECT DISTINCT LOWER(address) AS a FROM `{DS}.tokens`
  WHERE REGEXP_CONTAINS(LOWER(CONCAT(IFNULL(name, ''), ' ', IFNULL(symbol, ''))), r'{SCAM_RX}')
     OR (UPPER(TRIM(symbol)) IN ({syms}) AND LOWER(address) NOT IN ({offs}))
),
spam AS (              -- the tx sender, because fake tokens forge the from field of their Transfer events
  SELECT DISTINCT s AS a FROM (
    SELECT ptx.s, DATE(tr.ts) AS d, COUNT(DISTINCT tr.t) AS n
    FROM tr JOIN spam_tok ON tr.tok = spam_tok.a JOIN ptx USING (h)
    GROUP BY ptx.s, d
  ) WHERE n >= 100
)
SELECT 'approval_drainer' AS class_name, (SELECT COUNT(*) FROM drain) AS exact_count,
       CONCAT('ice phishing: ', CAST((SELECT COUNT(*) FROM ops) AS STRING),
              ' operators pulling approved tokens (nothing given back) from >=10 EOAs into <=3 wallets in 90 days,'
              ' + their wallets and drainer contracts') AS basis
UNION ALL
SELECT 'airdrop_spammer', (SELECT COUNT(*) FROM spam),
       'sender of scam/counterfeit tokens to >=100 recipients in one day'"""

# ---- transactions.input: ETH-claim phishing contracts (the input column is the expensive part)
BAIT = {"0x3158952e": "Claim()", "0x79372f9a": "ClaimReward()", "0x12798972": "ClaimRewards()",
        "0xb9a9d3d0": "ClaimAirdrop()", "0x5fba79f5": "SecurityUpdate()", "0x9c9316c5": "NetworkMerge()",
        "0xa16f15c3": "Connect()", "0x143087ee": "Verify()", "0x9cad7b18": "Multicall()"}
bait = ",".join(f"'{s}'" for s in BAIT)
Q_CLAIM = f"""
SELECT 'phishing_claim_contract' AS class_name, COUNT(*) AS exact_count,
       'contract paid ETH by >=5 senders through a bait no-argument function (Claim(), SecurityUpdate() ...)' AS basis
FROM (
  SELECT to_address FROM `{DS}.transactions`
  WHERE {WIN} AND value > 0 AND SUBSTR(input, 1, 10) IN ({bait})
  GROUP BY to_address HAVING COUNT(DISTINCT from_address) >= 5
)"""

Q_BENIGN = f"""
SELECT 'Benign' AS class_name, COUNT(DISTINCT from_address) AS exact_count,
       'distinct senders active in the window (pool to sample from, before removing flagged addresses)' AS basis
FROM `{DS}.transactions` WHERE {WIN}"""

plan = [("token name/symbol rules", Q_TOKENS),
        ("DEX scams + address poisoning", Q_TRANSFERS),
        ("approval drainers + airdrop spammers", Q_PHISH),
        ("ETH-claim phishing contracts", Q_CLAIM),
        ("Benign pool", Q_BENIGN)]
plan.append(("flash loans + sandwich MEV", Q_FLASH_MEV))
plan = [(lb, q) for lb, q in plan if lb not in SKIP_QUERIES]

print("\nSTEP 1: estimated scan cost (dry runs, free)", flush=True)
priced = []
for label, sql in plan:
    print(f"  pricing {label} ...", flush=True)
    gb = cost(sql)
    if gb is not None:
        priced.append((gb, label, sql))
        print(f"  {gb:9.1f} GB  {label}", flush=True)
print(f"  {sum(g for g, _, _ in priced):9.1f} GB  TOTAL  (budget {BUDGET_GB} GB, {spent:.1f} already used)\n")

rows = []
for gb, label, sql in sorted(priced):
    df = run(label, sql, gb)
    if df is not None:
        rows += list(df[["class_name", "exact_count", "basis"]].itertuples(index=False, name=None))

# ---------------------------------------------------------------- output
out = pd.DataFrame(rows, columns=["class_name", "exact_count", "basis"])
out["exact_count"] = out.exact_count.astype(int)
out = out.sort_values("exact_count", ascending=False)
counts = {**PREVIOUS, **dict(zip(out.class_name, out.exact_count))}
table = pd.DataFrame(sorted(counts.items(), key=lambda kv: -kv[1]), columns=["class_name", "exact_count"])
table["counted_in"] = ["this run" if c in set(out.class_name) else "earlier run" for c in table.class_name]
OUT = "/kaggle/working/bigquery_classes.csv"
table[["class_name", "exact_count"]].to_csv(OUT, index=False)

print(f"\nALL CLASSES AVAILABLE FROM BIGQUERY, {D1[:4]}-{D2[:4]} (exact)")
print(table.to_string(index=False))
print("\nbasis (classes counted in this run)")
for r in out.itertuples():
    print(f"  {r.class_name:24} {r.exact_count:>12,}  {r.basis}")
print("\nnot derivable from BigQuery alone: exploit_contract (needs per-incident victim-loss pricing or traces),"
      " ponzi (needs seed contracts to clone-match), nft_wash_trading (needs marketplace payment decoding)")
print("left out: mixer_user and ofac_sanctioned (risk labels, not attacks; their logs scan alone is ~2.7 TB."
      " The OFAC address list is published for free and needs no BigQuery)")
if skipped:
    print("skipped for budget: " + "; ".join(f"{lb} ({gb:.0f} GB)" for lb, gb in skipped))
print(f"\nscanned {spent:.1f} GB of {BUDGET_GB} GB this run. saved {OUT}")
