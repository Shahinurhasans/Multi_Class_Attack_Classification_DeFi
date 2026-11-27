# Export candidate CONTRACT addresses per class, 2020-2025, for .sol collection through the Etherscan API.
# Paste into one Kaggle notebook cell. Settings: Internet = On. No uploads needed.
# Output: /kaggle/working/bigquery_candidates.csv  (address, class_name, year, rule, strength)
#         download it into DATASET/RAW_DATASET, then run build_etherscan_candidates.py locally.
#
# Only contracts are exported: an EOA has no source code, so wallets (operators, deployers, look-alike addresses)
# are left out. Every class is over-collected because most scam contracts are never verified on Etherscan;
# the Etherscan step walks each class in priority order until it has enough verified sources.
# Same rules as kaggle_bigquery_classes.py (v6). Each query saves its own file as soon as it finishes, and a
# query whose file already exists is skipped, so a re-run after a crash only pays for what is missing.

import os
import time
import warnings
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
from google.cloud import bigquery

print("kaggle_export_addresses v1 starting", flush=True)   # if you do not see this line, restart the session
warnings.filterwarnings("ignore", message="BigQuery Storage module not found")
client = bigquery.Client()
DS = "bigquery-public-data.crypto_ethereum"
D1, D2 = "2020-01-01", "2025-12-31"
BUDGET_GB = 3000           # total this run may scan; the full export prices at ~2.7 TB without ETH-claim phishing
RUN_CLAIM = False          # ETH-claim phishing contracts: ~2.1 TB on its own (transactions.input)
BENIGN_PER_YEAR = 2000     # benign contracts sampled per creation year
BENIGN_MIN_SENDERS = 200   # a benign contract is called by at least this many wallets ...
BENIGN_MIN_DAYS = 180      # ... over at least this many days
FLASH_MAX_PER_DEPLOYER = 3 # deployers with more one-shot borrowers are searchers, not attackers
MEV_MAX_EOAS = 20          # a bot contract run by more wallets than this is a shared router
DRAINER_MAX_OPS = 5        # a contract used by more pull operators than this is shared infrastructure (Permit2 ...)
DRY_RUN_TIMEOUT = 120
WORK = "/kaggle/working"
spent = 0.0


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


print("connection check ...", flush=True)
_probe = cost(f"SELECT number FROM `{DS}.blocks` WHERE DATE(timestamp) = '2024-01-01'")
if _probe is None:
    raise SystemExit("BigQuery is not answering. Stop the session (power icon), start it again, re-run this cell.")
print(f"connection OK (probe would scan {_probe * 1024:.1f} MB)", flush=True)


def run(label, sql, gb):
    global spent
    if spent + gb > BUDGET_GB:
        print(f"[{label}] SKIPPED -- needs {gb:.1f} GB, {BUDGET_GB - spent:.1f} GB of budget left")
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
    print(f"[{label}] done, {gb:.1f} GB  (total {spent:.1f} GB), {len(df):,} rows")
    return df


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
CA = f"""ca AS (
  SELECT LOWER(address) AS a, MIN(block_timestamp) AS created FROM `{DS}.contracts`
  WHERE address IS NOT NULL GROUP BY 1
)"""

# every query returns rows of (address, class_name, year, rule, strength); higher strength = stronger evidence

# ---- tokens table: counterfeit and scam-airdrop token contracts
Q_TOKENS = f"""
WITH t AS (
  SELECT LOWER(address) AS a, EXTRACT(YEAR FROM block_timestamp) AS y,
         UPPER(TRIM(symbol)) IN ({syms}) AND LOWER(address) NOT IN ({offs}) AS fake,
         REGEXP_CONTAINS(LOWER(CONCAT(IFNULL(name, ''), ' ', IFNULL(symbol, ''))), r'{SCAM_RX}') AS bait
  FROM `{DS}.tokens` WHERE {WIN}
)
SELECT a AS address, 'spam_impersonation_token' AS class_name, MIN(y) AS year,
       IF(LOGICAL_OR(fake), 'counterfeit blue-chip symbol', 'URL / claim bait in name') AS rule,
       IF(LOGICAL_OR(fake), 1.0, 0.0) AS strength
FROM t WHERE fake OR bait
GROUP BY a"""

# ---- token_transfers: honeypot and rug-pull tokens, fake USDT/USDC used for address poisoning
Q_TRANSFERS = f"""
WITH pairs AS (
  SELECT DISTINCT LOWER(address) AS pair FROM `{DS}.tokens` WHERE symbol IN ('UNI-V2', 'SLP')
),
fake_stable AS (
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
  SELECT f.token, f.buyers, l.first_mint, SAFE_DIVIDE(l.burned, l.minted) AS burn,
         GREATEST(f.senders_to_pool - l.n_providers - IF(f.contract_sells, 1, 0), 0) AS sellers,
         CASE
           WHEN GREATEST(f.senders_to_pool - l.n_providers - IF(f.contract_sells, 1, 0), 0)
                <= GREATEST(1, 0.02 * f.buyers) THEN 'honeypot'
           WHEN l.minted > 0 AND l.burned >= 0.9 * l.minted AND l.last_burn > f.first_buy
                AND TIMESTAMP_DIFF(l.last_burn, l.first_mint, DAY) <= 30 THEN 'rug_pull'
         END AS category
  FROM flow f JOIN lp l USING (pair)
  WHERE l.first_mint BETWEEN '{D1}' AND '{D2} 23:59:59' AND f.buyers >= 10
),
pz3 AS (               -- transfers of counterfeit USDT/USDC, as (victim, look-alike) in both directions
  SELECT tt.tok, tt.f AS victim, tt.t AS fake, tt.ts FROM tt JOIN fake_stable fs ON tt.tok = fs.a
  WHERE tt.f != tt.t AND DATE(tt.ts) <= '{D2}'
  UNION ALL
  SELECT tt.tok, tt.t, tt.f, tt.ts FROM tt JOIN fake_stable fs ON tt.tok = fs.a
  WHERE tt.f != tt.t AND DATE(tt.ts) <= '{D2}'
),
r AS (                 -- real payments (>= 0.01) by those same victims
  SELECT DISTINCT f AS victim, t AS real FROM tt
  WHERE tok IN ({STABLES}) AND LENGTH(raw) > 4 AND DATE(ts) <= '{D2}'
    AND f IN (SELECT victim FROM pz3)
),
ptok AS (              -- fake token that put a look-alike (same first 4 + last 4 hex) next to a real payee
  SELECT p.tok, MIN(p.ts) AS first_ts, COUNT(DISTINCT p.victim) AS n_victims
  FROM pz3 p JOIN r ON r.victim = p.victim
  WHERE SUBSTR(p.fake, 3, 4) = SUBSTR(r.real, 3, 4) AND RIGHT(p.fake, 4) = RIGHT(r.real, 4) AND p.fake != r.real
  GROUP BY p.tok
)
SELECT token AS address, category AS class_name, EXTRACT(YEAR FROM MIN(first_mint)) AS year,
       CONCAT('buyers=', CAST(MAX(buyers) AS STRING), ' sellers=', CAST(MIN(sellers) AS STRING),
              ' lp_burned=', IFNULL(CAST(ROUND(MAX(burn), 3) AS STRING), 'na')) AS rule,
       IF(category = 'honeypot', IF(MIN(sellers) = 0, 1e6, 0), IF(MAX(burn) >= 0.99, 1e6, 0))
         + MAX(buyers) AS strength
FROM cls WHERE category IS NOT NULL
GROUP BY token, category
UNION ALL
SELECT tok, 'address_poisoning', EXTRACT(YEAR FROM first_ts),
       CONCAT('fake USDT/USDC that planted look-alikes for ', CAST(n_victims AS STRING), ' victims'),
       CAST(n_victims AS FLOAT64)
FROM ptok"""

# ---- token_transfers ordered by log_index + transactions: flash-loan borrower contracts and sandwich-bot contracts
Q_FLASH_MEV = f"""
WITH x AS (
  SELECT token_address AS tok, from_address AS f, to_address AS t, SAFE_CAST(value AS FLOAT64) AS v,
         transaction_hash AS h, block_number AS blk, log_index AS li, block_timestamp AS ts
  FROM `{DS}.token_transfers`
  WHERE {WIN} AND from_address != to_address
    AND from_address NOT IN ('{Z}', '{DEAD}') AND to_address NOT IN ('{Z}', '{DEAD}')
),
{CA},
toks AS (SELECT DISTINCT LOWER(address) AS a FROM `{DS}.tokens`),
etx AS (
  SELECT `hash` AS h, from_address AS eoa, to_address AS dst, receipt_contract_address AS made
  FROM `{DS}.transactions` WHERE DATE(block_timestamp) BETWEEN DATE_SUB('{D1}', INTERVAL 1 DAY) AND '{D2}'
),
loan AS (
  SELECT DISTINCT o.h, o.f AS lender, o.t AS borrower, o.ts
  FROM x o JOIN x i ON i.h = o.h AND i.tok = o.tok AND i.f = o.t AND i.t = o.f AND i.li > o.li
  WHERE o.v > 0 AND i.v >= o.v AND o.tok != o.t
),
lenders AS (SELECT lender FROM loan GROUP BY lender HAVING COUNT(DISTINCT borrower) >= 100),
fl AS (
  SELECT loan.* FROM loan JOIN lenders USING (lender)
  WHERE loan.borrower NOT IN (SELECT a FROM toks)
),
fb AS (SELECT borrower, COUNT(DISTINCT h) AS n_tx, MIN(ts) AS first_fl FROM fl GROUP BY borrower),
deploy AS (SELECT made AS borrower, eoa AS deployer FROM etx WHERE dst IS NULL AND made IS NOT NULL),
fl_by AS (SELECT DISTINCT fl.borrower, etx.eoa FROM fl JOIN etx ON etx.h = fl.h),
oneshot AS (
  SELECT DISTINCT fb.borrower, d.deployer, fb.first_fl, fb.n_tx
  FROM fb
  JOIN ca ON ca.a = fb.borrower
  JOIN deploy d ON d.borrower = fb.borrower
  JOIN fl_by s ON s.borrower = fb.borrower AND s.eoa = d.deployer
  WHERE fb.n_tx <= 3 AND TIMESTAMP_DIFF(fb.first_fl, ca.created, HOUR) BETWEEN 0 AND 24
),
dep_n AS (SELECT deployer, COUNT(DISTINCT borrower) AS n FROM oneshot GROUP BY deployer),
sand AS (
  SELECT fa.t AS bot, ef.eoa, fa.h, fa.ts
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
bots AS (
  SELECT bot, COUNT(DISTINCT eoa) AS n_eoa, COUNT(DISTINCT h) AS n_sand, MIN(ts) AS first_ts
  FROM sand GROUP BY bot
)
SELECT o.borrower AS address, 'flash_loan_attack' AS class_name, EXTRACT(YEAR FROM o.first_fl) AS year,
       CONCAT('one-shot flash borrower, ', CAST(o.n_tx AS STRING), ' flash txs; deployer ', o.deployer,
              ' made ', CAST(d.n AS STRING)) AS rule,
       1.0 / d.n AS strength
FROM oneshot o JOIN dep_n d USING (deployer)
WHERE d.n <= {FLASH_MAX_PER_DEPLOYER}
UNION ALL
SELECT b.bot, 'malicious_mev', EXTRACT(YEAR FROM b.first_ts),
       CONCAT('sandwich bot contract: ', CAST(b.n_sand AS STRING), ' sandwiches, ', CAST(b.n_eoa AS STRING),
              ' operator EOAs'),
       CAST(b.n_sand AS FLOAT64)
FROM bots b JOIN ca ON ca.a = b.bot
WHERE b.n_eoa <= {MEV_MAX_EOAS}"""

# ---- token_transfers + transactions: drainer contracts used by ice-phishing operators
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
ops AS (
  SELECT s FROM pulls GROUP BY s
  HAVING COUNT(DISTINCT owner) >= 10 AND COUNT(DISTINCT receiver) <= 3
     AND TIMESTAMP_DIFF(MAX(ts), MIN(ts), DAY) <= 90
),
c_ops AS (SELECT c, COUNT(DISTINCT s) AS n_ops FROM pulls GROUP BY c),
dc AS (
  SELECT p.c, MIN(p.ts) AS first_ts, COUNT(DISTINCT p.owner) AS n_victims
  FROM pulls p JOIN ops USING (s)
  WHERE p.c != p.tok AND p.c IN (SELECT a FROM ca)
  GROUP BY p.c
)
SELECT dc.c AS address, 'phishing' AS class_name, EXTRACT(YEAR FROM dc.first_ts) AS year,
       CONCAT('drainer contract: approved tokens pulled from ', CAST(dc.n_victims AS STRING), ' wallets') AS rule,
       CAST(dc.n_victims AS FLOAT64) AS strength
FROM dc JOIN c_ops USING (c)
WHERE c_ops.n_ops <= {DRAINER_MAX_OPS}"""

# ---- transactions.input: ETH-claim phishing contracts (optional, ~2.1 TB)
BAIT = {"0x3158952e": "Claim()", "0x79372f9a": "ClaimReward()", "0x12798972": "ClaimRewards()",
        "0xb9a9d3d0": "ClaimAirdrop()", "0x5fba79f5": "SecurityUpdate()", "0x9c9316c5": "NetworkMerge()",
        "0xa16f15c3": "Connect()", "0x143087ee": "Verify()", "0x9cad7b18": "Multicall()"}
bait = ",".join(f"'{s}'" for s in BAIT)
Q_CLAIM = f"""
SELECT to_address AS address, 'phishing' AS class_name, EXTRACT(YEAR FROM MIN(block_timestamp)) AS year,
       CONCAT('ETH paid through a bait function by ', CAST(COUNT(DISTINCT from_address) AS STRING),
              ' wallets') AS rule,
       CAST(COUNT(DISTINCT from_address) AS FLOAT64) AS strength
FROM `{DS}.transactions`
WHERE {WIN} AND value > 0 AND SUBSTR(input, 1, 10) IN ({bait})
GROUP BY to_address HAVING COUNT(DISTINCT from_address) >= 5"""

# ---- transactions: benign contracts (widely used, long-lived, created in the window), sampled per year
Q_BENIGN = f"""
WITH {CA},
bad AS (
  SELECT DISTINCT LOWER(address) AS a FROM `{DS}.tokens`
  WHERE REGEXP_CONTAINS(LOWER(CONCAT(IFNULL(name, ''), ' ', IFNULL(symbol, ''))), r'{SCAM_RX}')
     OR (UPPER(TRIM(symbol)) IN ({syms}) AND LOWER(address) NOT IN ({offs}))
),
act AS (
  SELECT to_address AS a, COUNT(DISTINCT from_address) AS n_senders,
         TIMESTAMP_DIFF(MAX(block_timestamp), MIN(block_timestamp), DAY) AS span
  FROM `{DS}.transactions` WHERE {WIN} AND to_address IS NOT NULL
  GROUP BY to_address
  HAVING COUNT(DISTINCT from_address) >= {BENIGN_MIN_SENDERS}
     AND TIMESTAMP_DIFF(MAX(block_timestamp), MIN(block_timestamp), DAY) >= {BENIGN_MIN_DAYS}
),
c AS (
  SELECT act.a, act.n_senders, act.span, EXTRACT(YEAR FROM ca.created) AS y
  FROM act JOIN ca ON ca.a = act.a
  WHERE DATE(ca.created) BETWEEN '{D1}' AND '{D2}' AND act.a NOT IN (SELECT a FROM bad)
)
SELECT a AS address, 'Benign' AS class_name, y AS year,
       CONCAT('called by ', CAST(n_senders AS STRING), ' wallets over ', CAST(span AS STRING), ' days') AS rule,
       CAST(n_senders AS FLOAT64) AS strength
FROM (SELECT *, ROW_NUMBER() OVER (PARTITION BY y ORDER BY FARM_FINGERPRINT(a)) AS rn FROM c)
WHERE rn <= {BENIGN_PER_YEAR}"""

plan = [("spam tokens", "tokens", Q_TOKENS),
        ("honeypot + rug_pull + poisoning tokens", "transfers", Q_TRANSFERS),
        ("flash-loan + sandwich-bot contracts", "flash_mev", Q_FLASH_MEV),
        ("drainer contracts", "phish", Q_PHISH),
        ("benign contracts", "benign", Q_BENIGN)]
if RUN_CLAIM:
    plan.append(("ETH-claim phishing contracts", "claim", Q_CLAIM))

print("\nSTEP 1: estimated scan cost (dry runs, free)", flush=True)
priced = []
for label, slug, sql in plan:
    path = f"{WORK}/cand_{slug}.csv"
    if os.path.exists(path):
        print(f"  {'saved':>9}     {label} (already in {path}, skipped)", flush=True)
        continue
    print(f"  pricing {label} ...", flush=True)
    gb = cost(sql)
    if gb is not None:
        priced.append((gb, label, path, sql))
        print(f"  {gb:9.1f} GB  {label}", flush=True)
print(f"  {sum(p[0] for p in priced):9.1f} GB  TOTAL  (budget {BUDGET_GB} GB)\n")

for gb, label, path, sql in sorted(priced):
    df = run(label, sql, gb)
    if df is not None:
        df.to_csv(path, index=False)

# ---------------------------------------------------------------- output
parts = [pd.read_csv(f"{WORK}/cand_{slug}.csv") for _, slug, _ in plan if os.path.exists(f"{WORK}/cand_{slug}.csv")]
if not parts:
    raise SystemExit("nothing exported yet")
out = pd.concat(parts, ignore_index=True)
out["address"] = out.address.str.lower()
out = out.dropna(subset=["address"]).drop_duplicates(["address", "class_name"])
out.to_csv(f"{WORK}/bigquery_candidates.csv", index=False)

print("\ncandidate contracts per class (before cross-class de-duplication)")
print(out.groupby("class_name").address.count().sort_values(ascending=False).to_string())
print("\nper class and year")
print(out.pivot_table(index="class_name", columns="year", values="address", aggfunc="count", fill_value=0)
      .to_string())
missing = [label for label, slug, _ in plan if not os.path.exists(f"{WORK}/cand_{slug}.csv")]
if missing:
    print("\nnot exported yet (re-run the cell to finish): " + ", ".join(missing))
print(f"\nscanned {spent:.1f} GB this run. saved {WORK}/bigquery_candidates.csv -- download it into RAW_DATASET")
