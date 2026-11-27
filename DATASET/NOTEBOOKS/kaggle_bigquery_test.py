# Kaggle BigQuery access test for bigquery-public-data.crypto_ethereum
# Paste into one Kaggle notebook cell. Settings: Internet = On. No GCP account attached.

from google.cloud import bigquery

DS = "bigquery-public-data.crypto_ethereum"
MAX_BYTES = 20 * 1024**3  # hard cap per query: 20 GB, so a mistake can't burn the quota


def run(sql, label, max_bytes=MAX_BYTES):
    """Dry-run first to show the cost, then run with a hard byte cap."""
    print(f"\n=== {label}")
    try:
        dry = client.query(sql, job_config=bigquery.QueryJobConfig(dry_run=True, use_query_cache=False))
        print(f"estimated scan: {dry.total_bytes_processed / 1024**3:.2f} GB")
    except Exception as e:
        print("dry run not available:", str(e)[:200])
    try:
        cfg = bigquery.QueryJobConfig(maximum_bytes_billed=max_bytes)
        df = client.query(sql, job_config=cfg).to_dataframe()
        print(df.to_string(index=False))
        return df
    except Exception as e:
        print("FAILED:", str(e)[:400])


# 1. Can we create a client without our own project or billing?
try:
    client = bigquery.Client()
    print("client OK, project =", client.project)
except Exception as e:
    raise SystemExit(f"Kaggle BigQuery client not available: {e}")

# 2. Is the data current? (partition filter keeps this tiny)
run(f"""
SELECT MAX(timestamp) AS latest_block_time, MAX(number) AS latest_block
FROM `{DS}.blocks`
WHERE timestamp >= TIMESTAMP_SUB(CURRENT_TIMESTAMP(), INTERVAL 30 DAY)
""", "dataset freshness")

# 3. One day of each table we need: checks access and shows per-day scan cost
day = "2024-01-15"
for table, cols in [
    ("transactions", "COUNT(*) AS n, COUNT(DISTINCT from_address) AS senders"),
    ("logs", "COUNT(*) AS n"),
    ("traces", "COUNT(*) AS n"),
    ("token_transfers", "COUNT(*) AS n"),
    ("contracts", "COUNT(*) AS n"),
]:
    run(f"SELECT {cols} FROM `{DS}.{table}` WHERE DATE(block_timestamp) = '{day}'",
        f"{table} on {day}")

# 4. A realistic mini-task: first/last activity of one known address over one month
run(f"""
SELECT MIN(block_timestamp) AS first_seen, MAX(block_timestamp) AS last_seen, COUNT(*) AS n_tx
FROM `{DS}.transactions`
WHERE DATE(block_timestamp) BETWEEN '2024-01-01' AND '2024-01-31'
  AND (from_address = '0x9008d19f58aabd9ed0d60971565aa8510560ab41'
       OR to_address = '0x9008d19f58aabd9ed0d60971565aa8510560ab41')
""", "one address, one month")

print("\nDone. Copy everything above and send it back.")
