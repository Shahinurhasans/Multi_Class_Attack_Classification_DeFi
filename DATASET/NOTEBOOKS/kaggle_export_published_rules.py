# Re-collect candidate CONTRACT addresses with the criteria published in peer-reviewed papers, 2020-2025.
# Paste into one Kaggle notebook cell. Settings: Internet = On. No uploads needed.
# Output: /kaggle/working/published_candidates.csv  (address, class_name, year, rule, strength)
#         download it into DATASET/RAW_DATASET, then run build_etherscan_candidates.py locally.
#
#   rug_pull                  Cernera et al., USENIX Security 2023
#                             1-day token (deployment to last event < 1 day) with a Uniswap V2 / fork pool that has
#                             exactly one Mint and one Burn, and the burner burns >= 99% of the minted LP tokens
#   malicious_mev             Qin, Zhou, Gervais, IEEE S&P 2022, the five sandwich heuristics
#                             same block and order; each front-run paired with one back-run; reverse direction;
#                             same sender or same contract; back-run amount within 90-110% of the front-run
#   address_poisoninga         Tsuchiya et al., USENIX Security 2025
#                             look-alike matches at least 3 leading + 4 trailing hex characters of a payee of USDT,
#                             USDC or DAI; tiny (< 10 USD), zero-value or counterfeit transfer within 100 blocks;
#                             victims with p(coincidental match) >= 0.999 are excluded
#   spam_impersonation_token  Gao et al., POMACS 2020
#                             type-1 identical name/symbol of a top-100 token; type-2 combination with its symbol
#
# Where these differ from the papers (state this in the methods section):
#   - Transfer events stand in for Mint/Burn and Swap events (the logs table costs ~2.7 TB).
#     A rug-pull token's "last event" is its last Transfer.
#   - Sandwich pools are any contract, not only the exchanges Qin et al. list. Contracts called by more than
#     MEV_MAX_EOAS attacker wallets, and token contracts, are removed as shared routers and tax tokens (not in the paper).
#   - Tiny transfers are checked on USDT, USDC and DAI only, where the USD value is known.
#   - The authentic-token list is the CoinGecko top 250 with an Ethereum contract (snapshot in
#     top_tokens_coingecko.csv), not the Etherscan + Coinranking union. Gao et al. used Etherscan's top 100.
#   - The list is a 2026 snapshot, so a token only counts as counterfeit if created after the official token,
#     and symbols shorter than 3 characters (4 for type-2) are ignored. Neither is in Gao et al.
#   - Gao et al.'s three manual false-positive checks are not automated: review a sample by hand.
#   - Only contracts are exported, because a wallet has no code. The papers also cover wallets.
#   - Each year runs as its own query (one query over 2020-2025 hit BigQuery's 6-hour limit). So the shared-router
#     limit and the victim counterparty limit are applied per year, tokens created on the last day of a year are
#     dropped because their one-day life is cut off, and a payment in the last 100 blocks of a year is not matched
#     with poisoning in the next year.
#   - Poisoning is searched from POISON_FIRST_YEAR only; the earlier rule found 6 contracts in 2020-2021.
# The run prints each paper's own figures next to ours as a plausibility check.
# honeypot and Benign are not re-collected. phishing comes from the DaaS dataset, flash_loan_attack and
# exploit_contract from curated lists; build_etherscan_candidates.py merges them.

import math
import os
import time
import warnings
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
from google.cloud import bigquery

print("kaggle_export_published_rules v2 starting", flush=True)   # if you do not see this line, restart the session
warnings.filterwarnings("ignore", message="BigQuery Storage module not found")
client = bigquery.Client()
DS = "bigquery-public-data.crypto_ethereum"
D1, D2 = "2020-01-01", "2025-12-31"
BUDGET_GB = 1500           # total this run may scan; keep it under what is left of the 30-day quota
YEARS = range(2020, 2026)  # one query per year, each saved when it finishes; a re-run only does the missing years
POISON_FIRST_YEAR = 2022
MERGE = True               # one scan per year for all rules; set False if a year fails (each rule then scans again)
MEV_MAX_EOAS = 20          # a contract used by more attacker wallets than this is a shared router (not in Qin et al.)
POISON_WINDOW_BLOCKS = 100 # Tsuchiya et al.: 20 minutes on Ethereum
COLLISION_P = 0.999        # Tsuchiya et al., Appendix C: p = 1 - exp(-r^2 / (2 * 16^7))
MAX_COUNTERPARTIES = math.ceil(math.sqrt(-math.log(1 - COLLISION_P) * 2 * 16**7))   # r at which p reaches COLLISION_P
DRY_RUN_TIMEOUT = 120
WORK = "/kaggle/working"
spent = 0.0
timed_out = False

TOP_TOKENS = [  # (symbol, name, official contract), by market cap; CoinGecko snapshot 2026-11-02
    ('WETH', 'Wrapped Ether', '0xc02aaa39b223fe8d0a0e5c4f27ead9083c756cc2'),
    ('WBTC', 'Wrapped BTC', '0x2260fac5e5542a773aa44fbcfedf7c193bc2c599'),
    ('STETH', 'stETH', '0xae7ab96520de3a18e5e111b5eaab095312d7fe84'),
    ('WSTETH', 'Wrapped liquid staked Ether 2.0', '0x7f39c581f595b53c5cb19bd0b3f8da6c935e2ca0'),
    ('WBETH', 'Wrapped Binance Beacon ETH', '0xa2e3356610840701bdf5611a53974510ae27e2e1'),
    ('USDT', 'Tether', '0xdac17f958d2ee523a2206206994597c13d831ec7'),
    ('BNB', 'BNB', '0xb8c77482e45f1f44de1745f52c74426c631bdd52'),
    ('USDC', 'USDC', '0xa0b86991c6218b36c1d19d4a2e9eb0ce3606eb48'),
    ('USDS', 'USDS', '0xdc035d45d973e3ec169d2276ddab16f1e407384f'),
    ('WBT', 'WhiteBIT Coin', '0x925206b8a707096ed26ae47c84747fe0bb734f59'),
    ('LINK', 'Chainlink', '0x514910771af9ca656af840dff83e8264ecf986ca'),
    ('LEO', 'LEO Token', '0x2af5d2ad76741191d15dfe7bf6ac92d4bd912ca3'),
    ('DAI', 'Dai', '0x6b175474e89094c44da98b954eedeac495271d0f'),
    ('USDE', 'Ethena USDe', '0x4c9edd5852cd905f086c759e8383e09bff1e68b3'),
    ('UNI', 'Uniswap', '0x1f9840a85d5af5bf1d1762f925bdaddc4201f984'),
    ('USD1', 'USD1', '0x8d0d000ee44948fc98c9b98a4fa4921476f08b0d'),
    ('GRAM', 'Gram (prev. Toncoin)', '0x582d872a1b094fc48f5de31d3b73f2d9be47def1'),
    ('XAUT', 'Tether Gold', '0x68749665ff8d2d112fa859aa293f07a622782f38'),
    ('USDG', 'Global Dollar', '0xe343167631d89b6ffc58b88d6b7fb0228795491d'),
    ('QNT', 'Quant', '0x4a220e6096b25eadb88358cb44068a3248254675'),
    ('PYUSD', 'PayPal USD', '0x6c3ea9036406852006290770bedfcaba0e23a0e8'),
    ('SHIB', 'Shiba Inu', '0x95ad61b0a150d79219dcf64e1e6cc01f0b64c4ce'),
    ('CRO', 'Cronos', '0xa0b73e1ff0b80914ab6fe0444e65848c4c34450b'),
    ('RLUSD', 'Ripple USD', '0x8292bb45bf1ee4d140127049757c2e0ff06317ed'),
    ('ENA', 'Ethena', '0x57e114b691db790c35207b2e685d4a43181e6061'),
    ('USDY', 'Ondo US Dollar Yield', '0x96f6ef951840721adbf46ac996b59e0235cb985c'),
    ('OKB', 'OKB', '0x75231f58b43240c9718dd58b4967c5114342a86c'),
    ('USYC', 'Circle USYC', '0x136471a34f6ef19fe571effc1ca711fdb8e49f2b'),
    ('AAVE', 'Aave', '0x7fc66500c84a76ad7e9c93437bfc5ac33e2ddae9'),
    ('PEPE', 'Pepe', '0x6982508145454ce325ddbe47a25d4ec3d2311933'),
    ('BUIDL', 'BlackRock USD Institutional Digital Liquidity Fund', '0x7712c34205737192402172409a8f7ccef8aa2aec'),
    ('ONDO', 'Ondo', '0xfaba6f8e4a5e8ab82f62fe7c39859fa577269be3'),
    ('USDF', 'Falcon USD', '0xfa2b947eec368f42195f24f36d2af29f7c24cec2'),
    ('EURSAFO', 'Spiko Amundi Overnight Swap Fund (EUR)', '0x0990b149e915cb08e2143a5c6f669c907eddc8b0'),
    ('PAXG', 'PAX Gold', '0x45804880de22913dafe09f4980848ece6ecbaf78'),
    ('U', 'United Stables', '0xce24439f2d9c6a2289f741120fe202248b666666'),
    ('WLFI', 'World Liberty Financial', '0xda5e1988097297dcdc1f90d4dfe7909e847cbef6'),
    ('SKY', 'Sky', '0x56072c95faa701256059aa122697b133aded9279'),
    ('MORPHO', 'Morpho', '0x58d97b57bb95320f9a05dc918aef65434969c2b2'),
    ('MNT', 'Mantle', '0x3c3a81e81dc49a522a592e7622a7e711c06bf354'),
    ('BTW', 'Bitway', '0x3a63de3572c69a1307ff08394f3ee7702c16d25d'),
    ('USDD', 'USDD', '0x4f8e5de400de08b164e7421b3ee387f461becd1a'),
    ('WLD', 'Worldcoin', '0x163f8c2467924be0ae7b5347228cabf260318753'),
    ('ICP', 'Internet Computer', '0x00f3c42833c3170159af4e92dbb451fb3f708917'),
    ('HTX', 'HTX DAO', '0x61ec85ab89377db65762e234c946b5c25a56e99e'),
    ('USDGO', 'USDGO', '0x4cf5920df52f5b1f246e2e38e1786ae1cf03ecf5'),
    ('BGB', 'Bitget Token', '0x54d2252757e1672eead234d27b1270728ff90581'),
    ('ARB', 'Arbitrum', '0xb50721bcf8d664c30412cfbc6cf7a15145234ad1'),
    ('GT', 'Gate', '0xe66747a101bff2dba3697199dcce5b743b454759'),
    ('POL', 'POL (ex-MATIC)', '0x455e53cbb86018ac2b8092fdcd39d8444affc3f6'),
    ('OUSD', 'Open USD', '0x9f6f3991d525015a6f8caf062c83b62fd3ac4436'),
    ('RENDER', 'Render', '0x6de037ef9ad2725eb40118bb1702ebb27e4aeb24'),
    ('LIT', 'Lighter', '0x232ce3bd40fcd6f80f3d55a522d03f25df784ee2'),
    ('NEXO', 'NEXO', '0xb62132e35a6c13ee1ee0f84dc5d40bad8d815206'),
    ('ZRO', 'LayerZero', '0x6985884c4392d348587b19cb9eaaf157f13271cd'),
    ('INJ', 'Injective', '0xe28b3b32b6c345a34ff64674606124dd5aceca30'),
    ('GHO', 'GHO', '0x40d16fc0246ad3160ccc09b8d0d3a2cd28ae6c2f'),
    ('CAKE', 'PancakeSwap', '0x152649ea73beab28c5b49b26eb48f7ead6d4c898'),
    ('USTB', 'Invesco Short Duration US Government Securities Fund', '0x43415eb6ff9db7e26a15b704e7a3edce97d31c4e'),
    ('ETHFI', 'Ether.fi', '0xfe0c30065b384f05761f15d0cc899d4f9f9cc0eb'),
    ('JAAA', 'Janus Henderson Anemoy AAA CLO Fund', '0x5a0f93d040de44e78f251b03c43be9cf317dcf64'),
    ('USD0', 'Usual USD', '0x73a15fed60bf67631dc6cd7bc5b6e8da8190acf5'),
    ('EURC', 'EURC', '0x1abaea1f7c830bd89acc67ec4af516284b1bc33c'),
    ('EUTBL', 'Spiko EU T-Bills Money Market Fund', '0xa0769f7a8fc65e47de93797b4e21c073c117fc80'),
    ('TUSD', 'TrueUSD', '0x0000000000085d4780b73119b644ae5ecd22b376'),
    ('A7A5', 'A7A5', '0x6fa0be17e4bea2fcfa22ef89bf8ac9aab0ab0fc9'),
    ('PENGU', 'Pudgy Penguins', '0x6418c0dd099a9fda397c766304cdd918233e8847'),
    ('CRV', 'Curve DAO', '0xd533a949740bb3306d119cc777fa900ba034cd52'),
    ('VIRTUAL', 'Virtuals Protocol', '0x44ff8620b8ca30902395a7bd3f2407e1a091bf73'),
    ('REUSD', 'Re Protocol reUSD', '0x5086bf358635b81d8c47c66d1c8b9e567db70c72'),
    ('FET', 'Artificial Superintelligence Alliance', '0xaea46a60368a7bd060eec7df8cba43b7ef41ad85'),
    ('BTT', 'BitTorrent', '0xc669928185dbce49d2230cc9b0979be6dc797957'),
    ('DRV', 'Derive', '0xb1d1eae60eea9525032a6dcb4c1ce336a1de71be'),
    ('KAU', 'Kinesis Gold', '0x14dab79fd7b7b3f748d434812fd6a9aac460ea52'),
    ('STRK', 'Starknet', '0xca14007eff0db1f8135f4c25b34de49ab0d42766'),
    ('SPX', 'SPX6900', '0xe0f63a424a4439cbe457d80e4f4b51ad25b2c56c'),
    ('PENDLE', 'Pendle', '0x808507121b80c02388fad14726482e061b8da827'),
    ('OUSG', 'Ondo Short-Term U.S. Government Bond Fund', '0x1b19c19393e2d034d8ff31ff34c81252fcbbee92'),
    ('APXUSD', 'apxUSD', '0x98a878b1cd98131b271883b390f68d2c90674665'),
    ('SOFID', 'SoFiUSD', '0x0cb6d03b0ac88a463f67b7ad99f9f3ec4678092e'),
    ('FDUSD', 'First Digital USD', '0xc5f0f7b66764f6ec8c8dff7ba683102295e16409'),
    ('FF', 'Falcon Finance', '0xfa1c09fc8b491b6a4d3ff53a10cad29381b3f949'),
    ('UB', 'Unibase', '0x6944e1df6bf5972305f9ab25df47ef10de01bcc8'),
    ('KITE', 'Kite', '0x118b70df4f06fa5678e7d543e6066e028c8ea0c0'),
    ('PIEVERSE', 'Pieverse', '0x0e63b9c287e32a05e6b9ab8ee8df88a2760225a9'),
    ('LDO', 'Lido DAO', '0x5a98fcbea516cf06857215779fd812ca3bef1b32'),
    ('OHM', 'Olympus', '0x64aa3364f17a4d01c6f1751fd97c2bd3d7e7f1d5'),
    ('USDAI', 'USDai', '0x0a1a1a107e45b7ced86833863f482bc5f4ed82ef'),
    ('GNO', 'Gnosis', '0x6810e776880c02933d47db1b9fc05908e5386b96'),
    ('BEAM', 'Beam', '0x62d0a8458ed7719fdaf978fe5929c6d342b0bfce'),
    ('BONK', 'Bonk', '0x1151cb3d861920e07a38e03eead12c32178567f6'),
    ('SAFO', 'Spiko Amundi Overnight Swap Fund', '0xcbade7d9bdee88411cb6cbcbb29952b742036992'),
    ('NFT', 'AINFT', '0x198d14f2ad9ce69e76ea330b374de4957c3f850a'),
    ('FLOKI', 'FLOKI', '0xcf0c122c6b73ff809c693db761e7baebe62b6a2e'),
    ('GRT', 'The Graph', '0xc944e90c64b2c07662a292be6244bdf05cda44a7'),
    ('FRAX', 'Legacy Frax Dollar', '0x853d955acef822db058eb8505911ed77f175b99e'),
    ('ENS', 'Ethereum Name Service', '0xc18360217d8f7ab5e7c516566761ea12ce7f9d72'),
    ('BAT', 'Basic Attention', '0x0d8775f648430679a709e98d2b0cb6250d2887ef'),
    ('COMP', 'Compound', '0xc00e94cb662c3520282e6f5717214004a7f26888'),
    ('SHFL', 'Shuffle', '0x8881562783028f5c1bcb985d2283d5e170d88888'),
    ('EURCV', 'EUR CoinVertible', '0x5f7827fdeb7c20b443265fc2f40845b715385ff2'),
    ('MGLO', 'Midas Fasanara Global Open', '0x1dd91a111606382b77a917633ed90feaf25e0f76'),
    ('CVX', 'Convex Finance', '0x4e3fbd56cd56c3e72c1403e103b45db9da5b9d2b'),
    ('EIGEN', 'EigenCloud (prev. EigenLayer)', '0xec53bf9167f50cdeb3ae105f56099aaab9061f83'),
    ('JASMY', 'JasmyCoin', '0x7420b4b9a0110cdc71fb720908340c03f9bc03ec'),
    ('SYRUP', 'Maple Finance', '0x643c4e15d7d62ad0abec4a9bd4b001aa3ef52d66'),
    ('BTSE', 'BTSE Token', '0x666d875c600aa06ac1cf15641361dec3b00432ef'),
    ('KAG', 'Kinesis Silver', '0x56ba8b58b7d1f6d384a1c4dd553f39ebc8741b8e'),
    ('USAT', 'USAT', '0x07041776f5007aca2a54844f50503a18a72a8b68'),
    ('ZAMA', 'Zama', '0xa12cc123ba206d4031d1c7f6223d1c2ec249f4f3'),
    ('USTBL', 'Spiko US T-Bills Money Market Fund', '0xe4880249745eac5f1ed9d8f7df844792d560e750'),
    ('ANVL', 'Anvil', '0xaeeaa594e7dc112d67b8547fe9767a02c15b5597'),
    ('GOMINING', 'GoMining Token', '0x7ddc52c4de30e94be3a6a0a2b259b2850f421989'),
    ('CRVUSD', 'crvUSD', '0xf939e0a03fb07f59a73314e73794be0e57ac1b4e'),
    ('TRAC', 'OriginTrail', '0xaa7a9ca87d3694b5755f213b5d04094b8d0f0a6f'),
    ('APYUSD', 'apyUSD', '0x38eeb52f0771140d10c4e9a9a72349a329fe8a6a'),
    ('AUSD', 'AUSD', '0x00000000efe302beaa2b3e6e1b18d08d69a9012a'),
    ('AXS', 'Axie Infinity', '0xbb0e17ef65f82ab018d8edd776e8dd940327b28b'),
    ('BORG', 'SwissBorg', '0x64d0f55cd8c7133a9d7102b13987235f486f2224'),
    ('FLUID', 'Fluid', '0x6f40d4a6237c257fff2db00fa0510deeecd303eb'),
    ('MX', 'MX', '0x11eef04c884e24d9b7b4760e7476d06ddf797f36'),
    ('Q', 'Quack AI', '0xc07e1300dc138601fa6b0b59f8d0fa477e690589'),
    ('STRCX', 'Strategy PP Variable xStock', '0x1aad217b8f78dba5e6693460e8470f8b1a3977f3'),
    ('XCN', 'Onyxcoin', '0xa2cd3d43c775978a96bdbf12d733d5a1ed94fb18'),
    ('MANA', 'Decentraland', '0x0f5d2fb29fb7d3cfee444a200298f468908cc942'),
    ('BR', 'Bedrock', '0x9b61879e91a0b1322f3d61c23aaf936231882096'),
    ('SENT', 'Sentient', '0x56a3ba04e95d34268a19b2a4474dc979babdaf76'),
    ('VSN', 'Vision', '0x699ccf919c1dfdfa4c374292f42cadc9899bf753'),
    ('RAIL', 'Railgun', '0xe76c6c83af64e4c60245d8c7de953df673a7a33d'),
    ('NPC', 'Non-Playable Coin', '0x8ed97a637a790be1feff5e888d43629dc05408f6'),
    ('SAND', 'The Sandbox', '0x3845badade8e6dff049820680d1f14bd3903a5d0'),
    ('JPYC', 'JPY Coin', '0xe7c3d8c9a439fede00d2600032d5db0be71c3c29'),
    ('JPYSC', 'JPYSC', '0x6781d5631bfe47432b089e64e3eab3b6edd26177'),
    ('CHZ', 'Chiliz', '0x3506424f91fd33084466f402d5d97f05f8e3b4af'),
    ('MSTRX', 'MicroStrategy xStock', '0xae2f842ef90c0d5213259ab82639d5bbf649b08e'),
    ('EDGE', 'edgeX', '0xb0076de78dc50581770bba1d211ddc0ad4f2a241'),
    ('THBILL', 'Theo Short Duration US Treasury Fund', '0x5fa487bca6158c64046b2813623e20755091da0b'),
    ('AIOZ', 'AIOZ Network', '0x626e8036deb333b408be468f951bdb42433cbf18'),
    ('NOPAL', 'Nest BlackOpal LiquidStone II Vault', '0x119dd7daff816f29d7ee47596ae5e4bdc4299165'),
    ('USD3', '3Jane USD3', '0x056b269eb1f75477a8666ae8c7fe01b64dd55ecc'),
    ('1INCH', '1INCH', '0x111111111117dc0aa78b770fa6a738034120c302'),
    ('RLB', 'Rollbit Coin', '0x046eee2cc3188071c02bfc1745a6b17c656e3f3d'),
    ('H', 'Humanity', '0xe76c5b78f93909d34404e9eb4c1f19e7582a5de1'),
    ('ZK', 'ZKsync', '0x66a5cfb2e9c529f14fe6364ad1075df3a649c0a5'),
]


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
        print(f"  dry run failed ({type(e).__name__}): {str(e)[:600]}", flush=True)
        return None


print("connection check ...", flush=True)
_probe = cost(f"SELECT number FROM `{DS}.blocks` WHERE DATE(timestamp) = '2024-01-01'")
if _probe is None:
    raise SystemExit("BigQuery is not answering. Stop the session (power icon), start it again, re-run this cell.")
print(f"connection OK (probe would scan {_probe * 1024:.1f} MB)", flush=True)


def run(label, sql, gb):
    global spent, timed_out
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
        print(f"[{label}] failed: {str(e)[:600]}")
        timed_out = "timed out" in str(e)
        return None
    spent += gb
    print(f"[{label}] done, {gb:.1f} GB  (total {spent:.1f} GB), {len(df):,} rows")
    return df


def sql_list(items):
    return ",".join("'" + s.replace("'", "\\'") + "'" for s in items)


AUTH = sql_list(a for _, _, a in TOP_TOKENS)
TOP100 = TOP_TOKENS[:100]
OFF100 = sql_list(a for _, _, a in TOP100)
TOP100_SQL = ", ".join("STRUCT(" + sql_list([s]) + " AS sym, " + sql_list([n.lower()]) + " AS nm, " + sql_list([a]) + " AS a)"
                       for s, n, a in TOP100)
SYM_RX = "|".join(sorted({s for s, _, _ in TOP100 if len(s) >= 4 and s.isalnum()}))   # shorter symbols match anything
USDT = "0xdac17f958d2ee523a2206206994597c13d831ec7"
USDC = "0xa0b86991c6218b36c1d19d4a2e9eb0ce3606eb48"
DAI = "0x6b175474e89094c44da98b954eedeac495271d0f"
Z = "0x0000000000000000000000000000000000000000"
DEAD = "0x000000000000000000000000000000000000dead"
WIN = "DATE(block_timestamp) BETWEEN '@@Y@@-01-01' AND '@@Y@@-12-31'"   # compose() fills in the year

# every query returns rows of (address, class_name, year, rule, strength)
# rows with a NULL address are plausibility figures: (NULL, '_stat_...', NULL, the paper's figure, our figure)
COMMON = {
    "x": f"""x AS (
  SELECT token_address AS tok, from_address AS f, to_address AS t, value AS raw,
         SAFE_CAST(value AS FLOAT64) AS v, transaction_hash AS h, block_number AS blk,
         log_index AS li, block_timestamp AS ts
  FROM `{DS}.token_transfers` WHERE {WIN}
)""",
    "ca": f"""ca AS (SELECT DISTINCT LOWER(address) AS a FROM `{DS}.contracts` WHERE address IS NOT NULL)""",
    "toks": f"""toks AS (SELECT DISTINCT LOWER(address) AS a FROM `{DS}.tokens`)""",
    "etx": f"""etx AS (
  SELECT `hash` AS h, from_address AS eoa, to_address AS dst FROM `{DS}.transactions` WHERE {WIN}
)""",
}

PARTS = {
    # ---- Cernera et al.: 1-day rug pulls
    "rug_pull": (["x"], f"""
pairs AS (SELECT DISTINCT LOWER(address) AS pair FROM `{DS}.tokens` WHERE symbol IN ('UNI-V2', 'SLP')),
tok_life AS (SELECT LOWER(address) AS token, MIN(block_timestamp) AS created FROM `{DS}.tokens` WHERE {WIN} GROUP BY 1),
last_ev AS (SELECT tok AS token, MAX(ts) AS last_ts FROM x GROUP BY tok),
one_day AS (              -- lifetime: deployment to last event, under one day
  SELECT l.token, l.created FROM tok_life l JOIN last_ev e USING (token)
  WHERE TIMESTAMP_DIFF(e.last_ts, l.created, SECOND) < 86400 AND DATE(l.created) < '@@Y@@-12-31'
),
lpx AS (SELECT x.tok AS pair, x.f, x.t, x.v, x.h, x.ts, x.li FROM x JOIN pairs ON x.tok = pairs.pair),
prov AS (                 -- first LP receiver; later fee mints to other addresses are not the provider's Mint
  SELECT pair, ARRAY_AGG(t ORDER BY ts, li LIMIT 1)[OFFSET(0)] AS provider
  FROM lpx WHERE f = '{Z}' AND t NOT IN ('{Z}', '{DEAD}') GROUP BY pair
),
lpm AS (
  SELECT l.pair, p.provider,
         COUNT(DISTINCT IF(l.f = '{Z}' AND l.t = p.provider, l.h, NULL)) AS n_mint,
         SUM(IF(l.f = '{Z}' AND l.t = p.provider, l.v, 0)) AS minted,
         COUNT(DISTINCT IF(l.f = l.pair AND l.t = '{Z}', l.h, NULL)) AS n_burn,
         SUM(IF(l.f = p.provider AND l.t = l.pair, l.v, 0)) AS returned
  FROM lpx l JOIN prov p USING (pair)
  GROUP BY l.pair, p.provider
),
tok_pool AS (
  SELECT DISTINCT x.tok AS token, p.pair FROM x JOIN pairs p ON x.t = p.pair WHERE x.tok != p.pair
),
rug AS (
  SELECT d.token, MIN(d.created) AS created, ANY_VALUE(m.pair) AS pair, ANY_VALUE(m.provider) AS provider
  FROM one_day d JOIN tok_pool tp USING (token) JOIN lpm m ON m.pair = tp.pair
  WHERE m.n_mint = 1 AND m.n_burn = 1 AND m.minted > 0 AND m.returned >= 0.99 * m.minted
  GROUP BY d.token
)""", f"""
SELECT token AS address, 'rug_pull' AS class_name, EXTRACT(YEAR FROM created) AS year,
       CONCAT('Cernera 1-day rug pull: pool ', pair, ', provider ', provider) AS rule, 1.0 AS strength
FROM rug
UNION ALL
SELECT CAST(NULL AS STRING), '_stat_rug_pulls_until_2022_03_07', CAST(NULL AS INT64),
       'Cernera et al. report 21,742 on Ethereum up to 2022-03-07', CAST(COUNT(*) AS FLOAT64)
FROM rug WHERE DATE(created) <= '2022-03-07'"""),

    # ---- Qin et al.: sandwich attacks
    "malicious_mev": (["x", "ca", "toks", "etx"], f"""
mevx AS (
  SELECT tok, f, t, v, h, blk, li, ts FROM x
  WHERE v > 0 AND f != t AND f NOT IN ('{Z}', '{DEAD}') AND t NOT IN ('{Z}', '{DEAD}')
),
leg1 AS (                 -- H1 same block and order, H3 reverse direction, H5 amount within 90-110%
  SELECT fa.f AS pool, fa.tok, fa.blk, fa.ts, fa.h AS h1, fa.li AS li1, bc.h AS h2, bc.li AS li2,
         fa.v AS v1, bc.v AS v2
  FROM mevx fa
  JOIN mevx bc ON bc.blk = fa.blk AND bc.tok = fa.tok AND bc.f = fa.t AND bc.t = fa.f
              AND bc.li > fa.li AND bc.h != fa.h
  WHERE bc.v BETWEEN 0.9 * fa.v AND 1.1 * fa.v AND fa.f IN (SELECT a FROM ca)
  QUALIFY ROW_NUMBER() OVER (PARTITION BY fa.h, fa.li ORDER BY bc.li) = 1
),
leg AS (                  -- H2 each front-run maps to one back-run, in both directions
  SELECT * FROM leg1 WHERE TRUE
  QUALIFY ROW_NUMBER() OVER (PARTITION BY h2, li2 ORDER BY li1) = 1
),
sw AS (                   -- H3 victim trades in the front-run's direction, H4 same sender or same contract
  SELECT DISTINCT leg.h1, leg.li1, leg.ts, leg.v1, leg.v2, e1.eoa, e1.dst
  FROM leg
  JOIN etx e1 ON e1.h = leg.h1
  JOIN etx e2 ON e2.h = leg.h2
  JOIN mevx vt ON vt.blk = leg.blk AND vt.tok = leg.tok AND vt.f = leg.pool
              AND vt.li > leg.li1 AND vt.li < leg.li2 AND vt.h != leg.h1 AND vt.h != leg.h2
  JOIN etx ev ON ev.h = vt.h
  WHERE (e1.eoa = e2.eoa OR e1.dst = e2.dst) AND ev.eoa != e1.eoa
),
bots AS (
  SELECT dst AS bot, COUNT(DISTINCT eoa) AS n_eoa, COUNT(DISTINCT h1) AS n_sand, MIN(ts) AS first_ts
  FROM sw WHERE dst IS NOT NULL GROUP BY dst
)""", f"""
SELECT b.bot AS address, 'malicious_mev' AS class_name, EXTRACT(YEAR FROM b.first_ts) AS year,
       'Qin sandwich contract' AS rule, CAST(b.n_sand AS FLOAT64) AS strength
FROM bots b JOIN ca ON ca.a = b.bot
WHERE b.n_eoa <= {MEV_MAX_EOAS} AND b.bot NOT IN (SELECT a FROM toks)
UNION ALL
SELECT CAST(NULL AS STRING), '_stat_sandwiches_2020_to_2021_08_05', CAST(NULL AS INT64),
       'Qin et al. report 750,529 from 2018-12 to 2021-08-05 on five exchanges', CAST(COUNT(DISTINCT h1) AS FLOAT64)
FROM sw WHERE DATE(ts) <= '2021-08-05'
UNION ALL
SELECT CAST(NULL AS STRING), '_stat_sandwiches_exact_amount', CAST(NULL AS INT64),
       'Qin et al. report 80.4% have an exact amount match', SUM(IF(v1 = v2, 1.0, 0.0))
FROM sw WHERE DATE(ts) <= '2021-08-05'"""),

    # ---- Tsuchiya et al.: address poisoning
    "address_poisoning": (["x", "ca", "etx"], f"""
orig AS (                 -- real stablecoin payments, one row per payee and 100-block bucket, so that a wallet
                          -- paying one address a million times stays small
  SELECT f AS victim, t AS intended, DIV(blk, {POISON_WINDOW_BLOCKS}) AS b, MIN(blk) AS first_blk, MAX(blk) AS last_blk
  FROM x WHERE tok IN ('{USDT}', '{USDC}', '{DAI}') AND raw != '0' AND f != t
  GROUP BY 1, 2, 3
),
counterparties AS (
  SELECT victim FROM (
    SELECT f AS victim, t AS other FROM x WHERE tok IN ('{USDT}', '{USDC}', '{DAI}') AND f != t
    UNION DISTINCT
    SELECT t, f FROM x WHERE tok IN ('{USDT}', '{USDC}', '{DAI}') AND f != t
  ) GROUP BY victim HAVING COUNT(DISTINCT other) >= {MAX_COUNTERPARTIES}
),
pz AS (
  SELECT t AS victim, f AS look, tok, h, blk, ts, 'tiny' AS kind FROM x
  WHERE f != t AND ((tok IN ('{USDT}', '{USDC}') AND v > 0 AND v < 1e7) OR (tok = '{DAI}' AND v > 0 AND v < 1e19))
  UNION ALL
  SELECT f, t, tok, h, blk, ts, 'zero' FROM x WHERE f != t AND raw = '0' AND tok IN ({AUTH})
  UNION ALL
  SELECT f, t, tok, h, blk, ts, 'counterfeit' FROM x WHERE f != t AND tok NOT IN ({AUTH})
),
pays AS (SELECT DISTINCT victim, intended FROM orig WHERE victim NOT IN (SELECT victim FROM counterparties)),
sends AS (SELECT DISTINCT victim, look FROM pz),
alike AS (                -- at least 3 leading + 4 trailing characters match; address pairs first, events after
  SELECT s.victim, s.look, p.intended
  FROM sends s JOIN pays p ON p.victim = s.victim AND SUBSTR(p.intended, 3, 3) = SUBSTR(s.look, 3, 3)
                          AND RIGHT(p.intended, 4) = RIGHT(s.look, 4)
  WHERE s.look != p.intended
),
reach AS (                -- blocks a bucket's payments cover: its own bucket from the first one, the next from the last
  SELECT victim, intended, b AS at_b, first_blk AS lo, first_blk + {POISON_WINDOW_BLOCKS} AS hi FROM orig
  UNION ALL
  SELECT victim, intended, b + 1, last_blk, last_blk + {POISON_WINDOW_BLOCKS} FROM orig
),
hits AS (                 -- poisoning event within the window after a payment to the look-alike's target
  SELECT DISTINCT p.h, p.tok, p.kind, p.ts, p.victim, p.look
  FROM pz p
  JOIN alike a ON a.victim = p.victim AND a.look = p.look
  JOIN reach r ON r.victim = a.victim AND r.intended = a.intended AND r.at_b = DIV(p.blk, {POISON_WINDOW_BLOCKS})
  WHERE p.blk BETWEEN r.lo AND r.hi
),
pcontracts AS (           -- counterfeit tokens, and the contracts that sent the poisoning transactions
  SELECT tok AS a, 'counterfeit token' AS role, ts, victim FROM hits WHERE kind = 'counterfeit'
  UNION ALL
  SELECT e.dst, 'attack contract', hits.ts, hits.victim
  FROM hits JOIN etx e ON e.h = hits.h JOIN ca ON ca.a = e.dst
  WHERE e.dst NOT IN ({AUTH})
)""", f"""
SELECT a AS address, 'address_poisoning' AS class_name, EXTRACT(YEAR FROM MIN(ts)) AS year,
       CONCAT('Tsuchiya ', MIN(role)) AS rule,
       CAST(COUNT(DISTINCT victim) AS FLOAT64) AS strength
FROM pcontracts GROUP BY a
UNION ALL
SELECT CAST(NULL AS STRING), '_stat_poisoning_transfers', CAST(NULL AS INT64),
       'Tsuchiya et al. report 17.3M poisoning transfers linked to contracts (Ethereum + BSC, two years)',
       CAST(COUNT(*) AS FLOAT64)
FROM hits
UNION ALL
SELECT CAST(NULL AS STRING), '_stat_counterfeit_contracts', CAST(NULL AS INT64),
       'Tsuchiya et al. report 6,280 counterfeit-token contracts (Ethereum + BSC)',
       CAST(COUNT(DISTINCT tok) AS FLOAT64)
FROM hits WHERE kind = 'counterfeit'"""),
}


def compose(labels, year):
    common = []
    for lb in labels:
        common += [c for c in PARTS[lb][0] if c not in common]
    ctes = ",\n".join([COMMON[c] for c in common] + [PARTS[lb][1].strip() for lb in labels])
    sels = "\nUNION ALL\n".join(PARTS[lb][2].strip() for lb in labels)
    return f"WITH\n{ctes}\n{sels}".replace("@@Y@@", str(year))


# ---- Gao et al.: counterfeit tokens, from the tokens table alone
Q_TOKENS = f"""
WITH top AS (SELECT * FROM UNNEST([{TOP100_SQL}])),
official AS (             -- a token can only copy an official token that already existed
  SELECT top.sym, top.nm, top.a, MIN(k.block_timestamp) AS created
  FROM top LEFT JOIN `{DS}.tokens` k ON LOWER(k.address) = top.a
  GROUP BY top.sym, top.nm, top.a
),
t AS (
  SELECT LOWER(address) AS a, block_timestamp AS ts, EXTRACT(YEAR FROM block_timestamp) AS y,
         UPPER(TRIM(symbol)) AS sym, LOWER(TRIM(name)) AS nm
  FROM `{DS}.tokens`
  WHERE DATE(block_timestamp) BETWEEN '{D1}' AND '{D2}' AND LOWER(address) NOT IN ({OFF100}) AND IFNULL(symbol, '') NOT IN ('UNI-V2', 'SLP')
),
hits AS (
  SELECT t.a, t.y, 1.0 AS s FROM t JOIN official o ON t.sym = o.sym
  WHERE LENGTH(o.sym) >= 3 AND IFNULL(t.ts > o.created, TRUE)
  UNION ALL
  SELECT t.a, t.y, 1.0 FROM t JOIN official o ON t.nm = o.nm
  WHERE LENGTH(o.nm) >= 3 AND IFNULL(t.ts > o.created, TRUE)
  UNION ALL
  SELECT t.a, t.y, 0.0 FROM t JOIN official o ON REGEXP_EXTRACT(t.sym, r'({SYM_RX})') = o.sym
  WHERE t.sym != o.sym AND IFNULL(t.ts > o.created, TRUE)
)
SELECT a AS address, 'spam_impersonation_token' AS class_name, MIN(y) AS year,
       IF(MAX(s) = 1, 'Gao type-1: identical name or symbol of a top-100 token',
          'Gao type-2: combines the symbol of a top-100 token') AS rule,
       MAX(s) AS strength
FROM hits GROUP BY a"""

plan = [("Gao counterfeit tokens", "tokens", Q_TOKENS)]
for y in YEARS:
    rules = [lb for lb in PARTS if lb != "address_poisoning" or y >= POISON_FIRST_YEAR]
    if MERGE or os.path.exists(f"{WORK}/pub_{y}_rules.csv"):
        plan.append((f"{y}: " + " + ".join(rules), f"{y}_rules", compose(rules, y)))
    else:
        plan += [(f"{y}: {lb}", f"{y}_{lb}", compose([lb], y)) for lb in rules]

print(f"\npoisoning: victims with >= {MAX_COUNTERPARTIES:,} counterparties are excluded (p >= {COLLISION_P})")
print("\nSTEP 1: estimated scan cost (dry runs, free)", flush=True)
priced = []
for label, slug, sql in plan:
    path = f"{WORK}/pub_{slug}.csv"
    if os.path.exists(path):
        print(f"  {'saved':>9}     {label} (already in {path}, skipped)", flush=True)
        continue
    print(f"  pricing {label} ...", flush=True)
    gb = cost(sql)
    if gb is not None:
        priced.append((gb, label, path, sql))
        print(f"  {gb:9.1f} GB  {label}", flush=True)
print(f"  {sum(p[0] for p in priced):9.1f} GB  TOTAL  (budget {BUDGET_GB} GB)\n")

for gb, label, path, sql in sorted(priced):   # smallest first, so a problem shows up early and cheaply
    df = run(label, sql, gb)
    if df is not None:
        df.to_csv(path, index=False)
    if timed_out:
        print("stopping: the larger years would hit the same 6-hour limit")
        break

# ---------------------------------------------------------------- output
parts = [pd.read_csv(f"{WORK}/pub_{slug}.csv") for _, slug, _ in plan if os.path.exists(f"{WORK}/pub_{slug}.csv")]
if not parts:
    raise SystemExit("nothing exported yet")
all_rows = pd.concat(parts, ignore_index=True)
stats = all_rows[all_rows.address.isna()]
out = all_rows.dropna(subset=["address"]).copy()
out["address"] = out.address.str.lower()
out = (out.sort_values("year").groupby(["address", "class_name"], as_index=False)     # a contract active in several years
       .agg(year=("year", "min"), rule=("rule", "first"), strength=("strength", "sum")))

print("\ncandidate contracts per class (before cross-class de-duplication)")
print(out.groupby("class_name").address.count().sort_values(ascending=False).to_string())
print("\nper class and year")
print(out.pivot_table(index="class_name", columns="year", values="address", aggfunc="count", fill_value=0).to_string())
print("\nplausibility check against the papers (a very different figure means the rule needs a second look)")
totals = stats.groupby(["class_name", "rule"]).strength.sum()     # yearly counts added up
for (name, rule), v in totals.items():
    print(f"  {name[6:]:42} ours {v:>14,.0f}   {rule}")
exact, all_sw = [totals[totals.index.get_level_values(0) == n].sum() for n in
                 ("_stat_sandwiches_exact_amount", "_stat_sandwiches_2020_to_2021_08_05")]
if all_sw:
    print(f"  {'sandwiches with an exact amount match':42} ours {exact / all_sw:>14.1%}")

final, partial = f"{WORK}/published_candidates.csv", f"{WORK}/published_candidates_PARTIAL.csv"
missing = [label for label, slug, _ in plan if not os.path.exists(f"{WORK}/pub_{slug}.csv")]
print(f"\nscanned {spent:.1f} GB this run.")
if missing:
    if os.path.exists(final):
        os.remove(final)
    out.to_csv(partial, index=False)
    print("NOT COMPLETE, do not build from this yet. Missing: " + "; ".join(missing))
    print("Re-run this cell in the same session to finish them. Saved years are not scanned again.")
    print(f"If the session may end, download every {WORK}/pub_*.csv now: a new session starts with an empty folder.")
else:
    out.to_csv(final, index=False)
    print(f"COMPLETE. saved {final} -- download it into RAW_DATASET")
