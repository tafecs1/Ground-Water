"""All settings. Every value can be overridden by an environment variable (GitHub repo Variables / Secrets).
Defaults reproduce the original Colab notebook unless a comment says FIX or NEW."""
import os, json, datetime as dt


def _env(k, d):
    v = os.environ.get(k)
    return d if v is None or str(v).strip() == "" else v


def _list(k, d, sep=","):
    v = os.environ.get(k)
    return [s.strip() for s in v.split(sep) if s.strip()] if v and v.strip() else d


def _bool(k, d):
    return str(_env(k, "1" if d else "0")).strip().lower() in ("1", "true", "yes", "y")


# ----------------------------------------- RUN SCOPE -----------------------------------------
STATES = _list("GW_STATES", ["Tamil Nadu"])          # TEST MODE. All India: GW_STATES=ALL
START_YEAR = int(_env("GW_START_YEAR", 2021))
TODAY = dt.date.fromisoformat(_env("GW_TODAY", dt.date.today().isoformat()))   # override only for testing
OFFLINE = _bool("GW_OFFLINE", False)                 # True = never call the internet (tests / local files only)
LOCAL_ONLY = _bool("GW_LOCAL_ONLY", False)           # True = do not write Google Sheets (files in out/ only)
USE_SATELLITE = _bool("GW_USE_SATELLITE", True)
RUN_FALLBACK = _bool("GW_RUN_FALLBACK", True)
RUN_ANALYTICS = _bool("GW_RUN_ANALYTICS", True)
VALIDATE_MAPPING = _bool("GW_VALIDATE_MAPPING", True)   # FIX: column check on manual files (was only on telemetry)

# ----------------------------------------- FOLDERS -------------------------------------------
DATA_DIR = _env("GW_DATA_DIR", "data/raw")           # raw downloads are kept unchanged here (cached between runs)
OUT_DIR = _env("GW_OUT_DIR", "out")                   # cleaned / analytical outputs (uploaded as a GitHub artifact)
CACHE_DAYS = float(_env("GW_CACHE_DAYS", 6))          # FIX: cached raw files older than this are re-downloaded
HTTP_TIMEOUT = int(_env("GW_HTTP_TIMEOUT", 300))

# ----------------------------------------- GOOGLE --------------------------------------------
SHEET_ID = _env("GW_SHEET_ID", "")                    # FIX: one fixed spreadsheet (dashboard stays connected)
EE_PROJECT = _env("GW_EE_PROJECT", "")                # blank = project_id inside the service-account key
MAX_CELLS_PER_TAB = int(_env("GW_MAX_CELLS_PER_TAB", 2_500_000))
SHEET_CELL_BUDGET = int(_env("GW_SHEET_CELL_BUDGET", 9_000_000))   # NEW: whole spreadsheet stays under Google's 10M-cell limit
MAX_TEL_FILES = int(_env("GW_MAX_TEL_FILES", 8))                    # NEW: newest telemetry datasets only (they are large hourly files)
MAX_RES_FILES = int(_env("GW_MAX_RES_FILES", 15))
MAX_TEL_FILES_PER_STATE = int(_env("GW_MAX_TEL_FILES_PER_STATE", 2))   # all-India runs: telemetry files per state
PER_STATE = _bool("GW_PER_STATE", True)
SAT_MAX_PER_UNIT = int(_env("GW_SAT_MAX_PER_UNIT", 2))      # satellite: wells sampled per tehsil (unit value is a median anyway)
SAT_MAX_PER_STATE = int(_env("GW_SAT_MAX_PER_STATE", 500))  # satellite: hard cap per state
SAT_MAX_AGE_MONTHS = int(_env("GW_SAT_MAX_AGE_MONTHS", 12)) # satellite only where groundwater data is <= 12 months old
TIME_BUDGET_MIN = int(_env("GW_TIME_BUDGET_MIN", 290))       # stop optional modules before GitHub's 6-hour limit                                   # all-India: each state gets its own latest month

# ----------------------------------------- SOURCES -------------------------------------------
NWDP = "https://nwdp.nwic.gov.in"
CKAN = [NWDP, "https://indiadataportal.com", "https://ckandev.indiadataportal.com"]
TN_FALLBACK = (f"{NWDP}/dataset/36e370ff-c31e-4190-a727-0e976674138f/resource/f3105f1c-6770-4846-9a86-98da1c1a29d0/"
               "download/ground_water_level_man_tamilnadu_sf_1970_2026.csv")
# Optional manual overrides: "Tamil Nadu=<url or local path>;Kerala=<url>"
GW_FILES = dict(x.split("=", 1) for x in _list("GW_FILES", [], ";") if "=" in x)
COLMAP = json.loads(_env("GW_COLMAP", "{}"))          # e.g. {"value": "Data Value", "date": "Data Acquisition Time"}
RAIN_URL = _list("GW_RAIN_URL", [])                   # one or more urls/paths (comma separated)
RESERVOIR_URL = _list("GW_RESERVOIR_URL", [])
EXTRACTION_URL = _list("GW_EXTRACTION_URL", [])
INDIAWRIS_URL = _env("GW_INDIAWRIS_URL", "")
RES_COLMAP = json.loads(_env("GW_RES_COLMAP", "{}"))  # NEW: force reservoir columns if auto-mapping is wrong
RAIN_COLMAP = json.loads(_env("GW_RAIN_COLMAP", "{}"))
RES_RELEVANCE = json.loads(_env("GW_RES_RELEVANCE", "{}"))   # {"District": ["Reservoir A", ...]}
VERIFIED_INACTIVE_FILE = _env("GW_VERIFIED_INACTIVE", "config/verified_inactive.csv")   # NEW: class E only from an official list

# ----------------------------------------- CELL 1 (MAIN) -------------------------------------
LATEST_MIN_FRAC = 0.5
YOY_BAND_M = float(_env("GW_YOY_BAND_M", 0.5))
MOM_MONTHS = 6
MIN_MONTH_FRAC = 0.5
MIN_VAL, MAX_VAL = 0, 300
RES_MATERIAL = 0.8
WIN_DAYS, RAIN_DAYS = 45, 90
BUFFER_M, BATCH = 1500, 150
MAX_STATIONS = int(_env("GW_MAX_STATIONS", 0))
SAT_ANCHOR = _env("GW_SAT_ANCHOR", "groundwater_month")   # FIX: satellite window ends at the latest GW month (or "today")
RAIN_MIN_DAY_COVER = 0.8                                   # NEW: month needs >= 80% of days with rainfall data
RAIN_MIN_NORMAL_MM = 10                                    # NEW: dry month (normal < 10 mm): % deviation is meaningless (-100% on a 3 mm normal)
RAIN_MAX_GAP_MONTHS = 3                                    # NEW: rainfall is used only if its month is within 3 months of the groundwater month
GEO_BLANKS = {"", "-", "--", "---", ".", "na", "n/a", "nil", "none", "null", "nan", "0", "not available", "unknown"}

# NEW: station trend (Sen's slope + Mann-Kendall) and registry
MIN_TREND_OBS, MIN_TREND_YEARS, TREND_P = 12, 3, 0.05
DELAY_MONTHS = 12            # last reading older than this (and a reading was due) -> class C instead of B
DUP_SPREAD_KM = 1.0          # same station code with coordinates further apart than this -> duplicate conflict

# ----------------------------------------- CELL 2 (FALLBACK) ---------------------------------
FRESH_TEL_DAYS, MAX_MANUAL_LAG, MAX_NOWCAST_LAG = 60, 2, 6
MIN_PAIRS, NOWCAST_MIN_YEARS = 2, 2
TEL_MAX_KM, TEL_MIN_DAYS = 3, 20
MIN_TRAIN, T5_MAX_STATIONS = 30, 0

# ----------------------------------------- CELL 3 (ANALYTICS) --------------------------------
WEIGHTS = {"gw_current": .15, "yoy": .15, "trend": .15, "mom": .10, "rain": .20, "reservoir": .10, "extraction": .10, "satellite": .05}
DEPTH_SCALE = (10, 40)
JUMP_M, JUMP_Z, FLAT_RUN = 5.0, 6.0, 6
CONF = dict(high_st=3, high_pairs=3, high_cov=.8, med_st=2, med_pairs=2, med_cov=.5, max_flag_share=.10)
CLASS_T = dict(amber=25, red=50, critical=70)
SEVERE_GROUP_SCORE, CRIT_GROUPS, MIN_COV_RED = 66, 3, .5
PERSIST_YOY, PERSIST_TREND = 1.0, 0.5
BT_MIN_N, MIN_HIST_PCTL = 100, 4
CLUSTER_KM, CLUSTER_MIN = 40, 3

INDIA_BOX = dict(lat=(6, 38), lon=(68, 98))
