"""Shared helpers: logging, source register, cached downloads, column mapping, date parsing, CKAN search."""
import os, re, time, shutil, warnings, datetime as dt
warnings.filterwarnings("ignore", message="Parsing dates in")
warnings.filterwarnings("ignore", message="Could not infer format")
warnings.filterwarnings("ignore", message="Mean of empty slice")
warnings.filterwarnings("ignore", message="All-NaN slice")
warnings.filterwarnings("ignore", category=FutureWarning, message="Downcasting")
import numpy as np, pandas as pd, requests
from . import config as C

LOG, SOURCES = [], []
H = {"User-Agent": "Mozilla/5.0 (groundwater-intelligence research pipeline)"}
TODAY = pd.Timestamp(C.TODAY)


def note(m):
    m = str(m); print(m, flush=True); LOG.append(f"{dt.datetime.now():%Y-%m-%d %H:%M:%S}  {m}")


def register(dataset, url, status, path="", rows="", detail=""):
    """Dataset source register (attribution + retrieval log). Never stores credentials."""
    SOURCES.append(dict(dataset=dataset, source_url=str(url)[:300], retrieved_at=str(pd.Timestamp.now().round("s")), status=status,
                        local_file=path, rows=rows, detail=str(detail)[:500]))


def dl(urls, name, dataset=""):
    """Download the first working url to DATA_DIR/name. Re-uses a cached copy younger than CACHE_DAYS.
    A url may also be a local file path. HTML error pages are rejected. Raw files are never modified."""
    os.makedirs(C.DATA_DIR, exist_ok=True)
    path = os.path.join(C.DATA_DIR, name); ds = dataset or name
    urls = [u for u in urls if u]
    if os.path.exists(path) and os.path.getsize(path) > 0 and time.time() - os.path.getmtime(path) < C.CACHE_DAYS * 86400:
        register(ds, urls[0] if urls else "cache", "CACHED (re-used)", path); return path
    errs = []
    for u in urls:
        try:
            if os.path.exists(u):
                shutil.copyfile(u, path); register(ds, u, "LOCAL FILE", path); return path
            if C.OFFLINE: raise RuntimeError("offline mode")
            tmp = path + ".part"
            with requests.get(u, stream=True, headers=H, timeout=C.HTTP_TIMEOUT) as r:
                r.raise_for_status()
                with open(tmp, "wb") as f:
                    for ch in r.iter_content(1 << 20): f.write(ch)
            with open(tmp, "rb") as f: head = f.read(600).lower()
            if b"<html" in head or b"<!doctype" in head:
                os.remove(tmp); raise RuntimeError("server returned an HTML page instead of CSV")
            os.replace(tmp, path); register(ds, u, "DOWNLOADED", path); return path
        except Exception as e:
            errs.append(f"{u[:150]} -> {str(e)[:150]}"); print("download failed:", errs[-1], flush=True)
    if os.path.exists(path) and os.path.getsize(path) > 0:
        register(ds, urls[0] if urls else "", "STALE CACHE USED (download failed)", path, detail=" | ".join(errs))
        note(f"{ds}: download failed, using older cached copy"); return path
    register(ds, " ; ".join(urls), "FAILED", detail=" | ".join(errs))
    raise RuntimeError("All download URLs failed: " + " | ".join(errs)[:400])


def pick(cols, pats, excl=r"$^"):
    for p in pats:
        for c in cols:
            cc = re.sub(r"\s+", " ", str(c)).strip()      # FIX: 'Ground Water \nLevel', trailing spaces
            if re.search(p, cc, re.I) and not re.search(excl, cc, re.I): return c


nz = lambda s: re.sub(r"\b(district|dist|taluk|taluka|tehsil|block|mandal|firka|and)\b|[^a-z0-9]", "", str(s).lower().replace("&", " and "))
num = lambda s: pd.to_numeric(s, errors="coerce")
nump = lambda s: pd.to_numeric(s.astype(str).str.replace("%", "", regex=False).str.replace(",", "", regex=False), errors="coerce")
lbl = lambda t: t.strftime("%b %Y")


def date_parser(sample):
    """FIX: decide day-first vs month-first ONCE from a sample, then apply the same rule to every chunk
    (per-chunk guessing can silently swap day and month)."""
    s = pd.Series(sample).dropna().astype(str).head(50_000)

    def rate(df):
        try: return pd.to_datetime(s, errors="coerce", dayfirst=df).notna().mean()
        except Exception: return 0.0
    a, b = rate(False), rate(True)
    dayfirst = b > a + 0.01
    mm = s.str.extract(r"^\s*(\d{1,2})[/\-.](\d{1,2})[/\-.](\d{2,4})")
    if mm[0].notna().mean() > .5:   # FIX: 01/08/2026 is ambiguous; Indian files are day-first unless a 2nd field > 12 proves otherwise
        f1, f2 = pd.to_numeric(mm[0]).max(), pd.to_numeric(mm[1]).max()
        dayfirst = not (f2 > 12 and f1 <= 12)

    def parse(x):
        x = pd.Series(x)
        d = pd.to_datetime(x, errors="coerce", dayfirst=dayfirst)
        miss = d.isna() & x.notna() & x.astype(str).str.strip().ne("")
        if miss.any():   # FIX: a file can switch timestamp format part-way (e.g. newer rows with a time part)
            d.loc[miss] = pd.to_datetime(x[miss].astype(str).str.strip(), errors="coerce", dayfirst=dayfirst, format="mixed")
        return d
    return parse


def validate_mapping(s, vmin, vmax, vname="", require_xy=True):
    """Checks an auto-detected column mapping before use (from the Colab fallback cell, now also used for manual files)."""
    iss = []; d = pd.to_datetime(s["date"], errors="coerce") if not np.issubdtype(s["date"].dtype, np.datetime64) else s["date"]
    if d.notna().mean() < .9: iss.append(f"date parse rate {d.notna().mean():.0%} < 90%")
    raw_v = s["value"]; nb = raw_v.notna() & raw_v.astype(str).str.strip().ne("")
    v = pd.to_numeric(raw_v, errors="coerce")
    if nb.sum() == 0: iss.append("value column is empty")
    elif v[nb].notna().mean() < .9: iss.append(f"value numeric rate {v[nb].notna().mean():.0%} < 90% (of non-blank cells)")
    if re.search(r"msl|elev|reduced|\brl\b|discharge|temp|batt|volt|cond", str(vname), re.I): iss.append(f"value column '{vname}' is not a depth-to-water field")
    if v.notna().any():
        if v.between(vmin, vmax).mean() < .8: iss.append(f"only {v.between(vmin, vmax).mean():.0%} of values within {vmin}-{vmax}")
        if not (0 <= v.median() <= 100): iss.append(f"median value {v.median():.1f} implausible for depth (m bgl)")
    if require_xy and "lat" in s and "lon" in s:
        la, lo = pd.to_numeric(s["lat"], errors="coerce"), pd.to_numeric(s["lon"], errors="coerce")
        has = la.notna() & lo.notna()                      # FIX: judge only rows that carry coordinates
        if has.sum() >= 20 and (la[has].between(*C.INDIA_BOX["lat"]) & lo[has].between(*C.INDIA_BOX["lon"])).mean() < .9:
            iss.append("lat/lon not within India for >=90% of rows that have coordinates (swapped or wrong column?)")
    nd = pd.to_datetime(s["date"], errors="coerce").dt.normalize().nunique() if not np.issubdtype(s["date"].dtype, np.datetime64) else s["date"].dt.normalize().nunique()
    if s["station"].nunique() > .95 * len(s) and len(s) > 50 and nd > 24:   # FIX: a one-quarter snapshot legitimately has one row per well
        iss.append("station column looks like a row id (not repeated over time)")
    if "type" in s and s["type"].notna().any() and not s["type"].astype(str).str.contains(r"level|depth", case=False).any(): iss.append("no 'level/depth' rows in data-type column")
    return len(iss) == 0, iss


INDIA_STATES = ["andhra pradesh", "arunachal pradesh", "assam", "bihar", "chhattisgarh", "goa", "gujarat", "haryana", "himachal pradesh", "jharkhand",
                "karnataka", "kerala", "madhya pradesh", "maharashtra", "manipur", "meghalaya", "mizoram", "nagaland", "odisha", "orissa", "punjab",
                "rajasthan", "sikkim", "tamil nadu", "telangana", "tripura", "uttar pradesh", "uttarakhand", "west bengal", "delhi", "jammu", "kashmir",
                "ladakh", "puducherry", "pondicherry", "chandigarh", "andaman", "lakshadweep", "dadra", "daman"]
DISTRICT_ALIASES = {"tuticorin": "thoothukudi", "thoothukkudi": "thoothukudi", "kanyakumari": "kanniyakumari", "kanchipuram": "kancheepuram",
                    "villupuram": "viluppuram", "thiruvarur": "tiruvarur", "tirupattur": "tirupathur", "nilgiri": "nilgiris", "thenilgiris": "nilgiris",
                    "teni": "theni", "dharampuri": "dharmapuri", "trichy": "tiruchirappalli", "tiruchchirappalli": "tiruchirappalli",
                    "gurgaon": "gurugram", "allahabad": "prayagraj", "faizabad": "ayodhya", "gulbarga": "kalaburagi", "bellary": "ballari",
                    "belgaum": "belagavi", "bangalore": "bengaluruurban", "mysore": "mysuru", "shimoga": "shivamogga", "tumkur": "tumakuru"}


STATE_CODES = {"andhra pradesh": ["AP"], "arunachal pradesh": ["AR"], "assam": ["AS"], "bihar": ["BR", "BH"], "chhattisgarh": ["CG", "CT", "CH"],
               "goa": ["GA", "GO"], "gujarat": ["GJ", "GU"], "haryana": ["HR", "HA"], "himachal pradesh": ["HP"], "jharkhand": ["JH", "JR"],
               "karnataka": ["KA", "KR"], "kerala": ["KL", "KE"], "madhya pradesh": ["MP"], "maharashtra": ["MH", "MA"], "manipur": ["MN"],
               "meghalaya": ["ML", "ME"], "mizoram": ["MZ", "MI"], "nagaland": ["NL", "NA"], "odisha": ["OD", "OR"], "punjab": ["PB", "PU"],
               "rajasthan": ["RJ", "RA"], "sikkim": ["SK"], "tamil nadu": ["TN"], "telangana": ["TS", "TG", "TL"], "tripura": ["TR"],
               "uttar pradesh": ["UP"], "uttarakhand": ["UK", "UT", "UA"], "west bengal": ["WB"], "delhi": ["DL", "DE"], "jammu and kashmir": ["JK"],
               "ladakh": ["LA", "LD"], "puducherry": ["PY", "PD", "PO"], "chandigarh": ["CH"], "andaman and nicobar islands": ["AN"],
               "lakshadweep": ["LK", "LD"], "dadra and nagar haveli and daman and diu": ["DN", "DD"]}
STATE_ALIASES = {"upgw": "uttar pradesh", "orissa": "odisha", "pondicherry": "puducherry", "tamilnadu": "tamil nadu", "j&k": "jammu and kashmir"}


_CAT = {}


def ckan_search_all(q, base=None, rows=1000):
    """NEW: every package for a query (pages through the whole catalogue, not just the first 100)."""
    base = base or C.NWDP; key = (base, q)
    if key in _CAT: return _CAT[key]
    out, start = [], 0
    while True:
        r = requests.get(f"{base}/api/3/action/package_search", params={"q": q, "rows": rows, "start": start}, headers=H, timeout=180)
        r.raise_for_status(); res = r.json()["result"]; out += res["results"]; start += rows
        if start >= res["count"] or not res["results"]: _CAT[key] = out; return out


def gw_kind(title):
    """'manual' / 'telemetry' for groundwater-LEVEL datasets, None for anything else (quality, rain, river, pressure ...)."""
    t = str(title).lower().replace("graund", "ground")
    if not re.search(r"ground ?water", t): return None
    if re.search(r"quality|temperature|pressure|rainfall|river|reservoir|canal|humid|wind|radiation|sunshine|snow|sediment|discharge|scada", t): return None
    if "manual" in t: return "manual"
    if "telemetr" in t or "dwlr" in t: return "telemetry"
    return None


def title_states(title):
    t = " " + re.sub(r"[^a-z& ]", " ", str(title).lower()) + " "
    found = [s for s in STATE_CODES if f" {s} " in t]
    found += [v for k, v in STATE_ALIASES.items() if f" {k} " in t and v not in found]
    return found


def is_national(title):
    return bool(re.search(r"central ground ?water board|\bcgwb\b", str(title).lower()))


def resource_years(text):
    ys = [int(y) for y in re.findall(r"(?<!\d)(19[5-9]\d|20\d\d)(?!\d)", str(text))]
    return (min(ys), max(ys)) if ys else None


def resource_matches_state(text, states):
    """True if a national-dataset file name carries one of the states' codes (e.g. ..._TN_2021_2026.csv) or name."""
    up = "_" + re.sub(r"[^A-Z0-9]+", "_", str(text).upper()) + "_"
    low = str(text).lower()
    for s in states:
        if s in low or s.replace(" ", "") in low.replace(" ", ""): return True
        if any(f"_{c}_" in up for c in STATE_CODES.get(s, [])): return True
    return False


def match_districts(pairs_src, pairs_tgt, cutoff=0.8):
    """NEW: map (state_key, district_key) of another dataset onto the groundwater district keys.
    Exact -> alias -> close spelling within the same state. Returns {(sk, dk_src): dk_tgt} and a log list."""
    import difflib
    tgt = {}
    for sk, dk in pairs_tgt: tgt.setdefault(sk, set()).add(dk)
    out, log = {}, []
    for sk, dk in pairs_src:
        cands = tgt.get(sk, set())
        if dk in cands: out[(sk, dk)] = dk; continue
        a = DISTRICT_ALIASES.get(dk)
        if a in cands: out[(sk, dk)] = a; log.append(f"{dk}->{a} (alias)"); continue
        m = difflib.get_close_matches(dk, sorted(cands), 1, cutoff)
        if m: out[(sk, dk)] = m[0]; log.append(f"{dk}->{m[0]} (spelling)")
        else: out[(sk, dk)] = dk
    return out, log


def find(q, must):
    """Search CKAN portals for CSV resources whose title/name matches every regex in `must`."""
    out = []
    if C.OFFLINE: return out
    for b in C.CKAN:
        try:
            r = requests.get(f"{b}/api/3/action/package_search", params={"q": q, "rows": 100}, headers=H, timeout=60); r.raise_for_status()
            for p in r.json()["result"]["results"]:
                for x in p.get("resources", []):
                    nm = f"{p['title']} {x.get('name', '')}".lower()
                    if (x.get("format") or "").upper() == "CSV" and all(re.search(m, nm) for m in must): out.append((b, p["title"], x))
        except Exception as e:
            print("search skip", b, str(e)[:80], flush=True)
    return out


def fetch(q, must, urls, name, prefer=None, strict=False, multi=False, exclude=None):
    """Explicit urls first; otherwise auto-discover on CKAN (prefer titles mentioning the run's states). Returns list of local paths."""
    if urls:
        out = []
        for i, u in enumerate(urls):
            try: out.append(dl([u], f"{name}_{i}.csv", name))
            except Exception as e: note(f"{name}: {e}")
        return out
    c = find(q, must)
    note(f"{name} candidates: {[(b.split('//')[1], t[:50], (x.get('last_modified') or '')[:10]) for b, t, x in c][:8]}")
    if not c:
        register(name, f"CKAN search '{q}'", "NOT FOUND", detail="no matching CSV resource" + (" (offline)" if C.OFFLINE else "")); return []
    if exclude:
        c = [z for z in c if not any(e in z[1].lower() for e in exclude)]
        note(f"{name}: {len(c)} candidate(s) after removing other states' datasets: {sorted({t[:70] for _, t, _ in c})[:6]}")
        if not c: register(name, f"CKAN search '{q}'", "NOT FOUND", detail="only other states' datasets found"); return []
    if prefer:
        pc = [z for z in c if any(p.lower() in z[1].lower() for p in prefer)]
        if not pc and strict:
            register(name, f"CKAN search '{q}'", "NOT FOUND", detail=f"no dataset title mentions {prefer}; candidates were other states: {[t[:60] for _, t, _ in c][:6]}")
            note(f"{name}: no dataset for {prefer} (only other states found) -> skipped, set the URL variable instead"); return []
        c = pc or c
    best = {}
    for z in c:   # newest resource per dataset title
        if z[1] not in best or (z[2].get("last_modified") or "") > (best[z[1]][2].get("last_modified") or ""): best[z[1]] = z
    pick_ = sorted(best.values(), key=lambda z: z[2].get("last_modified") or "", reverse=True)
    if multi and len(pick_) > C.MAX_RES_FILES: note(f"{name}: {len(pick_)} datasets, using newest {C.MAX_RES_FILES}")
    pick_ = pick_[:C.MAX_RES_FILES] if multi else pick_[:1]
    out = []
    for i, (b, t, x) in enumerate(pick_):
        note(f"{name} using: {t}")
        try: out.append(dl([f"{b}/en/datastore/dump/{x['id']}?bom=True", x.get("url")], f"{name}_{i}.csv" if multi else f"{name}.csv", f"{name}: {t}"))
        except Exception as e: note(f"{name}: {e}")
    return out


_ENC = {}


def enc_of(path):
    """FIX: some state files are not UTF-8 (e.g. Maharashtra, Telangana). Detect once per file."""
    if path in _ENC: return _ENC[path]
    e = "utf-8-sig"
    try:
        with open(path, "rb") as f:
            while True:
                b = f.read(8 << 20)
                if not b: break
                b.decode("utf-8", errors="strict") if len(b) < (8 << 20) else b[:-4].decode("utf-8", errors="strict")
    except UnicodeDecodeError:
        e = "latin-1"; note(f"{os.path.basename(path)}: not UTF-8, read as latin-1")
    _ENC[path] = e; return e


def read_head(path):
    return pd.read_csv(path, nrows=0, encoding=enc_of(path)).columns.tolist()
