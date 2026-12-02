"""Output book: every tab is saved as CSV in out/tabs/ and (unless GW_LOCAL_ONLY) written to ONE fixed Google Sheet.
FIX vs Colab: opens the sheet by ID (never creates a new file), clears and rewrites tabs, removes old colour rules,
retries on quota errors, and never writes more cells than the Sheets limit allows."""
import os, re, time, datetime as dt
import numpy as np, pandas as pd
from . import config as C
from .common import note


def _cv(x):
    if isinstance(x, (np.integer,)): return int(x)
    if isinstance(x, (np.floating,)): return float(x)
    if isinstance(x, (np.bool_,)): return bool(x)
    if isinstance(x, (pd.Timestamp, dt.date, dt.datetime)): return str(x.date()) if isinstance(x, pd.Timestamp) and x == x.normalize() else str(x)
    if isinstance(x, (list, tuple, dict, set)): return str(x)
    return x


def to_values(df):
    df = df.copy()
    num_ = df.select_dtypes("number").columns
    df[num_] = df[num_].mask(np.isinf(df[num_].astype(float)))
    for c in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[c]): df[c] = df[c].dt.strftime("%Y-%m-%d")
    df = df.round(2)
    vals = df.astype(object).where(df.notna(), "").values.tolist()
    return [[str(c) for c in df.columns]] + [[_cv(x) for x in row] for row in vals]


class Book:
    PAL = {"Green": (.72, .88, .80), "Good": (.72, .88, .80), "Stable": (.72, .88, .80), "Safe": (.72, .88, .80), "GREEN": (.72, .88, .80),
           "Amber": (1, .9, .6), "Watch": (1, .9, .6), "Semi-critical": (1, .9, .6), "AMBER": (1, .9, .6),
           "Red": (.96, .7, .69), "Low": (.96, .7, .69), "Critical": (.96, .7, .69), "Over-exploited": (.96, .7, .69), "RED": (.96, .7, .69), "CRITICAL": (.85, .45, .45)}

    def __init__(self, gc=None, sheet_id="", write_csv=True):
        self.gc, self.sheet_id, self.sh, self.write_csv = gc, sheet_id, None, write_csv
        self.tabs = {}           # name -> (df, colour)
        self.sheet_skip = set()  # tabs kept as CSV/Excel only
        self.tab_dir = os.path.join(C.OUT_DIR, "tabs"); os.makedirs(self.tab_dir, exist_ok=True)

    def put(self, name, df, colour=(), first=False):
        df = pd.DataFrame(df).copy()
        self.tabs[name] = (df, list(colour))
        if not self.write_csv: return
        safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", name)
        df.to_csv(os.path.join(self.tab_dir, f"{safe}.csv"), index=False)

    # -------------------------------- Google Sheets --------------------------------
    def _retry(self, f, what):
        for att in range(6):
            try: return f()
            except Exception as e:
                if att == 5 or not re.search(r"429|quota|rate|500|502|503|timed out|Connection", str(e), re.I): raise
                wait = 35 * (att + 1); note(f"Sheets busy on '{what}' ({str(e)[:80]}): retry in {wait}s"); time.sleep(wait)

    def flush(self, order=None, log=None):
        if not self.gc or not self.sheet_id:
            note("Google Sheets not written (GW_LOCAL_ONLY or no GW_SHEET_ID). All tabs are in out/tabs/*.csv"); return
        import gspread
        self.sh = self._retry(lambda: self.gc.open_by_key(self.sheet_id), "open")
        names = [n for n in self.tabs if n not in self.sheet_skip]
        if order: names = [n for n in order if n in self.tabs] + [n for n in names if n not in order]
        existing = {ws.title: ws for ws in self._retry(self.sh.worksheets, "list")}
        meta = self._retry(lambda: self.sh.fetch_sheet_metadata({"fields": "sheets(properties(sheetId,title),conditionalFormats)"}), "metadata")
        ncf = {s["properties"]["title"]: len(s.get("conditionalFormats", [])) for s in meta.get("sheets", [])}
        total_cells = 0; skipped = []
        for i, name in enumerate(names):
            df, colour = self.tabs[name]
            ncol = max(df.shape[1], 1)
            est = min(len(df) + 1, max(2, C.MAX_CELLS_PER_TAB // ncol)) * ncol
            if total_cells + est > C.SHEET_CELL_BUDGET:   # NEW: lower-priority tabs go to CSV only
                skipped.append(name)
                if name in existing:
                    self._retry(lambda: existing[name].clear(), f"clear {name}")
                    self._retry(lambda: existing[name].update(values=[["Too large for the Google Sheet in this run: see the CSV in the run's artifact (out/tabs)"]], range_name="A1"), f"note {name}")
                continue
            vals = to_values(df)
            max_rows = max(2, C.MAX_CELLS_PER_TAB // ncol)
            if len(vals) > max_rows:
                note(f"Tab '{name}' has {len(vals) - 1} rows x {ncol} cols: only the first {max_rows - 1} rows written to Sheets (full table in out/tabs)")
                vals = vals[:max_rows]
            total_cells += len(vals) * ncol
            if name in existing:
                ws = existing[name]
                self._retry(lambda: ws.clear(), f"clear {name}")
                self._retry(lambda: ws.resize(rows=max(len(vals), 2), cols=ncol), f"resize {name}")
            else:
                ws = self._retry(lambda: self.sh.add_worksheet(name, rows=max(len(vals), 2), cols=ncol), f"add {name}"); existing[name] = ws
            for j in range(0, len(vals), 5000):
                chunk = vals[j:j + 5000]
                self._retry(lambda: ws.update(values=chunk, range_name=f"A{j + 1}", value_input_option="RAW"), f"write {name}")
            reqs = [{"deleteConditionalFormatRule": {"sheetId": ws.id, "index": 0}} for _ in range(ncf.get(name, 0))]
            reqs.append({"updateSheetProperties": {"properties": {"sheetId": ws.id, "gridProperties": {"frozenRowCount": 1}}, "fields": "gridProperties.frozenRowCount"}})
            for c in colour:
                if c not in df: continue
                ci = list(df.columns).index(c)
                for t, (r_, g_, b_) in self.PAL.items():
                    reqs.append({"addConditionalFormatRule": {"index": 0, "rule": {
                        "ranges": [{"sheetId": ws.id, "startRowIndex": 1, "startColumnIndex": ci, "endColumnIndex": ci + 1}],
                        "booleanRule": {"condition": {"type": "TEXT_EQ", "values": [{"userEnteredValue": t}]},
                                        "format": {"backgroundColor": {"red": r_, "green": g_, "blue": b_}}}}}})
            self._retry(lambda: self.sh.batch_update({"requests": reqs}), f"format {name}")
            print(f"  sheet tab written: {name} ({len(vals) - 1} rows)", flush=True)
            time.sleep(4)
        if "Sheet1" in existing and "Sheet1" not in self.tabs and len(existing) > 1:
            try: self.sh.del_worksheet(existing["Sheet1"])
            except Exception: pass
        if skipped: note(f"Sheet cell budget reached: {len(skipped)} tab(s) kept as CSV only (artifact out/tabs): {', '.join(skipped)}")
        note(f"Google Sheet updated: {len(names) - len(skipped)} tabs, ~{total_cells:,} cells (limit 10,000,000)")
