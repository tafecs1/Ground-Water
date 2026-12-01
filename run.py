"""Entry point (GitHub Actions or local):  python run.py
Order follows the brief: 1 validate/load groundwater -> 2 registry & coverage -> 3 rainfall/reservoir/extraction
-> 4 satellite -> 5 fallback/early warning -> 6 analytics/risk/back-test -> 7 dashboard tabs, files, reports -> 8 Google Sheet."""
import sys, time, traceback
import pandas as pd
from gw import config as C
from gw.common import note, register
from gw.sheets import Book
from gw import auth, core, registry, supporting, exports, reports

ORDER = ["README", "D1_Tehsil_Latest", "D2_Tehsil_Month", "D3_Stations", "D4_District_Coverage", "0a_Definitions",
         "40_Coverage_Summary", "41_Station_Registry", "42_Coverage_District", "43_Coverage_Tehsil", "44_Field_Verification",
         "1_Status_Latest", "3.1_Month_x_Year", "3.2_MoM", "3.3_YTD", "4_YoY_Monthly", "13_Station_Trends", "Stations"]


def main():
    t0 = time.time(); ctx = {}
    note(f"Run start | states={C.STATES} | start year={C.START_YEAR} | today={C.TODAY} | offline={C.OFFLINE} | local_only={C.LOCAL_ONLY}")
    info = None if C.OFFLINE else auth.service_account_info()
    gc = None
    if not C.LOCAL_ONLY:
        if not info or not C.SHEET_ID: raise SystemExit("Missing GCP_SA_KEY or GW_SHEET_ID secret (or set GW_LOCAL_ONLY=1 to write files only)")
        gc = auth.sheets_client(info)
        gc.open_by_key(C.SHEET_ID)    # fail fast if the sheet is not shared with the service account
    ctx["EE_OK"] = auth.init_ee(info) if (C.USE_SATELLITE and info) else False
    book = Book(gc, C.SHEET_ID)

    # 1. groundwater (validated load) + tehsil tables
    core.run(ctx)
    # 2. registry & coverage
    registry.build(ctx)
    book.put("40_Coverage_Summary", ctx["cov_summary"]); book.put("41_Station_Registry", ctx["registry"], colour=["class_code"])
    book.put("42_Coverage_District", ctx["cov_district"]); book.put("43_Coverage_Tehsil", ctx["cov_unit"]); book.put("44_Field_Verification", ctx["field_list"])
    book.put("1_Status_Latest", ctx["st"], colour=["rag_yoy", "indicator"]); book.put("3.1_Month_x_Year", ctx["w"]); book.put("3.2_MoM", ctx["mom"])
    book.put("3.3_YTD", ctx["ytd"]); book.put("4_YoY_Monthly", ctx["yoy"], colour=["rag_yoy"]); book.put("Stations", ctx["sta"])
    book.put("13_Station_Trends", ctx["stt"].reset_index())
    # 3. rainfall / reservoir / extraction (each failure is logged, run continues)
    supporting.run(ctx, book)
    # 4. satellite
    if ctx["EE_OK"]:
        try:
            from gw import satellite; satellite.run(ctx, book)
        except Exception as ex: note(f"[satellite] SKIPPED: {str(ex)[:300]}"); register("Satellite module", "", "ERROR", detail=ex)
    # 5. fallback / early warning
    if C.RUN_FALLBACK:
        try:
            from gw import fallback; fallback.run(ctx, book)
        except AssertionError: raise
        except Exception as ex: note(f"[fallback] FAILED: {str(ex)[:300]}"); traceback.print_exc()
    # 6. analytics
    if C.RUN_ANALYTICS:
        try:
            from gw import analytics; analytics.run(ctx, book)
        except Exception as ex: note(f"[analytics] FAILED: {str(ex)[:300]}"); traceback.print_exc()
    # 7. dashboard tabs + files + reports
    exports.readme(ctx, book); exports.dashboard_tabs(ctx, book); exports.actual_vs_estimated(ctx, book)
    note(f"Processing finished in {time.time() - t0:.0f}s")
    exports.files(ctx, book)
    try: note(f"District reports written to {reports.write_all()}")
    except Exception as ex: note(f"[reports] skipped: {ex}")
    book.put("9_Run_Log", pd.DataFrame({"Run log": __import__('gw.common', fromlist=['LOG']).LOG}))
    # 8. Google Sheet (written last, so a failed run never leaves a half-updated sheet)
    book.flush(order=ORDER)
    note(f"DONE in {time.time() - t0:.0f}s | coverage: " + "; ".join(f"{r.Measure.split(' (')[0]}={r.Stations}" for r in ctx["cov_summary"].head(10).itertuples()))


if __name__ == "__main__":
    try: main()
    except SystemExit: raise
    except Exception:
        traceback.print_exc(); sys.exit(1)
