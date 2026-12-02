# Groundwater Intelligence (India, tehsil level)

This repo runs the groundwater pipeline from your three Colab cells (main, fallback, analytics) on **GitHub Actions** every Monday. Each run writes the results to **one fixed Google Sheet**, so a Looker Studio dashboard can stay connected to it.

The Colab logic is kept. The changes below fix the bugs found in the audit and add the coverage system from your master brief.

---

## 1. What changed from the Colab version

| Area | Colab problem | Now |
|---|---|---|
| Login | `google.colab` login + key upload, so it cannot run on GitHub | Service-account key read from a GitHub **secret**. It is never printed or saved. |
| Google Sheet | A new spreadsheet every run (and a service account usually can't create one) | Opens **your** sheet by ID, clears and rewrites each tab, removes old colour rules, retries on quota errors, and writes the Sheet **last** |
| Rainfall | Required `state_name/actual/normal`, so the file was always skipped | Maps `state, district, date, daily actual, daily normal, daily departure per, daily category`. Normal is summed only on days that have an actual value. A month needs at least 80% of its days. |
| Reservoir | Name column matched "Reservoir Level"; capacity was required | Each column role is mapped explicitly. A new **level-only** mode compares the current level with the same time of year in earlier years. |
| Hotspots | The `already_deep` flag was matched by row number after sorting, so each tehsil got another tehsil's value | Joined on state/district/tehsil |
| YTD | Run crashed whenever the latest month was January | YTD is skipped with a note |
| Column mapping | "Depth of Well" could be read as the water level; no check on manual files | Wider exclusion rules plus `validate_mapping` on every manual file |
| Dates | Day-first or month-first guessed per chunk | Decided once per file from a sample |
| Stations without a tehsil | Silently dropped | Kept in the registry |
| Trend | Line fit through tehsil medians of whichever wells reported | **Per-well Sen's slope + Mann-Kendall test**, tehsil = median of well slopes. The old method is kept as a column and checked. |
| CGWB categories | Safe was < 70% | Safe ≤ 70% (CGWB definition) |
| Satellite timing | Window ended *today* while groundwater ended at the latest month | Window ends at the latest groundwater month |
| **New: registry** | none | All stations, each with its own reporting schedule and a class A / A2 / B / C / D / E / F, plus field-verification reasons |
| **New: outputs** | Google Sheet only | CSV for every tab, Excel workbook, GeoJSON, charts, district reports, source register, transformation log |

### Missing-data classes

| Class | Meaning |
|---|---|
| **A** | Actual reading in the latest usable month |
| **A2** | Not scheduled that month (a quarterly CGWB-type well that is up to date). This is not "missing". |
| **B** | Missed a scheduled reading; last reading is 12 months old or less |
| **C** | Historical readings only (nothing for more than 12 months) |
| **D** | No usable reading ever |
| **E** | Inactive. Set **only** from `config/verified_inactive.csv` (an official list), never inferred from missing data. |
| **F** | Conflicting duplicate code (same code, coordinates more than 1 km apart or different districts) |

---

## 2. One-time setup (about 30 minutes)

Do the steps in order. Each step can be checked before you move on.

### Step 1: Google Cloud project and service account
1. Go to https://console.cloud.google.com and create a project, e.g. `groundwater-intelligence`. You can also reuse your Agri/Weather project if you prefer one key.
2. **APIs & Services → Library**: enable **Google Sheets API**, **Google Drive API** and **Google Earth Engine API**.
3. **IAM & Admin → Service Accounts → Create**, e.g. name `gw-runner`.
4. Give it these roles: **Earth Engine Resource Viewer** and **Service Usage Consumer**.
5. Open the service account → **Keys → Add key → JSON**. A file downloads. Keep it private and **never commit it to GitHub**.
6. Register the project for Earth Engine as **non-commercial**: https://code.earthengine.google.com/register

### Step 2: The Google Sheet
1. In your own Google Drive, create an empty sheet, e.g. `India_Groundwater_Watch`.
2. Click **Share** and add the service account's email (`gw-runner@<project>.iam.gserviceaccount.com`) as **Editor**.
3. Copy the sheet ID from the URL: `https://docs.google.com/spreadsheets/d/`**`THIS_PART`**`/edit`

### Step 3: GitHub repository
1. Create a repo, e.g. `tafecs1/groundwater-intelligence`. It can be public; no keys are stored in it.
2. Upload every file from this folder, keeping the folder structure. The `.github/workflows/groundwater.yml` file must be included. You can use **Add file → Upload files** on the website or:
   ```bash
   git init && git add . && git commit -m "Groundwater pipeline"
   git branch -M main
   git remote add origin https://github.com/tafecs1/groundwater-intelligence.git
   git push -u origin main
   ```

### Step 4: Secrets and variables
Go to the repo's **Settings → Secrets and variables → Actions**.

**Secrets** tab, then **New repository secret**:

| Name | Value |
|---|---|
| `GCP_SA_KEY` | Open the JSON key file in a text editor and paste the **whole** content |
| `GW_SHEET_ID` | The sheet ID from Step 2 |

**Variables** tab (optional; the defaults work):

| Name | Example | Purpose |
|---|---|---|
| `GW_STATES` | `Tamil Nadu` → later `ALL` | Which states to run |
| `GW_USE_SATELLITE` | `1` | `0` turns off Earth Engine |
| `GW_RAIN_URL` | direct CSV link | Use your known rainfall file instead of auto-search |
| `GW_RESERVOIR_URL` | direct CSV link | Same for reservoirs |
| `GW_EXTRACTION_URL` | direct CSV link | CGWB extraction-stage file |
| `GW_INDIAWRIS_URL` | direct CSV link | India-WRIS telemetry (DWLR) export |
| `GW_COLMAP` | `{"value":"Data Value","date":"Data Acquisition Time"}` | Force groundwater column names if auto-mapping fails |
| `GW_RES_COLMAP` / `GW_RAIN_COLMAP` | same JSON idea | Force reservoir / rainfall columns |
| `GW_RES_RELEVANCE` | `{"Coimbatore":["Aliyar"]}` | Score a reservoir only for districts it actually supplies |
| `GW_FILES` | `Tamil Nadu=https://...csv` | Override the groundwater file per state |

### Step 5: First run (Tamil Nadu, no satellite)
1. Open **Actions → Groundwater Intelligence → Run workflow**.
2. Set `states` = `Tamil Nadu` and `satellite` = `0`, then click **Run**.
3. When it finishes (green tick):
   - The **log** shows the column mapping for each file, "Latest usable month", the registry counts and the calculation check (should be PASS).
   - The **Google Sheet** now has the `README`, `D1…D4`, `40…44` and the original tabs.
   - At the bottom of the run page, **Artifacts → groundwater-outputs-N** contains the CSVs, Excel workbook, GeoJSON, charts and district reports.
4. If a source failed, open tab **99_Source_Register**. It shows the URL, the error and the actual columns found.

### Step 6: Turn on satellite, then all India
- Run again with `satellite` = `1`. Look for "Earth Engine ready" in the log.
- Set the variable `GW_STATES` = `ALL` once Tamil Nadu looks right.
- After that, the schedule runs every **Monday 06:00 IST** automatically.

---

## 3. Dashboard (Looker Studio)

1. Go to https://lookerstudio.google.com → **Create → Data source → Google Sheets** → pick your sheet.
2. Add these tabs as separate data sources:
   - **D1_Tehsil_Latest**: one row per tehsil (status, warning, risk, confidence, coverage, lat/lon). Use it for scorecards, tables and the map.
   - **D2_Tehsil_Month**: monthly time series. Set `month` as a Date for time charts.
   - **D3_Stations**: one row per well with lat/lon and its A–F class, for a station map.
   - **D4_District_Coverage**: coverage by district.
3. For maps, combine `latitude` and `longitude` into a *Geo → Latitude, Longitude* field.
4. To join with your Agri, Weather and Crop sheets, use **`geo_key`** = normalised `state|district|tehsil`. The other repos must build the same key with the same `nz()` rule (lower case, letters and digits only, words like "taluk" or "district" removed).

---

## 4. Outputs and where to find them (brief Part 9)

| # | Output | Where |
|---|---|---|
| 1 | Updated observations dataset | `out/observations_station_month.csv.gz` (labelled OBSERVED) |
| 2 | Master registry of all stations | `41_Station_Registry`, `out/station_registry.csv` |
| 3–5 | Station / district / tehsil coverage | `41`, `42_Coverage_District`, `43_Coverage_Tehsil`, `40_Coverage_Summary` |
| 6 | Missing-data classification | `class_code` / `missing_data_class` in the registry |
| 7 | Actual vs imputed vs predicted | `19b_Actual_vs_Estimate_vs_Prediction` |
| 8 | Data-quality report | `21_DQ_Summary`, `22_DQ_Station_Flags`, `24_Calc_Validation` |
| 9 | Trend analysis | `1_Status_Latest`, `13_Station_Trends`, `3.x`, `4_YoY_Monthly` |
| 10 | Risk assessment | `20_Ranked_Taluks`, `12_Early_Warning`, `25_Management_Lists`, `26_Hotspots` |
| 11 | Model performance | `29_BackTest_Summary`, `30`, `31` (MAE, RMSE, precision, recall, F1 vs persistence baseline) |
| 12 | Forecast report | `14_Forecast_1_3m` (6/12-month = "Insufficient data") |
| 13 | Field-verification list | `44_Field_Verification` |
| 14 | Transformation documentation | `98_Transformations` |
| 15 | Dataset source register | `99_Source_Register` |
| 16–17 | Heatmap and risk charts | `out/charts/*.png` |
| 18–20 | Excel, CSV, GeoJSON | `out/Groundwater_Workbook.xlsx`, `out/tabs/*.csv`, `out/*.geojson` |
| Reports | District / tehsil / station | `out/reports/*.md`, or locally: `python -m gw.reports --district "Coimbatore" --tehsil "Pollachi"` |

---

## 5. Testing on your own computer (optional)
```bash
pip install -r requirements.txt
python tests/make_fixtures.py     # SYNTHETIC test files only
pytest -q                         # 9 tests incl. a full offline run
# real run, files only (no Google Sheet):
GW_LOCAL_ONLY=1 GW_USE_SATELLITE=0 python run.py
```

## 6. All-India runs
- Every manual groundwater-level dataset on NWDP is used: the national CGWB dataset (one file per state and period) plus each state department's datasets. Files ending before 2021 are skipped.
- Each state is processed on its own, with **its own latest usable month** (column `latest_month`; tab `40b_Coverage_By_State`), then the results are merged into one national ranking.
- Telemetry (recorder) files: up to `GW_MAX_TEL_FILES_PER_STATE` (default 2) per state, smaller resolutions first.

## 7. Honest limits
- **The station count depends on `GW_STATES`.** Tamil Nadu mode only counts Tamil Nadu wells. Quote all-India numbers only from an `ALL` run.
- **Retrieval sources.** The code retrieves from NWDP (manual + telemetry), India-WRIS links you provide, IMD rainfall, CWC/India-WRIS reservoir and CGWB extraction files. State groundwater portals without a CSV/API are **not** scraped. Add their files through `GW_FILES` when you have them.
- **Indian government portals may be slow or block GitHub's US servers.** If downloads fail, the source register shows the error, last week's cached copy is used if one exists, and the run continues.
- **Risk score weights and thresholds are provisional.** Only the groundwater forecast part is back-tested. Random Forest / XGBoost were not added: they should be tried only if they beat the seasonal and persistence baselines in `29_BackTest_Summary`.
- **Water level is not storage, extraction or recharge.** Water supply and demand are not covered (no open source).
- **Tehsil names come from the source file**, not from boundary polygons. Adding LGD codes would make cross-repo joins exact.
