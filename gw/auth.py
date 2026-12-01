"""Secure authentication for GitHub Actions (no Colab login, no file upload).
The service-account JSON comes from the GitHub secret GCP_SA_KEY (or a local file path in GOOGLE_APPLICATION_CREDENTIALS).
The key is never printed, logged or written to out/."""
import os, json
from . import config as C
from .common import note

SCOPES = ["https://www.googleapis.com/auth/spreadsheets", "https://www.googleapis.com/auth/drive"]


def service_account_info():
    raw = os.environ.get("GCP_SA_KEY", "").strip()
    if raw:
        info = json.loads(raw)
    elif os.environ.get("GOOGLE_APPLICATION_CREDENTIALS") and os.path.exists(os.environ["GOOGLE_APPLICATION_CREDENTIALS"]):
        with open(os.environ["GOOGLE_APPLICATION_CREDENTIALS"]) as f: info = json.load(f)
    else:
        return None
    if info.get("type") != "service_account" or not {"client_email", "private_key", "project_id"} <= set(info):
        raise ValueError("GCP_SA_KEY is not a service-account key (needs type, client_email, private_key, project_id)")
    return info


def sheets_client(info):
    import gspread
    gc = gspread.service_account_from_dict(info, scopes=SCOPES)
    note(f"Google Sheets: authenticated as service account {info['client_email']}")
    return gc


def init_ee(info):
    """True if Earth Engine is ready. Service account must be registered for Earth Engine on the project."""
    try:
        import ee
        cred = ee.ServiceAccountCredentials(info["client_email"], key_data=json.dumps(info))
        ee.Initialize(cred, project=C.EE_PROJECT or info["project_id"], opt_url="https://earthengine-highvolume.googleapis.com")
        ee.Number(1).getInfo()
        note(f"Earth Engine ready (project {C.EE_PROJECT or info['project_id']})"); return True
    except Exception as e:
        m = str(e)[:250]; note(f"Earth Engine unavailable -> satellite skipped: {m}")
        if "not registered" in m.lower() or "permission" in m.lower() or "403" in m:
            note("  -> Register the Cloud project for Earth Engine (non-commercial) and give the service account 'Earth Engine Resource Viewer' + 'Service Usage Consumer'.")
        return False
