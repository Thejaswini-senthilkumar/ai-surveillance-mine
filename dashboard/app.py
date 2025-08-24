from __future__ import annotations
import os, time
from pathlib import Path
import pandas as pd
import streamlit as st

# ----------------- Page config -----------------
st.set_page_config(page_title="AI Surveillance Dashboard", layout="wide")

# Resolve paths relative to repo root
BASE = Path(__file__).resolve().parent.parent
ALERTS_CSV = BASE / "data" / "alerts" / "alerts.csv"

def _abs_path(p: str) -> str:
    """Return absolute path for files saved as relative in CSV."""
    if not p or str(p).lower() == "nan":
        return ""
    p = str(p).replace("\\", "/")
    if os.path.isabs(p):
        return p
    return str((BASE / p).resolve())
# ----------------- Sidebar -----------------
# --- Sidebar ---
st.sidebar.title("Controls")
refresh_sec = st.sidebar.number_input("Auto-refresh (sec)", min_value=0, max_value=60, value=5)
st.sidebar.caption("Set to 0 to disable auto-refresh")

SUP_PWD = os.environ.get("SUPERVISOR_PWD", "admin123")
pwd_input = st.sidebar.text_input("Supervisor key (to view screenshots)", type="password")
SHOW_IMAGES = (pwd_input == SUP_PWD)   # <- only show screenshots if key is correct


# Simple timer-based rerun (new Streamlit API)
if refresh_sec > 0:
    last = st.session_state.get("_last_refresh_ts", 0.0)
    if time.time() - last >= refresh_sec:
        st.session_state["_last_refresh_ts"] = time.time()
        st.rerun()

st.title("🔎 AI-Powered Surveillance – Alerts")

# Keep images sane on screen
st.markdown("""
<style>
img, .stImage img { max-width: 720px; width: 100%; height: auto; }
.st-emotion-cache-1kyxreq { padding-top: .3rem; }
</style>
""", unsafe_allow_html=True)


# ----------------- Data load -----------------
if not ALERTS_CSV.exists():
    st.info("No alerts yet. Run the detector to generate alerts.")
    st.stop()

def load_alerts(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)

    # ensure optional columns exist
    if "crop_path" not in df.columns:
        df["crop_path"] = ""

    # sanitize and convert to absolute paths
    for c in ["redacted_path", "evidence_path", "crop_path"]:
        if c in df.columns:
            df[c] = df[c].fillna("").astype(str).map(_abs_path)

    return df


df = load_alerts(ALERTS_CSV)
if df.empty:
    st.info("alerts.csv exists but has no rows yet.")
    st.stop()

# ----------------- Filters -----------------
left, mid, right = st.columns([1,1,2])
with left:
    cams = ["All"] + sorted(df["camera"].dropna().unique().tolist())
    cam = st.selectbox("Camera", cams, index=0)
with mid:
    types = ["All"] + sorted(df["type"].dropna().unique().tolist())
    atype = st.selectbox("Anomaly Type", types, index=0)
with right:
    last_n = st.slider("Show last N alerts", 5, 100, 24)

fdf = df.copy()
if cam != "All":
    fdf = fdf[fdf["camera"] == cam]
if atype != "All":
    fdf = fdf[fdf["type"] == atype]
fdf = fdf.tail(last_n)

# ----------------- KPIs -----------------
k1, k2, k3, k4 = st.columns(4)
k1.metric("Total alerts", len(df))
k2.metric("Cameras", df["camera"].nunique())
k3.metric("Types", df["type"].nunique())
k4.metric("Last event", df.iloc[-1]["ts"] if len(df) else "—")

with st.expander("Counts by type", expanded=False):
    st.dataframe(df.groupby("type", dropna=False).size().rename("count"))

# ----------------- Table -----------------
st.subheader("Events")
st.dataframe(
    fdf[["ts","camera","type","track_id","frame_idx"]].sort_values("ts"),
    use_container_width=True,
    hide_index=True,
)

# ----------------- Gallery -----------------
st.markdown("---")
st.subheader("Screenshots")

if not SHOW_IMAGES:
    st.info("Enter the supervisor key in the sidebar to view screenshots.")
else:
    colL, colR = st.columns(2)

    with colL:
        st.markdown("**Redacted Preview**")
        for _, r in fdf.iloc[::-1].iterrows():  # newest first
            rp = r.get("redacted_path", "")
            cap = f'{r["ts"]} | {r["camera"]} | {r["type"]}'
            if rp and Path(rp).exists():
                st.image(rp, caption=cap, use_container_width=True)
            else:
                if rp:
                    st.caption(f"Missing redacted file: {rp}")

    with colR:
        st.markdown("**Subject crop**")
        for _, r in fdf.iloc[::-1].iterrows():
            cp = r.get("crop_path", "")
            if cp and cp.lower() != "nan" and Path(cp).exists():
                st.image(cp, width=180)

# ----------------- Download -----------------
st.markdown("---")
st.download_button(
    "Download alerts.csv",
    data=df.to_csv(index=False).encode("utf-8"),
    file_name="alerts.csv",
    mime="text/csv",
)
