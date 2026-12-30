"""
Smart Forest Fire Detection & Early Warning System — HCI-Focused Live Dashboard
BS Software Engineering (7th Semester) | Fatima Jinnah Women University

HCI Principles Applied:
  - Visibility of System Status (live connection badge, freshness timer, LED state)
  - Recognition over Recall (inline Normal/Elevated/Alert badges on every sensor)
  - Visual Hierarchy & Gestalt Grouping (Hero Risk Gauge + grouped sensor cards)
  - Progressive Disclosure (clean tabs: Trends, Location & Alerts, Data & Model)
  - Color-Blind Safe & WCAG AA Contrast (icon + label + score, soft tinted cards)
  - Error Prevention & User Control (guided setup, instant Demo toggle, manual refresh)
"""
import os
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
import numpy as np
import pandas as pd
import requests
import altair as alt
import streamlit as st
from nosql_store import NoSQLStore

# Auto-load local dashboard/.env if present (keeps ThingSpeak ID & MongoDB URI ready)
_env_file = Path(__file__).resolve().parent / ".env"
if _env_file.exists():
    for _line in _env_file.read_text(encoding="utf-8").splitlines():
        if "=" in _line and not _line.strip().startswith("#"):
            _k, _v = _line.split("=", 1)
            os.environ.setdefault(_k.strip(), _v.strip())

_logo_path = Path(__file__).resolve().parent / "logo.svg"

st.set_page_config(
    page_title="CanopyWatch — Smart Forest Fire Early Warning System",
    page_icon=str(_logo_path),
    layout="wide",
    initial_sidebar_state="expanded",
)

# Shared SVG brand mark (CanopyWatch)
LOGO_SVG = '<svg width="32" height="32" viewBox="0 0 32 32" fill="none" xmlns="http://www.w3.org/2000/svg" aria-label="CanopyWatch logo" style="flex-shrink:0;"><rect width="32" height="32" rx="7" fill="#1c1c1c"/><path d="M16 6L9 16.5H13.5L10.5 23.5H21.5L18.5 16.5H23L16 6Z" fill="#3ecf8e"/><circle cx="24" cy="8" r="2.2" fill="#3ecf8e"/></svg>'

# -------------------- SUPABASE-INSPIRED DESIGN SYSTEM --------------------
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&display=swap');

  :root {
    --cw-primary: #3ecf8e;
    --cw-primary-deep: #24b47e;
    --cw-canvas: #ffffff;
    --cw-canvas-soft: #fafafa;
    --cw-canvas-night: #1c1c1c;
    --cw-canvas-night-soft: #202020;
    --cw-hairline: #dfdfdf;
    --cw-hairline-strong: #c7c7c7;
    --cw-hairline-cool: #ededed;
    --cw-ink: #171717;
    --cw-ink-mute: #707070;
    --cw-ink-mute-2: #9a9a9a;
    --cw-mono: ui-monospace, Menlo, Monaco, Consolas, monospace;
  }

  html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    color: var(--cw-ink);
  }
  .stApp {
    background-color: var(--cw-canvas);
    color: var(--cw-ink);
  }
  .block-container {
    padding-top: 1.5rem;
    padding-bottom: 2.5rem;
    max-width: 1280px;
  }
  section[data-testid="stSidebar"] {
    background-color: var(--cw-canvas-soft);
    border-right: 1px solid var(--cw-hairline-cool);
  }

  /* Buttons: tight 6px radius, emerald primary with near-black ink */
  .stButton > button, .stDownloadButton > button {
    border-radius: 6px !important;
    font-weight: 500 !important;
    font-size: 14px !important;
    border: 1px solid var(--cw-hairline-strong) !important;
    background-color: var(--cw-canvas) !important;
    color: var(--cw-ink) !important;
    transition: border-color 0.15s ease, background-color 0.15s ease;
  }
  .stButton > button:hover, .stDownloadButton > button:hover {
    border-color: var(--cw-ink) !important;
    background-color: var(--cw-canvas-soft) !important;
  }
  .stButton > button[kind="primary"] {
    background-color: var(--cw-primary) !important;
    border-color: var(--cw-primary) !important;
    color: var(--cw-ink) !important;
  }
  .stButton > button[kind="primary"]:hover {
    background-color: var(--cw-primary-deep) !important;
    border-color: var(--cw-primary-deep) !important;
    color: var(--cw-ink) !important;
  }

  /* Header bar */
  .top-bar {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 14px;
    background: var(--cw-canvas);
    border: 1px solid var(--cw-hairline);
    border-radius: 12px;
    padding: 16px 20px;
    margin-bottom: 18px;
    box-shadow: 0 1px 3px rgba(0, 0, 0, 0.06);
  }
  .brand-lockup {
    display: flex;
    align-items: center;
    gap: 12px;
  }
  .top-title {
    font-size: 20px;
    font-weight: 500;
    letter-spacing: -0.02em;
    color: var(--cw-ink);
    margin: 0;
    line-height: 1.2;
  }
  .top-title .accent {
    color: var(--cw-primary-deep);
  }
  .top-sub {
    font-size: 13px;
    color: var(--cw-ink-mute);
    margin-top: 2px;
    font-family: var(--cw-mono);
  }
  .status-pills {
    display: flex;
    align-items: center;
    gap: 8px;
    flex-wrap: wrap;
  }
  .pill {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    font-size: 12px;
    font-weight: 500;
    padding: 4px 10px;
    border-radius: 9999px;
    border: 1px solid var(--cw-hairline);
    background: var(--cw-canvas-soft);
    color: var(--cw-ink);
  }
  .pill-live {
    background: rgba(62, 207, 142, 0.14);
    color: var(--cw-ink);
    border-color: rgba(62, 207, 142, 0.45);
  }
  .pill-demo {
    background: var(--cw-canvas-soft);
    color: var(--cw-ink);
    border-color: var(--cw-hairline);
  }
  .dot {
    width: 7px; height: 7px; border-radius: 50%; display: inline-block;
  }
  .dot-live { background: var(--cw-primary); }
  .dot-demo { background: var(--cw-ink-mute); }

  /* Cards */
  .card {
    background: var(--cw-canvas);
    border: 1px solid var(--cw-hairline);
    border-radius: 12px;
    padding: 20px 22px;
    box-shadow: 0 1px 3px rgba(0, 0, 0, 0.06);
    height: 100%;
  }
  .card-title {
    font-size: 12px;
    font-weight: 500;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--cw-ink-mute);
    margin-bottom: 10px;
  }
  .sensor-card {
    background: var(--cw-canvas);
    border: 1px solid var(--cw-hairline);
    border-radius: 12px;
    padding: 15px 16px;
    margin-bottom: 12px;
    height: 132px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    box-shadow: 0 1px 3px rgba(0, 0, 0, 0.05);
    transition: border-color 0.15s ease;
  }
  .sensor-card:hover {
    border-color: var(--cw-hairline-strong);
  }
  .sensor-head {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 8px;
    margin-bottom: 8px;
  }
  .sensor-label {
    font-size: 12.5px;
    font-weight: 500;
    color: var(--cw-ink-mute);
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }
  .sensor-val {
    font-family: var(--cw-mono);
    font-size: 26px;
    font-weight: 500;
    letter-spacing: -0.02em;
    color: var(--cw-ink);
    line-height: 1.15;
    font-variant-numeric: tabular-nums;
  }
  .sensor-unit {
    font-family: var(--cw-mono);
    font-size: 13px;
    font-weight: 400;
    color: var(--cw-ink-mute);
    margin-left: 3px;
  }
  .sensor-foot {
    font-size: 12px;
    color: var(--cw-ink-mute-2);
    margin-top: 6px;
  }
  .badge {
    font-size: 11px;
    font-weight: 500;
    padding: 2px 8px;
    border-radius: 9999px;
    border: 1px solid transparent;
  }
  .b-ok   { background: rgba(62, 207, 142, 0.14); color: #171717; border-color: rgba(62, 207, 142, 0.4); }
  .b-warn { background: #FFFBEB; color: #92400E; border-color: #FDE68A; }
  .b-high { background: #FFF7ED; color: #9A3412; border-color: #FED7AA; }
  .b-crit { background: #FEF2F2; color: #991B1B; border-color: #FECACA; }

  /* Dark-night inverted action & spec panels (Supabase canvas-night) */
  .action-box {
    background: var(--cw-canvas-night);
    color: #ffffff;
    border-radius: 8px;
    padding: 13px 15px;
    margin-top: 12px;
    font-size: 13px;
    line-height: 1.5;
    border-left: 3px solid var(--cw-primary);
  }
  .night-panel {
    background: var(--cw-canvas-night);
    color: #ffffff;
    border: 1px solid #2e2e2e;
    border-radius: 12px;
    padding: 20px 22px;
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.08);
  }
  .night-panel .night-label {
    font-size: 12px;
    font-weight: 500;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--cw-primary);
    margin-bottom: 6px;
  }
  .night-panel code {
    font-family: var(--cw-mono);
    background: var(--cw-canvas-night-soft);
    color: #ededed;
    padding: 2px 6px;
    border-radius: 4px;
    font-size: 12px;
  }

  /* Tabs styling */
  .stTabs [data-baseweb="tab-list"] {
    gap: 8px;
    border-bottom: 1px solid var(--cw-hairline-cool);
  }
  .stTabs [data-baseweb="tab"] {
    padding: 10px 16px;
    font-weight: 500;
    font-size: 14px;
    color: var(--cw-ink-mute);
  }
  .stTabs [aria-selected="true"] {
    color: var(--cw-ink);
  }
</style>
""", unsafe_allow_html=True)


# -------------------- SIDEBAR (CLEAN & GROUPED) --------------------
with st.sidebar:
    st.markdown(
        f'<div style="display:flex;align-items:center;gap:10px;margin-bottom:4px;">'
        f'{LOGO_SVG}'
        f'<div>'
        f'<div style="font-size:16px;font-weight:500;letter-spacing:-0.02em;color:#171717;line-height:1.15;">'
        f'Canopy<span style="color:#24b47e;">Watch</span>'
        f'</div>'
        f'<div style="font-size:11px;color:#707070;">Telemetry &amp; Alert Controls</div>'
        f'</div>'
        f'</div>',
        unsafe_allow_html=True,
    )
    st.caption("Configure your ESP32 cloud feed and phone alerts.")

    default_cid = os.environ.get("THINGSPEAK_CHANNEL_ID", "")
    default_rkey = os.environ.get("THINGSPEAK_READ_KEY", "")
    default_mongo = os.environ.get("MONGODB_URI", "")
    try:
        default_cid = default_cid or st.secrets.get("THINGSPEAK_CHANNEL_ID", "")
        default_rkey = default_rkey or st.secrets.get("THINGSPEAK_READ_KEY", "")
        default_mongo = default_mongo or st.secrets.get("MONGODB_URI", "")
    except Exception:
        pass

    source = st.segmented_control(
        "Data Source",
        options=["Live ThingSpeak", "Demo Preview"],
        default="Live ThingSpeak" if default_cid else "Demo Preview",
    )

    if source == "Live ThingSpeak":
        channel_id = st.text_input("ThingSpeak Channel ID", value=default_cid, placeholder="e.g. 2849102")
        read_key = st.text_input("Read API Key (optional if public)", value=default_rkey, type="password")
    else:
        channel_id, read_key = "", ""

    st.divider()
    st.markdown("#### Refresh & Window")
    n_points = st.slider("History window (readings)", 20, 150, 60, step=10)
    c_ref1, c_ref2 = st.columns(2)
    with c_ref1:
        auto_refresh = st.toggle("Auto (20s)", value=False)
    with c_ref2:
        if st.button("Refresh", icon=":material/refresh:", width="stretch"):
            st.cache_data.clear()
            st.rerun()

    st.divider()
    st.markdown("#### Node & Push Alerts")
    node_name = st.text_input("Node Name", value="Margalla Node 1")
    ntfy_topic = st.text_input("ntfy Topic", value="fjwu-margalla-fire-854255")
    col_lat, col_lon = st.columns(2)
    with col_lat:
        node_lat = st.number_input("Lat", value=33.7400, format="%.4f")
    with col_lon:
        node_lon = st.number_input("Lon", value=73.0300, format="%.4f")

    if st.button("Send Test Phone Alert", icon=":material/notifications_active:", type="primary", width="stretch"):
        if ntfy_topic.strip():
            try:
                r = requests.post(
                    f"https://ntfy.sh/{ntfy_topic.strip()}",
                    data=f"Test alert from {node_name} dashboard at {datetime.now().strftime('%H:%M:%S')}.",
                    headers={
                        "Title": "Margalla Fire Watch - Test Alert",
                        "Priority": "default",
                        "Tags": "fire,white_check_mark",
                    },
                    timeout=10,
                )
                if r.status_code == 200:
                    st.success("Alert delivered to ntfy.")
                else:
                    st.error(f"ntfy error (HTTP {r.status_code}).")
            except Exception as e:
                st.error(f"Network error: {e}")
        else:
            st.warning("Enter an ntfy topic first.")

    st.divider()
    st.markdown("#### :material/database: NoSQL Database")
    mongo_uri = st.text_input(
        "MongoDB URI (optional)",
        value=default_mongo,
        type="password",
        placeholder="Leave blank for local TinyDB NoSQL",
        help="Auto-loaded from dashboard/.env. Clear to use local NoSQL.",
    )
    save_demo = st.checkbox("Also archive Demo readings", value=False)


# -------------------- DATA LOADERS --------------------
@st.cache_data(ttl=15, show_spinner=False)
def fetch_thingspeak(cid: str, rkey: str, results: int) -> pd.DataFrame:
    url = f"https://api.thingspeak.com/channels/{cid}/feeds.json"
    params = {"results": results}
    if rkey:
        params["api_key"] = rkey
    resp = requests.get(url, params=params, timeout=15)
    resp.raise_for_status()
    feeds = resp.json().get("feeds", [])
    if not feeds:
        return pd.DataFrame()

    rows = []
    for f in feeds:
        def num(k):
            try:
                return float(f.get(k)) if f.get(k) not in (None, "") else np.nan
            except ValueError:
                return np.nan

        rows.append({
            "Time": pd.to_datetime(f["created_at"], utc=True).tz_convert("Asia/Karachi").tz_localize(None),
            "Temp": num("field1"),
            "Humidity": num("field2"),
            "Smoke": num("field3"),
            "Flame": int(num("field4") == 1) if not np.isnan(num("field4")) else 0,
            "Rise": num("field5"),
            "MLProb": num("field6"),
            "Score": num("field7"),
            "Level": int(num("field8")) if not np.isnan(num("field8")) else 0,
        })
    return pd.DataFrame(rows).sort_values("Time").reset_index(drop=True)


def make_demo_data(n: int) -> pd.DataFrame:
    now = datetime.now()
    times = [now - timedelta(seconds=20 * (n - 1 - i)) for i in range(n)]
    rng = np.random.default_rng(11)
    t = np.linspace(28.0, 39.5, n) + rng.normal(0, 0.3, n)
    h = np.linspace(52.0, 19.0, n) + rng.normal(0, 0.8, n)
    s = np.clip(np.linspace(15, 580, n) + rng.normal(0, 20, n), 0, 2000)
    r = np.clip(np.gradient(t) * 2.4, 0, 3.0)
    ml = np.clip(np.linspace(0.24, 0.79, n) + rng.normal(0, 0.015, n), 0, 1)
    sc = np.clip(
        0.75 * (20 * np.clip((t - 25) / 20, 0, 1) + 20 * np.clip((60 - h) / 45, 0, 1)
                + 40 * np.clip(s / 1500, 0, 1) + 20 * np.clip(r / 2, 0, 1))
        + 0.25 * (ml * 100),
        0, 100,
    )
    lv = np.where(sc <= 30, 0, np.where(sc <= 60, 1, np.where(sc <= 80, 2, 3)))
    return pd.DataFrame({
        "Time": pd.to_datetime(times),
        "Temp": np.round(t, 1),
        "Humidity": np.round(h, 1),
        "Smoke": np.round(s, 0),
        "Flame": 0,
        "Rise": np.round(r, 2),
        "MLProb": np.round(ml, 2),
        "Score": np.round(sc, 1),
        "Level": lv,
    })


# -------------------- SVG GAUGE HELPER --------------------
def render_gauge_svg(score: float, level: int, color: str, label: str) -> str:
    pct = max(0.0, min(100.0, float(score))) / 100.0
    # Semicircle arc length for r=84 is pi*84 ≈ 263.89
    arc_len = 263.89
    dash = arc_len * pct
    return f"""
    <div style="display:flex;flex-direction:column;align-items:center;padding:4px 0;">
      <svg viewBox="0 0 220 132" width="220" height="132" aria-label="Fire Risk Score Gauge">
        <path d="M 26 112 A 84 84 0 0 1 194 112" fill="none" stroke="#ededed" stroke-width="16" stroke-linecap="round"/>
        <path d="M 26 112 A 84 84 0 0 1 194 112" fill="none" stroke="{color}" stroke-width="16" stroke-linecap="round"
              stroke-dasharray="{dash:.1f} {arc_len:.1f}"/>
        <text x="110" y="92" text-anchor="middle" font-size="38" font-weight="500" font-family="ui-monospace, Menlo, monospace" fill="#171717">{score:.0f}</text>
        <text x="110" y="114" text-anchor="middle" font-size="11" font-weight="500" fill="#707070">OUT OF 100</text>
        <text x="20" y="128" text-anchor="middle" font-size="10" fill="#9a9a9a">0</text>
        <text x="110" y="16" text-anchor="middle" font-size="10" fill="#9a9a9a">50</text>
        <text x="200" y="128" text-anchor="middle" font-size="10" fill="#9a9a9a">100</text>
      </svg>
      <div style="margin-top:2px;font-size:15px;font-weight:700;color:{color};letter-spacing:0.04em;">
        {label} RISK
      </div>
    </div>
    """


def sensor_card_html(label: str, val: str, unit: str, badge_text: str, badge_cls: str, foot: str) -> str:
    return f"""
    <div class="sensor-card">
      <div class="sensor-head">
        <span class="sensor-label">{label}</span>
        <span class="badge {badge_cls}">{badge_text}</span>
      </div>
      <div>
        <span class="sensor-val">{val}</span><span class="sensor-unit">{unit}</span>
      </div>
      <div class="sensor-foot">{foot}</div>
    </div>
    """


# -------------------- LOAD DATA --------------------
is_live = (source == "Live ThingSpeak")
df = pd.DataFrame()
if is_live:
    if not channel_id.strip():
        st.markdown("""
        <div class="card" style="max-width:640px;margin:40px auto;text-align:center;">
          <div style="margin-bottom:8px;color:#2563EB;">
            <svg width="36" height="36" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
              <path d="M4.9 19.1C1 15.2 1 8.8 4.9 4.9"/><path d="M7.8 16.2c-2.3-2.3-2.3-6.1 0-8.5"/>
              <circle cx="12" cy="12" r="2"/><path d="M16.2 7.8c2.3 2.3 2.3 6.1 0 8.5"/>
              <path d="M19.1 4.9C23 8.8 23 15.1 19.1 19"/>
            </svg>
          </div>
          <h3 style="margin:0 0 8px 0;">Connect Your ThingSpeak Channel</h3>
          <p style="color:#475569;font-size:14px;">
            Enter your <b>ThingSpeak Channel ID</b> in the left sidebar to stream live ESP32 readings,
            or switch to <b>Demo Preview</b> to explore the interface right away.
          </p>
        </div>
        """, unsafe_allow_html=True)
        st.stop()
    try:
        df = fetch_thingspeak(channel_id.strip(), read_key.strip(), n_points)
    except Exception as e:
        st.error(f"Could not reach ThingSpeak channel `{channel_id}`. Check the Channel ID, internet connection, or Read API Key.\n\nDetails: {e}")
        st.stop()
    if df.empty:
        st.warning("ThingSpeak channel connected, but no readings have arrived yet. Start Wokwi or power on the ESP32 and wait 20 seconds.")
        st.stop()
else:
    df = make_demo_data(n_points)

# -------------------- NOSQL PERSISTENCE --------------------
store = NoSQLStore(mongo_uri=mongo_uri)
if store.mongo_error:
    st.sidebar.warning(f"MongoDB unreachable ({store.mongo_error[:60]}...). Using local NoSQL.")
if is_live or save_demo:
    store.save_dataframe(df, node_name=node_name, lat=node_lat, lon=node_lon, source=source)
db_stats = store.get_stats()

latest = df.iloc[-1]
score_val = float(latest["Score"]) if pd.notna(latest["Score"]) else 0.0
lvl = int(latest["Level"]) if pd.notna(latest["Level"]) else 0
last_time = latest["Time"]

LEVEL_CFG = {
    0: ("LOW", "#24b47e", "#3ecf8e", "Green LED active. Normal conditions — routine logging every 20s."),
    1: ("MODERATE", "#B45309", "#ffdb13", "Yellow LED active. Elevated fire danger — monitor sensor trends closely."),
    2: ("HIGH", "#C2410C", "#fb923c", "Red LED + beeping buzzer active. Push alert sent via ntfy — verify area."),
    3: ("CRITICAL", "#DC2626", "#f87171", "Red LED + continuous siren active. Repeated urgent alerts sent — dispatch responders immediately."),
}
lvl_label, lvl_color, lvl_border, lvl_action = LEVEL_CFG.get(lvl, LEVEL_CFG[0])

# -------------------- TOP STATUS BAR (Visibility of System Status) --------------------
pill_html = (
    '<span class="pill pill-live"><span class="dot dot-live"></span>LIVE THINGSPEAK</span>'
    if is_live else
    '<span class="pill pill-demo"><span class="dot dot-demo"></span>DEMO PREVIEW</span>'
)
st.markdown(
    f'<div class="top-bar">'
    f'<div class="brand-lockup">{LOGO_SVG}'
    f'<div>'
    f'<div class="top-title">Canopy<span class="accent">Watch</span></div>'
    f'<div style="font-size:13px;color:#707070;margin-top:2px;">Smart Forest Fire Early Warning System</div>'
    f'</div>'
    f'</div>'
    f'<div class="status-pills">'
    f'{pill_html}'
    f'<span class="pill" style="font-family:ui-monospace,Menlo,monospace;">{node_name} &bull; {node_lat:.4f}°N, {node_lon:.4f}°E</span>'
    f'<span class="pill">'
    f'<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    f'<ellipse cx="12" cy="5" rx="9" ry="3"/><path d="M3 5v14a9 3 0 0 0 18 0V5"/><path d="M3 12a9 3 0 0 0 18 0"/>'
    f'</svg>'
    f'NoSQL: {db_stats["readings_count"]} docs'
    f'</span>'
    f'<span class="pill">Updated {last_time.strftime("%d %b, %H:%M:%S")}</span>'
    f'</div>'
    f'</div>',
    unsafe_allow_html=True,
)

# -------------------- HERO ROW: RISK GAUGE + GROUPED SENSOR CARDS --------------------
hero_left, hero_right = st.columns([1.05, 1.95], gap="medium")

with hero_left:
    gauge_svg = render_gauge_svg(score_val, lvl, lvl_color, lvl_label)
    st.markdown(f"""
    <div class="card">
      <div class="card-title">Overall Fire Risk Assessment</div>
      {gauge_svg}
      <div class="action-box" style="border-left-color:{lvl_border};">
        <strong style="color:#3ecf8e;font-weight:500;">Status &amp; Action</strong><br/>{lvl_action}
      </div>
      <div style="display:flex;justify-content:space-between;font-size:11px;font-family:ui-monospace,Menlo,monospace;color:#707070;margin-top:14px;padding-top:10px;border-top:1px solid #ededed;">
        <span>0–30 Low</span><span>31–60 Mod</span><span>61–80 High</span><span>81–100 Crit</span>
      </div>
    </div>
    """, unsafe_allow_html=True)

with hero_right:
    # Recognition over Recall: classify each reading into a clear human status badge
    t_val = float(latest["Temp"]) if pd.notna(latest["Temp"]) else 0.0
    h_val = float(latest["Humidity"]) if pd.notna(latest["Humidity"]) else 0.0
    s_val = float(latest["Smoke"]) if pd.notna(latest["Smoke"]) else 0.0
    r_val = float(latest["Rise"]) if pd.notna(latest["Rise"]) else 0.0
    m_val = float(latest["MLProb"]) * 100.0 if pd.notna(latest["MLProb"]) else 0.0
    f_val = int(latest["Flame"])

    t_b = ("Alert", "b-crit") if t_val > 38 else (("Warm", "b-warn") if t_val > 32 else ("Normal", "b-ok"))
    h_b = ("Very Dry", "b-crit") if h_val < 25 else (("Dry", "b-warn") if h_val < 40 else ("Normal", "b-ok"))
    s_b = ("High Smoke", "b-crit") if s_val > 300 else (("Rising", "b-warn") if s_val > 100 else ("Clean Air", "b-ok"))
    r_b = ("Rapid Rise", "b-high") if r_val > 1.0 else (("Rising", "b-warn") if r_val > 0.3 else ("Stable", "b-ok"))
    m_b = ("High Risk", "b-high") if m_val >= 65 else (("Moderate", "b-warn") if m_val >= 40 else ("Low Risk", "b-ok"))
    f_b = ("FLAME!", "b-crit") if f_val == 1 else ("No Flame", "b-ok")

    r1c1, r1c2, r1c3 = st.columns(3, gap="small")
    with r1c1:
        st.markdown(sensor_card_html("Temperature (DHT22)", f"{t_val:.1f}", "°C", t_b[0], t_b[1], "Threshold: > 38 °C abnormal"), unsafe_allow_html=True)
    with r1c2:
        st.markdown(sensor_card_html("Humidity (DHT22)", f"{h_val:.0f}", "%", h_b[0], h_b[1], "Threshold: < 25% dry danger"), unsafe_allow_html=True)
    with r1c3:
        st.markdown(sensor_card_html("Smoke (MQ-2)", f"+{s_val:.0f}", "raw", s_b[0], s_b[1], "Above clean-air baseline"), unsafe_allow_html=True)

    r2c1, r2c2, r2c3 = st.columns(3, gap="small")
    with r2c1:
        st.markdown(sensor_card_html("Temp Rise Rate", f"+{r_val:.2f}", "°C/min", r_b[0], r_b[1], "1-minute rolling slope"), unsafe_allow_html=True)
    with r2c2:
        st.markdown(sensor_card_html("ML Weather Forecast", f"{m_val:.0f}", "%", m_b[0], m_b[1], "25% weight • Pakistan LR"), unsafe_allow_html=True)
    with r2c3:
        st.markdown(sensor_card_html("Flame Sensor (IR)", "DETECTED" if f_val else "Clear", "", f_b[0], f_b[1], "Forces Critical immediately"), unsafe_allow_html=True)

# -------------------- PROGRESSIVE DISCLOSURE TABS --------------------
tab_trends, tab_loc, tab_data = st.tabs([":material/trending_up: Live Trends", ":material/location_on: Map & Alert Log", ":material/description: Data & ML Info"])

with tab_trends:
    c_left, c_right = st.columns(2, gap="medium")

    with c_left:
        st.markdown("#### Risk Score (0–100) vs ML Forecast (%)")
        risk_long = pd.DataFrame({
            "Time": df["Time"],
            "Final Risk Score": df["Score"],
            "ML Weather Risk (%)": df["MLProb"] * 100.0,
        }).melt("Time", var_name="Metric", value_name="Value")

        base = alt.Chart(risk_long).mark_line(strokeWidth=2.2).encode(
            x=alt.X("Time:T", title="Time"),
            y=alt.Y("Value:Q", title="Score / %", scale=alt.Scale(domain=[0, 100])),
            color=alt.Color("Metric:N", scale=alt.Scale(range=["#171717", "#3ecf8e"]),
                            legend=alt.Legend(orient="top", title=None)),
            tooltip=["Time:T", "Metric:N", alt.Tooltip("Value:Q", format=".1f")],
        )
        rules = alt.Chart(pd.DataFrame({"y": [30, 60, 80], "lbl": ["Moderate (30)", "High (60)", "Critical (80)"]})).mark_rule(
            strokeDash=[4, 4], color="#c7c7c7"
        ).encode(y="y:Q")
        st.altair_chart((base + rules).properties(height=280), use_container_width=True)

    with c_right:
        st.markdown("#### Temperature (°C) & Relative Humidity (%)")
        th_long = df[["Time", "Temp", "Humidity"]].rename(
            columns={"Temp": "Temperature (°C)", "Humidity": "Humidity (%)"}
        ).melt("Time", var_name="Sensor", value_name="Value")
        th_chart = alt.Chart(th_long).mark_line(strokeWidth=2.2).encode(
            x=alt.X("Time:T", title="Time"),
            y=alt.Y("Value:Q", title="°C / %"),
            color=alt.Color("Sensor:N", scale=alt.Scale(range=["#171717", "#644fc1"]),
                            legend=alt.Legend(orient="top", title=None)),
            tooltip=["Time:T", "Sensor:N", alt.Tooltip("Value:Q", format=".1f")],
        ).properties(height=280)
        st.altair_chart(th_chart, use_container_width=True)

    st.markdown("#### Smoke Level (+above baseline)")
    smoke_chart = alt.Chart(df).mark_area(
        line={"color": "#24b47e", "strokeWidth": 2},
        color=alt.Gradient(
            gradient="linear",
            stops=[alt.GradientStop(color="rgba(62,207,142,0.32)", offset=0),
                   alt.GradientStop(color="rgba(62,207,142,0.03)", offset=1)],
            x1=1, x2=1, y1=0, y2=1,
        ),
    ).encode(
        x=alt.X("Time:T", title="Time"),
        y=alt.Y("Smoke:Q", title="Smoke (+raw)"),
        tooltip=["Time:T", alt.Tooltip("Smoke:Q", format=".0f")],
    ).properties(height=210)
    st.altair_chart(smoke_chart, use_container_width=True)

with tab_loc:
    m_col, log_col = st.columns([1.2, 1], gap="medium")
    with m_col:
        st.markdown(f"#### Deployed Sensor Location — {node_name}")
        st.map(pd.DataFrame({"lat": [node_lat], "lon": [node_lon]}), zoom=12, height=320)
        st.caption(f"Google Maps: https://maps.google.com/?q={node_lat:.5f},{node_lon:.5f}  |  ntfy channel: `https://ntfy.sh/{ntfy_topic}`")

    with log_col:
        st.markdown("#### Recent High / Critical Events")
        alerts_df = df[df["Level"] >= 2][["Time", "Score", "Temp", "Humidity", "Smoke", "Flame"]].copy()
        if alerts_df.empty:
            st.success("No High or Critical alerts recorded in the current window.")
        else:
            alerts_df["Severity"] = np.where(alerts_df["Score"] > 80, "CRITICAL", "HIGH")
            st.dataframe(
                alerts_df.sort_values("Time", ascending=False).head(15),
                use_container_width=True,
                hide_index=True,
            )

with tab_data:
    st.markdown("#### :material/database: NoSQL Database Archive")
    d1, d2, d3 = st.columns(3)
    d1.metric("Active NoSQL Engine", db_stats["backend"].split(" (")[0])
    d2.metric("Saved Readings (docs)", db_stats["readings_count"])
    d3.metric("Saved Alerts (docs)", db_stats["alerts_count"])
    st.caption(f"Storage location: `{db_stats['path_or_uri']}` — every live ThingSpeak reading & High/Critical alert is automatically stored as a deduplicated JSON document.")

    if db_stats["sample_doc"]:
        with st.expander("View Latest NoSQL Document (JSON)", expanded=False):
            st.json(db_stats["sample_doc"])

    c_dl1, c_dl2 = st.columns(2)
    with c_dl1:
        st.download_button(
            "Download NoSQL Archive (JSON)",
            store.export_json().encode("utf-8"),
            file_name="fire_watch_nosql_archive.json",
            mime="application/json",
            icon=":material/download:",
            width="stretch",
        )
    with c_dl2:
        st.download_button(
            "Download Current Table (CSV)",
            df.to_csv(index=False).encode("utf-8"),
            file_name=f"{node_name.lower().replace(' ', '_')}_telemetry.csv",
            mime="text/csv",
            icon=":material/download:",
            width="stretch",
        )

    st.markdown("---")
    st.markdown("#### Raw Telemetry Table")
    st.dataframe(df.sort_values("Time", ascending=False), use_container_width=True, hide_index=True)

    st.markdown("---")
    st.markdown("""
    <div class="night-panel">
      <div class="night-label">On-Node ML Predictor</div>
      <div style="font-size:14px;line-height:1.55;color:#ededed;">
        Model: <code>LogisticRegression</code> retrained on Pakistan (Margalla Hills &amp; Murree/Ayubia, 2012–2026, 9,712 days).<br/>
        Inputs: <code>Temp</code>, <code>Humidity</code> (DHT22) + <code>Wind</code>, <code>Rain</code> (Open-Meteo).<br/>
        Unseen 2021–2026 test performance: <code>ROC-AUC = 0.799</code> &nbsp;•&nbsp; <code>Recall = 72.1%</code>.<br/>
        Fusion: <code>0.75 * Sensors + 0.25 * ML_Forecast</code>, guarded by the two-sensor agreement rule.
      </div>
    </div>
    """, unsafe_allow_html=True)

if auto_refresh:
    time.sleep(20)
    st.rerun()
