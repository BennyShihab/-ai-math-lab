"""
HackTheBox-inspired theme for AI Math Lab.
Call apply_theme() at the top of every page after set_page_config.
"""

import streamlit as st

# ── Colour tokens ─────────────────────────────────────────────────────────────
HTB_BG        = "#141d2b"
HTB_CARD      = "#1a2332"
HTB_CARD2     = "#0d1321"
HTB_BORDER    = "#2b3a55"
HTB_GREEN     = "#9fef00"
HTB_CYAN      = "#00b4d8"
HTB_PURPLE    = "#bd93f9"
HTB_ORANGE    = "#ff9f43"
HTB_RED       = "#ff6b6b"
HTB_YELLOW    = "#ffcc02"
HTB_TEXT      = "#a4b1cd"
HTB_TEXT_BRIGHT = "#f0f6fc"

# Per-topic accent colours (used in charts + headings)
TOPIC_COLORS = {
    "calculus":      HTB_GREEN,
    "linear_algebra": HTB_CYAN,
    "probability":   HTB_PURPLE,
    "statistics":    HTB_ORANGE,
    "lab":           HTB_RED,
    "practice":      HTB_YELLOW,
    "glossary":      HTB_GREEN,
}

CHART_DEFAULTS = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(color=HTB_TEXT_BRIGHT, family="'JetBrains Mono', 'Courier New', monospace"),
    xaxis=dict(showgrid=True, gridcolor="#1e2d45", linecolor="#2b3a55", zerolinecolor="#2b3a55"),
    yaxis=dict(showgrid=True, gridcolor="#1e2d45", linecolor="#2b3a55", zerolinecolor="#2b3a55"),
    legend=dict(bgcolor="rgba(0,0,0,0)", bordercolor="#2b3a55"),
)


HTB_CSS = """
<style>
/* ── Google Fonts ─────────────────────────────────────── */
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:ital,wght@0,400;0,700;1,400&family=Inter:wght@400;600;700;900&display=swap');

/* ── Root / App Background ───────────────────────────── */
.stApp {
    background-color: #141d2b;
    background-image:
        linear-gradient(rgba(159,239,0,0.025) 1px, transparent 1px),
        linear-gradient(90deg, rgba(159,239,0,0.025) 1px, transparent 1px);
    background-size: 48px 48px;
}

/* ── Sidebar ─────────────────────────────────────────── */
section[data-testid="stSidebar"] {
    background-color: #0d1321 !important;
    border-right: 1px solid rgba(159,239,0,0.15) !important;
}
section[data-testid="stSidebar"] * {
    color: #a4b1cd !important;
    font-family: 'JetBrains Mono', monospace !important;
}
section[data-testid="stSidebar"] a {
    color: #9fef00 !important;
}
section[data-testid="stSidebar"] a:hover {
    color: #ffffff !important;
    text-shadow: 0 0 8px rgba(159,239,0,0.6) !important;
}

/* ── Typography ──────────────────────────────────────── */
.stApp, .stMarkdown p, .stMarkdown li, .stMarkdown td, .stMarkdown th {
    color: #a4b1cd;
    font-family: 'Inter', sans-serif;
}
h1, h2, h3, h4 {
    font-family: 'JetBrains Mono', 'Courier New', monospace !important;
    color: #f0f6fc !important;
    letter-spacing: -0.5px;
}
code, pre {
    font-family: 'JetBrains Mono', 'Courier New', monospace !important;
    background: #0d1321 !important;
    color: #9fef00 !important;
    border: 1px solid #2b3a55 !important;
    border-radius: 4px !important;
}

/* ── Shared card classes ─────────────────────────────── */
.htb-card {
    background: #1a2332;
    border: 1px solid #2b3a55;
    border-radius: 8px;
    padding: 1.2rem 1.5rem;
    margin-bottom: 1rem;
    position: relative;
    transition: border-color 0.2s;
}
.htb-card:hover {
    border-color: rgba(159,239,0,0.35);
}
.htb-card::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 2px;
    background: linear-gradient(90deg, #9fef00, transparent);
    border-radius: 8px 8px 0 0;
}

.htb-terminal {
    background: #0d1321;
    border: 1px solid #2b3a55;
    border-radius: 8px;
    padding: 1rem 1.4rem;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.88rem;
    color: #9fef00;
    margin-bottom: 1rem;
    position: relative;
}
.htb-terminal::before {
    content: '● ● ●';
    display: block;
    color: #2b3a55;
    font-size: 0.7rem;
    margin-bottom: 0.6rem;
    letter-spacing: 4px;
}

.htb-insight {
    background: rgba(159,239,0,0.07);
    border-left: 3px solid #9fef00;
    border-radius: 0 6px 6px 0;
    padding: 0.8rem 1.1rem;
    margin: 0.8rem 0;
    color: #a4b1cd;
}
.htb-ai-box {
    background: rgba(0,180,216,0.07);
    border-left: 3px solid #00b4d8;
    border-radius: 0 6px 6px 0;
    padding: 0.8rem 1.1rem;
    margin: 0.8rem 0;
    color: #a4b1cd;
}
.htb-warn-box {
    background: rgba(255,107,107,0.07);
    border-left: 3px solid #ff6b6b;
    border-radius: 0 6px 6px 0;
    padding: 0.8rem 1.1rem;
    margin: 0.8rem 0;
    color: #a4b1cd;
}

/* ── Section titles ──────────────────────────────────── */
.htb-title-green  { font-family:'JetBrains Mono',monospace; font-size:2rem; font-weight:800; color:#9fef00; letter-spacing:-1px; }
.htb-title-cyan   { font-family:'JetBrains Mono',monospace; font-size:2rem; font-weight:800; color:#00b4d8; letter-spacing:-1px; }
.htb-title-purple { font-family:'JetBrains Mono',monospace; font-size:2rem; font-weight:800; color:#bd93f9; letter-spacing:-1px; }
.htb-title-orange { font-family:'JetBrains Mono',monospace; font-size:2rem; font-weight:800; color:#ff9f43; letter-spacing:-1px; }
.htb-title-red    { font-family:'JetBrains Mono',monospace; font-size:2rem; font-weight:800; color:#ff6b6b; letter-spacing:-1px; }
.htb-title-yellow { font-family:'JetBrains Mono',monospace; font-size:2rem; font-weight:800; color:#ffcc02; letter-spacing:-1px; }
.htb-prefix { color: #2b3a55; }

/* ── Badges / status pills ───────────────────────────── */
.htb-badge {
    display: inline-block;
    padding: 2px 10px;
    border-radius: 3px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.5px;
    margin-right: 5px;
    border: 1px solid;
}
.badge-green  { color:#9fef00; border-color:#9fef00; background:rgba(159,239,0,0.08); }
.badge-cyan   { color:#00b4d8; border-color:#00b4d8; background:rgba(0,180,216,0.08); }
.badge-purple { color:#bd93f9; border-color:#bd93f9; background:rgba(189,147,249,0.08); }
.badge-orange { color:#ff9f43; border-color:#ff9f43; background:rgba(255,159,67,0.08); }
.badge-red    { color:#ff6b6b; border-color:#ff6b6b; background:rgba(255,107,107,0.08); }
.badge-yellow { color:#ffcc02; border-color:#ffcc02; background:rgba(255,204,2,0.08); }

/* ── Streamlit widget overrides ──────────────────────── */
/* Buttons */
.stButton > button {
    background: transparent !important;
    border: 1px solid #9fef00 !important;
    color: #9fef00 !important;
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 0.85rem !important;
    letter-spacing: 0.5px !important;
    border-radius: 4px !important;
    transition: all 0.2s !important;
}
.stButton > button:hover {
    background: rgba(159,239,0,0.1) !important;
    box-shadow: 0 0 12px rgba(159,239,0,0.3) !important;
    color: #ffffff !important;
}

/* Page links */
.stPageLink a {
    border: 1px solid #2b3a55 !important;
    border-radius: 4px !important;
    color: #9fef00 !important;
    font-family: 'JetBrains Mono', monospace !important;
    transition: all 0.2s !important;
}
.stPageLink a:hover {
    border-color: #9fef00 !important;
    background: rgba(159,239,0,0.08) !important;
    box-shadow: 0 0 8px rgba(159,239,0,0.2) !important;
}

/* Tabs */
.stTabs [role="tablist"] {
    background: #0d1321;
    border: 1px solid #2b3a55;
    border-radius: 6px;
    padding: 4px;
    gap: 2px;
}
.stTabs [role="tab"] {
    background: transparent !important;
    color: #a4b1cd !important;
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 0.82rem !important;
    border: 1px solid transparent !important;
    border-radius: 4px !important;
    transition: all 0.15s !important;
}
.stTabs [role="tab"]:hover {
    color: #f0f6fc !important;
    border-color: #2b3a55 !important;
}
.stTabs [aria-selected="true"] {
    background: rgba(159,239,0,0.12) !important;
    color: #9fef00 !important;
    border-color: rgba(159,239,0,0.4) !important;
}

/* Sliders */
.stSlider [data-testid="stTickBarMin"],
.stSlider [data-testid="stTickBarMax"] { color: #a4b1cd !important; }
.stSlider [data-baseweb="slider"] div[role="slider"] {
    background: #9fef00 !important;
    border: 2px solid #9fef00 !important;
    box-shadow: 0 0 8px rgba(159,239,0,0.4) !important;
}

/* Metric cards */
[data-testid="stMetric"] {
    background: #1a2332 !important;
    border: 1px solid #2b3a55 !important;
    border-radius: 6px !important;
    padding: 0.8rem 1rem !important;
}
[data-testid="stMetric"] label {
    color: #a4b1cd !important;
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 0.78rem !important;
}
[data-testid="stMetric"] [data-testid="stMetricValue"] {
    color: #9fef00 !important;
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 1.6rem !important;
}

/* Input fields */
.stNumberInput input, .stTextInput input, .stSelectbox select {
    background: #0d1321 !important;
    border: 1px solid #2b3a55 !important;
    color: #f0f6fc !important;
    font-family: 'JetBrains Mono', monospace !important;
    border-radius: 4px !important;
}
.stNumberInput input:focus, .stTextInput input:focus {
    border-color: #9fef00 !important;
    box-shadow: 0 0 6px rgba(159,239,0,0.25) !important;
}

/* Expanders */
details {
    background: #1a2332 !important;
    border: 1px solid #2b3a55 !important;
    border-radius: 6px !important;
    padding: 0 !important;
}
details summary {
    color: #9fef00 !important;
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 0.9rem !important;
    padding: 0.7rem 1rem !important;
}
details summary:hover { background: rgba(159,239,0,0.05) !important; }

/* Alert boxes */
.stSuccess, [data-testid="stSuccess"] {
    background: rgba(159,239,0,0.07) !important;
    border: 1px solid rgba(159,239,0,0.3) !important;
    color: #9fef00 !important;
    border-radius: 6px !important;
}
.stInfo, [data-testid="stInfo"] {
    background: rgba(0,180,216,0.07) !important;
    border: 1px solid rgba(0,180,216,0.3) !important;
    color: #00b4d8 !important;
    border-radius: 6px !important;
}
.stWarning, [data-testid="stWarning"] {
    background: rgba(255,159,67,0.07) !important;
    border: 1px solid rgba(255,159,67,0.3) !important;
    color: #ff9f43 !important;
    border-radius: 6px !important;
}
.stError, [data-testid="stError"] {
    background: rgba(255,107,107,0.07) !important;
    border: 1px solid rgba(255,107,107,0.3) !important;
    color: #ff6b6b !important;
    border-radius: 6px !important;
}

/* HR */
hr { border-color: #2b3a55 !important; }

/* Caption / small text */
.stCaption, small, caption { color: #6e7c96 !important; }

/* Code blocks in st.code() */
.stCode, [data-testid="stCode"] {
    background: #0d1321 !important;
    border: 1px solid #2b3a55 !important;
    border-radius: 6px !important;
}
.stCode code { background: transparent !important; border: none !important; }

/* Select slider */
.stSelectSlider [data-baseweb="slider"] div[role="slider"] {
    background: #9fef00 !important;
    border-color: #9fef00 !important;
}

/* Download button */
.stDownloadButton > button {
    background: rgba(159,239,0,0.1) !important;
    border: 1px solid #9fef00 !important;
    color: #9fef00 !important;
    font-family: 'JetBrains Mono', monospace !important;
}
.stDownloadButton > button:hover {
    background: rgba(159,239,0,0.2) !important;
    box-shadow: 0 0 12px rgba(159,239,0,0.35) !important;
}

/* Scrollbar */
::-webkit-scrollbar { width: 6px; height: 6px; }
::-webkit-scrollbar-track { background: #0d1321; }
::-webkit-scrollbar-thumb { background: #2b3a55; border-radius: 3px; }
::-webkit-scrollbar-thumb:hover { background: #9fef00; }

/* Dataframe */
[data-testid="stDataFrame"] table {
    background: #1a2332 !important;
    border: 1px solid #2b3a55 !important;
}
[data-testid="stDataFrame"] th {
    background: #0d1321 !important;
    color: #9fef00 !important;
    font-family: 'JetBrains Mono', monospace !important;
    border-color: #2b3a55 !important;
}
[data-testid="stDataFrame"] td {
    color: #a4b1cd !important;
    border-color: #2b3a55 !important;
}

/* Markdown tables */
.stMarkdown table {
    border-collapse: collapse;
    width: 100%;
    background: #1a2332;
    border: 1px solid #2b3a55;
    border-radius: 6px;
    overflow: hidden;
}
.stMarkdown th {
    background: #0d1321;
    color: #9fef00 !important;
    font-family: 'JetBrains Mono', monospace;
    padding: 0.6rem 1rem;
    border-bottom: 1px solid #2b3a55;
    text-transform: uppercase;
    font-size: 0.8rem;
    letter-spacing: 0.5px;
}
.stMarkdown td {
    color: #a4b1cd;
    padding: 0.5rem 1rem;
    border-bottom: 1px solid #1e2d45;
}
.stMarkdown tr:hover td { background: rgba(159,239,0,0.04); }

/* Number input arrows */
.stNumberInput button { color: #9fef00 !important; border-color: #2b3a55 !important; }

/* Checkbox */
.stCheckbox label { color: #a4b1cd !important; }
[data-testid="stCheckbox"] [aria-checked="true"] { background: #9fef00 !important; }

/* Radio */
.stRadio label { color: #a4b1cd !important; font-family: 'JetBrains Mono', monospace !important; }

/* Select box */
[data-baseweb="select"] div {
    background: #0d1321 !important;
    border-color: #2b3a55 !important;
    color: #f0f6fc !important;
}

/* Plotly chart container */
[data-testid="stPlotlyChart"] {
    border: 1px solid #2b3a55;
    border-radius: 8px;
    overflow: hidden;
    background: rgba(13,19,33,0.6);
}

/* Blinking cursor for terminal titles */
@keyframes blink {
    0%, 100% { opacity: 1; }
    50%       { opacity: 0; }
}
.cursor { animation: blink 1s step-end infinite; color: #9fef00; }

/* Glow pulse for accent elements */
@keyframes glow-pulse {
    0%, 100% { box-shadow: 0 0 4px rgba(159,239,0,0.2); }
    50%       { box-shadow: 0 0 14px rgba(159,239,0,0.5); }
}
.htb-glow { animation: glow-pulse 2.5s ease-in-out infinite; }
</style>
"""


def apply_theme():
    """Inject HTB CSS into the current Streamlit page."""
    st.markdown(HTB_CSS, unsafe_allow_html=True)


def htb_header(text: str, prefix: str = ">_", color_class: str = "htb-title-green"):
    """Render a terminal-style page header."""
    st.markdown(
        f'<div class="{color_class}">'
        f'<span class="htb-prefix">{prefix}&nbsp;</span>{text}'
        f'<span class="cursor">█</span></div>',
        unsafe_allow_html=True,
    )


def htb_card(content: str, glow: bool = False):
    cls = "htb-card htb-glow" if glow else "htb-card"
    st.markdown(f'<div class="{cls}">{content}</div>', unsafe_allow_html=True)


def htb_badge(text: str, color: str = "green"):
    return f'<span class="htb-badge badge-{color}">{text}</span>'


def htb_metric_row(items: list):
    """items = list of (label, value, color_class) tuples rendered as inline metrics."""
    html = '<div style="display:flex;gap:1rem;flex-wrap:wrap;margin:0.8rem 0;">'
    for label, value, color in items:
        html += f"""
        <div style="background:#1a2332;border:1px solid #2b3a55;border-radius:6px;
                    padding:0.6rem 1.2rem;min-width:120px;border-top:2px solid {color};">
            <div style="color:#6e7c96;font-family:'JetBrains Mono',monospace;font-size:0.72rem;
                        text-transform:uppercase;letter-spacing:1px;">{label}</div>
            <div style="color:{color};font-family:'JetBrains Mono',monospace;font-size:1.4rem;
                        font-weight:700;margin-top:0.2rem;">{value}</div>
        </div>"""
    html += "</div>"
    st.markdown(html, unsafe_allow_html=True)
