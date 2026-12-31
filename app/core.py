"""Shared helpers for the Streamlit app: secrets, cached data and cached AI objects."""
from __future__ import annotations

import html
import os
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from ai.text_to_sql import DATA_PATH

REPO_URL = "https://github.com/Meghana-Badiger/adhereiq"
TIER_ORDER = ["High", "Medium", "Low"]
TIER_COLORS = ["#E76624", "#338CED", "#00A888"]          # High/Medium/Low: CVD-validated on the dark surface
ACCENT = "#FFA41B"                                       # portfolio "flow" amber (works on both themes for marks)
MUTED = "#8E8E96"                                        # mid-gray: readable on dark and light
FAINT = "rgba(128,128,128,.28)"                          # tracks, stems, donut background
OK, WARN, ALARM, MARKER, FLOW = "var(--ok)", "var(--warn)", "var(--alarm)", "var(--marker)", "var(--flow)"
AI_QUESTIONS_PER_SESSION = 10

DISCLAIMER = ("All data is **synthetic** (generated with Synthea). Nothing here describes real "
              "people, and nothing here is medical advice.")


def load_secrets() -> None:
    """On Streamlit Cloud the API key lives in st.secrets; locally it comes from .env."""
    try:
        for key in ("GEMINI_API_KEY", "GEMINI_MODEL", "GEMINI_EMBED_MODEL"):
            if key in st.secrets and not os.getenv(key):
                os.environ[key] = str(st.secrets[key])
    except Exception:  # no secrets.toml locally -> fine, .env is used
        pass


def ai_enabled() -> bool:
    return bool(os.getenv("GEMINI_API_KEY"))


@st.cache_data(show_spinner=False)
def load_cohort() -> pd.DataFrame:
    df = pd.read_parquet(DATA_PATH)
    df["therapy_start_date"] = pd.to_datetime(df["therapy_start_date"])
    df["stopped"] = df["outcome_365"].eq("discontinued")
    return df


def kaplan_meier(days: pd.Series, event: pd.Series, horizon: int = 365) -> pd.DataFrame:
    """Share of patients still on therapy on each day (Kaplan-Meier).
    event = True if the patient stopped on that day; False = censored (still on therapy at the
    end of follow-up, died, or data cut-off) -> they leave the risk set without counting as a stop."""
    days = days.to_numpy()
    event = event.to_numpy()
    surv, s = [], 1.0
    for t in range(horizon + 1):
        at_risk = (days >= t).sum()
        stops = ((days == t) & event).sum()
        if at_risk > 0:
            s *= 1 - stops / at_risk
        surv.append(s)
    return pd.DataFrame({"day": np.arange(horizon + 1), "still_on_therapy": surv})


@st.cache_resource(show_spinner="Starting the AI cohort builder...")
def get_text_to_sql():
    from ai.text_to_sql import TextToSQL
    return TextToSQL()


def ai_budget_left() -> int:
    return AI_QUESTIONS_PER_SESSION - st.session_state.get("ai_calls", 0)


def spend_ai_call() -> None:
    st.session_state["ai_calls"] = st.session_state.get("ai_calls", 0) + 1


# ======================================================================
# UI components (HTML + CSS). Content is our own data, escaped with html.escape.
# ======================================================================
ASSETS = Path(__file__).with_name("assets")
TIER_COLOR = dict(zip(TIER_ORDER, TIER_COLORS))

CSS = """
<style>
/* Portfolio design tokens. Dark is the default; [data-aiq-theme=light] is set by a small script
   that reads Streamlit's active theme, so custom HTML follows the Dark/Light switch. */
:root {--paper:#0A0A0B; --panel:#121214; --panel-2:#1C1C1F; --ink:#EDEDEE; --graphite:#A1A1AA;
  --rule:rgba(255,255,255,.09); --tint:rgba(255,255,255,.03); --track:#2A2A2E; --flow:#FFA41B; --flow-soft:rgba(255,164,27,.08);
  --ok:#3DDC97; --warn:#FFD166; --alarm:#FF6B5E; --marker:#7FD1FF; --grid:rgba(255,255,255,.025);
  --title-grad:linear-gradient(180deg,#FFFFFF 30%,#FFC56B 100%); --shadow:0 18px 50px -24px rgba(255,164,27,.45);
  --mono:'Geist Mono', ui-monospace, Consolas, monospace;}
html[data-aiq-theme="light"] {--paper:#F5F4F0; --panel:#FFFFFF; --panel-2:#EFEDE8; --ink:#141416; --graphite:#5C5C66;
  --rule:rgba(20,20,22,.10); --tint:rgba(20,20,22,.025); --track:#E4E1DA; --flow:#E07B00; --flow-soft:rgba(224,123,0,.08);
  --ok:#12A36B; --warn:#B87900; --alarm:#C62828; --marker:#2B4EFF; --grid:rgba(20,20,22,.035);
  --title-grad:linear-gradient(180deg,#141416 35%,#B86200 100%); --shadow:0 18px 50px -28px rgba(224,123,0,.45);}

.block-container {padding-top: 5rem; padding-bottom: 5rem; max-width: 1180px;}
h1, h2, h3 {letter-spacing: -0.03em;}
.mono {font-family: var(--mono);}
.muted {color: var(--graphite);}
.gap-lg {height: 2.6rem;} .gap-md {height: 1.4rem;}

/* page hero (all pages) */
.hero {background: radial-gradient(600px 260px at 88% 30%, var(--flow-soft), transparent 70%), var(--panel);
  border: 1px solid var(--rule); border-radius: 20px; padding: 32px 36px; margin-bottom: 1.8rem; position: relative; overflow: hidden;}
.hero:before {content: ""; position: absolute; inset: 0; pointer-events: none;
  background-image: linear-gradient(var(--grid) 1px, transparent 1px), linear-gradient(90deg, var(--grid) 1px, transparent 1px); background-size: 32px 32px;}
.hero .eyebrow {font-family: var(--mono); font-size: .78rem; color: var(--graphite); display: flex; align-items: center; gap: 10px; position: relative;}
.hero .eyebrow:before {content: ""; width: 22px; height: 1px; background: var(--flow);}
.hero h1 {color: var(--ink); font-size: 2.25rem; font-weight: 700; margin: .6rem 0 .6rem 0; padding: 0; line-height: 1.12; position: relative;}
.hero p {color: var(--graphite); font-size: 1.02rem; margin: 0; max-width: 780px; line-height: 1.6; position: relative;}
.chips {display: flex; flex-wrap: wrap; gap: 8px; margin-top: 20px; position: relative;}
.chip {border: 1px solid var(--rule); background: var(--tint); color: var(--ink); padding: 5px 13px; border-radius: 999px; font-size: .76rem; font-family: var(--mono);}
.chip.dot:before {content: "●"; color: var(--ok); margin-right: 7px; font-size: .7rem;}
.chip.light {color: var(--flow); border-color: var(--flow); background: var(--flow-soft);}

/* section headers */
.section-eyebrow {font-family: var(--mono); color: var(--graphite); font-size: .76rem; display: flex; align-items: center; gap: 10px; margin-top: 10px;}
.section-eyebrow:before {content: ""; width: 18px; height: 1px; background: var(--flow);}
.section-title {font-weight: 700; font-size: 1.35rem; color: var(--ink); letter-spacing: -0.03em; margin: 4px 0 4px 0;}
.section-sub {color: var(--graphite); font-size: .9rem; margin-bottom: 14px; line-height: 1.5;}
.center {text-align: center;} .center .section-eyebrow {justify-content: center;}

/* KPI row (portfolio stat style) */
.kpis {display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); margin: 4px 0 28px 0;
  border-top: 1px solid var(--rule); border-bottom: 1px solid var(--rule);}
.kpi {padding: 22px 22px; border-right: 1px solid var(--rule);}
.kpi:last-child {border-right: none;}
.kpi .value {font-size: 2.35rem; font-weight: 700; color: var(--ink); letter-spacing: -0.04em; line-height: 1.05;}
.kpi .value .u {color: var(--accent, var(--flow));}
.kpi .label {color: var(--ink); font-size: .92rem; margin-top: 10px;}
.kpi .note {color: var(--graphite); font-size: .74rem; margin-top: 6px; font-family: var(--mono); line-height: 1.5;}

/* cards */
.insight {background: var(--panel); border: 1px solid var(--rule); border-radius: 16px; padding: 18px 20px; margin-bottom: 14px;}
.insight .t {font-family: var(--mono); color: var(--graphite); font-size: .74rem; margin-bottom: 6px;}
.insight .big {font-weight: 700; font-size: 1.45rem; letter-spacing: -0.03em; color: var(--accent, var(--flow));}
.insight .d {color: var(--graphite); font-size: .87rem; line-height: 1.55; margin-top: 4px;}
.badge {display: inline-block; padding: 3px 12px; border-radius: 999px; font-weight: 600; font-size: .76rem;
  font-family: var(--mono); border: 1px solid currentColor; background: var(--tint);}
.pheader {display: flex; align-items: center; gap: 14px; flex-wrap: wrap; margin-bottom: 6px;}
.pheader .pid {font-size: 1.55rem; font-weight: 700; color: var(--ink); letter-spacing: -0.03em;}
.pheader .meta {color: var(--graphite); font-family: var(--mono); font-size: .8rem;}
.facts {display: grid; grid-template-columns: repeat(auto-fit, minmax(130px, 1fr)); gap: 12px; margin-top: 8px;}
.fact {background: var(--panel-2); border: 1px solid var(--rule); border-radius: 12px; padding: 11px 13px;}
.fact .k {color: var(--graphite); font-size: .7rem; font-family: var(--mono);}
.fact .v {color: var(--ink); font-weight: 600; font-size: 1.05rem; margin-top: 3px;}
.fact.flag {border-color: var(--alarm); background: color-mix(in srgb, var(--alarm) 8%, transparent);}
.fact.flag .v {color: var(--alarm);}
.story {background: var(--panel); border: 1px solid var(--rule); border-left: 3px solid var(--flow); border-radius: 14px;
  padding: 18px 22px; color: var(--ink); line-height: 1.7; font-size: .98rem;}
.story .src {display: block; margin-top: 12px; color: var(--graphite); font-size: .74rem; font-family: var(--mono);}
.steps {display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 16px; margin: 8px 0 8px 0;}
.step {background: var(--panel); border: 1px solid var(--rule); border-radius: 18px; padding: 20px 22px;}
.step .n {font-family: var(--mono); font-size: .72rem; color: var(--flow);}
.step .n.bronze {color: #C8692E;} .step .n.silver {color: #5D82B3;} .step .n.gold {color: #C9920F;}
.step .t {font-weight: 600; color: var(--ink); margin: 8px 0 6px 0; font-size: 1.05rem; line-height: 1.3;}
.step .d {color: var(--graphite); font-size: .85rem; line-height: 1.55;}
[data-testid="stBaseButton-primary"], [data-testid="stBaseLinkButton-primary"] {border-radius: 999px !important;}
[data-testid="stBaseButton-primary"] p, [data-testid="stBaseLinkButton-primary"] p {color: #111 !important; font-weight: 600;}

/* example-question cards */
[class*="st-key-example_"] button {height: 5rem; min-height: 5rem; justify-content: flex-start; text-align: left;
  background: var(--panel); border: 1px solid var(--rule); border-radius: 14px; padding: 12px 16px;}
[class*="st-key-example_"] button:hover {border-color: var(--flow); background: var(--flow-soft);}
[class*="st-key-example_"] button *, [class*="st-key-example_"] .stMarkdownEllipsis {white-space: normal !important;
  overflow: visible !important; text-overflow: clip !important; -webkit-line-clamp: unset !important; max-width: 100% !important;}
[class*="st-key-example_"] button p {text-align: left; line-height: 1.4; font-size: .88rem;}

/* ---------- AI assistant ---------- */
@keyframes stream {0% {transform: translateX(-40%); opacity: 0;} 15% {opacity: .9;} 100% {transform: translateX(140%); opacity: 0;}}
@keyframes pulse {0%,100% {box-shadow: 0 0 0 0 color-mix(in srgb, var(--flow) 55%, transparent);} 50% {box-shadow: 0 0 0 8px transparent;}}
@keyframes blink {0%,100% {opacity: .35;} 50% {opacity: 1;}}
@keyframes travel {0% {left: 0%; opacity: 0;} 10% {opacity: 1;} 90% {opacity: 1;} 100% {left: 100%; opacity: 0;}}
@keyframes glow {0%,100% {box-shadow: 0 0 0 4px var(--flow-soft), var(--shadow);} 50% {box-shadow: 0 0 0 7px var(--flow-soft), var(--shadow);}}
.ai-hero {position: relative; overflow: hidden; text-align: center; padding: 64px 32px 40px 32px; border-radius: 26px;
  background: radial-gradient(700px 300px at 50% 0%, var(--flow-soft), transparent 70%), var(--panel); border: 1px solid var(--rule);}
.ai-hero:before {content: ""; position: absolute; inset: 0; pointer-events: none;
  background-image: linear-gradient(var(--grid) 1px, transparent 1px), linear-gradient(90deg, var(--grid) 1px, transparent 1px); background-size: 36px 36px;}
.ai-hero .streams {position: absolute; inset: 0; pointer-events: none;}
.ai-hero .streams i {position: absolute; height: 1px; width: 45%; left: 0;
  background: linear-gradient(90deg, transparent, color-mix(in srgb, var(--flow) 45%, transparent), transparent); animation: stream 8s linear infinite;}
.ai-hero .live {display: inline-flex; align-items: center; gap: 8px; font-family: var(--mono); font-size: .76rem; color: var(--graphite);
  border: 1px solid var(--rule); border-radius: 999px; padding: 6px 15px; background: var(--tint); position: relative;}
.ai-hero .live b {width: 7px; height: 7px; border-radius: 50%; background: var(--ok); display: inline-block; animation: blink 1.6s infinite;}
.ai-hero h1 {font-size: 3.2rem; font-weight: 800; letter-spacing: -0.045em; line-height: 1.05; margin: 22px 0 16px 0; padding: 0; position: relative;
  background: var(--title-grad); -webkit-background-clip: text; background-clip: text; color: transparent;}
.ai-hero p {color: var(--graphite); max-width: 680px; margin: 0 auto; font-size: 1.06rem; line-height: 1.65; position: relative;}
.ai-hero p b {color: var(--ink); font-weight: 600;}
[class*="st-key-hero_box"] {max-width: 860px; margin: -34px auto 0 auto; position: relative; z-index: 3;}
[class*="st-key-hero_box"] [data-testid="stChatInput"] {border: 1px solid var(--flow) !important; border-radius: 18px !important;
  background: var(--panel) !important; animation: glow 3s ease-in-out infinite;}
[class*="st-key-hero_box"] [data-testid="stChatInput"] textarea {font-size: 1.05rem;}
.flow {display: grid; grid-template-columns: repeat(5, 1fr); position: relative; margin: 18px 0 10px 0;}
.flow .node {text-align: center; position: relative; padding: 0 10px;}
.flow .dot {width: 50px; height: 50px; border-radius: 50%; margin: 0 auto 14px auto; display: grid; place-items: center;
  background: var(--panel-2); border: 1px solid var(--rule); font-size: 1.2rem; position: relative; z-index: 2;}
.flow .node:nth-child(2) .dot {animation: pulse 5s infinite 0s;} .flow .node:nth-child(3) .dot {animation: pulse 5s infinite 1s;}
.flow .node:nth-child(4) .dot {animation: pulse 5s infinite 2s;} .flow .node:nth-child(5) .dot {animation: pulse 5s infinite 3s;}
.flow .node:nth-child(6) .dot {animation: pulse 5s infinite 4s;}
.flow .node:not(:last-child):after {content: ""; position: absolute; top: 25px; left: calc(50% + 30px); right: calc(-50% + 30px); height: 1px; background: var(--rule);}
.flow .wire {position: absolute; top: 22px; left: 10%; right: 10%; height: 7px; z-index: 1;}
.flow .wire span {position: absolute; top: 0; width: 7px; height: 7px; border-radius: 50%; background: var(--flow); box-shadow: 0 0 12px var(--flow); animation: travel 5s linear infinite;}
.flow .k {font-family: var(--mono); font-size: .7rem; color: var(--flow);}
.flow .t {font-weight: 600; color: var(--ink); font-size: .98rem; margin-top: 4px;}
.flow .d {color: var(--graphite); font-size: .8rem; line-height: 1.5; margin-top: 6px;}
.stats {display: grid; grid-template-columns: repeat(5, 1fr); border-top: 1px solid var(--rule); border-bottom: 1px solid var(--rule); margin: 8px 0;}
.stats div {padding: 18px 10px; border-right: 1px solid var(--rule); text-align: center;}
.stats div:last-child {border-right: none;}
.stats b {display: block; font-size: 1.7rem; font-weight: 700; letter-spacing: -0.03em; color: var(--ink);}
.stats b span {color: var(--flow);}
.stats small {font-family: var(--mono); color: var(--graphite); font-size: .72rem;}
.trace {display: flex; flex-direction: column; margin: 6px 0;}
.tstep {display: grid; grid-template-columns: 28px 1fr auto; gap: 14px; align-items: start; padding: 9px 0; position: relative;}
.tstep:not(:last-child):before {content: ""; position: absolute; left: 13px; top: 36px; bottom: -6px; width: 1px; background: var(--rule);}
.tstep .ic {width: 28px; height: 28px; border-radius: 50%; display: grid; place-items: center; font-size: .8rem;
  border: 1px solid var(--rule); background: var(--panel-2); color: var(--graphite);}
.tstep.done .ic {background: color-mix(in srgb, var(--ok) 14%, transparent); border-color: var(--ok); color: var(--ok);}
.tstep.fail .ic {background: color-mix(in srgb, var(--alarm) 14%, transparent); border-color: var(--alarm); color: var(--alarm);}
.tstep.now .ic {border-color: var(--flow); color: var(--flow); animation: pulse 1.4s infinite;}
.tstep.todo {opacity: .4;}
.tstep .h {font-weight: 600; color: var(--ink); font-size: .93rem;}
.tstep .x {color: var(--graphite); font-size: .82rem; margin-top: 2px;}
.tstep .ms {font-family: var(--mono); font-size: .72rem; color: var(--graphite); padding-top: 5px;}
.rchips {display: flex; flex-wrap: wrap; gap: 10px; margin-top: 8px;}
.rchip {border: 1px solid var(--rule); border-radius: 10px; padding: 7px 11px; background: var(--panel-2); min-width: 126px;}
.rchip .c {font-family: var(--mono); font-size: .76rem; color: var(--ink);}
.rchip .w {font-size: .68rem; color: var(--graphite); margin-top: 2px;}
.rchip .bar {height: 3px; border-radius: 2px; background: var(--track); margin-top: 6px; overflow: hidden;}
.rchip .bar i {display: block; height: 100%; background: var(--marker);}
.rchip.kw {border-color: var(--flow);} .rchip.kw .bar i {background: var(--flow);}
.ans-head {font-size: 1.15rem; line-height: 1.6; color: var(--ink);}
.ans-head b {color: var(--flow);}
.bignum {display: flex; align-items: baseline; gap: 12px; margin: 2px 0 8px 0;}
.bignum b {font-size: 3.2rem; font-weight: 800; letter-spacing: -0.05em; color: var(--ink); line-height: 1;}
.bignum span {font-family: var(--mono); color: var(--graphite); font-size: .85rem;}
.meta-row {display: flex; flex-wrap: wrap; gap: 8px; margin: 10px 0 6px 0;}
.meta-row span {font-family: var(--mono); font-size: .7rem; color: var(--graphite); border: 1px solid var(--rule); border-radius: 999px; padding: 3px 10px;}
.meta-row span.cache {color: var(--ok); border-color: var(--ok);}
[data-testid="stChatMessage"] {background: transparent; padding: 8px 0; margin-bottom: 6px;}
[data-testid="stChatMessage"]:has(.msg-user) {flex-direction: row-reverse;}
[data-testid="stChatMessage"]:has(.msg-user) [data-testid="stChatMessageContent"] {background: var(--flow-soft);
  border: 1px solid color-mix(in srgb, var(--flow) 40%, transparent); border-radius: 18px 18px 4px 18px; padding: 10px 18px;
  flex: 0 1 auto; max-width: 72%; margin-left: auto; text-align: left;}
[data-testid="stChatMessage"]:has(.msg-ai) [data-testid="stChatMessageContent"] {background: var(--panel); border: 1px solid var(--rule);
  border-radius: 18px 18px 18px 4px; padding: 18px 22px;}
[class*="st-key-fu_"] button {border-radius: 999px; border-color: color-mix(in srgb, var(--flow) 45%, transparent); background: var(--flow-soft); min-height: 2.1rem;}
[class*="st-key-fu_"] button p {font-size: .82rem;}
/* theme switch in the sidebar */
.aiq-switch {display: flex; gap: 4px; background: var(--tint); border: 1px solid var(--rule); border-radius: 999px; padding: 4px; margin: 4px 0 2px 0;}
.aiq-switch button {flex: 1; border: 0; background: transparent; color: var(--graphite); font: 500 .8rem 'Geist', sans-serif;
  padding: 7px 10px; border-radius: 999px; cursor: pointer;}
.aiq-switch button.on {background: var(--flow-soft); color: var(--flow); box-shadow: inset 0 0 0 1px var(--flow);}
</style>
"""


def inject_css() -> None:
    st.html(CSS)
    # Second safety net (no JavaScript needed): if Streamlit reports a light theme, switch the tokens.
    try:
        if st.context.theme.type == "light":
            light = CSS[CSS.index('html[data-aiq-theme="light"] {') + 31:]
            st.html("<style>:root {" + light[:light.index("}")] + "}</style>")
    except Exception:
        pass


def _e(text) -> str:
    return html.escape(str(text))


def hero(eyebrow: str, title: str, subtitle: str, chips: list[str] | None = None) -> None:
    chip_html = "".join(f'<span class="chip{" dot" if i == 0 else ""}">{_e(c)}</span>' for i, c in enumerate(chips or []))
    st.html(f'<div class="hero"><div class="eyebrow">{_e(eyebrow)}</div><h1>{_e(title)}</h1>'
            f'<p>{_e(subtitle)}</p>{f"<div class=chips>{chip_html}</div>" if chip_html else ""}</div>')


def _value(v) -> str:
    """Colour the unit (%, ×) in the accent colour, like the portfolio's stat style."""
    v = _e(v)
    for unit in ("%", "×"):
        if v.endswith(unit):
            return f'{v[:-1]}<span class="u">{unit}</span>'
    return v


def kpi_cards(cards: list[dict]) -> None:
    """cards: dicts with label, value, note, accent (hex), icon (emoji)."""
    body = "".join(
        f'<div class="kpi" style="--accent:{c.get("accent", ACCENT)}">'
        f'<div class="value">{_value(c["value"])}</div><div class="label">{_e(c["label"])}</div>'
        f'<div class="note">{_e(c.get("note", ""))}</div></div>'
        for c in cards)
    st.html(f'<div class="kpis">{body}</div>')


def insight(title: str, big: str, text: str, accent: str = ACCENT) -> None:
    st.html(f'<div class="insight" style="--accent:{accent}"><div class="t">{_e(title)}</div>'
            f'<div class="big">{_e(big)}</div><div class="d">{_e(text)}</div></div>')


def section(title: str, subtitle: str = "", eyebrow: str = "", center: bool = False) -> None:
    st.html(f'<div class="{"center" if center else ""}">'
            + (f'<div class="section-eyebrow">{_e(eyebrow)}</div>' if eyebrow else "")
            + f'<div class="section-title">{_e(title)}</div>'
            + (f'<div class="section-sub">{_e(subtitle)}</div>' if subtitle else "") + "</div>")


def gap(size: str = "lg") -> None:
    st.html(f'<div class="gap-{size}"></div>')


def tier_badge(tier: str) -> str:
    return f'<span class="badge" style="color:{TIER_COLOR.get(tier, MUTED)}">{_e(tier)} risk</span>'


THEME_JS = """
<script>
(function () {
  // On streamlit.app the page sits inside a cross-origin iframe: never touch window.parent.
  const doc = document;
  function lum(rgb) { const m = (rgb || '').match(/[\\d.]+/g); if (!m) return 0; return (0.299*m[0] + 0.587*m[1] + 0.114*m[2]) / 255; }
  function sync() {
    try {
      const app = doc.querySelector('.stApp'); if (!app) return;
      const light = lum(getComputedStyle(app).backgroundColor) > 0.5;
      doc.documentElement.setAttribute('data-aiq-theme', light ? 'light' : 'dark');
      doc.querySelectorAll('.aiq-switch button').forEach(function (b) {
        b.classList.toggle('on', (b.dataset.mode === 'Light') === light);
        b.onclick = function () { setTheme(b.dataset.mode); };
      });
    } catch (e) { console.log('aiq theme sync', e); }
  }
  function key(p) { return 'stActiveTheme-' + p + '-v2'; }
  // Default = Dark: on a visitor's first visit (no choice made yet) switch to Dark once.
  try {
    const ls = window.localStorage, saved = ls.getItem(key(window.location.pathname));
    if (!ls.getItem('aiq-theme-chosen') && (!saved || saved === '"System"')) {
      ls.setItem('aiq-theme-chosen', 'default');
      setTheme('Dark', true);
      return;
    }
  } catch (e) {}
  function setTheme(mode, isDefault) {
    if (!isDefault) { try { window.localStorage.setItem('aiq-theme-chosen', 'user'); } catch (e) {} }
    // Streamlit remembers the theme per URL path, so save it for this app's base path and every page.
    const path = window.location.pathname;
    const base = path.replace(/(overview|explorer|about)\\/?$/, '');
    [path, base, base + 'overview', base + 'explorer', base + 'about'].forEach(function (p) {
      try { window.localStorage.setItem(key(p), JSON.stringify(mode)); } catch (e) {}
    });
    window.location.reload();
  }
  if (!window.__aiqTheme) { window.__aiqTheme = true; setInterval(sync, 400); }
  sync();
})();
</script>
"""


def theme_switch() -> None:
    """Dark / Light pill switch (sidebar). Uses Streamlit's own saved theme choice, then reloads."""
    st.html('<div class="mono muted" style="font-size:.72rem;margin-top:4px">appearance</div>'
            '<div class="aiq-switch"><button data-mode="Dark">● Dark</button><button data-mode="Light">○ Light</button></div>'
            + THEME_JS, unsafe_allow_javascript=True)
