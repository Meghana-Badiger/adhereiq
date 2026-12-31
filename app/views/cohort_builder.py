"""Ask AdhereIQ: the landing page. An AI assistant that answers plain-English questions about the
patient cohort, and shows its work: which columns it found (RAG), the SQL it wrote, the safety
checks it passed, and the result as a chart and a table."""
import html
import re
import time

import altair as alt
import pandas as pd
import sqlglot
import streamlit as st

from core import ACCENT, MUTED, ai_budget_left, ai_enabled, gap, get_text_to_sql, load_cohort, section, spend_ai_call

EXAMPLES = [
    "How many patients are in each risk tier?",
    "What percentage of women over 65 stopped therapy?",
    "Average PDC for patients on insulin versus not on insulin",
    "Discontinuation rate in percent for low income patients by risk tier",
    "List the 10 highest risk patients who are socially isolated",
    "Average HbA1c of patients who stopped versus those who persisted",
]
STEPS = [  # (key, title, what it means)
    ("retrieve", "Understand", "Find the relevant columns in the data dictionary (RAG)"),
    ("generate", "Write SQL", "Gemini drafts one read-only query"),
    ("guard", "Safety check", "Code parses the SQL and allow-lists it"),
    ("run", "Run", "DuckDB executes it on a locked copy of the data"),
]
FOLLOW_UPS = [  # (column the follow-up adds, wording)
    ("risk_tier", "by risk tier"), ("gender", "for women vs men"), ("on_insulin", "for patients on insulin vs not"),
    ("age", "only for patients aged 65 and over"), ("income", "only for low income patients (40000 or less)"),
    ("outcome_365", "for patients who stopped vs persisted"),
]

df = load_cohort()
chat = st.session_state.setdefault("chat", [])
asked = st.session_state.setdefault("asked", set())


@st.cache_resource
def answer_cache() -> dict:
    """Shared across visitors: the same question never calls Gemini twice (protects the free quota)."""
    return {}


def ask(q: str) -> None:
    st.session_state["pending_q"] = q


# ---------------------------------------------------------------- rendering helpers
def trace_html(trace: list[dict], live: bool = False) -> str:
    done = {t["step"]: t for t in trace}          # last entry per step wins (self-correction)
    failed_final = trace and not trace[-1]["ok"]
    rows, reached_now = [], False
    for key, title, meaning in STEPS:
        t = done.get(key)
        if t:
            cls, icon = ("done", "✓") if t["ok"] else ("fail", "✕")
            rows.append(f'<div class="tstep {cls}"><div class="ic">{icon}</div><div><div class="h">{title}</div>'
                        f'<div class="x">{html.escape(t["detail"])}</div></div><div class="ms">{t["ms"]:,} ms</div></div>')
        elif live and not reached_now and not failed_final:
            reached_now = True
            rows.append(f'<div class="tstep now"><div class="ic">●</div><div><div class="h">{title}…</div>'
                        f'<div class="x">{meaning}</div></div><div class="ms">working</div></div>')
        else:
            rows.append(f'<div class="tstep todo"><div class="ic">·</div><div><div class="h">{title}</div>'
                        f'<div class="x">{meaning}</div></div><div class="ms"></div></div>')
    return f'<div class="trace">{"".join(rows)}</div>'


def retrieval_html(retrieval: list[dict]) -> str:
    chips = []
    top = max((r["score"] for r in retrieval), default=1) or 1
    for r in retrieval:
        width = max(4, min(100, round(100 * r["score"] / top)))
        how = "keyword match" if r["how"] == "keyword" else f"meaning · cosine {r['score']:.2f}"
        chips.append(f'<div class="rchip {"kw" if r["how"] == "keyword" else ""}"><div class="c">{html.escape(r["column"])}</div>'
                     f'<div class="w">{how}</div><div class="bar"><i style="width:{width}%"></i></div></div>')
    return f'<div class="rchips">{"".join(chips)}</div>'


def nice(col: str) -> str:
    return col.replace("_", " ")


def fmt(v) -> str:
    try:
        f = float(v)
        return f"{f:,.0f}" if f.is_integer() else f"{f:,.2f}".rstrip("0").rstrip(".")
    except (TypeError, ValueError):
        return str(v)


def headline(data: pd.DataFrame) -> str:
    """One plain-English sentence summarising the result (rule-based: no extra AI call)."""
    cats = [c for c in data.columns if not pd.api.types.is_numeric_dtype(data[c])]
    nums = [c for c in data.columns if pd.api.types.is_numeric_dtype(data[c]) and not pd.api.types.is_bool_dtype(data[c])]
    if data.empty:
        return "No patients match that question."
    if len(cats) == 1 and nums and 2 <= len(data) <= 25 and "patient_id" not in cats:
        num = nums[-1]
        hi, lo = data.loc[data[num].idxmax()], data.loc[data[num].idxmin()]
        return (f"<b>{html.escape(str(hi[cats[0]]))}</b> has the highest {nice(num)} ({fmt(hi[num])}); "
                f"<b>{html.escape(str(lo[cats[0]]))}</b> the lowest ({fmt(lo[num])}).")
    return f"Here {'is' if len(data) == 1 else 'are'} the <b>{len(data):,}</b> matching row{'s' if len(data) != 1 else ''}."


def chart(data: pd.DataFrame):
    """Pick a chart for the result's shape: category + number -> bars; 2 categories + number -> grouped bars."""
    if not 2 <= len(data) <= 25:
        return None
    cats = [c for c in data.columns if not pd.api.types.is_numeric_dtype(data[c]) or pd.api.types.is_bool_dtype(data[c])]
    nums = [c for c in data.columns if c not in cats]
    if not nums or "patient_id" in cats:
        return None
    num = nums[-1]
    data = data.assign(**{c: data[c].astype(str) for c in cats})
    tip = [alt.Tooltip(c) for c in data.columns]
    if len(cats) == 1:
        top = data[num].max()
        base = alt.Chart(data).encode(
            y=alt.Y(f"{cats[0]}:N", sort="-x", title=None, axis=alt.Axis(labelFontSize=13, labelPadding=8)),
            x=alt.X(f"{num}:Q", title=nice(num), axis=alt.Axis(tickCount=5, grid=True)), tooltip=tip)
        bars = base.mark_bar(cornerRadiusEnd=4, size=22).encode(
            color=alt.value(ACCENT), opacity=alt.condition(alt.datum[num] == top, alt.value(1), alt.value(0.38)))
        text = base.mark_text(align="left", dx=6, fontWeight="bold", color=MUTED).encode(text=alt.Text(f"{num}:Q", format=",.4~f"))
        return (bars + text).properties(height=40 * len(data) + 40)
    if len(cats) == 2:
        return (alt.Chart(data).mark_bar(cornerRadiusEnd=4, size=14)
                .encode(y=alt.Y(f"{cats[0]}:N", title=None), yOffset=f"{cats[1]}:N", x=alt.X(f"{num}:Q", title=nice(num)),
                        color=alt.Color(f"{cats[1]}:N", title=nice(cats[1]), scale=alt.Scale(range=["#E76624", "#338CED", "#00A888"]),
                                        legend=alt.Legend(orient="top")), tooltip=tip)
                .properties(height=34 * len(data) + 60))
    return None


def follow_ups(question: str, sql: str) -> list[tuple[str, str]]:
    """(button label, full question) pairs that extend the last question along a new dimension."""
    base = re.sub(r"[?.!\s]+$", "", question)
    used = (sql or "").lower()
    return [(f"…{words}", f"{base} {words}?") for col, words in FOLLOW_UPS if col not in used][:3]


def show_answer(msg: dict, idx: int) -> None:
    r = msg["result"]
    st.html('<span class="msg-ai"></span>')
    if r["error"]:
        st.html(f'<div class="ans-head">I couldn\'t answer that from this dataset.</div>'
                f'<div class="muted" style="font-size:.88rem;margin-top:6px">{html.escape(r["error"])} '
                'It holds one row per patient: demographics, labs before therapy, adherence (PDC), outcome in year 1 '
                'and the model\'s risk score. Try one of the examples.</div>')
        with st.expander("How I handled it", icon=":material/shield:"):
            st.html(trace_html(r["trace"]))
            if r["sql"]:
                st.code(r["sql"], language="sql")
        return
    data = r["data"]
    if data.shape == (1, 1):
        st.html(f'<div class="bignum"><b>{html.escape(fmt(data.iat[0, 0]))}</b><span>{html.escape(nice(data.columns[0]))}</span></div>')
    else:
        st.html(f'<div class="ans-head">{headline(data)}</div>')
    total_ms = sum(t["ms"] for t in r["trace"])
    st.html('<div class="meta-row">'
            + (f'<span class="cache">⚡ instant · cached answer · 0 AI calls</span>' if msg.get("cached") else f'<span>answered in {total_ms / 1000:.1f} s</span>')
            + f'<span>model {html.escape(str(r["model"]))}</span><span>{len(r["retrieval"])} columns retrieved</span>'
            + f'<span>{len(r["trace"])} steps · {r["attempts"]} attempt{"s" if r["attempts"] > 1 else ""}</span></div>')
    c = chart(data)
    tabs = st.tabs(([":material/bar_chart: Chart"] if c is not None else []) +
                   [":material/table: Table", ":material/code: SQL", ":material/psychology: How I answered"])
    i = 0
    if c is not None:
        tabs[0].altair_chart(c, width="stretch")
        i = 1
    with tabs[i]:
        st.dataframe(data, hide_index=True, width="stretch")
        st.download_button("Download CSV", data.to_csv(index=False), "adhereiq_answer.csv", "text/csv",
                           key=f"dl_{idx}", icon=":material/download:")
    with tabs[i + 1]:
        st.code(sqlglot.transpile(r["sql"], read="duckdb", pretty=True)[0], language="sql")
        st.caption("Exactly what ran. Every query is parsed and checked before it touches the data.")
    with tabs[i + 2]:
        st.html(trace_html(r["trace"]))
        st.html('<div class="mono muted" style="font-size:.74rem;margin-top:14px">columns retrieved for the prompt '
                '(amber = keyword match, blue bar = similarity of meaning)</div>' + retrieval_html(r["retrieval"]))
    if idx == len(chat) - 1:
        st.html('<div class="mono muted" style="font-size:.74rem;margin:16px 0 6px 0">dig deeper</div>')
        cols = st.columns(3)
        for j, (label, q) in enumerate(follow_ups(msg["question"], r["sql"])):
            cols[j].button(label, key=f"fu_{idx}_{j}", on_click=ask, args=(q,), width="stretch",
                           icon=":material/subdirectory_arrow_right:", help=q)


# ---------------------------------------------------------------- landing
if not chat and "pending_q" not in st.session_state:
    st.html(f"""
    <div class="ai-hero">
      <div class="streams"><i style="top:20%;animation-delay:0s"></i><i style="top:46%;animation-delay:2.6s;width:30%"></i>
        <i style="top:74%;animation-delay:5s;width:38%"></i></div>
      <span class="live"><b></b>live · gemini ai · {len(df):,} synthetic patients</span>
      <h1>Talk to your patient data.</h1>
      <p>AdhereIQ tracks whether diabetes patients keep taking <b>semaglutide (Ozempic)</b> and predicts
      <b>who is likely to stop</b>. Ask anything in plain English: no SQL, no dashboards.
      Watch the AI work, then get the answer as a chart.</p>
      <div style="height:34px"></div>
    </div>""")
    with st.container(key="hero_box"):
        typed = st.chat_input("Ask a question, e.g. What share of patients on insulin stopped therapy?", key="hero_input")
        gap("md")
        st.html('<div class="mono muted center" style="font-size:.74rem;margin-bottom:6px">not sure what to ask? try one ↓</div>')
        for row in (EXAMPLES[:3], EXAMPLES[3:]):
            cols = st.columns(3, gap="small")
            for col, q in zip(cols, row):
                col.button(q, key=f"example_{EXAMPLES.index(q)}", on_click=ask, args=(q,), width="stretch",
                           icon=":material/arrow_outward:")
    if typed:
        ask(typed)
        st.rerun()

    gap()
    section("What AdhereIQ does", "One platform, three jobs, each built on the one before.", "the idea", center=True)
    st.html("""<div class="steps">
      <div class="step"><div class="n">01 · track</div><div class="t">Who keeps taking the medicine?</div>
        <div class="d">Pharmacy fills become <b>adherence</b> (PDC: share of days covered) and <b>persistence</b>
        (days until a patient stops). See the Adherence overview.</div></div>
      <div class="step"><div class="n">02 · predict</div><div class="t">Who is likely to stop?</div>
        <div class="d">An <b>XGBoost</b> model scores every patient on the day therapy starts; <b>SHAP</b> explains
        each score. See the Patient risk explorer.</div></div>
      <div class="step"><div class="n">03 · ask</div><div class="t">Explore it by just asking</div>
        <div class="d">This assistant answers questions about the whole cohort and shows exactly how it got
        each answer: columns, SQL, safety checks.</div></div>
    </div>""")

    gap()
    section("How the AI answers", "Every question goes through the same transparent, safety-checked pipeline.",
            "under the hood", center=True)
    st.html("""
    <div class="flow"><div class="wire"><span></span></div>
      <div class="node"><div class="dot">💬</div><div class="k">01 · you</div><div class="t">Ask in English</div>
        <div class="d">“How many women over 65 stopped?”</div></div>
      <div class="node"><div class="dot">🔎</div><div class="k">02 · rag</div><div class="t">Understand</div>
        <div class="d">Finds the matching columns by keyword and meaning</div></div>
      <div class="node"><div class="dot">✨</div><div class="k">03 · llm</div><div class="t">Write SQL</div>
        <div class="d">Gemini drafts one query, guided by worked examples</div></div>
      <div class="node"><div class="dot">🛡️</div><div class="k">04 · guardrails</div><div class="t">Safety check</div>
        <div class="d">Read-only, one table, real columns, row limit</div></div>
      <div class="node"><div class="dot">📊</div><div class="k">05 · answer</div><div class="t">Chart + table</div>
        <div class="d">You see the result, the SQL and every step</div></div>
    </div>""")
    gap("md")
    st.html("""<div class="stats">
      <div><b>1,170</b><small>patients</small></div><div><b>21</b><small>columns understood</small></div>
      <div><b>5</b><small>safety checks / query</small></div><div><b>100<span>%</span></b><small>on a 22-question test</small></div>
      <div><b>₹0</b><small>cost to run</small></div>
    </div>""")
    gap("md")
    st.caption("All data is synthetic (Synthea). Nothing here describes real people or is medical advice.")
    st.stop()

# ---------------------------------------------------------------- conversation
h1, h2 = st.columns([5, 1], vertical_alignment="bottom")
with h1:
    section("Ask AdhereIQ", "Ask follow-ups below. Open “How I answered” on any reply to see the AI's reasoning.", "ai assistant")
with h2:
    if st.button("New chat", icon=":material/add_comment:", width="stretch"):
        st.session_state["chat"] = []
        st.rerun()

if not ai_enabled():
    st.warning("The AI is not configured on this server (no `GEMINI_API_KEY`).")
    st.stop()

for i, msg in enumerate(chat):
    with st.chat_message("user", avatar=":material/person:"):
        st.html('<span class="msg-user"></span>')
        st.markdown(msg["question"])
    with st.chat_message("assistant", avatar=":material/auto_awesome:"):
        show_answer(msg, i)

question = st.chat_input("Ask a follow-up, e.g. …and only for patients on insulin?", key="chat_input")
question = question or st.session_state.pop("pending_q", None)

if question:
    key = " ".join(question.lower().split())
    with st.chat_message("user", avatar=":material/person:"):
        st.html('<span class="msg-user"></span>')
        st.markdown(question)
    with st.chat_message("assistant", avatar=":material/auto_awesome:"):
        st.html('<span class="msg-ai"></span>')
        cache = answer_cache()
        if key in cache:
            chat.append({"question": question, "result": cache[key], "cached": True})
            st.rerun()
        if ai_budget_left() <= 0:
            st.error("You've used this session's free AI questions. Earlier answers still work. Please come back later!")
            st.stop()
        live = st.empty()
        steps: list[dict] = []

        def on_step(entry: dict) -> None:
            steps.append(entry)
            live.html(trace_html(steps, live=True))

        live.html(trace_html([], live=True))
        try:
            r = get_text_to_sql().ask(key, on_step=on_step)
        except Exception as e:
            live.empty()
            st.error("The AI service is busy or out of free quota right now. Please try again in a minute.")
            st.caption(type(e).__name__)
            st.stop()
        spend_ai_call()
        result = {"sql": r.sql, "data": r.data, "error": r.error, "trace": r.trace, "retrieval": r.retrieval,
                  "attempts": r.attempts, "model": r.model}
        if not r.error:
            cache[key] = result
        time.sleep(0.4)            # let the finished timeline show for a moment
    chat.append({"question": question, "result": result, "cached": False})
    st.rerun()

st.caption(f"Free AI questions left this session: {max(ai_budget_left(), 0)} · cached answers are free and instant.")
