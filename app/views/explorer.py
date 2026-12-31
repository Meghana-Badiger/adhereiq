"""Patient risk explorer: filter patients, pick one, read why the model flagged them."""
import html

import altair as alt
import pandas as pd
import streamlit as st

from ai.narrative import explain
from core import (
    FAINT,
    MUTED,
    TIER_COLOR,
    TIER_ORDER,
    ai_budget_left,
    ai_enabled,
    hero,
    load_cohort,
    section,
    spend_ai_call,
    tier_badge,
)

df = load_cohort()

SHORT = {"latest_hba1c": "HbA1c", "income": "income", "latest_bmi": "BMI", "latest_systolic_bp": "blood pressure",
         "days_since_last_hba1c": "time since HbA1c test", "age_at_index": "age", "is_female": "sex",
         "years_with_diabetes": "years with diabetes", "n_active_meds": "other medicines",
         "n_active_conditions": "conditions", "has_social_isolation": "social isolation",
         "on_insulin": "insulin", "n_visits_365d": "visits", "n_er_visits_365d": "ER visits"}

hero("patient risk explorer · xgboost + shap",
     "Find the patients most likely to stop, and see why",
     "Every patient was scored at therapy start by the XGBoost model. SHAP shows which facts pushed "
     "each score up; Gemini turns them into a short, fact-checked explanation.")

# ---------- Filters ----------
with st.container(border=True):
    f1, f2, f3, f4 = st.columns([1.7, 1.2, 1.8, 2.6])
    tiers = f1.pills("Risk tier", TIER_ORDER, selection_mode="multi", default=["High"])
    sex = f2.segmented_control("Sex", ["All", "F", "M"], default="All")
    age = f3.slider("Age", int(df["age"].min()), int(df["age"].max()),
                    (int(df["age"].min()), int(df["age"].max())))
    flags = f4.pills("Only patients who are", ["on insulin", "isolated", "low income"], selection_mode="multi")

view = df[df["risk_tier"].isin(tiers or TIER_ORDER) & df["age"].between(*age)]
if sex and sex != "All":
    view = view[view["gender"] == sex]
if "on insulin" in flags:
    view = view[view["on_insulin"] == 1]
if "isolated" in flags:
    view = view[view["socially_isolated"] == 1]
if "low income" in flags:
    view = view[view["income"] <= 40000]
view = view.sort_values("risk_score", ascending=False).reset_index(drop=True)

section(f"{len(view):,} patients match", "Sorted by risk. Click a row to open the patient card.", "cohort")
drivers = view["top_risk_factors"].map(lambda v: " · ".join(SHORT.get(f.strip(), f.strip()) for f in str(v).split(",")))
table = view.assign(patient=view["patient_id"].str[:8], drivers=drivers)[
    ["patient", "risk_tier", "risk_score", "drivers", "age", "gender", "income", "hba1c", "bmi"]]
event = st.dataframe(
    table, hide_index=True, width="stretch", height=300, on_select="rerun", selection_mode="single-row",
    column_config={
        "patient": "Patient", "risk_tier": "Tier", "age": "Age", "gender": "Sex",
        "risk_score": st.column_config.ProgressColumn("Risk score", min_value=0.0,
                                                      max_value=float(df["risk_score"].max()), format="%.3f"),
        "drivers": st.column_config.TextColumn("Top model drivers (SHAP)", width="large"),
        "income": st.column_config.NumberColumn("Income", format="$%d"),
        "hba1c": st.column_config.NumberColumn("HbA1c %", format="%.1f"),
        "bmi": st.column_config.NumberColumn("BMI", format="%.1f"),
    },
)

rows = event.selection.rows
if not rows:
    st.info("Select a patient in the table to open their risk card.", icon=":material/touch_app:")
    st.stop()

row = view.iloc[rows[0]]
pct = (df["risk_score"] < row["risk_score"]).mean()          # share of patients with a lower score
top = max(1, round(100 * (df["risk_score"] >= row["risk_score"]).mean()))   # "top X%" (ties included)

# ---------- Patient card ----------
with st.container(border=True):
    st.html(f'<div class="pheader"><span class="pid">Patient {html.escape(row["patient_id"][:8])}</span>'
            f'{tier_badge(row["risk_tier"])}<span class="meta">top {top}% of risk scores · '
            f'id {html.escape(row["patient_id"])}</span></div>')

    g, facts_col = st.columns([1, 2.4], gap="large")
    with g:
        color = TIER_COLOR[row["risk_tier"]]
        gauge = pd.DataFrame({"part": ["score", "rest"], "v": [pct, 1 - pct]})
        donut = (alt.Chart(gauge).mark_arc(innerRadius=62, outerRadius=86, cornerRadius=6)
                 .encode(theta="v:Q", color=alt.Color("part:N", scale=alt.Scale(domain=["score", "rest"],
                                                                               range=[color, FAINT]), legend=None),
                         order=alt.Order("part:N", sort="descending")))
        center = (alt.Chart(pd.DataFrame({"t": [f"{row['risk_score']:.2f}"]}))
                  .mark_text(fontSize=30, fontWeight="bold", color=MUTED).encode(text="t:N"))
        sub = (alt.Chart(pd.DataFrame({"t": ["risk score"]}))
               .mark_text(fontSize=11, dy=26, color=MUTED).encode(text="t:N"))
        st.altair_chart((donut + center + sub).properties(height=210), width="stretch")

    with facts_col:
        def fact(k, v, flag=False):
            return f'<div class="fact{" flag" if flag else ""}"><div class="k">{k}</div><div class="v">{html.escape(str(v))}</div></div>'
        hba1c = "not recorded" if pd.isna(row["hba1c"]) else f"{row['hba1c']:.1f}%"
        cards = [
            fact("Age", int(row["age"]), row["age"] >= 65),
            fact("Sex", {"F": "Female", "M": "Male"}[row["gender"]]),
            fact("Income", f"${int(row['income']):,}", row["income"] <= 40000),
            fact("HbA1c", hba1c, pd.isna(row["hba1c"]) or row["hba1c"] >= 8),
            fact("BMI", f"{row['bmi']:.1f}", row["bmi"] >= 35),
            fact("Insulin", "Yes" if row["on_insulin"] else "No", bool(row["on_insulin"])),
            fact("Isolated", "Yes" if row["socially_isolated"] else "No", bool(row["socially_isolated"])),
            fact("ER visits (1 yr)", int(row["er_visits_last_year"]), row["er_visits_last_year"] >= 2),
            fact("Other medicines", int(row["other_medications"])),
            fact("Visits (1 yr)", int(row["visits_last_year"])),
        ]
        st.html(f'<div class="facts">{"".join(cards)}</div>')
        st.caption("Facts measured before therapy start. Red = a known risk signal in this cohort.")
        chips = "".join(f'<span class="chip light">{html.escape(SHORT.get(f.strip(), f.strip()))}</span>'
                        for f in str(row["top_risk_factors"]).split(","))
        st.html(f'<div style="margin-top:8px;display:flex;align-items:center;gap:10px;flex-wrap:wrap">'
                f'<span class="mono muted" style="font-size:.76rem">top model drivers</span>'
                f'<span class="chips" style="margin:0">{chips}</span></div>')

    # ---------- Explanation ----------
    section("Why this patient was flagged", eyebrow="explanation")
    cache = st.session_state.setdefault("narratives", {})
    pid = row["patient_id"]
    n = cache.get(pid)
    if n is None and ai_enabled() and ai_budget_left() > 0:
        b1, b2 = st.columns([1, 3])
        if b1.button("Explain with AI", type="primary", icon=":material/auto_awesome:", width="stretch"):
            with st.spinner("Writing a grounded explanation..."):
                n = explain(row)
            spend_ai_call()
            cache[pid] = n
            st.rerun()
        b2.caption(f"Gemini rewrites only the facts above; code rejects invented numbers and medical advice. "
                   f"AI explanations left this session: {ai_budget_left()}.")
        n = explain(row, use_llm=False)
    elif n is None:
        n = explain(row, use_llm=False)

    text, disclaimer = n.text.split("\n\n")[0], n.text.split("\n\n")[-1]
    source = (f"✨ Written by Gemini ({n.source.split(':', 1)[1]}) · fact-checked by code"
              if n.source.startswith("llm:") else "Rule-based summary (no AI)")
    note = f" · {n.note}" if n.note else ""
    st.html(f'<div class="story">{html.escape(text)}<span class="src">{html.escape(source + note)}<br>'
            f'{html.escape(disclaimer)}</span></div>')

    with st.expander("What actually happened (not used by the model)", icon=":material/visibility:"):
        o1, o2, o3 = st.columns(3)
        o1.metric("Outcome in year 1", row["outcome_365"].replace("_", " ").replace("censored ", "censored: "))
        o2.metric("Days on therapy", int(row["persistence_days"]))
        o3.metric("PDC (days covered)", f"{row['pdc']:.0%}")
        st.caption("Shown only to compare the prediction with reality. Using these as inputs would leak the future.")
