"""Overview: who stays on GLP-1 therapy, and does the risk model separate patients?"""
import altair as alt
import pandas as pd
import streamlit as st

from core import (
    ACCENT,
    FAINT,
    MUTED,
    TIER_COLORS,
    TIER_ORDER,
    hero,
    insight,
    kaplan_meier,
    kpi_cards,
    load_cohort,
    section,
)

df = load_cohort()
overall = df["stopped"].mean()
by_tier = (df.groupby("risk_tier")
             .agg(patients=("patient_id", "size"), stopped=("stopped", "mean"), avg_score=("risk_score", "mean"))
             .reindex(TIER_ORDER).reset_index())
rate = by_tier.set_index("risk_tier")["stopped"]
stops = df[df["stopped"]]
early_share = (stops["persistence_days"] <= 60).mean()
missing = df[df["hba1c"].isna()]["stopped"].mean()

hero("glp-1 real-world evidence · synthetic cohort",
     "Who stays on GLP-1 therapy, and who is about to stop?",
     "Type 2 diabetes patients starting semaglutide (Ozempic), followed for their first year. "
     "Adherence is measured from pharmacy fills; an ML model flags who is likely to stop, and why.",
     [f"{len(df):,} patients", "Semaglutide (Ozempic)", "First 365 days", "XGBoost + SHAP", "Gemini AI"])

kpi_cards([
    {"icon": "👥", "label": "Patients", "value": f"{len(df):,}", "note": "started semaglutide", "accent": "var(--marker)"},
    {"icon": "💊", "label": "Adherent", "value": f"{df['is_adherent'].mean():.0%}",
     "note": "PDC ≥ 80% of days covered", "accent": "var(--ok)"},
    {"icon": "📉", "label": "Stopped in year 1", "value": f"{overall:.0%}",
     "note": "gap in supply beyond grace period", "accent": "var(--warn)"},
    {"icon": "🎯", "label": "Stop rate, high-risk tier", "value": f"{rate['High']:.0%}",
     "note": f"vs {rate['Low']:.0%} in the low-risk tier", "accent": "var(--alarm)"},
    {"icon": "⏱️", "label": "Stops in first 60 days", "value": f"{early_share:.0%}",
     "note": "the dose-titration window", "accent": "var(--flow)"},
])

with st.container(border=True):
    c1, c2 = st.columns([4, 1.2], vertical_alignment="center")
    c1.html('<div class="mono" style="color:var(--flow);font-size:.76rem">✨ ai assistant</div>'
            '<div style="font-size:1.1rem;font-weight:600;margin-top:2px">Have a question these charts don\'t answer? '
            'Ask AdhereIQ in plain English.</div>')
    c2.page_link("views/cohort_builder.py", label="Ask the AI", icon=":material/auto_awesome:", width="stretch")

left, right = st.columns([2.3, 1], gap="large")

with left:
    tab1, tab2, tab3 = st.tabs([":material/show_chart: Persistence curve",
                                ":material/bar_chart: Risk tiers",
                                ":material/groups: Who stops?"])
    with tab1:
        section("Share of patients still on therapy",
                "Kaplan-Meier curve by model risk tier. Hover to read exact values.", "persistence")
        curves = []
        for tier in TIER_ORDER:
            sub = df[df["risk_tier"] == tier]
            curves.append(kaplan_meier(sub["persistence_days"], sub["stopped"]).assign(group=f"{tier} risk"))
        curves.append(kaplan_meier(df["persistence_days"], df["stopped"]).assign(group="All patients"))
        data = pd.concat(curves)
        domain = [f"{t} risk" for t in TIER_ORDER] + ["All patients"]
        hover = alt.selection_point(fields=["day"], nearest=True, on="pointerover", empty=False)
        X = alt.X("day:Q", title="Days since therapy start", scale=alt.Scale(domain=[0, 365], nice=False))
        Y = alt.Y("still_on_therapy:Q", title="Still on therapy", axis=alt.Axis(format="%"),
                  scale=alt.Scale(domain=[0.3, 1.02], nice=False))
        base = alt.Chart(data).encode(
            x=X, y=Y,
            color=alt.Color("group:N", title=None, scale=alt.Scale(domain=domain, range=TIER_COLORS + [MUTED]),
                            legend=alt.Legend(orient="top")),
        )
        lines = base.mark_line(interpolate="step-after", strokeWidth=3).encode(
            strokeDash=alt.condition(alt.datum.group == "All patients", alt.value([6, 4]), alt.value([1, 0])))
        band = (alt.Chart(pd.DataFrame({"day": [0], "end": [60]}))
                .mark_rect(opacity=0.10, color=ACCENT).encode(x=X, x2="end:Q"))
        band_label = (alt.Chart(pd.DataFrame({"day": [30], "still_on_therapy": [0.34], "t": ["dose titration"]}))
                      .mark_text(color=ACCENT, fontWeight="bold", fontSize=11).encode(x=X, y=Y, text="t:N"))
        rule = (alt.Chart(data).mark_rule(color=MUTED)
                .encode(x=X, opacity=alt.condition(hover, alt.value(0.6), alt.value(0))).add_params(hover))
        points = base.mark_circle(size=70).encode(
            opacity=alt.condition(hover, alt.value(1), alt.value(0)),
            tooltip=["group:N", "day:Q", alt.Tooltip("still_on_therapy:Q", format=".1%", title="still on therapy")])
        st.altair_chart((band + band_label + lines + rule + points).properties(height=380), width="stretch")
        st.caption("Patients who die or reach the data cut-off are *censored*: they leave the curve "
                   "without counting as a stop. Steps every ~90 days are prescription check-ins.")

    with tab2:
        section("Does the model separate patients?", "Actual stop rate within one year, by predicted risk tier.", "model check")
        bars = (alt.Chart(by_tier)
                .mark_bar(cornerRadiusTopLeft=10, cornerRadiusTopRight=10, size=90)
                .encode(x=alt.X("risk_tier:N", sort=TIER_ORDER, title=None, axis=alt.Axis(labelAngle=0, labelFontSize=13)),
                        y=alt.Y("stopped:Q", title="Actually stopped", axis=alt.Axis(format="%")),
                        color=alt.Color("risk_tier:N", scale=alt.Scale(domain=TIER_ORDER, range=TIER_COLORS), legend=None),
                        tooltip=["risk_tier", "patients", alt.Tooltip("stopped:Q", format=".1%"),
                                 alt.Tooltip("avg_score:Q", format=".3f", title="avg predicted risk")]))
        labels = bars.mark_text(dy=-12, fontWeight="bold", fontSize=15, color=MUTED).encode(text=alt.Text("stopped:Q", format=".0%"))
        avg = (alt.Chart(pd.DataFrame({"y": [overall]})).mark_rule(strokeDash=[6, 4], color=MUTED)
               .encode(y="y:Q"))
        st.altair_chart((bars + labels + avg).properties(height=360), width="stretch")
        st.caption(f"Dashed line = overall rate ({overall:.0%}). High = top 20% of model scores, "
                   "Medium = next 30%, Low = remaining 50%.")

    with tab3:
        section("Stop rate by patient group", "Orange = above the overall rate, aqua = below. Associations in synthetic data, not causes.", "subgroups")
        groups = pd.concat([
            df.assign(group="Age", value=pd.cut(df["age"], [0, 49, 64, 200], labels=["< 50", "50–64", "65+"]).astype(str)),
            df.assign(group="Income", value=pd.cut(df["income"], [-1, 40000, 10**9], labels=["≤ $40k", "> $40k"]).astype(str)),
            df.assign(group="HbA1c", value=df["hba1c"].map(
                lambda v: "not recorded" if pd.isna(v) else ("≥ 8 (poor control)" if v >= 8 else "< 8"))),
            df.assign(group="Insulin", value=df["on_insulin"].map({1: "on insulin", 0: "no insulin"})),
            df.assign(group="Social isolation", value=df["socially_isolated"].map({1: "isolated", 0: "not isolated"})),
        ])
        summary = groups.groupby(["group", "value"]).agg(patients=("patient_id", "size"),
                                                          stopped=("stopped", "mean")).reset_index()
        summary["label"] = summary["group"] + " · " + summary["value"]
        order = ["Age · < 50", "Age · 50–64", "Age · 65+", "HbA1c · < 8", "HbA1c · ≥ 8 (poor control)",
                 "HbA1c · not recorded", "Income · > $40k", "Income · ≤ $40k", "Insulin · no insulin",
                 "Insulin · on insulin", "Social isolation · not isolated", "Social isolation · isolated"]
        dots = alt.Chart(summary).encode(
            y=alt.Y("label:N", sort=order, title=None, axis=alt.Axis(labelFontSize=12, labelLimit=260)),
            x=alt.X("stopped:Q", title="Stopped within 1 year", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 0.6])))
        stems = dots.mark_bar(size=3, color=FAINT)                     # thin bar from 0 = lollipop stem
        heads = dots.mark_circle(size=260, opacity=1).encode(
            color=alt.condition(alt.datum.stopped > overall, alt.value("#E76624"), alt.value("#00A888")),
            tooltip=["group", "value", "patients", alt.Tooltip("stopped:Q", format=".1%")])
        text = dots.mark_text(dx=18, fontWeight="bold", fontSize=11, align="left", color=MUTED).encode(text=alt.Text("stopped:Q", format=".0%"))
        avg = alt.Chart(pd.DataFrame({"x": [overall]})).mark_rule(strokeDash=[6, 4], color=MUTED).encode(x="x:Q")
        st.altair_chart((stems + avg + heads + text).properties(height=440), width="stretch")

with right:
    section("Key insights", eyebrow="insights")
    insight("titration is the danger zone", f"{early_share:.0%} of stops",
            "happen in the first 60 days, while the dose is being increased.")
    insight("the model ranks risk well", f"{rate['High'] / rate['Low']:.1f}× higher",
            f"stop rate in the high-risk tier ({rate['High']:.0%}) than the low-risk tier ({rate['Low']:.0%}).", "var(--alarm)")
    insight("missing labs are a warning sign", f"{missing:.0%} stopped",
            f"among patients with no valid HbA1c on record, vs {overall:.0%} overall.", "var(--warn)")
    insight("adherence ≠ persistence", f"{df['pdc'].mean():.2f} average PDC",
            "Patients can stay on therapy yet still miss days of medicine; both are tracked.", "var(--marker)")
