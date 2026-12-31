"""AdhereIQ: GLP-1 therapy adherence & discontinuation-risk app (synthetic data).

Run locally from the repo root:  streamlit run app/streamlit_app.py
"""
import streamlit as st

from core import ASSETS, DISCLAIMER, inject_css, load_secrets, theme_switch

st.set_page_config(page_title="AdhereIQ", page_icon=":pill:", layout="wide")
load_secrets()
inject_css()
st.logo(str(ASSETS / "logo.svg"), icon_image=str(ASSETS / "icon.svg"), size="large")

pages = [
    st.Page("views/cohort_builder.py", title="Ask AdhereIQ (AI)", icon=":material/auto_awesome:", default=True),
    st.Page("views/overview.py", title="Adherence overview", icon=":material/monitoring:"),
    st.Page("views/explorer.py", title="Patient risk explorer", icon=":material/person_search:"),
    st.Page("views/about.py", title="How it's built", icon=":material/info:"),
]

nav = st.navigation(pages)

# Sidebar BEFORE .run(): a page may call st.stop(), which would skip anything after it
with st.sidebar:
    theme_switch()
    st.html('''<div class="insight" style="margin-top:6px">
      <div class="t">what is this?</div>
      <div class="d">An AI-powered platform that tracks whether diabetes patients keep taking
      <b style="color:var(--ink)">Ozempic</b>, predicts who will stop, and answers your questions in plain English.</div>
    </div>''')
    st.page_link("views/cohort_builder.py", label="Ask the AI a question", icon=":material/arrow_outward:")
    st.caption(DISCLAIMER)

nav.run()
