import streamlit as st
import altair as alt

from model import ModelConfig, default_parameters, run_scenario

st.set_page_config(page_title="Land-use carbon model (SE)", layout="wide")
st.title("Klimateffekter av förändrad markanvändning (Gotaland/Svealand)")
st.caption("Streamlit-demo: arlig dC och CO2e ar 1-50. Parametrar i model.py ar placeholders.")

cfg = ModelConfig()
landuses, forests = default_parameters()

c1, c2, c3, c4 = st.columns(4)
with c1:
    scenario = st.selectbox("Scenario", list("ABCDEFGHIJKL"), index=3)
with c2:
    zone = st.selectbox("Klimatzon", list(cfg.zones), index=0)
with c3:
    bon_from = st.selectbox("Bonitet fran", list(cfg.bonitets), index=6)
with c4:
    bon_to = st.selectbox("Bonitet till", list(cfg.bonitets), index=6)

res = run_scenario(cfg, landuses, forests, scenario, zone, int(bon_from), int(bon_to))

st.subheader("Tabell")
st.dataframe(res, use_container_width=True, height=420)

st.subheader("CO2e-utveckling")
melt = res[["Year", "CO2e_kgCO2_ha", "CO2e_cum_kgCO2_ha"]].melt("Year", var_name="Serie", value_name="Varde")
chart = alt.Chart(melt).mark_line().encode(
    x="Year:Q",
    y="Varde:Q",
    color="Serie:N",
    tooltip=["Year", "Serie", "Varde"],
).properties(height=360)

st.altair_chart(chart, use_container_width=True)
