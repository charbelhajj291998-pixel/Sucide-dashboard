"""
MSBA382 Healthcare Analytics — Individual Project
Suicide Rates & Mental-Illness Burden: A Global Population-Level Dashboard

Consultant dashboard exploring WHAT patterns explain suicide rates across
countries (1990-2016): demographics (sex, age), geography, socioeconomics,
and mental-illness burden — framed with public-health measures (rate per
100k, prevalence, risk factors).

Run locally:   streamlit run app.py
"""

import os
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

from data_utils import load_data, rate_by, AGE_ORDER

# --------------------------------------------------------------------------- #
# Page config + light clinical styling
# --------------------------------------------------------------------------- #
st.set_page_config(page_title="Suicide & Mental-Health Burden | MSBA382",
                   page_icon="🩺", layout="wide")

INK = "#1f2a37"
TEAL = "#2c6e7f"
CLAY = "#c08457"
MUTED = "#6b7785"
SEQ = "Teal"  # calm sequential scale for maps (avoids alarmist red)

st.markdown(f"""
<style>
.block-container {{padding-top: 2rem; padding-bottom: 3rem;}}
h1, h2, h3 {{color: {INK};}}
.kpi-card {{
    background:#ffffff; border:1px solid #e6eaee; border-radius:14px;
    padding:18px 20px; box-shadow:0 1px 2px rgba(20,40,60,.04);
}}
.kpi-num {{font-size:30px; font-weight:700; color:{TEAL}; line-height:1.1;}}
.kpi-lbl {{font-size:13px; color:{MUTED}; margin-top:4px;}}
.note {{
    background:#fbf6f0; border-left:4px solid {CLAY}; border-radius:6px;
    padding:12px 16px; font-size:14px; color:#5a4633;
}}
.support {{font-size:12.5px; color:{MUTED}; border-top:1px solid #e6eaee;
    margin-top:30px; padding-top:12px;}}
</style>
""", unsafe_allow_html=True)


@st.cache_data(show_spinner=False)
def get_data():
    return load_data()


# --------------------------------------------------------------------------- #
# Password landing page (brief asks for a password-protected landing page)
# --------------------------------------------------------------------------- #
APP_PASSWORD = "MSBA382"


def password_gate():
    if st.session_state.get("auth_ok"):
        return True

    col = st.columns([1, 1.2, 1])[1]
    with col:
        st.markdown("<div style='height:6vh'></div>", unsafe_allow_html=True)
        st.markdown(f"<h1 style='text-align:center;color:{TEAL};margin-bottom:0'>🩺 Global Suicide &amp; "
                    "Mental-Health Burden</h1>", unsafe_allow_html=True)
        st.markdown(f"<p style='text-align:center;color:{MUTED}'>MSBA382 — Healthcare Analytics · "
                    "Consultant Dashboard</p>", unsafe_allow_html=True)
        st.markdown("<div style='height:2vh'></div>", unsafe_allow_html=True)
        pw = st.text_input("Enter access password", type="password",
                           placeholder="Password")
        if st.button("Enter dashboard", use_container_width=True, type="primary"):
            if pw == APP_PASSWORD:
                st.session_state["auth_ok"] = True
                st.rerun()
            else:
                st.error("Incorrect password.")
        st.caption("Demo access password: **MSBA382**")
    return False


if not password_gate():
    st.stop()

full, cy = get_data()

# --------------------------------------------------------------------------- #
# Sidebar filters
# --------------------------------------------------------------------------- #
st.sidebar.header("Filters")
yr_min, yr_max = int(cy.year.min()), int(cy.year.max())
yr = st.sidebar.slider("Year range", yr_min, yr_max, (yr_min, yr_max))

all_countries = sorted(cy.country.unique())
sel_countries = st.sidebar.multiselect(
    "Countries (blank = all)", all_countries, default=[])

sex_opt = st.sidebar.radio("Sex", ["Both", "male", "female"], horizontal=True)

st.sidebar.markdown("---")
st.sidebar.caption("**Sources**  \n"
                   "WHO / World Bank / UNDP — suicide rates 1985–2016 (Kaggle)  \n"
                   "IHME GBD 2019 via Our World in Data — mental-illness prevalence")
if st.sidebar.button("Log out"):
    st.session_state["auth_ok"] = False
    st.rerun()


def apply_filters(d, country_col="country"):
    m = (d.year >= yr[0]) & (d.year <= yr[1])
    if sel_countries:
        m &= d[country_col].isin(sel_countries)
    d = d[m]
    if sex_opt != "Both" and "sex" in d.columns:
        d = d[d.sex == sex_opt]
    return d


f_full = apply_filters(full)
f_cy = apply_filters(cy)

# --------------------------------------------------------------------------- #
# Header
# --------------------------------------------------------------------------- #
st.title("Global Suicide & Mental-Illness Burden")
st.markdown(
    f"<p style='color:{MUTED};font-size:15px;margin-top:-8px'>"
    "What explains suicide rates across countries — demographics, geography, "
    "or mental-illness burden? A population-level (ecological) view, 1990–2016."
    "</p>", unsafe_allow_html=True)

tabs = st.tabs(["Overview", "Geographic Map", "Trends Over Time",
                "Gender & Age", "Mental-Illness Burden", "Prediction (bonus)"])

# --------------------------------------------------------------------------- #
# TAB 1 — Overview / KPIs
# --------------------------------------------------------------------------- #
with tabs[0]:
    st.subheader("The burden at a glance")

    overall = f_full["suicides_no"].sum() / f_full["population"].sum() * 100000 \
        if len(f_full) else np.nan
    m_rate = rate_by(full[full.sex == "male"].pipe(apply_filters), "sex")
    # safer male/female rates on current filter (sex filter aware)
    base = apply_filters(full)
    mr = base[base.sex == "male"]
    fr = base[base.sex == "female"]
    male_rate = mr.suicides_no.sum() / mr.population.sum() * 100000 if len(mr) else np.nan
    female_rate = fr.suicides_no.sum() / fr.population.sum() * 100000 if len(fr) else np.nan
    ratio = male_rate / female_rate if female_rate else np.nan

    c1, c2, c3, c4 = st.columns(4)
    for col, num, lbl in [
        (c1, f"{f_cy.country.nunique()}", "Countries"),
        (c2, f"{overall:.1f}", "Suicides per 100k (overall)"),
        (c3, f"{ratio:.1f}×", "Male : female rate"),
        (c4, f"{yr[0]}–{yr[1]}", "Years covered"),
    ]:
        col.markdown(f"<div class='kpi-card'><div class='kpi-num'>{num}</div>"
                     f"<div class='kpi-lbl'>{lbl}</div></div>", unsafe_allow_html=True)

    st.markdown("<div style='height:14px'></div>", unsafe_allow_html=True)
    st.markdown(
        "<div class='note'><b>What this dashboard answers</b><br>"
        "1. Where is the suicide burden highest? (geographic map)<br>"
        "2. How has it changed over time? (trends)<br>"
        "3. Who is most at risk? (gender &amp; age distribution)<br>"
        "4. Does mental-illness burden explain it? (risk-factor analysis)<br>"
        "5. Can we predict a country's rate from its risk factors? (regression)"
        "</div>", unsafe_allow_html=True)

    st.markdown("##### Headline finding")
    st.write(
        "The strongest, cleanest signals are **demographic** (men and older "
        "adults) and **geographic** (an Eastern-European / post-Soviet cluster). "
        "Country-level mental-illness prevalence, on its own, is only **weakly** "
        "related to suicide rate — pointing to broader **social determinants of "
        "health** rather than clinical prevalence alone.")

# --------------------------------------------------------------------------- #
# TAB 2 — Geographic map
# --------------------------------------------------------------------------- #
with tabs[1]:
    st.subheader("Where is the suicide burden highest?")
    map_year = st.slider("Year", yr[0], yr[1], yr[1], key="mapyear")
    md = cy[cy.year == map_year].copy()
    if sel_countries:
        md = md[md.country.isin(sel_countries)]

    if len(md):
        fig = px.choropleth(
            md, locations="code", color="suicide_rate_100k",
            hover_name="country",
            hover_data={"code": False, "suicide_rate_100k": ":.1f",
                        "depression": ":.1f"},
            color_continuous_scale=SEQ, range_color=(0, 35),
            labels={"suicide_rate_100k": "Rate /100k"})
        fig.update_layout(height=520, margin=dict(l=0, r=0, t=10, b=0),
                          coloraxis_colorbar=dict(title="Per 100k"),
                          geo=dict(showframe=False, projection_type="natural earth"))
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No data for the current filter.")

    topn = (md.sort_values("suicide_rate_100k", ascending=False)
              .head(10)[["country", "suicide_rate_100k"]])
    st.markdown(f"**Highest-rate countries in {map_year}**")
    fig2 = px.bar(topn.sort_values("suicide_rate_100k"),
                  x="suicide_rate_100k", y="country", orientation="h",
                  color_discrete_sequence=[TEAL],
                  labels={"suicide_rate_100k": "Suicides per 100k", "country": ""})
    fig2.update_layout(height=320, margin=dict(l=0, r=0, t=6, b=0))
    st.plotly_chart(fig2, use_container_width=True)

# --------------------------------------------------------------------------- #
# TAB 3 — Trends over time
# --------------------------------------------------------------------------- #
with tabs[2]:
    st.subheader("How has the suicide rate changed over time?")

    def yearly_rate(d):
        return (d.groupby("year")
                 .apply(lambda x: x.suicides_no.sum() / x.population.sum() * 100000,
                        include_groups=False)
                 .reset_index(name="rate"))

    glob = yearly_rate(f_full)
    fig = px.line(glob, x="year", y="rate", markers=True,
                  color_discrete_sequence=[TEAL],
                  labels={"rate": "Suicides per 100k", "year": "Year"})
    fig.update_layout(height=380, margin=dict(l=0, r=0, t=10, b=0))
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("**By sex over time**")
    base = apply_filters(full)
    bysex = (base.groupby(["year", "sex"])
                 .apply(lambda x: x.suicides_no.sum() / x.population.sum() * 100000,
                        include_groups=False).reset_index(name="rate"))
    fig3 = px.line(bysex, x="year", y="rate", color="sex", markers=True,
                   color_discrete_map={"male": TEAL, "female": CLAY},
                   labels={"rate": "Suicides per 100k", "year": "Year"})
    fig3.update_layout(height=360, margin=dict(l=0, r=0, t=10, b=0))
    st.plotly_chart(fig3, use_container_width=True)

# --------------------------------------------------------------------------- #
# TAB 4 — Gender & Age distribution
# --------------------------------------------------------------------------- #
with tabs[3]:
    st.subheader("Who is most at risk?")
    base = apply_filters(full)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**By sex**")
        g = (base.groupby("sex")
                 .apply(lambda x: x.suicides_no.sum() / x.population.sum() * 100000,
                        include_groups=False).reset_index(name="rate"))
        fig = px.bar(g, x="sex", y="rate", color="sex",
                     color_discrete_map={"male": TEAL, "female": CLAY},
                     labels={"rate": "Suicides per 100k", "sex": ""})
        fig.update_layout(height=360, showlegend=False, margin=dict(l=0, r=0, t=6, b=0))
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        st.markdown("**By age group**")
        a = (base.groupby("age")
                 .apply(lambda x: x.suicides_no.sum() / x.population.sum() * 100000,
                        include_groups=False).reindex(AGE_ORDER).reset_index(name="rate"))
        fig = px.bar(a, x="age", y="rate", color_discrete_sequence=[TEAL],
                     labels={"rate": "Suicides per 100k", "age": ""})
        fig.update_layout(height=360, margin=dict(l=0, r=0, t=6, b=0))
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("**Sex × age — where risk concentrates**")
    pivot = (base.groupby(["age", "sex"])
                 .apply(lambda x: x.suicides_no.sum() / x.population.sum() * 100000,
                        include_groups=False).reset_index(name="rate"))
    heat = pivot.pivot(index="age", columns="sex", values="rate").reindex(AGE_ORDER)
    fig = px.imshow(heat, color_continuous_scale=SEQ, aspect="auto",
                    labels=dict(color="Rate /100k"), text_auto=".1f")
    fig.update_layout(height=380, margin=dict(l=0, r=0, t=6, b=0))
    st.plotly_chart(fig, use_container_width=True)

# --------------------------------------------------------------------------- #
# TAB 5 — Mental-illness burden (subtypes + honest risk-factor link)
# --------------------------------------------------------------------------- #
with tabs[4]:
    st.subheader("Does mental-illness burden explain suicide rates?")

    illness = ["depression", "anxiety", "bipolar", "schizophrenia", "eating"]
    mean_prev = f_cy[illness].mean().reset_index()
    mean_prev.columns = ["disorder", "prevalence"]
    st.markdown("**Mental-illness subtypes — average prevalence (% of population)**")
    fig = px.bar(mean_prev.sort_values("prevalence"), x="prevalence", y="disorder",
                 orientation="h", color_discrete_sequence=[CLAY],
                 labels={"prevalence": "Share of population (%)", "disorder": ""})
    fig.update_layout(height=300, margin=dict(l=0, r=0, t=6, b=0))
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("**Risk-factor check: prevalence vs suicide rate (each point = a country-year)**")
    factor = st.selectbox("Mental-illness factor", ["depression", "anxiety"], index=0)
    sc = f_cy.dropna(subset=[factor, "suicide_rate_100k"])
    corr = sc[factor].corr(sc["suicide_rate_100k"])
    fig = px.scatter(sc, x=factor, y="suicide_rate_100k",
                     hover_name="country", opacity=0.5,
                     color_discrete_sequence=[TEAL],
                     labels={factor: f"{factor.title()} prevalence (%)",
                             "suicide_rate_100k": "Suicides per 100k"})
    # manual least-squares trendline (avoids statsmodels dependency)
    if len(sc) > 2:
        slope, intercept = np.polyfit(sc[factor], sc["suicide_rate_100k"], 1)
        xs = np.array([sc[factor].min(), sc[factor].max()])
        fig.add_trace(go.Scatter(x=xs, y=slope * xs + intercept, mode="lines",
                                 line=dict(color=CLAY, width=3), name="trend"))
    fig.update_layout(height=420, margin=dict(l=0, r=0, t=6, b=0), showlegend=False)
    st.plotly_chart(fig, use_container_width=True)

    st.markdown(
        f"<div class='note'><b>Correlation = {corr:+.2f} — weak.</b> "
        "Country-level mental-illness prevalence does <b>not</b> strongly explain "
        "suicide rate. This is the <b>ecological fallacy</b>: a relationship seen at "
        "the population level need not hold for individuals. High reported prevalence "
        "often reflects better diagnosis in wealthier countries, while the highest "
        "suicide rates sit in post-Soviet states where alcohol and social rupture "
        "dominate — i.e. broader <b>social determinants of health</b>.</div>",
        unsafe_allow_html=True)

# --------------------------------------------------------------------------- #
# TAB 6 — Prediction (bonus): regression
# --------------------------------------------------------------------------- #
with tabs[5]:
    st.subheader("Predicting a country's suicide rate from its risk factors")

    d = f_cy.dropna(subset=["suicide_rate_100k", "depression", "anxiety",
                            "gdp_per_capita"]).copy()
    d["log_gdp"] = np.log10(d["gdp_per_capita"].clip(lower=1))
    feats = ["depression", "anxiety", "log_gdp"]
    X, y = d[feats].values, d["suicide_rate_100k"].values

    if len(d) > 30:
        model = LinearRegression().fit(X, y)
        r2 = r2_score(y, model.predict(X))

        coef = pd.DataFrame({"factor": ["Depression prevalence",
                                        "Anxiety prevalence", "log GDP/capita"],
                             "effect": model.coef_})
        c1, c2 = st.columns([1.3, 1])
        with c1:
            fig = px.bar(coef, x="effect", y="factor", orientation="h",
                         color="effect", color_continuous_scale=[CLAY, TEAL],
                         labels={"effect": "Effect on suicides per 100k", "factor": ""})
            fig.update_layout(height=300, coloraxis_showscale=False,
                              margin=dict(l=0, r=0, t=6, b=0))
            st.plotly_chart(fig, use_container_width=True)
        with c2:
            st.markdown(f"<div class='kpi-card'><div class='kpi-num'>{r2:.2f}</div>"
                        "<div class='kpi-lbl'>R² (variance explained)</div></div>",
                        unsafe_allow_html=True)
            st.caption("A modest R² confirms the story: these factors explain only "
                       "part of the variation — demographics and geography carry the rest.")

        st.markdown("**Try it — estimate a rate from risk factors**")
        cc = st.columns(3)
        dep = cc[0].slider("Depression prevalence (%)",
                           float(d.depression.min()), float(d.depression.max()),
                           float(d.depression.median()))
        anx = cc[1].slider("Anxiety prevalence (%)",
                           float(d.anxiety.min()), float(d.anxiety.max()),
                           float(d.anxiety.median()))
        gdp = cc[2].slider("GDP per capita ($)", 500, 80000, 15000, step=500)
        pred = model.predict([[dep, anx, np.log10(max(gdp, 1))]])[0]
        st.markdown(f"<div class='note'>Estimated suicide rate: "
                    f"<b>{max(pred,0):.1f} per 100,000</b></div>",
                    unsafe_allow_html=True)
    else:
        st.info("Not enough data in the current filter to fit the model — widen the filters.")

# --------------------------------------------------------------------------- #
# Support-resource footer (responsible for a sensitive public-health topic)
# --------------------------------------------------------------------------- #
st.markdown(
    "<div class='support'>This dashboard presents population-level statistics for "
    "public-health analysis only. If you or someone you know is struggling, please "
    "reach out to a local crisis line or health professional — e.g. the "
    "International Association for Suicide Prevention lists crisis centres worldwide "
    "(iasp.info/resources/Crisis_Centres).</div>", unsafe_allow_html=True)
