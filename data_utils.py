"""
data_utils.py
-------------
Loads, cleans, harmonizes and merges the two real source datasets for the
MSBA382 Healthcare Analytics individual project.

Source A: Suicide Rates Overview 1985-2016 (Kaggle; WHO + World Bank + UNDP)
Source B: Mental-illness prevalence 1990-2019 (Our World in Data; IHME GBD 2019)

The two are crossed on country + year over their common window (1990-2016).
Everything here is deterministic and cached by the app so the dashboard stays fast.
"""

import os
import pandas as pd
import numpy as np

# Absolute paths so it runs the same locally (incl. Windows) and on Streamlit Cloud
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
SUICIDE_CSV = os.path.join(DATA_DIR, "suicide_rates_1985_2016.csv")
MENTAL_CSV = os.path.join(DATA_DIR, "mental_illness_prevalence_1990_2019.csv")

AGE_ORDER = ["5-14 years", "15-24 years", "25-34 years",
             "35-54 years", "55-74 years", "75+ years"]

# Suicide-file country name -> Mental-health-file (OWID/IHME) naming
COUNTRY_MAP = {
    "Republic of Korea": "South Korea",
    "Russian Federation": "Russia",
    "Czech Republic": "Czechia",
    "Cabo Verde": "Cape Verde",
    "Saint Vincent and Grenadines": "Saint Vincent and the Grenadines",
    "Macau": "Macao",
}


def _load_suicide():
    s = pd.read_csv(SUICIDE_CSV)
    s.columns = [c.strip().replace("\ufeff", "") for c in s.columns]
    s = s.rename(columns={
        "suicides/100k pop": "suicide_rate_100k",
        "gdp_for_year ($)": "gdp_year",
        "gdp_per_capita ($)": "gdp_per_capita",
        "HDI for year": "hdi",
    })
    s["gdp_year"] = s["gdp_year"].astype(str).str.replace(",", "", regex=False)
    s["gdp_year"] = pd.to_numeric(s["gdp_year"], errors="coerce")
    s["country"] = s["country"].replace(COUNTRY_MAP)
    return s


def _load_mental():
    m = pd.read_csv(MENTAL_CSV)
    ren = {}
    for c in m.columns:
        cl = c.lower()
        if "schizophrenia" in cl:
            ren[c] = "schizophrenia"
        elif "depress" in cl:
            ren[c] = "depression"
        elif "anxiety" in cl:
            ren[c] = "anxiety"
        elif "bipolar" in cl:
            ren[c] = "bipolar"
        elif "eating" in cl:
            ren[c] = "eating"
    m = m.rename(columns=ren).rename(
        columns={"Entity": "country", "Year": "year", "Code": "code"})
    return m


def load_data():
    """Return (df_full, df_country_year).

    df_full          : row-level merge (country x year x sex x age) + illness prevalence
    df_country_year  : one row per country-year with aggregate rate + illness prevalence + ISO code
    """
    s = _load_suicide()
    m = _load_mental()

    illness = ["depression", "anxiety", "bipolar", "schizophrenia", "eating"]
    mh = m[["country", "year", "code"] + illness]

    df = s.merge(mh, on=["country", "year"], how="inner")

    # Country-year aggregate (population-weighted overall rate)
    grp = df.groupby(["country", "year"])
    cy = grp.agg(
        suicides_no=("suicides_no", "sum"),
        population=("population", "sum"),
        depression=("depression", "mean"),
        anxiety=("anxiety", "mean"),
        bipolar=("bipolar", "mean"),
        schizophrenia=("schizophrenia", "mean"),
        eating=("eating", "mean"),
        gdp_per_capita=("gdp_per_capita", "mean"),
        hdi=("hdi", "mean"),
        code=("code", "first"),
    ).reset_index()
    cy["suicide_rate_100k"] = cy["suicides_no"] / cy["population"] * 100000

    return df, cy


def rate_by(df, col):
    """Population-weighted suicide rate per 100k grouped by `col`."""
    g = (df.groupby(col)
           .apply(lambda x: x["suicides_no"].sum() / x["population"].sum() * 100000,
                  include_groups=False))
    return g


if __name__ == "__main__":
    full, cy = load_data()
    print("full:", full.shape, "| country-year:", cy.shape)
    print("countries:", cy["country"].nunique(), "| years:",
          cy["year"].min(), "-", cy["year"].max())
    print("\nrate by sex:\n", rate_by(full, "sex").round(2))
    print("\ncorr depression vs rate:",
          round(cy["depression"].corr(cy["suicide_rate_100k"]), 3))
