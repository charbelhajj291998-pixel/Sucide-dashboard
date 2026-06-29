# Global Suicide & Mental-Illness Burden — MSBA382 Healthcare Analytics

A consultant-style Streamlit dashboard exploring **what explains suicide rates
across countries (1990–2016)** — demographics (sex, age), geography,
socioeconomics, and mental-illness burden — using public-health measures
(rate per 100,000, prevalence, risk factors).

## Data sources (both real, web-sourced)
- **Suicide Rates Overview 1985–2016** — Kaggle (compiled from WHO mortality,
  World Bank GDP, UNDP HDI). `data/suicide_rates_1985_2016.csv`
- **Mental-illness prevalence** — Our World in Data / IHME Global Burden of
  Disease 2019. `data/mental_illness_prevalence_1990_2019.csv`

The two are merged on **country + year** over their common window (1990–2016):
98 countries, ~24,600 rows.

## Dashboard tabs
1. **Overview** — KPIs and the questions the tool answers
2. **Geographic Map** — world choropleth of suicide rate by year
3. **Trends Over Time** — global and by-sex trends
4. **Gender & Age** — distribution and a sex × age risk heatmap
5. **Mental-Illness Burden** — illness subtypes + honest risk-factor analysis
   (with the ecological-fallacy caveat)
6. **Prediction (bonus)** — regression of suicide rate on risk factors + an
   interactive estimator

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```
Access password: **MSBA382**

## Publish (Streamlit Community Cloud — free)
1. Push this folder to a public GitHub repo.
2. Go to https://share.streamlit.io → **New app** → pick the repo.
3. Main file path: `app.py`. Deploy.
4. Share the public URL (the password landing page protects entry).

## Files
```
app.py                                  # dashboard
data_utils.py                           # load / clean / merge
requirements.txt
.streamlit/config.toml                  # theme
data/suicide_rates_1985_2016.csv
data/mental_illness_prevalence_1990_2019.csv
```
