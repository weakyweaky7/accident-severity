"""Accident Severity Intelligence: a local dispatch dashboard (Streamlit).

Start from the project folder:
    .venv/bin/streamlit run app/app.py
Then open http://localhost:8501 in the browser.

The app only reads files that the notebooks saved (no training happens here):
models/lgbm_multiclass_pipeline.joblib, data/processed/*.csv, reports/*.csv and app/data/*.csv
(app/data is created by app/prepare_app_data.py).
"""
import sys
import warnings
from datetime import date, datetime, time
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_DIR))
from src.config import PROCESSED_DIR, REPORTS_DIR, AUTHOR, DATASET_URL
from src.features import add_features, feature_columns, BOOL_COLS

warnings.filterwarnings("ignore", message="X does not have valid feature names")
APP_DATA = PROJECT_DIR / "app" / "data"
# US state borders for the maps (vector graphics, works in every browser, no WebGL needed)
US_STATES = alt.topo_feature("https://cdn.jsdelivr.net/npm/vega-datasets@v1.29.0/data/us-10m.json", "states")
alt.data_transformers.disable_max_rows()
BLUE, RED, ORANGE, GRAY, DARK = "#1F5F8B", "#C0392B", "#D68910", "#95A5A6", "#1E2A38"
STATUS_COLORS = {"sent, high severity": RED, "sent, low severity": ORANGE, "missed high severity": BLUE,
                 "not sent": "#AAB4BE"}

st.set_page_config(page_title="Accident Severity Intelligence", layout="wide")

# plain website look: hide Streamlit's own menu / toolbar / footer, add a simple header and footer
st.markdown("""
<style>
#MainMenu, header[data-testid="stHeader"], footer, div[data-testid="stToolbar"] {visibility: hidden; height: 0;}
.block-container {padding-top: 0.5rem; padding-bottom: 1rem; max-width: 1250px;}
.site-header {border-bottom: 1px solid rgba(128, 128, 128, 0.35); padding: 14px 0 12px 0; margin-bottom: 8px;}
.site-header .name {font-size: 1.45rem; font-weight: 700;}
.site-header .sub {font-size: 0.93rem; opacity: 0.75; margin-top: 2px;}
div[data-testid="stMetric"] {border: 1px solid rgba(128, 128, 128, 0.35); border-radius: 6px; padding: 10px 14px;
                             background: transparent;}
div[data-testid="stMetricLabel"] p {font-size: 0.85rem; opacity: 0.8;}
.note {opacity: 0.7; font-size: 0.84rem;}
.site-footer {border-top: 1px solid rgba(128, 128, 128, 0.35); margin-top: 28px; padding-top: 10px; opacity: 0.7;
              font-size: 0.82rem;}
</style>
<div class="site-header">
  <div class="name">Accident Severity Intelligence</div>
  <div class="sub">Ranking road accidents by their expected impact on traffic, using only information known when
  the accident is reported. US Accidents data, 2016–2023.</div>
</div>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------------------
# Data loading (cached)
# ---------------------------------------------------------------------------------------
@st.cache_data
def load_board():
    df = pd.read_csv(APP_DATA / "dispatch_test.csv", parse_dates=["Start_Time"])
    df["date"] = df["Start_Time"].dt.date
    return df


@st.cache_data
def load_csv(path, **kw):
    return pd.read_csv(path, **kw)


@st.cache_resource
def load_model():
    return joblib.load(PROJECT_DIR / "models" / "lgbm_multiclass_pipeline.joblib")


board = load_board()
val_scores = load_csv(PROCESSED_DIR / "val_ranking_scores.csv")
models = load_csv(REPORTS_DIR / "model_comparison.csv")
ts_results = load_csv(REPORTS_DIR / "time_series_results.csv")
leak = load_csv(REPORTS_DIR / "leakage_check_validation.csv")
forecasts = load_csv(PROCESSED_DIR / "daily_forecasts.csv", parse_dates=["date"])
hotspots = load_csv(APP_DATA / "hotspots_ca.csv")


def capture(y_high, score, k):
    """Top-k share selection: recall, precision, lift, number caught."""
    n = max(1, int(round(k * len(score))))
    order = np.argsort(-score, kind="stable")[:n]
    caught = int(y_high[order].sum())
    total = int(y_high.sum())
    base = y_high.mean() if len(y_high) else 0
    precision = caught / n
    return {"n": n, "caught": caught, "total": total, "recall": caught / total if total else np.nan,
            "precision": precision, "lift": precision / base if base > 0 else np.nan, "selected": order}


# ---------------------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------------------
with st.sidebar:
    st.subheader("Settings")
    capacity = st.slider("Team capacity, % of accidents", 1, 30, 10) / 100
    st.caption("The service can send a team to this share of accidents.")
    st.divider()
    st.markdown("**About the data**")
    st.caption("Severity 1–4 shows the impact on traffic (delay), not injuries. High severity means 3 or 4. "
               "The model was trained on 2016–2020, tuned on 2021 and tested on 2022–2023.")
    st.markdown(f"[Dataset on Kaggle]({DATASET_URL})")

tab_board, tab_whatif, tab_cost, tab_forecast, tab_hot, tab_about = st.tabs(
    ["Dispatch board", "Risk check", "Cost policy", "Workload forecast", "Hotspots", "Model"])

# ---------------------------------------------------------------------------------------
# 1. Dispatch board
# ---------------------------------------------------------------------------------------
with tab_board:
    st.markdown("#### Dispatch board, test period 2022 – March 2023")
    c1, c2, c3 = st.columns([1.3, 1.3, 1.4])
    with c1:
        mode = st.radio("Period", ["One day", "Whole test period"], horizontal=True)
    days = sorted(board["date"].unique())
    with c2:
        if mode == "One day":
            day = st.date_input("Day", value=date(2022, 6, 15), min_value=days[0], max_value=days[-1])
            part = board[board["date"] == day]
        else:
            st.write("")
            part = board
    with c3:
        state_pick = st.selectbox("State", ["All states"] + sorted(part["State"].unique()))
    if state_pick != "All states":
        part = part[part["State"] == state_pick]

    if len(part) < 5:
        st.warning("Too few accidents in the sample for this choice. Please choose another day or state.")
    else:
        res = capture(part["high_severity"].values, part["score"].values, capacity)
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Accidents", f"{len(part):,}", help="Accidents in the 2022–2023 test sample (120k rows)")
        m2.metric("High severity", f"{part['high_severity'].mean():.1%}")
        m3.metric("Caught", f"{res['caught']} of {res['total']}", help=f"High-severity accidents in the top {capacity:.0%}")
        m4.metric("Recall", f"{res['recall']:.1%}" if res["total"] else "–",
                  help=f"Random choice would catch about {capacity:.0%}")
        m5.metric("Lift", f"{res['lift']:.2f}" if res["total"] else "–", help="How many times better than random choice")

        show = part.copy()
        show["selected"] = False
        show.iloc[res["selected"], show.columns.get_loc("selected")] = True
        show["status"] = np.select(
            [show["selected"] & (show["high_severity"] == 1), show["selected"],
             ~show["selected"] & (show["high_severity"] == 1)],
            ["sent, high severity", "sent, low severity", "missed high severity"], "not sent")
        color_map = {"sent, high severity": [192, 57, 43, 220], "sent, low severity": [214, 137, 16, 200],
                     "missed high severity": [31, 95, 139, 220], "not sent": [149, 165, 166, 110]}
        show["color"] = show["status"].map(color_map)
        left, right = st.columns([3, 2])
        with left:
            points = show if len(show) <= 4000 else show.sample(4000, random_state=42)
            states = alt.Chart(US_STATES).mark_geoshape(fill="#D5DBE1", stroke="white", strokeWidth=0.7)
            dots = alt.Chart(points).mark_circle(size=28 if mode == "One day" else 10, opacity=0.85).encode(
                longitude="Start_Lng:Q", latitude="Start_Lat:Q",
                color=alt.Color("status:N", title=None, scale=alt.Scale(domain=list(STATUS_COLORS),
                                                                      range=list(STATUS_COLORS.values())),
                                legend=alt.Legend(orient="bottom", columns=2)),
                tooltip=["City", "Street", "Severity", alt.Tooltip("score:Q", format=".3f"), "status"])
            st.altair_chart((states + dots).project("albersUsa").properties(height=430), use_container_width=True)
            if len(show) > 4000:
                st.caption("The map shows a random 4,000 of the accidents; the numbers above use all of them.")
        with right:
            st.markdown(f"**Highest risk first** ({res['n']:,} accidents fit the capacity)")
            top = show.sort_values("score", ascending=False).head(200)
            st.dataframe(top[["Start_Time", "State", "City", "Street", "weather_group", "score", "Severity"]]
                         .rename(columns={"Start_Time": "Time", "weather_group": "Weather", "score": "Risk score"}),
                         hide_index=True, height=430,
                         column_config={"Risk score": st.column_config.NumberColumn(format="%.3f")})

# ---------------------------------------------------------------------------------------
# 2. Risk check (what-if)
# ---------------------------------------------------------------------------------------
with tab_whatif:
    st.markdown("#### Risk check for a new accident")
    st.caption("Fill in what is known when the accident is reported. The saved LightGBM pipeline returns the "
               "probability of each Severity class.")
    state_centers = board.groupby("State")[["Start_Lat", "Start_Lng"]].mean()
    f1, f2, f3 = st.columns(3)
    with f1:
        w_state = st.selectbox("State", sorted(state_centers.index), index=sorted(state_centers.index).index("CA"))
        w_street = st.text_input("Street name", "I-405 N")
        w_day = st.date_input("Date", value=date(2022, 7, 15), key="wday")
        w_hour = st.slider("Hour of day", 0, 23, 17)
    with f2:
        w_weather = st.selectbox("Weather", ["Fair", "Clear", "Cloudy", "Mostly Cloudy", "Light Rain", "Rain",
                                             "Heavy Rain", "Light Snow", "Snow", "Fog", "Haze", "Thunderstorm"])
        w_temp = st.slider("Temperature, °F", -10, 110, 70)
        w_vis = st.slider("Visibility, miles", 0.0, 10.0, 10.0, 0.5)
        w_wind = st.slider("Wind speed, mph", 0, 50, 8)
    with f3:
        st.write("Road objects nearby")
        w_signal = st.checkbox("Traffic signal")
        w_crossing = st.checkbox("Crossing")
        w_junction = st.checkbox("Junction")
        w_stop = st.checkbox("Stop sign")
        w_station = st.checkbox("Station")

    is_night = w_hour < 6 or w_hour >= 19
    row = {c: False for c in BOOL_COLS}
    row.update({"Traffic_Signal": w_signal, "Crossing": w_crossing, "Junction": w_junction, "Stop": w_stop,
                "Station": w_station})
    row.update({
        "Start_Time": pd.Timestamp(datetime.combine(w_day, time(w_hour, 0))),
        "State": w_state, "Street": w_street,
        "Start_Lat": float(state_centers.loc[w_state, "Start_Lat"]),
        "Start_Lng": float(state_centers.loc[w_state, "Start_Lng"]),
        "Temperature(F)": float(w_temp), "Humidity(%)": 60.0, "Pressure(in)": 29.9, "Visibility(mi)": float(w_vis),
        "Wind_Speed(mph)": float(w_wind), "Precipitation(in)": 0.0, "Weather_Condition": w_weather,
        "Wind_Direction": "VAR", "Timezone": "US/Pacific" if w_state in ["CA", "OR", "WA", "NV"] else "US/Eastern",
        "Sunrise_Sunset": "Night" if is_night else "Day", "Civil_Twilight": "Night" if is_night else "Day",
        "Severity": 2,
    })
    one = add_features(pd.DataFrame([row]))
    proba = load_model().predict_proba(one[feature_columns("full")])[0]
    score = proba[2] + proba[3]
    rank_pct = (board["score"] > score).mean()

    st.divider()
    r1, r2 = st.columns([2, 3])
    with r1:
        st.metric("Risk score, P(Severity 3) + P(Severity 4)", f"{score:.3f}")
        st.metric("Position among 2022–2023 accidents", f"top {max(rank_pct, 0.001):.1%}")
        if rank_pct <= capacity:
            st.success(f"Within the top {capacity:.0%}: send a team.")
        else:
            st.info(f"Outside the top {capacity:.0%}: lower priority.")
    with r2:
        pdf = pd.DataFrame({"Severity": ["1", "2", "3", "4"], "Probability": proba})
        chart = alt.Chart(pdf).mark_bar(size=46).encode(
            x=alt.X("Severity:N", title="Severity (impact on traffic)", axis=alt.Axis(labelAngle=0)),
            y=alt.Y("Probability:Q", axis=alt.Axis(format="%"), title="Probability"),
            color=alt.condition(alt.datum.Severity >= "3", alt.value(RED), alt.value(GRAY)),
            tooltip=[alt.Tooltip("Probability:Q", format=".1%")]).properties(height=260)
        st.altair_chart(chart, use_container_width=True)
    st.markdown("<span class='note'>The model learned from 2016–2020. In 2022–2023 high severity is rarer, so use the "
                "score to compare accidents, not as an exact chance. The location is the centre of the chosen "
                "state.</span>", unsafe_allow_html=True)

# ---------------------------------------------------------------------------------------
# 3. Cost policy
# ---------------------------------------------------------------------------------------
with tab_cost:
    st.markdown("#### Cost-based dispatch threshold")
    ratio = st.slider("A missed high-severity accident costs N times more than an extra trip", 1, 20, 5)
    v_y, v_s = val_scores["high"].values, val_scores["score"].values
    t_y, t_s = board["high_severity"].values, board["score"].values
    thresholds = np.unique(np.quantile(v_s, np.linspace(0, 1, 201)))

    def costs(y, s, t):
        send = s >= t
        fn = np.sum(~send & (y == 1))
        fp = np.sum(send & (y == 0))
        return (ratio * fn + fp) / len(y), send.mean(), np.sum(send & (y == 1)) / y.sum()

    val_curve = pd.DataFrame([(t, *costs(v_y, v_s, t)) for t in thresholds],
                             columns=["threshold", "cost", "sent", "recall"])
    best_t = val_curve.loc[val_curve["cost"].idxmin(), "threshold"]
    t_cost, t_sent, t_recall = costs(t_y, t_s, best_t)
    nobody, everybody = ratio * t_y.mean(), 1 - t_y.mean()
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Threshold (chosen on 2021)", f"{best_t:.3f}")
    k2.metric("Accidents that get a team", f"{t_sent:.1%}")
    k3.metric("High severity caught", f"{t_recall:.1%}")
    k4.metric("Cost per accident", f"{t_cost:.3f}")
    st.markdown(f"Simple policies on 2022–2023: send nobody costs **{nobody:.3f}**, send everybody costs "
                f"**{everybody:.3f}** per accident. A trip pays off only if the chance of high severity is above "
                f"1 / (1 + {ratio}) = **{1 / (1 + ratio):.1%}**.")
    test_curve = pd.DataFrame([(t, *costs(t_y, t_s, t)) for t in thresholds], columns=["threshold", "cost", "sent", "recall"])
    plot = pd.concat([val_curve.assign(period="validation 2021"), test_curve.assign(period="test 2022–2023")])
    chart = alt.Chart(plot).mark_line(strokeWidth=2.5).encode(
        x=alt.X("sent:Q", title="Share of accidents that get a team", axis=alt.Axis(format="%")),
        y=alt.Y("cost:Q", title="Cost per accident"),
        color=alt.Color("period:N", title=None, scale=alt.Scale(range=[BLUE, RED]))).properties(height=320)
    st.altair_chart(chart, use_container_width=True)

# ---------------------------------------------------------------------------------------
# 4. Workload forecast
# ---------------------------------------------------------------------------------------
with tab_forecast:
    st.markdown("#### Accidents per day: one-day-ahead forecast")
    fc = forecasts[(forecasts["date"] >= "2021-01-01") & (~forecasts["outage"])]
    start, end = st.slider("Period", min_value=fc["date"].min().to_pydatetime(), max_value=fc["date"].max().to_pydatetime(),
                           value=(datetime(2022, 5, 1), datetime(2022, 8, 31)), format="YYYY-MM-DD")
    view = fc[(fc["date"] >= start) & (fc["date"] <= end)]
    long = view.melt(id_vars="date", value_vars=["actual", "LightGBM (lags)", "SARIMA", "Seasonal naive (last week)"],
                     var_name="series", value_name="accidents")
    chart = alt.Chart(long).mark_line().encode(
        x=alt.X("date:T", title=None), y=alt.Y("accidents:Q", title="Accidents per day"),
        color=alt.Color("series:N", title=None,
                        scale=alt.Scale(domain=["actual", "LightGBM (lags)", "SARIMA", "Seasonal naive (last week)"],
                                        range=[DARK, RED, BLUE, GRAY])),
        strokeWidth=alt.condition(alt.datum.series == "actual", alt.value(2.2), alt.value(1.4))).properties(height=340)
    st.altair_chart(chart, use_container_width=True)
    st.markdown("**Error on the test period (2022 – March 2023)**")
    st.dataframe(ts_results[ts_results["period"] == "test 2022-2023"].drop(columns="period").round(1),
                 hide_index=True)

# ---------------------------------------------------------------------------------------
# 5. Hotspots
# ---------------------------------------------------------------------------------------
with tab_hot:
    st.markdown("#### Local accident hotspots in California")
    st.caption("Dense groups of accidents found with DBSCAN (2 km radius) on 2016–2020. Risk ratio = share of high "
               "severity in the hotspot divided by the average share. The risk of these hotspots stays similar in "
               "2022–2023 (Spearman 0.78), so they can help to choose where teams wait.")
    min_n = st.slider("Minimum number of accidents in a hotspot (training sample)", 40, 500, 100, 20)
    hs = hotspots[hotspots["accidents_train"] >= min_n].copy()
    hs["risk_train"] = hs["risk_ratio_train"].round(2)
    hs["risk_test"] = hs["risk_ratio_test"].round(2)
    hs["risk_group"] = pd.cut(hs["risk_ratio_train"], [0, 0.9, 1.2, 10],
                              labels=["below average", "about average", "above average (> 1.2)"])
    states = alt.Chart(US_STATES).mark_geoshape(fill="#D5DBE1", stroke="white", strokeWidth=1, clip=True)
    dots = alt.Chart(hs).mark_circle(opacity=0.85, stroke="white", strokeWidth=0.5).encode(
        longitude="lng:Q", latitude="lat:Q",
        size=alt.Size("accidents_train:Q", title="Accidents 2016–2020", scale=alt.Scale(range=[60, 900])),
        color=alt.Color("risk_group:N", title="Risk 2016–2020",
                        scale=alt.Scale(domain=["below average", "about average", "above average (> 1.2)"],
                                        range=[BLUE, ORANGE, RED])),
        tooltip=["city", "accidents_train", "risk_train", "accidents_test", "risk_test"])
    ca_map = (states + dots).project(type="mercator", center=[-119.3, 36.4], scale=2300).properties(height=480)
    st.altair_chart(ca_map, use_container_width=True)
    st.dataframe(hs.sort_values("risk_ratio_train", ascending=False)[
        ["city", "accidents_train", "risk_train", "accidents_test", "risk_test"]]
        .rename(columns={"city": "City", "accidents_train": "Accidents 2016–2020", "risk_train": "Risk 2016–2020",
                         "accidents_test": "Accidents 2022–2023", "risk_test": "Risk 2022–2023"}), hide_index=True)

# ---------------------------------------------------------------------------------------
# 6. Model
# ---------------------------------------------------------------------------------------
with tab_about:
    st.markdown("#### Model comparison")
    st.dataframe(models[["model", "macro_f1_val", "macro_f1_test", "pr_auc_high_3_4_test", "accuracy"]]
                 .rename(columns={"model": "Model", "macro_f1_val": "Macro F1 2021", "macro_f1_test": "Macro F1 2022–2023",
                                  "pr_auc_high_3_4_test": "PR-AUC (3–4) test", "accuracy": "Accuracy test"}).round(3),
                 hide_index=True)
    st.markdown("#### Leakage check (validation 2021)")
    st.dataframe(leak.round(3), hide_index=True)
    st.markdown("Not used by the model: End_Time and duration, End_Lat / End_Lng, Distance, Description (known only "
                "after the accident) and Source (data provider). Split by time: train 2016–2020, validation 2021, "
                "test 2022–2023.")

st.markdown(f"<div class='site-footer'>{AUTHOR} · Data: <a href='{DATASET_URL}'>US Accidents, Kaggle</a></div>",
            unsafe_allow_html=True)
