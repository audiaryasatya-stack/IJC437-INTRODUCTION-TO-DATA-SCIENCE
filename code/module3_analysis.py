"""
module3_analysis.py
===================
IJC437 Introduction to Data Science -- Coding Report
Project: "Rhythms, Day Types and Predictability of Smart-Building Energy Consumption"

Stages (following the data-discovery process in Fig. 1 of the brief):
  1. Question   : RQ1 temporal structure & load composition,
                  RQ2 clustering of daily profiles (K-means),
                  RQ3 hourly consumption forecasting (baselines vs ML).
  2. Gather     : smart_building_data.load_building / load_all_zones
  3. Structure  : hourly aggregation, day x hour matrix, lag features
  4. Explore    : descriptive statistics, periodicity, clustering, models
  5. Communicate: PNG figures in ../figures, result tables in ../results (JSON/CSV)

Code flow
---------
  Section 1  load the cleaned data and record data-quality counts
  Section 2  RQ1 -- descriptive statistics, weekly periodicity (ACF), hourly
             profiles, load composition by zone/type, temperature relation,
             detection of the base-load break (server-room HVAC)
  Section 3  RQ2 -- K-means on shape-normalised daily profiles, K selection,
             external validation against inferred weekends and Portuguese
             public holidays, PCA view and cluster calendar
  Section 4  RQ3 -- 24-hour-ahead forecasting with naive baselines, Ridge,
             Random Forest and Gradient Boosting; chronological split,
             time-series cross-validation, evaluation before/after the break,
             permutation importance
  Section 5  write every quoted number to results.json

Run:  python code/module3_analysis.py
"""

from __future__ import annotations

import json
import os
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import gridspec
from matplotlib.colors import ListedColormap
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    silhouette_score,
)
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import smart_building_data as sbd

warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(HERE, "..", "figures", "module3")
RES_DIR = os.path.join(HERE, "..", "results", "module3")
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(RES_DIR, exist_ok=True)

RANDOM_STATE = 42
RESULTS: dict = {}            # every number quoted in the report is stored here

# Okabe-Ito palette (colour-blind safe) -- colour meaning is consistent across figures
C_CONS = "#0072B2"      # consumption
C_PV = "#E69F00"        # PV generation
C_WEEKEND = "#56B4E9"   # weekend (inferred)
C_LOAD = {sbd.LOAD_HVAC: "#D55E00", sbd.LOAD_LIGHT: "#009E73", sbd.LOAD_SOCKETS: "#CC79A7"}
C_CLUSTER = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9"]
GRID_KW = dict(color="#d9d9d9", linewidth=0.6)
LOAD_ORDER = [sbd.LOAD_SOCKETS, sbd.LOAD_HVAC, sbd.LOAD_LIGHT]

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.titleweight": "bold",
        "axes.labelsize": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#666666",
        "legend.frameon": False,
        "figure.dpi": 150,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
    }
)


def save(fig: plt.Figure, name: str) -> None:
    """Save a figure into FIG_DIR and close it."""
    fig.savefig(os.path.join(FIG_DIR, name))
    plt.close(fig)


# =========================================================================== #
# 1. GATHER + STRUCTURE
# =========================================================================== #
print(">> loading data ...")
raw = sbd.load_building()          # 5-minute building series, cleaned
zones = sbd.load_all_zones()       # per-load series for the five zones
hourly = sbd.hourly_building(raw)  # hourly means (8,760 rows)

RESULTS["n_rows"] = int(len(raw))
RESULTS["n_days"] = int(raw["day"].nunique())
RESULTS["n_invalid_cons"] = int((~raw["cons_valid"]).sum())
RESULTS["n_zero_cons"] = int(raw["cons_zero"].sum())
RESULTS["n_stale_cons"] = int(raw["cons_stale"].sum())
RESULTS["days_with_stale"] = sorted(raw.loc[raw["cons_stale"], "day"].unique().tolist())
RESULTS["pct_invalid_cons"] = round(100 * (~raw["cons_valid"]).mean(), 2)
RESULTS["days_with_outage"] = sorted(raw.loc[~raw["cons_valid"], "day"].unique().tolist())
RESULTS["n_pv_invalid_days"] = int(raw.loc[~raw["pv_valid"], "day"].nunique())
RESULTS["pv_invalid_days"] = sorted(raw.loc[~raw["pv_valid"], "day"].unique().tolist())
RESULTS["n_temp_nan"] = int(raw["temperature_c"].isna().sum())

# sample rows for the report table
raw[["time", "consumption_w", "generation_w", "temperature_c", "day", "hour"]].head(6).to_csv(
    os.path.join(RES_DIR, "sample_raw.csv"), index=False
)

# =========================================================================== #
# 2. RQ1 -- DESCRIPTIVE STATISTICS, DAILY/WEEKLY RHYTHM, LOAD COMPOSITION
# =========================================================================== #
print(">> RQ1: descriptives & rhythms ...")
desc = raw[["consumption_w", "generation_w", "temperature_c"]].describe().T
desc.to_csv(os.path.join(RES_DIR, "descriptive.csv"))
RESULTS["desc"] = desc.round(2).to_dict(orient="index")

valid = raw[raw["cons_valid"]]
annual_cons_mwh = valid["consumption_w"].sum() * sbd.INTERVAL_HOURS / 1e6
pv_ok = raw[raw["pv_valid"]]
annual_pv_mwh_valid_days = pv_ok["generation_w"].sum() * sbd.INTERVAL_HOURS / 1e6
# self-consumed PV = min(consumption, generation) in every interval
self_cons = np.minimum(pv_ok["consumption_w"].fillna(0), pv_ok["generation_w"]).sum() * sbd.INTERVAL_HOURS / 1e6
RESULTS["annual_cons_mwh_measured"] = round(annual_cons_mwh, 2)
RESULTS["annual_pv_mwh_valid_days"] = round(annual_pv_mwh_valid_days, 2)
RESULTS["pv_self_consumption_ratio"] = round(self_cons / annual_pv_mwh_valid_days, 3)
cons_on_pv_days = pv_ok["consumption_w"].sum() * sbd.INTERVAL_HOURS / 1e6
RESULTS["pv_coverage_ratio_valid_days"] = round(annual_pv_mwh_valid_days / cons_on_pv_days, 3)
RESULTS["pv_peak_kw"] = round(raw["generation_w"].max() / 1000, 2)
RESULTS["cons_peak_kw"] = round(raw["consumption_w"].max() / 1000, 2)

# --- 2a. periodicity: autocorrelation of daily energy ---------------------- #
daily = hourly.groupby("day").agg(
    cons_kwh=("consumption_kw", "sum"),
    pv_kwh=("generation_kw", "sum"),
    temp=("temperature_c", "mean"),
    n_valid=("n_valid", "sum"),
    dow_pos=("dow_pos", "first"),
    is_weekend=("is_weekend", "first"),
)
daily_ok = daily[daily["n_valid"] == sbd.INTERVALS_PER_DAY]      # complete days only
acf = {lag: round(daily["cons_kwh"].autocorr(lag), 3) for lag in range(1, 22)}
RESULTS["daily_acf"] = acf
dow_stats = daily_ok.groupby("dow_pos")["cons_kwh"].agg(["mean", "median", "std", "count"]).round(1)
dow_stats["label"] = dow_stats.index.map(sbd.DOW_LABELS)
dow_stats.to_csv(os.path.join(RES_DIR, "dow_stats.csv"))
RESULTS["dow_stats"] = dow_stats.to_dict(orient="index")
wk = daily_ok[~daily_ok["is_weekend"]]["cons_kwh"]
we = daily_ok[daily_ok["is_weekend"]]["cons_kwh"]
RESULTS["weekday_daily_kwh"] = round(wk.mean(), 1)
RESULTS["weekend_daily_kwh"] = round(we.mean(), 1)
RESULTS["weekend_reduction_pct"] = round(100 * (1 - we.mean() / wk.mean()), 1)

fig = plt.figure(figsize=(8.5, 3.2))
gs = gridspec.GridSpec(1, 2, width_ratios=[1.3, 1], wspace=0.3)
ax = fig.add_subplot(gs[0])
lags = list(acf.keys())
ax.bar(lags, [acf[l] for l in lags], color=[C_CONS if l % 7 == 0 else "#b8c7d6" for l in lags], width=0.7)
ax.axhline(0, color="#666", lw=0.6)
ax.set_xticks(lags)
ax.set_xlabel("Lag (days)")
ax.set_ylabel("Autocorrelation of daily energy")
ax.set_title("(a) Autocorrelation: peaks at lags 7, 14, 21")
ax.grid(axis="y", **GRID_KW)
ax.set_axisbelow(True)
for l in (7, 14, 21):
    ax.annotate(f"{acf[l]:.2f}", (l, acf[l]), textcoords="offset points", xytext=(0, 3), ha="center", fontsize=8)
ax = fig.add_subplot(gs[1])
order = [6, 0, 1, 2, 3, 4, 5]          # Mon..Sun
means = [dow_stats.loc[p, "mean"] for p in order]
labels = [sbd.DOW_LABELS[p] for p in order]
cols = [C_WEEKEND if p in sbd.WEEKEND_POSITIONS else C_CONS for p in order]
bars = ax.bar(labels, means, color=cols, width=0.7)
for b, m in zip(bars, means):
    ax.annotate(f"{m:.0f}", (b.get_x() + b.get_width() / 2, m), textcoords="offset points", xytext=(0, 3), ha="center", fontsize=8)
ax.set_ylabel("Mean daily energy (kWh)")
ax.set_title("(b) Daily energy by 7-day cycle position")
ax.grid(axis="y", **GRID_KW)
ax.set_axisbelow(True)
ax.set_ylim(0, max(means) * 1.15)
fig.text(0.5, -0.04, "Day labels (Mon–Sun) are inferred from the periodicity; the dataset contains no dates.", ha="center", fontsize=8, color="#555")
save(fig, "fig1_periodicity.png")

# --- 2b. hourly profile, weekdays vs weekends + PV ------------------------- #
prof = hourly[hourly["n_valid"] == 12].groupby(["is_weekend", "hour"])["consumption_kw"].agg(
    mean="mean", q25=lambda s: s.quantile(0.25), q75=lambda s: s.quantile(0.75)
).reset_index()
pv_prof = hourly[hourly["pv_valid"]].groupby("hour")["generation_kw"].mean()
RESULTS["hourly_profile"] = {
    "weekday": prof[~prof.is_weekend].set_index("hour")["mean"].round(2).to_dict(),
    "weekend": prof[prof.is_weekend].set_index("hour")["mean"].round(2).to_dict(),
    "pv": pv_prof.round(2).to_dict(),
}
RESULTS["peak_hour_weekday"] = int(prof[~prof.is_weekend].set_index("hour")["mean"].idxmax())
RESULTS["peak_kw_weekday"] = round(prof[~prof.is_weekend]["mean"].max(), 2)
RESULTS["night_base_kw"] = round(prof[~prof.is_weekend].set_index("hour")["mean"].loc[[1, 2, 3, 4]].mean(), 2)
RESULTS["pv_peak_hour"] = int(pv_prof.idxmax())
RESULTS["pv_peak_mean_kw"] = round(pv_prof.max(), 2)

fig, ax = plt.subplots(figsize=(7.5, 3.4))
for flag, col, lab, ls in [(False, C_CONS, "Consumption – weekdays (inferred)", "-"), (True, C_WEEKEND, "Consumption – weekends (inferred)", "--")]:
    p = prof[prof.is_weekend == flag]
    ax.fill_between(p["hour"], p["q25"], p["q75"], color=col, alpha=0.18, lw=0)
    ax.plot(p["hour"], p["mean"], color=col, lw=2, ls=ls, label=lab)
ax.plot(pv_prof.index, pv_prof.values, color=C_PV, lw=2, ls="-.", label="PV generation (mean, valid PV days)")
ax.set_xticks(range(0, 24, 2))
ax.set_xlabel("Hour of day")
ax.set_ylabel("Mean power (kW)")
ax.set_title("Daily consumption profile (ribbon = 25–75 % quartiles) and PV generation")
ax.grid(axis="y", **GRID_KW)
ax.set_axisbelow(True)
ax.legend(loc="upper left", fontsize=8)
ax.set_ylim(0, None)
save(fig, "fig2_daily_profile.png")

# --- 2c. load composition by zone and type --------------------------------- #
# mean of each individual load, then summed per (zone, type) -- not a mean across loads
per_load = zones.groupby(["zone", "load_type", "load"])["power_w"].mean()
load_mean = per_load.groupby(["zone", "load_type"]).sum().unstack().fillna(0) / 1000
load_mean.to_csv(os.path.join(RES_DIR, "load_mean_kw.csv"))
RESULTS["load_mean_kw"] = load_mean.round(3).to_dict(orient="index")
total_zone = load_mean.sum().sum()
RESULTS["share_by_type_pct"] = (100 * load_mean.sum() / total_zone).round(1).to_dict()
RESULTS["share_zone2_pct"] = round(100 * load_mean.loc[2].sum() / total_zone, 1)
RESULTS["sum_zone_kw"] = round(total_zone, 3)
RESULTS["building_mean_kw"] = round(valid["consumption_w"].mean() / 1000, 3)

# hourly profile of each load type (weekdays and weekends)
zones_h = zones.merge(raw[["day", "slot", "is_weekend"]], on=["day", "slot"], how="left")


def _type_profile(frame):
    """Hourly mean of every load, summed to load type (kW)."""
    per = frame.groupby(["load_type", "load", "hour"])["power_w"].mean()
    return per.groupby(["load_type", "hour"]).sum().unstack(0) / 1000


type_prof = _type_profile(zones_h[~zones_h.is_weekend])
type_prof_we = _type_profile(zones_h[zones_h.is_weekend])
RESULTS["type_profile_weekday_kw"] = type_prof.round(3).to_dict()
RESULTS["sockets_night_kw"] = round(type_prof.loc[[1, 2, 3, 4], sbd.LOAD_SOCKETS].mean(), 2)
RESULTS["sockets_peak_kw"] = round(type_prof[sbd.LOAD_SOCKETS].max(), 2)

fig = plt.figure(figsize=(8.5, 3.4))
gs = gridspec.GridSpec(1, 2, width_ratios=[1, 1.25], wspace=0.35)
ax = fig.add_subplot(gs[0])
left = np.zeros(len(load_mean))
hatches = {sbd.LOAD_HVAC: "", sbd.LOAD_LIGHT: "//", sbd.LOAD_SOCKETS: ".."}
for lt in LOAD_ORDER:
    vals = load_mean[lt].values
    ax.barh([f"Zone {z}" for z in load_mean.index], vals, left=left, color=C_LOAD[lt], hatch=hatches[lt], edgecolor="white", linewidth=1, label=lt)
    left += vals
for i, tot in enumerate(left):
    ax.annotate(f"{tot:.2f} kW", (tot, i), textcoords="offset points", xytext=(4, -3), fontsize=8)
ax.invert_yaxis()
ax.set_xlabel("Annual mean power (kW)")
ax.set_title("(a) Load composition by zone")
ax.legend(fontsize=8, loc="lower right")
ax.grid(axis="x", **GRID_KW)
ax.set_axisbelow(True)
ax.set_xlim(0, left.max() * 1.25)
ax = fig.add_subplot(gs[1])
for lt in LOAD_ORDER:
    ax.plot(type_prof.index, type_prof[lt], color=C_LOAD[lt], lw=2, label=f"{lt} – weekdays")
    ax.plot(type_prof_we.index, type_prof_we[lt], color=C_LOAD[lt], lw=1.2, ls="--", alpha=0.8)
ax.plot([], [], color="#555", lw=1.2, ls="--", label="(dashed: weekends)")
ax.set_xticks(range(0, 24, 3))
ax.set_xlabel("Hour of day")
ax.set_ylabel("Mean power (kW)")
ax.set_title("(b) Hourly profile per load type (all zones)")
ax.grid(axis="y", **GRID_KW)
ax.set_axisbelow(True)
ax.legend(fontsize=7.5, loc="upper left")
ax.set_ylim(0, None)
save(fig, "fig3_load_composition.png")

# --- 2d. temperature -- daily consumption relation ------------------------- #
d_ok = daily_ok.dropna(subset=["temp"])
r_wk = np.corrcoef(d_ok[~d_ok.is_weekend]["temp"], d_ok[~d_ok.is_weekend]["cons_kwh"])[0, 1]
r_we = np.corrcoef(d_ok[d_ok.is_weekend]["temp"], d_ok[d_ok.is_weekend]["cons_kwh"])[0, 1]
RESULTS["corr_temp_cons_weekday"] = round(r_wk, 3)
RESULTS["corr_temp_cons_weekend"] = round(r_we, 3)
# temperature vs daily HVAC power
hvac_daily = zones[zones.load_type == sbd.LOAD_HVAC].groupby("day")["power_w"].mean() / 1000
tmp = daily_ok.join(hvac_daily.rename("hvac_kw")).dropna(subset=["temp", "hvac_kw"])
RESULTS["corr_temp_hvac_weekday"] = round(np.corrcoef(tmp[~tmp.is_weekend]["temp"], tmp[~tmp.is_weekend]["hvac_kw"])[0, 1], 3)
# correlation with |temperature - 18 °C| (U-shaped heating/cooling hypothesis)
tmp["t_dev"] = (tmp["temp"] - 18).abs()
RESULTS["corr_tdev_hvac_weekday"] = round(np.corrcoef(tmp[~tmp.is_weekend]["t_dev"], tmp[~tmp.is_weekend]["hvac_kw"])[0, 1], 3)

# --- 2e. structural change of the base load (break point) ------------------ #
# The night base load (01-04 h) is tracked across the year. Zenodo notes that
# HVAC#2 of Zone 2 (server room) was removed from monitoring near the end of
# the year; the day is detected from the data rather than assumed.
night = raw[(raw.hour >= 1) & (raw.hour <= 4)].groupby("day")["consumption_w"].mean() / 1000
night_roll = night.rolling(7, center=True, min_periods=4).mean()
hvac2 = zones[zones.load == "zone 2 - HVAC#2"].groupby("day")["power_w"].mean() / 1000
hvac2_roll = hvac2.rolling(7, center=True, min_periods=4).mean()
# break day = first day (after day 200) on which the night base load falls
# below 2.6 kW and stays there for seven consecutive days
low7 = pd.concat([night.shift(-k) < 2.6 for k in range(7)], axis=1).all(axis=1)
BREAK_DAY = int(low7[(low7.index > 200) & low7].index.min())
RESULTS["break_day"] = BREAK_DAY
RESULTS["night_base_before_kw"] = round(night[(night.index >= 100) & (night.index < BREAK_DAY)].mean(), 2)
RESULTS["night_base_after_kw"] = round(night[night.index >= BREAK_DAY].mean(), 2)
RESULTS["hvac2_before_kw"] = round(hvac2[(hvac2.index >= 100) & (hvac2.index < BREAK_DAY)].mean(), 2)
RESULTS["hvac2_after_kw"] = round(hvac2[hvac2.index >= BREAK_DAY].mean(), 2)

fig, ax = plt.subplots(figsize=(8.5, 3))
ax.plot(night.index, night.values, color=C_CONS, lw=0.7, alpha=0.4)
ax.plot(night_roll.index, night_roll.values, color=C_CONS, lw=2, label="Building base load 01–04 h (7-day rolling mean)")
ax.plot(hvac2_roll.index, hvac2_roll.values, color=C_LOAD[sbd.LOAD_HVAC], lw=2, ls="--", label="HVAC#2 Zone 2 – server room (7-day rolling mean)")
ax.axvline(BREAK_DAY, color="#555", lw=1, ls=":")
ax.annotate(f"break point ≈ day {BREAK_DAY}", (BREAK_DAY, ax.get_ylim()[1] * 0.92), xytext=(-8, 0), textcoords="offset points", ha="right", fontsize=8)
ax.set_xlabel("Day index (0 = first recorded day)")
ax.set_ylabel("Mean power (kW)")
ax.set_title("Night base load across the year and the server-room structural change")
ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2)
ax.grid(axis="y", **GRID_KW)
ax.set_axisbelow(True)
ax.set_ylim(0, None)
save(fig, "fig4_baseload_break.png")

# =========================================================================== #
# 3. RQ2 -- CLUSTERING OF DAILY PROFILES (K-MEANS)
# =========================================================================== #
print(">> RQ2: clustering ...")
profiles = sbd.daily_profiles(hourly)              # day x 24 h (kW), complete days only
RESULTS["n_days_clustered"] = int(len(profiles))
RESULTS["days_dropped_clustering"] = sorted(set(range(365)) - set(profiles.index))
HOURS = list(range(24))

# SHAPE profiles: each day is divided by its own daily mean so that clusters
# capture the schedule pattern (when load rises/falls) rather than absolute
# magnitude, which also changes with season and the base-load break (Chicco, 2012).
shape = profiles.div(profiles.mean(axis=1), axis=0)
scaler = StandardScaler()
Xs = scaler.fit_transform(shape.values)

k_range = range(2, 9)
k_eval = []
for k in k_range:
    km = KMeans(n_clusters=k, n_init=20, random_state=RANDOM_STATE).fit(Xs)
    k_eval.append(
        dict(
            k=k,
            inertia=round(km.inertia_, 1),
            silhouette=round(silhouette_score(Xs, km.labels_), 3),
            calinski_harabasz=round(calinski_harabasz_score(Xs, km.labels_), 1),
            davies_bouldin=round(davies_bouldin_score(Xs, km.labels_), 3),
        )
    )
k_eval = pd.DataFrame(k_eval)
k_eval.to_csv(os.path.join(RES_DIR, "kmeans_k_selection.csv"), index=False)
RESULTS["k_eval"] = k_eval.to_dict(orient="records")
FINAL_K = int(k_eval.sort_values("silhouette", ascending=False).iloc[0]["k"])   # highest silhouette
RESULTS["final_k"] = FINAL_K

# Robustness comparison: clustering on raw kW profiles (magnitude + shape)
Xraw = StandardScaler().fit_transform(profiles.values)
raw_eval = []
for k in (2, 3, 4):
    km_r = KMeans(n_clusters=k, n_init=20, random_state=RANDOM_STATE).fit(Xraw)
    lab_r = km_r.labels_
    tab = pd.DataFrame({"c": lab_r, "we": (profiles.index % 7).isin(sbd.WEEKEND_POSITIONS), "post": profiles.index >= BREAK_DAY, "kwh": profiles.sum(axis=1).values})
    g = tab.groupby("c").agg(n=("c", "size"), pct_weekend=("we", "mean"), pct_post_break=("post", "mean"), daily_kwh=("kwh", "mean"))
    g[["pct_weekend", "pct_post_break"]] = (100 * g[["pct_weekend", "pct_post_break"]]).round(0)
    raw_eval.append(dict(k=k, silhouette=round(silhouette_score(Xraw, lab_r), 3), clusters=g.round(1).to_dict(orient="records")))
RESULTS["raw_profile_clustering"] = raw_eval

fig, axes = plt.subplots(1, 2, figsize=(8, 3))
axes[0].plot(k_eval.k, k_eval.inertia, marker="o", color=C_CONS)
axes[0].set_xlabel("Number of clusters K")
axes[0].set_ylabel("Inertia (WCSS)")
axes[0].set_title("(a) Elbow method")
axes[1].plot(k_eval.k, k_eval.silhouette, marker="o", color=C_CONS)
axes[1].set_xlabel("Number of clusters K")
axes[1].set_ylabel("Silhouette score")
axes[1].set_title("(b) Silhouette (higher is better)")
for ax in axes:
    ax.grid(**GRID_KW)
    ax.set_axisbelow(True)
    ax.set_xticks(list(k_range))
save(fig, "fig5_k_selection.png")

# Final model
km = KMeans(n_clusters=FINAL_K, n_init=50, random_state=RANDOM_STATE).fit(Xs)
labels = km.labels_
# label 0 = cluster with the lowest weekend share ("working days"), and so on
is_we_arr = (profiles.index % 7).isin(sbd.WEEKEND_POSITIONS)
order_c = np.argsort([is_we_arr[labels == c].mean() for c in range(FINAL_K)])
remap = {old: new for new, old in enumerate(order_c)}
labels = np.vectorize(remap.get)(labels)

prof_lab = profiles.copy()
prof_lab["cluster"] = labels
prof_lab["dow_pos"] = prof_lab.index % 7
prof_lab["is_weekend"] = is_we_arr
prof_lab = prof_lab.join(daily[["temp", "pv_kwh"]])
prof_lab.to_csv(os.path.join(RES_DIR, "daily_profiles_clustered.csv"))

RESULTS["final_silhouette"] = round(silhouette_score(Xs, labels), 3)
summary = []
for c in range(FINAL_K):
    sub = prof_lab[prof_lab.cluster == c]
    cen = sub[HOURS].mean()
    summary.append(
        dict(
            cluster=c,
            n_days=int(len(sub)),
            n_weekend=int(sub.is_weekend.sum()),
            pct_weekend=round(100 * sub.is_weekend.mean(), 1),
            daily_kwh=round(sub[HOURS].sum(axis=1).mean(), 1),
            peak_kw=round(cen.max(), 2),
            peak_hour=int(cen.idxmax()),
            night_kw=round(sub[[1, 2, 3, 4]].mean().mean(), 2),
            peak_to_night=round(cen.max() / sub[[1, 2, 3, 4]].mean().mean(), 2),
            mean_temp=round(sub["temp"].mean(), 1),
        )
    )
summary = pd.DataFrame(summary)
summary.to_csv(os.path.join(RES_DIR, "cluster_summary.csv"), index=False)
RESULTS["cluster_summary"] = summary.to_dict(orient="records")
ct = pd.crosstab(prof_lab["cluster"], prof_lab["dow_pos"].map(sbd.DOW_LABELS))
ct = ct[[sbd.DOW_LABELS[p] for p in [6, 0, 1, 2, 3, 4, 5]]]
ct.to_csv(os.path.join(RES_DIR, "cluster_by_dow.csv"))
RESULTS["cluster_by_dow"] = ct.to_dict(orient="index")

# Inferred working days that behave like weekends -> holiday candidates
weekend_like_c = int(summary.sort_values("pct_weekend", ascending=False).iloc[0]["cluster"])
odd_weekdays = sorted(prof_lab.index[(prof_lab.cluster == weekend_like_c) & (~prof_lab.is_weekend)].tolist())
odd_weekends = sorted(prof_lab.index[(prof_lab.cluster != weekend_like_c) & (prof_lab.is_weekend)].tolist())
RESULTS["weekend_like_cluster"] = weekend_like_c
RESULTS["weekday_days_in_weekend_cluster"] = odd_weekdays
RESULTS["weekend_days_in_weekday_cluster"] = odd_weekends
# Calendar hypothesis: day 0 = Tuesday 1 January 2019 (Porto, Portugal).
# Portuguese public holidays in 2019 that fell on a working day:
PT_HOLIDAYS_2019 = {
    0: "New Year's Day (1 Jan)", 63: "Carnival (5 Mar)", 108: "Good Friday (19 Apr)",
    114: "Freedom Day (25 Apr)", 120: "Labour Day (1 May)", 160: "Portugal Day (10 Jun)",
    170: "Corpus Christi (20 Jun)", 226: "Assumption (15 Aug)", 304: "All Saints' Day (1 Nov)",
    358: "Christmas Day (25 Dec)",
}
RESULTS["pt_holidays_matched"] = {d: PT_HOLIDAYS_2019[d] for d in odd_weekdays if d in PT_HOLIDAYS_2019}
RESULTS["pt_holidays_total"] = len(PT_HOLIDAYS_2019)

pca = PCA(n_components=2, random_state=RANDOM_STATE).fit(Xs)
pcs = pca.transform(Xs)
RESULTS["pca_explained"] = [round(v, 3) for v in pca.explained_variance_ratio_]

fig = plt.figure(figsize=(9, 3.5))
gs = gridspec.GridSpec(1, 2, width_ratios=[1.3, 1], wspace=0.3)
ax = fig.add_subplot(gs[0])
shape_lab = shape.copy()
shape_lab["cluster"] = labels
for c in range(FINAL_K):
    sub = shape_lab[shape_lab.cluster == c]
    cen = sub[HOURS].mean()
    for _, row in sub.sample(min(30, len(sub)), random_state=RANDOM_STATE).iterrows():
        ax.plot(HOURS, row[HOURS].values, color=C_CLUSTER[c], alpha=0.12, lw=0.7)
    nm = "working days" if c != weekend_like_c else "weekends/holidays"
    ax.plot(HOURS, cen.values, color=C_CLUSTER[c], lw=2.4, label=f"Cluster {c} – {nm} (n={len(sub)})")
ax.axhline(1, color="#666", lw=0.7, ls=":")
ax.set_xticks(range(0, 24, 3))
ax.set_xlabel("Hour of day")
ax.set_ylabel("Power relative to daily mean")
ax.set_title("(a) Cluster centroids and sample days")
ax.legend(fontsize=8, loc="upper left")
ax.grid(axis="y", **GRID_KW)
ax.set_axisbelow(True)
ax = fig.add_subplot(gs[1])
markers = {False: "o", True: "^"}
for c in range(FINAL_K):
    for we_flag in (False, True):
        m = (labels == c) & (is_we_arr == we_flag)
        ax.scatter(pcs[m, 0], pcs[m, 1], s=18, color=C_CLUSTER[c], marker=markers[we_flag], alpha=0.75, edgecolor="white", linewidth=0.4)
ax.scatter([], [], marker="o", color="#555", label="working day (inferred)")
ax.scatter([], [], marker="^", color="#555", label="weekend (inferred)")
ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.0f}% variance)")
ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.0f}% variance)")
ax.set_title("(b) PCA view (colour = cluster, marker = day type)")
ax.legend(fontsize=8, loc="best")
ax.grid(**GRID_KW)
ax.set_axisbelow(True)
save(fig, "fig6_clusters.png")

# cluster calendar: day position x week
n_weeks = int(np.ceil(365 / 7))
cal = np.full((7, n_weeks), np.nan)
ROW_OF_POS = {6: 0, 0: 1, 1: 2, 2: 3, 3: 4, 4: 5, 5: 6}      # row 0 = Mon ... row 6 = Sun
for d, c in zip(prof_lab.index, labels):
    cal[ROW_OF_POS[d % 7], d // 7] = c
fig, ax = plt.subplots(figsize=(9, 2.4))
cmap = ListedColormap(C_CLUSTER[:FINAL_K])
cmap.set_bad("#e6e6e6")
ax.imshow(np.ma.masked_invalid(cal), aspect="auto", cmap=cmap, vmin=-0.5, vmax=FINAL_K - 0.5, interpolation="nearest")
for d in odd_weekdays:
    ax.text(d // 7, ROW_OF_POS[d % 7], "✱", ha="center", va="center", fontsize=7, color="white")
ax.set_yticks(range(7))
ax.set_yticklabels([sbd.DOW_LABELS[p] for p in [6, 0, 1, 2, 3, 4, 5]])
ax.set_xlabel("Week number (day index // 7)")
ax.set_title("Cluster membership calendar (✱ = inferred working day behaving like a holiday; grey = day dropped)")
handles = [plt.Rectangle((0, 0), 1, 1, color=C_CLUSTER[c]) for c in range(FINAL_K)]
ax.legend(handles, [f"Cluster {c}" for c in range(FINAL_K)], fontsize=8, loc="upper left", bbox_to_anchor=(1.0, 1.0))
save(fig, "fig7_cluster_calendar.png")

# =========================================================================== #
# 4. RQ3 -- HOURLY CONSUMPTION FORECASTING (24-HOUR HORIZON)
# =========================================================================== #
print(">> RQ3: forecasting ...")
h = hourly.copy()
# n_valid = number of valid 5-minute readings in the hour (12 = complete hour);
# < 12 means at least one interval is missing, so the whole hour is excluded
h.loc[h["n_valid"] < 12, "consumption_kw"] = np.nan
h["temperature_c"] = h["temperature_c"].interpolate(limit=6)
h["hour_sin"] = np.sin(2 * np.pi * h["hour"] / 24)
h["hour_cos"] = np.cos(2 * np.pi * h["hour"] / 24)
h["weekend"] = h["is_weekend"].astype(int)
h["dow_pos"] = h["dow_pos"].astype(int)
h["lag_24"] = h["consumption_kw"].shift(24)           # same hour yesterday
h["lag_168"] = h["consumption_kw"].shift(168)         # same hour last week
h["roll_mean_24"] = h["consumption_kw"].shift(24).rolling(24, min_periods=12).mean()
h["night_base_prev"] = h.groupby("day")["consumption_kw"].transform(lambda s: s.iloc[1:5].mean()).shift(24)
FEATURES = ["hour_sin", "hour_cos", "dow_pos", "weekend", "temperature_c", "lag_24", "lag_168", "roll_mean_24", "night_base_prev"]
FEATURE_LABELS = {
    "hour_sin": "hour (sin)", "hour_cos": "hour (cos)", "dow_pos": "day-of-week position", "weekend": "weekend (0/1)",
    "temperature_c": "temperature (°C)", "lag_24": "same hour, previous day", "lag_168": "same hour, previous week",
    "roll_mean_24": "mean of previous 24 h", "night_base_prev": "previous night base load",
}
data = h.dropna(subset=FEATURES + ["consumption_kw"]).copy()
RESULTS["n_hours_model"] = int(len(data))
RESULTS["features"] = [FEATURE_LABELS[f] for f in FEATURES]

split_day = int(np.floor(365 * 0.7))     # first 70 % of days = training, last 30 % = test (chronological)
train = data[data.day < split_day]
test = data[data.day >= split_day]
RESULTS["split_day"] = split_day
RESULTS["n_train"] = int(len(train))
RESULTS["n_test"] = int(len(test))


def metrics(y, yhat):
    """MAE, RMSE, MAPE and R² for one set of predictions."""
    mae = mean_absolute_error(y, yhat)
    rmse = np.sqrt(mean_squared_error(y, yhat))
    mape = np.mean(np.abs((y - yhat) / y)) * 100
    return dict(MAE_kW=round(mae, 3), RMSE_kW=round(rmse, 3), MAPE_pct=round(mape, 2), R2=round(r2_score(y, yhat), 3))


models = {
    "Naive 24 h (persistence)": None,
    "Seasonal naive 168 h": None,
    "Ridge regression": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
    "Random Forest": RandomForestRegressor(n_estimators=300, min_samples_leaf=3, max_features=0.6, random_state=RANDOM_STATE, n_jobs=-1),
    "Gradient Boosting (HGB)": HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_leaf_nodes=31, l2_regularization=0.1, random_state=RANDOM_STATE),
}
ML_MODELS = [m for m, v in models.items() if v is not None]
y_tr, y_te = train["consumption_kw"].values, test["consumption_kw"].values
preds = {}
for name, mdl in models.items():
    if name.startswith("Naive"):
        preds[name] = test["lag_24"].values
    elif name.startswith("Seasonal"):
        preds[name] = test["lag_168"].values
    else:
        mdl.fit(train[FEATURES], y_tr)
        preds[name] = mdl.predict(test[FEATURES])

# evaluate on the whole test set and separately before/after the base-load break
segments = {
    "Whole test set": np.ones(len(test), dtype=bool),
    "Test before break": (test.day < BREAK_DAY).values,
    "Test after break": (test.day >= BREAK_DAY).values,
}
rows = []
for seg, mask in segments.items():
    for name in models:
        rows.append(dict(segment=seg, model=name, n=int(mask.sum()), **metrics(y_te[mask], preds[name][mask])))
res = pd.DataFrame(rows)
res.to_csv(os.path.join(RES_DIR, "forecast_results.csv"), index=False)
RESULTS["forecast_results"] = res.to_dict(orient="records")
RESULTS["test_days_before_break"] = int(BREAK_DAY - split_day)
RESULTS["test_days_after_break"] = int(365 - BREAK_DAY)

# time-series cross-validation (5 folds, expanding window) on the training data
tscv = TimeSeriesSplit(n_splits=5)
cv_rows = []
for name in ML_MODELS:
    maes, rmses = [], []
    for tr_idx, va_idx in tscv.split(train):
        mdl = models[name]
        mdl.fit(train.iloc[tr_idx][FEATURES], y_tr[tr_idx])
        p = mdl.predict(train.iloc[va_idx][FEATURES])
        maes.append(mean_absolute_error(y_tr[va_idx], p))
        rmses.append(np.sqrt(mean_squared_error(y_tr[va_idx], p)))
    cv_rows.append(dict(model=name, cv_MAE_mean=round(np.mean(maes), 3), cv_MAE_std=round(np.std(maes), 3), cv_RMSE_mean=round(np.mean(rmses), 3)))
# baselines on the same folds
for name, col in [("Naive 24 h (persistence)", "lag_24"), ("Seasonal naive 168 h", "lag_168")]:
    maes, rmses = [], []
    for tr_idx, va_idx in tscv.split(train):
        p = train.iloc[va_idx][col].values
        maes.append(mean_absolute_error(y_tr[va_idx], p)); rmses.append(np.sqrt(mean_squared_error(y_tr[va_idx], p)))
    cv_rows.append(dict(model=name, cv_MAE_mean=round(np.mean(maes), 3), cv_MAE_std=round(np.std(maes), 3), cv_RMSE_mean=round(np.mean(rmses), 3)))
cv_res = pd.DataFrame(cv_rows)
cv_res.to_csv(os.path.join(RES_DIR, "forecast_cv.csv"), index=False)
RESULTS["forecast_cv"] = cv_res.to_dict(orient="records")

# best ML model by RMSE on the whole test set
full = res[res.segment == "Whole test set"].set_index("model")
best_name = full.loc[ML_MODELS].sort_values("RMSE_kW").index[0]
RESULTS["best_model"] = best_name
best = models[best_name]
best.fit(train[FEATURES], y_tr)
pi = permutation_importance(best, test[FEATURES], y_te, n_repeats=15, random_state=RANDOM_STATE, scoring="neg_mean_absolute_error")
imp = pd.Series(pi.importances_mean, index=[FEATURE_LABELS[f] for f in FEATURES]).sort_values(ascending=False)
imp.to_csv(os.path.join(RES_DIR, "permutation_importance.csv"))
RESULTS["permutation_importance"] = imp.round(4).to_dict()

test = test.copy()
test["pred"] = preds[best_name]
test["abs_err"] = (test["pred"] - test["consumption_kw"]).abs()
test["err"] = test["pred"] - test["consumption_kw"]
err_hour = test.groupby("hour")["abs_err"].mean()
RESULTS["mae_by_daytype"] = {("weekend" if k else "weekday"): round(v, 3) for k, v in test.groupby("weekend")["abs_err"].mean().items()}
RESULTS["bias_before_break"] = round(test.loc[test.day < BREAK_DAY, "err"].mean(), 3)
RESULTS["bias_after_break"] = round(test.loc[test.day >= BREAK_DAY, "err"].mean(), 3)
RESULTS["mae_worst_hour"] = int(err_hour.idxmax())
RESULTS["mae_worst_hour_val"] = round(err_hour.max(), 3)

fig = plt.figure(figsize=(9, 5.6))
gs = gridspec.GridSpec(2, 2, height_ratios=[1.1, 1], width_ratios=[1, 1.15], hspace=0.55, wspace=0.75)
ax = fig.add_subplot(gs[0, :])
win = test[(test.day >= BREAK_DAY - 7) & (test.day < BREAK_DAY + 7)]
ax.plot(win["t_index"] / 24, win["consumption_kw"], color="#333", lw=1.3, label="Actual")
ax.plot(win["t_index"] / 24, win["pred"], color=C_CONS, lw=1.3, ls="--", label=f"Prediction – {best_name}")
ax.plot(win["t_index"] / 24, win["lag_24"], color="#999999", lw=1, ls=":", label="Naive 24 h")
for d in range(BREAK_DAY - 7, BREAK_DAY + 7):
    if d % 7 in sbd.WEEKEND_POSITIONS:
        ax.axvspan(d, d + 1, color=C_WEEKEND, alpha=0.12, lw=0)
ax.axvline(BREAK_DAY, color="#555", lw=1, ls=":")
ax.annotate("break point", (BREAK_DAY, ax.get_ylim()[0] + 0.15), xytext=(4, 0), textcoords="offset points", fontsize=8, color="#555")
ax.set_xlabel("Day index")
ax.set_ylabel("Hourly consumption (kW)")
ax.set_title("(a) Actual vs predicted around the base-load break (shaded = inferred weekends)")
ax.legend(fontsize=8, loc="upper center", ncol=3, bbox_to_anchor=(0.5, -0.22))
ax.grid(axis="y", **GRID_KW)
ax.set_axisbelow(True)
ax = fig.add_subplot(gs[1, 0])
ax.bar(err_hour.index, err_hour.values, color=C_CONS, width=0.8)
ax.set_xlabel("Hour of day")
ax.set_ylabel("MAE (kW)")
ax.set_title("(b) Mean absolute error per hour (test)")
ax.set_xticks(range(0, 24, 3))
ax.grid(axis="y", **GRID_KW)
ax.set_axisbelow(True)
ax = fig.add_subplot(gs[1, 1])
imp_top = imp.head(8)[::-1]
ax.barh(imp_top.index, imp_top.values, color=C_CONS)
ax.set_xlabel("Increase in MAE when feature is shuffled (kW)")
ax.set_title("(c) Permutation importance (test data)")
ax.grid(axis="x", **GRID_KW)
ax.set_axisbelow(True)
save(fig, "fig8_forecast.png")

fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.6), sharex=True, sharey=True)
for ax, (seg, mask) in zip(axes, [("before break", test.day < BREAK_DAY), ("after break", test.day >= BREAK_DAY)]):
    sub = test[mask]
    ax.scatter(sub["consumption_kw"], sub["pred"], s=6, alpha=0.35, color=C_CONS, edgecolor="none")
    lim = [0, max(test["consumption_kw"].max(), test["pred"].max()) * 1.05]
    ax.plot(lim, lim, color="#666", lw=0.8, ls="--")
    ax.set_xlim(lim); ax.set_ylim(lim)
    r2 = r2_score(sub["consumption_kw"], sub["pred"]); mae = mean_absolute_error(sub["consumption_kw"], sub["pred"])
    ax.set_title(f"Test {seg}\nR² = {r2:.3f}, MAE = {mae:.2f} kW")
    ax.set_xlabel("Actual (kW)")
    ax.grid(**GRID_KW); ax.set_axisbelow(True)
axes[0].set_ylabel("Predicted (kW)")
fig.subplots_adjust(wspace=0.15)
save(fig, "fig9_actual_vs_pred.png")

# =========================================================================== #
# 5. SAVE ALL RESULTS
# =========================================================================== #
with open(os.path.join(RES_DIR, "results.json"), "w") as f:
    json.dump(RESULTS, f, indent=2, default=str)
print(json.dumps({k: v for k, v in RESULTS.items() if not isinstance(v, (dict, list))}, indent=1))
print(res.to_string(index=False))
print(cv_res.to_string(index=False))
print(summary.to_string(index=False))
print(k_eval.to_string(index=False))
print("holidays matched:", RESULTS["pt_holidays_matched"])
print(">> done. Figures in", FIG_DIR)
