"""
Tashkent Air Quality: PM2.5 analysis and next-day prediction
AI Mini Project #2 - Topic 4: AI for city problems in Tashkent

Data: Open-Meteo Air Quality API (CAMS global model, hourly PM2.5/PM10/NO2/CO,
      aggregated to daily means) + Open-Meteo Historical Weather API (ERA5).
      Location 41.31N, 69.28E, 2024-01-01 .. 2025-11-30 (700 days).

Run:  python analysis.py   (needs pandas, numpy, scikit-learn, matplotlib)
"""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.neighbors import KNeighborsRegressor, KNeighborsClassifier
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import (mean_absolute_error, mean_squared_error, r2_score,
                             accuracy_score, f1_score, recall_score, precision_score)

RNG = 42
OUT = "figures"
import os; os.makedirs(OUT, exist_ok=True)

# ---------- style (reference palette) ----------
BLUE, ORANGE, AQUA, GRAY, INK, INK2 = "#257de0", "#f47230", "#00b894", "#9c9c9c", "#191919", "#666666"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11, "axes.edgecolor": "#cccccc",
    "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": "#ececec", "grid.linewidth": 0.8, "axes.titleweight": "bold",
    "axes.titlesize": 13, "axes.titlecolor": INK, "figure.dpi": 150,
})

# ---------- 1. load & validate ----------
df = pd.read_csv("tashkent_daily.csv", parse_dates=["date"]).set_index("date")
checks = {
    "rows": len(df),
    "missing_values": int(df.isna().sum().sum()),
    "duplicate_dates": int(df.index.duplicated().sum()),
    "date_gaps": int((df.index.to_series().diff().dt.days > 1).sum()),
    "negative_pm25": int((df.pm25 < 0).sum()),
}
print("Data checks:", checks)

# ---------- 2. EDA ----------
WHO_24H, WHO_ANNUAL = 15, 5
df["month"] = df.index.month
df["season"] = df.month.map(lambda m: "Winter" if m in (12, 1, 2) else "Spring" if m in (3, 4, 5)
                            else "Summer" if m in (6, 7, 8) else "Autumn")
eda = {
    "mean_2024": round(df.loc["2024", "pm25"].mean(), 1),
    "mean_all": round(df.pm25.mean(), 1),
    "max_day": str(df.pm25.idxmax().date()), "max_val": float(df.pm25.max()),
    "pct_days_over_who24h": round((df.pm25 > WHO_24H).mean() * 100, 1),
    "season_mean": df.groupby("season").pm25.mean().round(1).to_dict(),
    "corr": df[["pm25", "pm10", "no2", "co", "temp", "rh", "wind", "precip"]].corr()["pm25"].round(2).to_dict(),
}
print("EDA:", eda)

# Fig 1: time series
fig, ax = plt.subplots(figsize=(10, 3.8))
ax.plot(df.index, df.pm25, color=BLUE, lw=1.2, label="Daily mean")
ax.plot(df.index, df.pm25.rolling(30, center=True).mean(), color=ORANGE, lw=2.2, label="30-day mean")
ax.axhline(WHO_24H, color=INK2, ls="--", lw=1.2, label="WHO 24-h guideline (15 µg/m³)")
ax.legend(loc="upper left", frameon=False, fontsize=9, ncol=3)
ax.set_ylim(0, 68)
ax.set_title("Daily PM2.5 in Tashkent, Jan 2024 – Nov 2025")
ax.set_ylabel("PM2.5 (µg/m³)")
fig.tight_layout(); fig.savefig(f"{OUT}/fig1_timeseries.png"); plt.close(fig)

# Fig 2: monthly profile
mon = df.groupby("month").pm25.mean()
fig, ax = plt.subplots(figsize=(6.5, 3.8))
cols = [ORANGE if m in (11, 12, 1, 2) else BLUE for m in mon.index]
ax.bar(mon.index, mon.values, color=cols, width=0.7)
ax.axhline(WHO_24H, color=INK2, ls="--", lw=1.2)
ax.set_xticks(range(1, 13), ["J", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D"])
ax.set_title("Average PM2.5 by month"); ax.set_ylabel("PM2.5 (µg/m³)")
ax.text(7.5, WHO_24H + 0.8, "WHO 24-h guideline", color=INK2, fontsize=9, ha="center")
ax.grid(axis="x", visible=False)
fig.tight_layout(); fig.savefig(f"{OUT}/fig2_monthly.png"); plt.close(fig)

# Fig 3: diurnal winter vs summer
di = pd.read_csv("diurnal.csv")
fig, ax = plt.subplots(figsize=(6.5, 3.8))
ax.plot(di.hour, di.winter, color=ORANGE, lw=2.2, marker="o", ms=4)
ax.plot(di.hour, di.summer, color=BLUE, lw=2.2, marker="o", ms=4)
ax.text(23.3, di.winter.iloc[-1], "Winter", color=INK, va="center", fontsize=10)
ax.text(23.3, di.summer.iloc[-1], "Summer", color=INK, va="center", fontsize=10)
ax.set_xticks(range(0, 24, 3)); ax.set_xlim(0, 25.5)
ax.set_xlabel("Hour of day (Tashkent time)"); ax.set_ylabel("PM2.5 (µg/m³)")
ax.set_title("Hourly pattern: evening peak in winter")
fig.tight_layout(); fig.savefig(f"{OUT}/fig3_diurnal.png"); plt.close(fig)

# ---------- 3. Feature engineering ----------
# Goal: predict TODAY's PM2.5 from information known the evening before
# (PM2.5 of previous days) + today's weather (assumed available as a forecast).
f = df.copy()
f["pm25_lag1"] = f.pm25.shift(1)
f["pm25_lag2"] = f.pm25.shift(2)
f["pm25_roll7"] = f.pm25.shift(1).rolling(7).mean()
f["no2_lag1"] = f.no2.shift(1)
f["month_sin"] = np.sin(2 * np.pi * f.month / 12)
f["month_cos"] = np.cos(2 * np.pi * f.month / 12)
f["heating"] = f.month.isin([11, 12, 1, 2, 3]).astype(int)
f["weekend"] = (f.index.dayofweek >= 5).astype(int)
FEATS = ["pm25_lag1", "pm25_lag2", "pm25_roll7", "no2_lag1", "temp", "rh", "wind", "precip",
         "month_sin", "month_cos", "heating", "weekend"]
f = f.dropna(subset=FEATS)

# Chronological split (no shuffling -> no future leakage)
SPLIT = "2025-06-01"
train, test = f[f.index < SPLIT], f[f.index >= SPLIT]
Xtr, ytr, Xte, yte = train[FEATS], train.pm25, test[FEATS], test.pm25
print(f"Train {train.index.min().date()}..{train.index.max().date()} n={len(train)} | "
      f"Test {test.index.min().date()}..{test.index.max().date()} n={len(test)}")

# ---------- 4. Regression models ----------
reg_models = {
    "Persistence (yesterday)": None,
    "Linear Regression": make_pipeline(StandardScaler(), LinearRegression()),
    "kNN (k=7)": make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=7, weights="distance")),
    "Decision Tree": DecisionTreeRegressor(max_depth=5, min_samples_leaf=10, random_state=RNG),
    "Random Forest": RandomForestRegressor(n_estimators=300, max_depth=8, min_samples_leaf=5, random_state=RNG),
}
reg_res, preds = [], {}
for name, m in reg_models.items():
    if m is None:
        p = Xte.pm25_lag1.values
    else:
        m.fit(Xtr, ytr); p = m.predict(Xte)
    preds[name] = p
    reg_res.append({"model": name, "MAE": mean_absolute_error(yte, p),
                    "RMSE": mean_squared_error(yte, p) ** 0.5, "R2": r2_score(yte, p)})
reg_res = pd.DataFrame(reg_res).round(2)
print(reg_res.to_string(index=False))

# Fig 4: MAE comparison
fig, ax = plt.subplots(figsize=(6.5, 3.6))
r = reg_res.sort_values("MAE", ascending=False)
colors = [GRAY if "Persistence" in n else BLUE for n in r.model]
best = reg_res[~reg_res.model.str.contains("Persistence")].sort_values("MAE").iloc[0]["model"]  # best ML model
colors = [ORANGE if n == best else c for n, c in zip(r.model, colors)]
ax.barh(r.model, r.MAE, color=colors, height=0.6)
for y, v in enumerate(r.MAE):
    ax.text(v + 0.1, y, f"{v:.2f}", va="center", fontsize=10, color=INK)
ax.set_xlabel("Mean absolute error on test set (µg/m³) — lower is better")
ax.set_title("Model comparison: daily PM2.5 prediction")
ax.grid(axis="y", visible=False)
fig.tight_layout(); fig.savefig(f"{OUT}/fig4_model_mae.png"); plt.close(fig)

# Fig 5: actual vs predicted (best model)
fig, ax = plt.subplots(figsize=(10, 3.8))
ax.plot(test.index, yte, color=INK2, lw=1.6)
ax.plot(test.index, preds[best], color=ORANGE, lw=1.8)
ax.text(test.index[3], yte.max() * 0.95, "Actual", color=INK2, fontsize=10)
ax.text(test.index[3], yte.max() * 0.85, f"Predicted ({best})", color=ORANGE, fontsize=10)
ax.set_ylabel("PM2.5 (µg/m³)")
ax.set_title(f"Test period Jun–Nov 2025: actual vs predicted")
fig.tight_layout(); fig.savefig(f"{OUT}/fig5_pred_vs_actual.png"); plt.close(fig)

# Fig 6: feature importance (Random Forest)
rf = reg_models["Random Forest"]
imp = pd.Series(rf.feature_importances_, index=FEATS).sort_values()
nice = {"pm25_lag1": "PM2.5 yesterday", "pm25_lag2": "PM2.5 2 days ago", "pm25_roll7": "PM2.5 7-day avg",
        "no2_lag1": "NO₂ yesterday", "temp": "Temperature", "rh": "Humidity", "wind": "Max wind speed",
        "precip": "Precipitation", "month_sin": "Month (sin)", "month_cos": "Month (cos)",
        "heating": "Heating season", "weekend": "Weekend"}
fig, ax = plt.subplots(figsize=(6.5, 3.8))
ax.barh([nice[i] for i in imp.index], imp.values, color=BLUE, height=0.6)
ax.set_xlabel("Importance (Random Forest)"); ax.set_title("What drives the prediction?")
ax.grid(axis="y", visible=False)
fig.tight_layout(); fig.savefig(f"{OUT}/fig6_importance.png"); plt.close(fig)

# ---------- 5. Classification: will tomorrow exceed the WHO 24-h guideline? ----------
ytr_c, yte_c = (ytr > WHO_24H).astype(int), (yte > WHO_24H).astype(int)
clf_models = {
    "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
    "kNN (k=7)": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=7)),
    "Decision Tree": DecisionTreeClassifier(max_depth=4, min_samples_leaf=10, random_state=RNG),
    "Random Forest": RandomForestClassifier(n_estimators=300, max_depth=8, min_samples_leaf=5, random_state=RNG),
}
clf_res = []
for name, m in [("Persistence (yesterday)", None)] + list(clf_models.items()):
    if m is None:
        p = (Xte.pm25_lag1 > WHO_24H).astype(int)
    else:
        m.fit(Xtr, ytr_c); p = m.predict(Xte)
    clf_res.append({"model": name, "Accuracy": accuracy_score(yte_c, p), "Precision": precision_score(yte_c, p),
                    "Recall": recall_score(yte_c, p), "F1": f1_score(yte_c, p)})
clf_res = pd.DataFrame(clf_res).round(2)
print(f"Test days over WHO 24-h: {yte_c.mean():.0%}; majority-class accuracy: {max(yte_c.mean(), 1-yte_c.mean()):.2f}")
print(clf_res.to_string(index=False))

# ---------- 6. Error by season (limitation check) ----------
bp = pd.Series(preds[best], index=test.index)
err = (bp - yte).abs().groupby(test.index.month).mean().round(2)
print("Best model MAE by test month:", err.to_dict())

json.dump({"checks": checks, "eda": eda, "reg": reg_res.to_dict("records"), "clf": clf_res.to_dict("records"),
           "best": best, "err_by_month": {int(k): v for k, v in err.items()},
           "n_train": len(train), "n_test": len(test), "test_over_who": round(float(yte_c.mean()), 2)},
          open("results.json", "w"), indent=2)
