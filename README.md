# Predicting Daily PM2.5 Air Pollution in Tashkent with Machine Learning

**AI Course – Mini Project #2** · Topic 4: Local Problem Solving (AI for city problems in Tashkent)
**Group E40B** · Presentation: 7 December · Final submission deadline: 14 December

---

## Team

| Name | Student ID | Role |
|---|---|---|
| Oydinov Bexruz (Leader) | 202390243 | Project coordination, data collection, Python analysis |
| Murtazoyev Xondamir (Co-Leader) | 202390241 | Model training and evaluation, results analysis |
| Abdumurodov Mashrab | 202390257 | Literature review, report writing |
| Sayfulloyev Muhammad | 202390201 | Presentation slides and speaker script |

---

## Project Goal

> **Can a simple machine-learning model, trained on past pollution and weather data, predict tomorrow's PM2.5 level in Tashkent and warn of days that exceed the WHO 24-hour guideline (15 µg/m³)?**

PM2.5 (particles smaller than 2.5 µm) is the air pollutant with the largest health impact. Tashkent regularly exceeds WHO guidelines, especially in winter. We tested whether algorithms from the course can forecast daily PM2.5 and serve as the basis of a simple public alert.

---

## Key Findings

| Finding | Result |
|---|---|
| Winter vs summer PM2.5 | 24.7 vs 11.2 µg/m³ (winter is more than 2× higher) |
| Days above the WHO 24-h guideline (15 µg/m³) | 50.6% of all days |
| Evening pattern | In winter, PM2.5 rises after 17:00 and stays near 34 µg/m³ until midnight |
| Strongest correlations with PM2.5 | Temperature (r = −0.63), wind speed (r = −0.40), humidity (r = 0.55), NO₂ (r = 0.73) |
| Predicting the exact value | No ML model clearly beat the "same as yesterday" baseline |
| Warning of unhealthy days | Logistic Regression: 92% accuracy, 96% precision, 79% recall |

---

## Data

| Item | Description |
|---|---|
| Period | 1 January 2024 – 30 November 2025 (700 consecutive days) |
| Location | Central Tashkent (41.31° N, 69.28° E) |
| Pollution | Hourly PM2.5, PM10, NO₂, CO from the Copernicus Atmosphere Monitoring Service (CAMS) model, via the [Open-Meteo Air Quality API](https://open-meteo.com/en/docs/air-quality-api), averaged to daily means |
| Weather | Daily mean temperature, mean relative humidity, maximum wind speed, precipitation from ERA5 reanalysis, via the [Open-Meteo Historical Weather API](https://open-meteo.com/en/docs/historical-weather-api) |
| Retrieved | 5 December 2026 |

**Columns in `tashkent_daily.csv`:** `date`, `pm25`, `pm10`, `no2`, `co` (µg/m³), `temp` (°C), `rh` (%), `wind` (km/h), `precip` (mm).
`diurnal.csv` holds the average PM2.5 for each hour of the day in winter (Dec–Feb) and summer (Jun–Aug).

**Data quality checks (run automatically):** 700 rows, 0 missing values, 0 duplicate dates, 0 date gaps, 0 negative concentrations.

---

## Method

1. **Features:** PM2.5 at days t−1 and t−2, 7-day average up to t−1, NO₂ at t−1, temperature, humidity, wind, precipitation, month (sine/cosine), heating-season flag (Nov–Mar), weekend flag.
2. **Split by time (no shuffling):** train 8 Jan 2024 – 31 May 2025 (510 days), test 1 Jun – 30 Nov 2025 (183 days).
3. **Regression** (predict the PM2.5 value): Linear Regression, kNN (k = 7), Decision Tree (depth 5), Random Forest (300 trees).
4. **Classification** (is the day above 15 µg/m³?): Logistic Regression, kNN, Decision Tree, Random Forest.
5. **Baseline:** "today equals yesterday" (persistence), used for both tasks.
6. **Metrics:** MAE, RMSE, R² (regression); accuracy, precision, recall, F1 (classification). Random seed 42.

---

## Results

### Predicting the PM2.5 value (test set, µg/m³)

| Model | MAE | RMSE | R² |
|---|---|---|---|
| Persistence (yesterday) | **3.20** | 4.68 | 0.79 |
| Linear Regression | 3.21 | 4.69 | 0.79 |
| Random Forest | 3.29 | 4.99 | 0.76 |
| Decision Tree | 3.84 | 5.77 | 0.68 |
| kNN (k = 7) | 3.92 | 6.07 | 0.65 |

### Warning of unhealthy days (34% of test days exceed 15 µg/m³)

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Persistence (yesterday) | 0.89 | 0.84 | 0.83 | 0.83 |
| **Logistic Regression** | **0.92** | **0.96** | 0.79 | **0.87** |
| Random Forest | 0.90 | 0.91 | 0.78 | 0.84 |
| Decision Tree | 0.85 | 0.78 | 0.79 | 0.79 |
| kNN (k = 7) | 0.81 | 0.87 | 0.54 | 0.67 |

**Interpretation:** yesterday's PM2.5 carries about 60% of the Random Forest's feature importance, so a simple persistence rule is hard to beat for exact values. For the warning task, Logistic Regression improves on the baseline, and when it warns it is almost always right, but it misses about one in five unhealthy days.

---

## Repository Structure

```
AI project/
├── README.md                                 This file
├── Tashkent_Air_Quality_Presentation.pptx    5-minute presentation (7 slides, speaker notes included)
├── Tashkent_Air_Quality_Report.docx          Written report (4 pages, 12 pt)
├── Speaker_Script.docx                       Printable talk script (~4.5 minutes)
├── Code_and_Data.zip                         analysis.py + CSV files, for submission as an attachment
├── code/
│   ├── analysis.py                           Full analysis: checks, EDA, models, figures
│   ├── tashkent_daily.csv                    Daily dataset (700 rows)
│   └── diurnal.csv                           Hourly winter/summer profile
└── figures/                                  The six charts used in the slides and report (PNG)
```

---

## How to Reproduce

**Requirements:** Python 3.9 or newer, with `pandas`, `numpy`, `scikit-learn` and `matplotlib`.

```bash
pip install pandas numpy scikit-learn matplotlib

cd code
python analysis.py
```

The script prints the data checks, summary statistics and both result tables, and writes:

- `figures/` – the six charts (created inside the folder you run the script from, i.e. `code/figures/`)
- `results.json` – all numbers used in the report

Running it again with the same data gives the same results (fixed random seed).

---

## Limitations

- **Modelled, not measured data.** CAMS is a model estimate. Its 2024 average is 17.8 µg/m³, while the U.S. Embassy monitor measured 52.3 µg/m³, so absolute levels are underestimated. The seasonal and daily patterns are still informative.
- **One location.** A single grid point stands for the whole city; no traffic, heating-fuel or emissions data were used.
- **Short test period.** The test set covers June–November 2025 only, not a full winter. Errors were largest in November (MAE 6.3 µg/m³ for the best regression model).
- **Next-day features include that day's weather,** which in real use would come from a weather forecast.

## Future Work

- Train on ground sensors (Air Tashkent, U.S. Embassy monitor, the 2026 Tashkent sensor dataset on Mendeley Data).
- Add weather forecasts and traffic data; predict 2–3 days ahead.
- Try time-series models such as gradient boosting or LSTM.
- Prototype a public alert service.

---

## Use of AI Tools

We used Claude (Anthropic) to help collect the data, write the analysis code, and draft the slides, speaker script and report. We ran the code, checked the numbers against the program output, and reviewed and understood all content before submission.

---

## References

1. World Bank (2024). *Air Quality Assessment for Tashkent and the Roadmap for Air Quality Management Improvement in Uzbekistan.*
2. Abdullajanov, B. et al. (2026). Comparative assessment of PM2.5 pollution in Uzbekistan and international air quality standards. *Ecological Questions*, 37(1). doi:10.12775/EQ.2026.002
3. World Health Organization (2021). *WHO Global Air Quality Guidelines.*
4. Open-Meteo Air Quality API (CAMS global atmospheric composition forecasts). https://open-meteo.com/en/docs/air-quality-api
5. Open-Meteo Historical Weather API (ERA5 reanalysis). https://open-meteo.com/en/docs/historical-weather-api
6. Pedregosa, F. et al. (2011). Scikit-learn: Machine learning in Python. *JMLR*, 12, 2825–2830.
7. IQAir (2025). Tashkent among the most polluted cities in the world. https://www.iqair.com/us/newsroom/tashkent-among-the-most-polluted-cities-in-the-world-11-20-2025
8. Tashkent Air Quality dataset (2026). Mendeley Data, V2. doi:10.17632/nmpz7jds4f.2

*Data attribution: contains modified Copernicus Atmosphere Monitoring Service information and ERA5 data, accessed through Open-Meteo.*
