# Tableau dashboard

An interactive Tableau Public dashboard built from the committed results in `results/`.

**Live:** https://public.tableau.com/app/profile/rithvik.rahul/viz/CaliforniaWildfireEscalationDashboard/WillItGrowCaliforniawildfireescalation1992-2024

| File | What it is |
|---|---|
| `wildfire_dashboard.twbx` | Packaged workbook (data included). Opens in the free Tableau Public app. |
| `fires_by_year.csv` | Fires, large fires (300+ acres) and large-fire rate per year, 1992–2024, with the calibrated boosting model's predicted rate (`results/weather/yearly.csv`). |
| `fire_map_cells.csv` | Fires and large fires per 0.25° cell in each test period (`results/weather/map_cells.csv`). |
| `model_top10_comparison.csv` | Large fires each model finds in its riskiest 10% of fires (`results/top10_model_comparison.csv`). |
| `review_curve.csv` | Recall at review budgets of 1–100% for histogram gradient boosting with 5-year history and weather (`results/risk_review/capture.csv`). |
| `make_extract.py` | Rebuilds the CSVs: `python -I tableau/make_extract.py results tableau` |

The CSVs only reshape the committed results (rates converted to counts, columns renamed), so every number traces back to `results/`. Check totals: 283,283 fires; 520 large fires in 2016–2020 and 282 in 2021–2024.

**Dashboard:** fires and large-fire rate by year (dual axis), a map of large fires by cell, recall vs. share of fires reviewed, and a model comparison at a 10% review budget. A `Test period` parameter switches the map and model comparison between 2016–2020 and 2021–2024.
