# Will It Grow? California wildfire escalation

Predict whether a reported California wildfire will reach **300 acres**, using information available at discovery. The modeling table has one row per fire.

## Data sources

| Source | What the pipeline uses |
|---|---|
| [USDA FPA Fire-Occurrence Database, 7th edition](https://doi.org/10.2737/RDS-2013-0009.7) | The download script verifies the SQLite archive checksum. The pipeline extracts California fires from 1992–2024 and builds labels from final acreage and local history from earlier ignitions. |
| [Climatology Lab gridMET](https://www.climatologylab.org/gridmet.html) | Daily California subsets for ten weather and fuel variables. Each fire gets summaries from the seven complete days before discovery. December 1991 supplies the lookback for early 1992 fires. |

## Download and train

Run from the `wildfire/` root with Python 3.11, curl, unzip, and shasum. The weather download saves 340 variable-year subsets and resumes from completed files.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"

sh src/data_pipeline/download_fires.sh
python -m data_pipeline.cohort
python -m model.train_baselines fires

python -m data_pipeline.weather_download
python -m data_pipeline.weather_features
python -m model.train_baselines weather
```

Both training commands fit LASSO and histogram gradient boosting. Training uses **1992–2010**, Platt calibration uses **2011–2015**, and the two test periods are **2016–2020** and **2021–2024**.

### Additional models

Run these after the weather baseline, in the same environment.

```sh
python -m model.compare_fire_history_and_elastic_net   # Elastic net and local-history variants
python -m model.train_random_forest     # Bootstrap random forest
python -m model.train_full_sample_forest      # All training fires per tree
python -m model.train_weather_pca_ridge        # Ridge with and without weather PCA
```

For XGBoost, install the OpenMP runtime on macOS (`brew install libomp` with Homebrew). Run the history experiment first because XGBoost uses its five-year-history feature list.

```sh
python -m pip install xgboost==2.1.4
python -m model.train_xgboost        # Fixed 200-tree XGBoost
python -m model.tune_boosting_precision        # Optional precision-tuning experiment
```

## Where to look

| Path | Contents |
|---|---|
| [src/data_pipeline/](src/data_pipeline/) | Downloads, cohort construction, local fire history, and weather join |
| [src/model/](src/model/) | Shared preprocessing, model trainers, and experiments |
| `data/raw/` and `data/processed/` | Downloads and modeling tables |
| `results/` | Fitted models, predictions, and saved analysis tables and figures |

Keep `src` on the Python path when loading saved models. The elastic-net estimator is in [src/model/elastic_logit.py](src/model/elastic_logit.py).

In 2021–2024, fixed-tree XGBoost found **161 of 282 large fires** in its highest-risk 10%, for **5.25% precision** and **57.1% recall**. With weather removed, the same model configuration found **132** at the same review budget. [Model comparison](results/top10_model_comparison.csv) · [Weather comparison](results/weather_ablation.csv)

## Dashboard

An interactive [Tableau Public dashboard](https://public.tableau.com/app/profile/rithvik.rahul/viz/CaliforniaWildfireEscalationDashboard/WillItGrowCaliforniawildfireescalation1992-2024) shows fires by year, where large fires happened, and how many large fires each model catches at a 10% review budget. The workbook and its data are in [tableau/](tableau/).
