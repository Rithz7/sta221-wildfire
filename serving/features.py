"""Input schema shared by training and serving.

The random forest uses the same columns as the repo's weather models
(`model.train_baselines weather`): nine fire/history features, 30 gridMET
summaries of the seven days before discovery, an imputation flag, and two
categorical columns.
"""
from data_pipeline.cohort import BASE, CATEGORIES
from data_pipeline.weather_download import VARIABLES


def weather_columns():
    cols = ["wx_imputed"]
    for var in VARIABLES:
        stats = ["last", "mean"]
        if var == "pr":
            stats.append("total")
        elif var in ("rmax", "rmin", "fm100", "fm1000"):
            stats.append("min")
        else:
            stats.append("max")
        cols += [f"wx_{var}_{s}" for s in stats]
    # train_baselines drops wx_pr_mean (it is wx_pr_total / 7)
    return [c for c in cols if c != "wx_pr_mean"]


NUMERIC = BASE + weather_columns()
FEATURES = NUMERIC + CATEGORIES
