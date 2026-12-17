import sys, pandas as pd, numpy as np
R=sys.argv[1]; O=sys.argv[2]
def period(y):
    return "1992-2010 (train)" if y<=2010 else "2011-2015 (calibration)" if y<=2015 else "2016-2020 (test)" if y<=2020 else "2021-2024 (test)"
P={"test":"2016-2020 (test)","test2":"2021-2024 (test)","2016–2020":"2016-2020 (test)","2021–2024":"2021-2024 (test)"}
# 1 yearly
y=pd.read_csv(f"{R}/weather/yearly.csv")
b=y[y.model=="boost_platt"].set_index("year")
d=pd.DataFrame({"year":b.index,"fires":b.fires.values})
d["large_fires"]=(b.observed*b.fires).round().astype(int).values
d["large_fire_rate"]=d.large_fires/d.fires
d["model_predicted_rate"]=b.predicted.values
d["period"]=d.year.map(period)
d.to_csv(f"{O}/fires_by_year.csv",index=False)
# 2 map
m=pd.read_csv(f"{R}/weather/map_cells.csv")
m=pd.DataFrame({"period":m.split.map(P),"cell_lat":m.cell_lat,"cell_lon":m.cell_lon,"fires":m.fires,
  "large_fires":(m.observed*m.fires).round().astype(int),"large_fire_rate":m.observed})
m.to_csv(f"{O}/fire_map_cells.csv",index=False)
# 3 top10
names={"lasso_cumulative":("LASSO","All prior history"),"lasso_removed":("LASSO","History removed"),"lasso_five_year":("LASSO","5-year history"),
"boost_cumulative":("Hist. gradient boosting","All prior history"),"boost_removed":("Hist. gradient boosting","History removed"),"boost_five_year":("Hist. gradient boosting","5-year history"),
"elastic_cumulative":("Elastic net","All prior history"),"forest":("Random forest (bootstrap)","Standard"),"forest_all_rows":("Random forest (all rows)","Standard"),
"full_ridge":("Ridge","Standard"),"pca_ridge":("Ridge + weather PCA","Standard"),"xgboost_fixed":("XGBoost (200 trees)","Standard"),"xgboost_weighted":("XGBoost (weighted)","Standard"),
"fire_only_lasso":("LASSO","No weather"),"fire_only_boost":("Hist. gradient boosting","No weather")}
t=pd.read_csv(f"{R}/top10_model_comparison.csv")
t=pd.DataFrame({"model_key":t.model,"model_family":t.model.map(lambda k:names[k][0]),"variant":t.model.map(lambda k:names[k][1]),
 "uses_weather":np.where(t.model.str.startswith("fire_only"),"No","Yes"),"period":t.years.map(P),
 "fires_reviewed":t.reviewed,"large_found":t.large_found,"total_large":t.total_large,"precision":t.precision,"recall":t.capture})
t.to_csv(f"{O}/model_top10_comparison.csv",index=False)
# 4 review curve
c=pd.read_csv(f"{R}/risk_review/capture.csv")
c=pd.DataFrame({"period":c.split.map(P),"review_percent":c.review_percent,"fires_reviewed":c.reviewed,"large_found":c.captured,"recall":c.recall})
c.to_csv(f"{O}/review_curve.csv",index=False)
for f in ["fires_by_year","fire_map_cells","model_top10_comparison","review_curve"]:
    x=pd.read_csv(f"{O}/{f}.csv"); print(f,x.shape, x.isna().sum().sum()); print(x.head(2).to_string())
print(d.groupby("period")[["fires","large_fires"]].sum()); print(m.groupby("period")[["fires","large_fires"]].sum())
