import sys
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler
from sklearn.tree import DecisionTreeRegressor



CSV_PATH = sys.argv[1] if len(sys.argv) > 1 else "/Users/ahmetefeyavuz/Desktop/Pleumi/worldbank_data_2000plus.csv"
TARGET = "SP.DYN.LE00.IN"
FEATURES = [
    "NY.GDP.PCAP.PP.CD", "NV.AGR.TOTL.ZS", "FP.CPI.TOTL.ZG", "SP.URB.TOTL.IN.ZS",   
    "SH.STA.BASS.ZS", "SH.H2O.BASW.ZS", "SH.IMM.IDPT", "SH.XPD.CHEX.PC.CD",        
    "SH.XPD.GHED.GD.ZS", "SH.TBS.INCD",
    "EN.ATM.PM25.MC.M3", "EG.CFT.ACCS.ZS", "EN.GHG.CO2.PC.CE.AR5",                 
]
LOG_COLS = ["NY.GDP.PCAP.PP.CD", "SH.XPD.CHEX.PC.CD", "EN.GHG.CO2.PC.CE.AR5"]       
TRAIN_END = 2018
COVID_YEARS = [2020, 2021]
FILL_LIMIT = 3          
SEED = 42


AGGREGATES = {
    "WLD", "EUU", "HIC", "LIC", "LMC", "UMC", "MIC", "LMY", "OED", "ARB", "CEB", "EAS", "EAP",
    "ECS", "ECA", "EMU", "FCS", "HPC", "IBD", "IBT", "IDA", "IDB", "IDX", "LAC", "LCN", "LDC",
    "LTE", "MEA", "MNA", "NAC", "OSS", "PRE", "PSS", "PST", "SAS", "SSA", "SSF", "SST", "TEA",
    "TEC", "TLA", "TMN", "TSA", "TSS", "AFE", "AFW", "CSS", "INX",
}


df = pd.read_csv(CSV_PATH)
df = df[(df["year"] >= 2000) & ~df["country_code"].isin(AGGREGATES)].dropna(subset=[TARGET])
df = df[["country_code", "year", TARGET] + FEATURES].sort_values(["country_code", "year"])
print(f"{len(df)} satır, {df['country_code'].nunique()} ülke")



train = df[df["year"] <= TRAIN_END].copy()

train[FEATURES] = train.groupby("country_code")[FEATURES].transform(
    lambda s: s.interpolate(limit=FILL_LIMIT, limit_direction="both"))

filled = df.copy()
filled[FEATURES] = filled.groupby("country_code")[FEATURES].ffill(limit=FILL_LIMIT)
test = filled[filled["year"] > TRAIN_END].copy()

for part in (train, test):
    part[LOG_COLS] = np.log1p(part[LOG_COLS].clip(lower=0))     

X_train, y_train = train[FEATURES], train[TARGET]
X_test, y_test = test[FEATURES], test[TARGET]
print(f"Eğitim: {X_train.shape}, Test: {X_test.shape}")


def pipe(model):
    return make_pipeline(SimpleImputer(strategy="median"), RobustScaler(), model)

models = {
    "Linear Regression": pipe(LinearRegression()),
    "Decision Tree": pipe(DecisionTreeRegressor(random_state=SEED)),
    "Random Forest": pipe(RandomForestRegressor(n_estimators=200, max_features="sqrt",
                                                random_state=SEED, n_jobs=-1)),
}



no_covid = ~test["year"].isin(COVID_YEARS).to_numpy()
rows = []
for name, model in models.items():
    pred = model.fit(X_train, y_train).predict(X_test)
    for label, mask in [("2019+ tümü", slice(None)), ("COVID hariç", no_covid)]:
        yt, yp = y_test.to_numpy()[mask], pred[mask]
        rows.append({"model": name, "test": label, "MAE": mean_absolute_error(yt, yp),
                     "MSE": mean_squared_error(yt, yp), "R2": r2_score(yt, yp)})
print("\n=== Zamana göre test ===")
print(pd.DataFrame(rows).round(3).to_string(index=False))


all_df = df.copy()
all_df[FEATURES] = all_df.groupby("country_code")[FEATURES].transform(
    lambda s: s.interpolate(limit=FILL_LIMIT, limit_direction="both"))
all_df[LOG_COLS] = np.log1p(all_df[LOG_COLS].clip(lower=0))

cv_rows = []
for name, model in models.items():
    r = cross_validate(model, all_df[FEATURES], all_df[TARGET], groups=all_df["country_code"],
                       cv=GroupKFold(n_splits=5),
                       scoring=["neg_mean_absolute_error", "neg_mean_squared_error", "r2"])
    cv_rows.append({"model": name, "MAE": -r["test_neg_mean_absolute_error"].mean(),
                    "MSE": -r["test_neg_mean_squared_error"].mean(),
                    "R2": r["test_r2"].mean(), "R2_std": r["test_r2"].std()})
print("\n=== Ülke bazlı 5 katlı CV (görülmemiş ülkeler) ===")
print(pd.DataFrame(cv_rows).round(3).to_string(index=False))


rf = models["Random Forest"]                      
pred_rf = rf.predict(X_test)
imp = permutation_importance(rf, X_test, y_test, n_repeats=10, random_state=SEED,
                             scoring="r2", n_jobs=-1)
imp_df = (pd.DataFrame({"feature": FEATURES, "importance": imp.importances_mean,
                        "std": imp.importances_std})
          .sort_values("importance", ascending=False))
print("\n=== Permutation importance (R² düşüşü) ===")
print(imp_df.round(4).to_string(index=False))

fig, ax = plt.subplots(1, 2, figsize=(15, 6))
t = imp_df.iloc[::-1]
ax[0].barh(t["feature"], t["importance"], xerr=t["std"], color="steelblue")
ax[0].set_title("Permutation importance (Random Forest)")
ax[0].set_xlabel("R² düşüşü")
ax[1].scatter(y_test, pred_rf, alpha=0.5, edgecolors="k", linewidth=0.3)
lim = [min(y_test.min(), pred_rf.min()), max(y_test.max(), pred_rf.max())]
ax[1].plot(lim, lim, "r--", label="Mükemmel tahmin")
ax[1].set_xlabel("Gerçek (yıl)"); ax[1].set_ylabel("Tahmin (yıl)")
ax[1].set_title("Gerçek vs. tahmin (test)"); ax[1].legend()
plt.tight_layout()
plt.show()



res = test[["country_code", "year", TARGET]].assign(Tahmin=pred_rf)
res["Hata"] = (res[TARGET] - res["Tahmin"]).abs()
print("\n=== En büyük 10 hata ===")
print(res.sort_values("Hata", ascending=False).head(10).round(2).to_string(index=False))