import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler
from sklearn.tree import DecisionTreeRegressor

FOLDER = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(FOLDER, "worldbank_data_2000plus.csv")
TARGET = "SP.DYN.LE00.IN"
SEED = 42

FEATURES = {
    "NY.GDP.PCAP.PP.CD": "Kişi başı GDP",
    "NV.AGR.TOTL.ZS": "Tarımın GDP payı",
    "FP.CPI.TOTL.ZG": "Enflasyon",
    "SP.URB.TOTL.IN.ZS": "Kentleşme",
    "SH.STA.BASS.ZS": "Temel sanitasyon",
    "SH.H2O.BASW.ZS": "Temel içme suyu",
    "SH.IMM.IDPT": "DPT aşılaması",
    "SH.XPD.CHEX.PC.CD": "Kişi başı sağlık harcaması",
    "SH.XPD.GHED.GD.ZS": "Devlet sağlık harcaması",
    "SH.TBS.INCD": "Tüberküloz",
    "EN.ATM.PM25.MC.M3": "Hava kirliliği (PM2.5)",
    "EG.CFT.ACCS.ZS": "Temiz yakıt erişimi",
    "EN.GHG.CO2.PC.CE.AR5": "Kişi başı CO2",
    # extra features
    "SE.SEC.ENRR": "Ortaöğretim okullaşma",
    "SL.UEM.TOTL.ZS": "İşsizlik",
    "SH.MED.PHYS.ZS": "Doktor sayısı",
    "SH.HIV.INCD.ZS": "HIV",
    "SN.ITK.DEFC.ZS": "Yetersiz beslenme",
    "SP.DYN.TFRT.IN": "Doğurganlık",
}
LOG_COLS = ["NY.GDP.PCAP.PP.CD", "SH.XPD.CHEX.PC.CD", "EN.GHG.CO2.PC.CE.AR5", "SH.HIV.INCD.ZS"]

# regions and income groups, not countries
AGGREGATES = {
    "WLD", "EUU", "HIC", "LIC", "LMC", "UMC", "MIC", "LMY", "OED", "ARB", "CEB", "EAR", "EAS",
    "EAP", "ECS", "ECA", "EMU", "FCS", "HPC", "IBD", "IBT", "IDA", "IDB", "IDX", "LAC", "LCN",
    "LDC", "LTE", "MEA", "MNA", "NAC", "OSS", "PRE", "PSS", "PST", "SAS", "SSA", "SSF", "SST",
    "TEA", "TEC", "TLA", "TMN", "TSA", "TSS", "AFE", "AFW", "CSS", "INX",
}

cols = list(FEATURES)
df = pd.read_csv(CSV_PATH, usecols=["country_code", "year", TARGET] + cols)
df = df[(df["year"] >= 2000) & ~df["country_code"].isin(AGGREGATES)]
df = df.sort_values(["country_code", "year"])

# fill small gaps inside each country (only features, never the target)
df[cols] = df.groupby("country_code")[cols].transform(
    lambda s: s.interpolate(limit=3, limit_direction="both"))
df[LOG_COLS] = np.log1p(df[LOG_COLS].clip(lower=0))

# rows with an empty target are kept as unlabeled data
labeled = df[df[TARGET].notna()].reset_index(drop=True)
unlabeled = df[df[TARGET].isna()].reset_index(drop=True)
print(f"{df['country_code'].nunique()} ülke, {len(labeled)} etiketli satır, {len(unlabeled)} etiketsiz satır")


def random_forest():
    return RandomForestRegressor(n_estimators=200, max_features="sqrt", random_state=SEED, n_jobs=-1)


def semi_supervised_fit(model, train, unl, cols):
    model = make_pipeline(SimpleImputer(strategy="median"), RobustScaler(), model)
    # 1) learn from labeled rows  2) predict the empty targets  3) learn again from all rows
    model.fit(train[cols], train[TARGET])
    pseudo = model.predict(unl[cols])
    X = pd.concat([train[cols], unl[cols]])
    y = np.concatenate([train[TARGET], pseudo])
    return model.fit(X, y)


def predict_unseen(model, cols):
    pred = np.zeros(len(labeled))
    for tr, te in GroupKFold(n_splits=5).split(labeled, groups=labeled["country_code"]):
        train, test = labeled.iloc[tr], labeled.iloc[te]
        # unlabeled rows of the test countries are left out too
        unl = unlabeled[~unlabeled["country_code"].isin(test["country_code"])]
        pred[te] = semi_supervised_fit(model, train, unl, cols).predict(test[cols])
    return pred


y = labeled[TARGET]
models = {
    "Linear Regression": LinearRegression(),
    "Decision Tree": DecisionTreeRegressor(random_state=SEED),
    "Random Forest": random_forest(),
}
rows = []
for name, model in models.items():
    pred = predict_unseen(model, cols)
    rows.append({"Model": name, "MAE": mean_absolute_error(y, pred),
                 "MSE": mean_squared_error(y, pred), "R2": r2_score(y, pred)})
print("\n=== Semi-supervised sonuçlar (görülmemiş ülkeler) ===")
print(pd.DataFrame(rows).round(3).to_string(index=False))

# pred now holds the Random Forest predictions
error = (y - pred).abs()
base_mae = error.mean()

limits = [1, 2, 3, 5]
percent = [(error <= k).mean() * 100 for k in limits]
print("\n=== Tahminlerin yüzde kaçı doğru ===")
for k, p in zip(limits, percent):
    print(f"En fazla {k} yıl hata ile: %{p:.1f}")

# ablation: remove one feature, measure, put it back
print("\nAblation çalışıyor, birkaç dakika sürebilir...")
rows = []
for f in cols:
    rest = [c for c in cols if c != f]
    mae = mean_absolute_error(y, predict_unseen(random_forest(), rest))
    rows.append({"Çıkarılan": FEATURES[f], "MAE": mae, "MAE değişimi": mae - base_mae})
ablation = pd.DataFrame(rows).sort_values("MAE değişimi", ascending=False)
print(f"\n=== Ablation (hiçbiri çıkarılmadan MAE: {base_mae:.3f}) ===")
print(ablation.round(3).to_string(index=False))

fig, ax = plt.subplots(1, 3, figsize=(21, 7))
t = ablation.iloc[::-1]
ax[0].barh(t["Çıkarılan"], t["MAE değişimi"],
           color=np.where(t["MAE değişimi"] > 0, "steelblue", "lightgray"))
ax[0].axvline(0, color="k", linewidth=0.8)
ax[0].set_title("Ablation: değişken çıkarılınca hata ne kadar arttı?")
ax[0].set_xlabel("MAE değişimi (yıl)")

ax[1].scatter(y, pred, s=15, alpha=0.4)
lim = [min(y.min(), pred.min()), max(y.max(), pred.max())]
ax[1].plot(lim, lim, "r--", label="Mükemmel tahmin")
ax[1].set_title("Gerçek vs. tahmin (görülmemiş ülkeler)")
ax[1].set_xlabel("Gerçek (yıl)")
ax[1].set_ylabel("Tahmin (yıl)")
ax[1].legend()

bars = ax[2].bar([f"±{k} yıl" for k in limits], percent, color="steelblue")
ax[2].bar_label(bars, fmt="%%%.1f")
ax[2].set_ylim(0, 100)
ax[2].set_title("Tahminlerin yüzde kaçı doğru?")
ax[2].set_xlabel("Kabul edilen hata payı")
ax[2].set_ylabel("Doğru tahmin (%)")

plt.tight_layout()
plt.savefig(os.path.join(FOLDER, "Pleumi_final_grafik.png"), dpi=150)
plt.show()
