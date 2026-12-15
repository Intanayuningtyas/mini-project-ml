"""Mini Project ML End-to-End (CRISP-DM) - Prediksi Nilai Ujian Mahasiswa (Regresi)"""
import warnings; warnings.filterwarnings("ignore")
import pandas as pd, numpy as np, joblib
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, GridSearchCV, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# 1. BUSINESS UNDERSTANDING
print("1. Tujuan: memprediksi exam_score dari kebiasaan belajar & gaya hidup mahasiswa.")
print("   Jenis masalah: REGRESI. Metrik: MAE, RMSE, R2 (utama: RMSE).\n")

# 2. DATA UNDERSTANDING (EDA)
df = pd.read_csv("student_habits_performance.csv")
print("2. Shape:", df.shape)
print("   Missing value:", df.isna().sum()[df.isna().sum() > 0].to_dict())
print("   exam_score: mean=%.1f std=%.1f min=%.1f max=%.1f" % (df.exam_score.mean(), df.exam_score.std(), df.exam_score.min(), df.exam_score.max()))
corr = df.select_dtypes("number").corr()["exam_score"].drop("exam_score").sort_values(ascending=False)
print("   Korelasi dgn exam_score:\n", corr.round(3).to_string(), "\n")
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].hist(df.exam_score, bins=25, color="skyblue"); ax[0].set_title("Distribusi exam_score")
corr.plot(kind="barh", ax=ax[1], color="skyblue"); ax[1].set_title("Korelasi dgn exam_score")
plt.tight_layout(); plt.show()

# 3. DATA PREPARATION
df = df.drop(columns="student_id")                       # ID tidak informatif
num_raw = df.select_dtypes("number").drop(columns="exam_score")
q1, q3 = num_raw.quantile(.25), num_raw.quantile(.75); iqr = q3 - q1
out = ((num_raw < q1 - 1.5*iqr) | (num_raw > q3 + 1.5*iqr)).sum()
print("3. Outlier (IQR):", out[out > 0].to_dict(), "-> dipertahankan (nilai wajar)")
df["parental_education_level"] = df["parental_education_level"].fillna("Unknown")  # missing -> kategori
df["screen_hours"] = df["social_media_hours"] + df["netflix_hours"]                 # feature engineering
print("   Missing parental_education_level -> 'Unknown'; fitur baru: screen_hours")
X, y = df.drop(columns="exam_score"), df["exam_score"]
num_cols = X.select_dtypes("number").columns.tolist()
cat_cols = X.select_dtypes(exclude="number").columns.tolist()
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"   Split 80/20: {len(Xtr)} latih, {len(Xte)} uji (target numerik -> tanpa stratify/imbalance)\n")

def pipe(m):
    pre = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
        ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), cat_cols)])
    return Pipeline([("pre", pre), ("m", m)])

# 4. MODELING (3 algoritma regresi + tuning)
cfg = {
 "Decision Tree":     (GridSearchCV, pipe(DecisionTreeRegressor(random_state=42)),
                       {"m__max_depth": [3, 5, 7, 10, None], "m__min_samples_leaf": [1, 3, 5, 10], "m__min_samples_split": [2, 5, 10]}),
 "Random Forest":     (RandomizedSearchCV, pipe(RandomForestRegressor(random_state=42)),
                       {"m__n_estimators": [100, 200, 300], "m__max_depth": [None, 5, 10], "m__min_samples_leaf": [1, 3, 5]}),
 "Gradient Boosting": (GridSearchCV, pipe(GradientBoostingRegressor(random_state=42)),
                       {"m__n_estimators": [100, 200], "m__learning_rate": [0.05, 0.1], "m__max_depth": [2, 3]}),
}
print("4. Tuning (CV 5-fold, scoring RMSE):")
rows, models = [], {}
for name, (S, p, grid) in cfg.items():
    kw = dict(n_iter=8, random_state=42) if S is RandomizedSearchCV else {}
    s = S(p, grid, cv=5, scoring="neg_root_mean_squared_error", n_jobs=-1, **kw).fit(Xtr, ytr)
    pr = s.predict(Xte)
    bp = {k.replace("m__", ""): v for k, v in s.best_params_.items()}
    rows.append({"Model": name, "Best Params": bp, "CV RMSE": -s.best_score_,
                 "MAE": mean_absolute_error(yte, pr), "RMSE": np.sqrt(mean_squared_error(yte, pr)), "R2": r2_score(yte, pr)})
    models[name] = s.best_estimator_
    print("  ", name, "->", bp)

# 5. EVALUATION
res = pd.DataFrame(rows).sort_values("RMSE").reset_index(drop=True)
res[["CV RMSE", "MAE", "RMSE", "R2"]] = res[["CV RMSE", "MAE", "RMSE", "R2"]].round(3)
print("\n5. Hasil di data uji:\n", res.drop(columns="Best Params").to_string(index=False))
best = res.loc[0, "Model"]; bm = models[best]
print(f"\n   Model terbaik: {best} (RMSE terendah, R2 tertinggi)")
pr = bm.predict(Xte)
# diagram perbandingan model
fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
m = ["CV RMSE", "MAE", "RMSE"]; w = 0.25; xs = np.arange(len(res))
for i, k in enumerate(m):
    bars = ax[0].bar(xs + (i - 1) * w, res[k], w, label=k, color=["lightblue", "skyblue", "cornflowerblue"][i])
    ax[0].bar_label(bars, fmt="%.2f", fontsize=8)
ax[0].set_xticks(xs); ax[0].set_xticklabels(res["Model"]); ax[0].set_ylabel("Galat (poin nilai)")
ax[0].set_title("Perbandingan Galat (lebih kecil lebih baik)"); ax[0].legend()
bars = ax[1].bar(res["Model"], res["R2"], color="skyblue"); ax[1].bar_label(bars, fmt="%.3f")
ax[1].set_ylim(0, 1); ax[1].set_ylabel("R2"); ax[1].set_title("Perbandingan R2 (lebih besar lebih baik)")
plt.tight_layout(); plt.show()
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].scatter(yte, pr, s=10, color="skyblue"); ax[0].plot([yte.min(), 100], [yte.min(), 100], "k--")
ax[0].set_xlabel("Aktual"); ax[0].set_ylabel("Prediksi"); ax[0].set_title(f"Aktual vs Prediksi - {best}")
ax[1].hist(yte - pr, bins=25, color="skyblue"); ax[1].set_title("Distribusi Residual")
plt.tight_layout(); plt.show()
# fitur terpenting (permutation importance, berlaku untuk semua model)
pi = permutation_importance(bm, Xte, yte, n_repeats=10, random_state=42, scoring="neg_root_mean_squared_error")
imp = pd.Series(pi.importances_mean, index=X.columns).sort_values()
print("   Fitur paling berpengaruh (kenaikan RMSE bila diacak):\n", imp.sort_values(ascending=False).head(5).round(3).to_string())
imp.tail(8).plot(kind="barh", color="skyblue", title="Fitur Terpenting"); plt.tight_layout(); plt.show()
res.to_csv("hasil_evaluasi.csv", index=False)

# 6. DEPLOYMENT
defaults = {c: float(X[c].median()) for c in num_cols}
cats = {c: sorted(X[c].unique().tolist()) for c in cat_cols}
joblib.dump({"model": bm, "name": best, "num_cols": num_cols, "cat_cols": cat_cols,
             "defaults": defaults, "cats": cats, "rmse": float(res.loc[0, "RMSE"]),
             "y_test": yte.values, "y_pred": pr, "importance": imp.tail(8)}, "model.joblib")
print("6. Model disimpan -> model.joblib (dipakai app.py)")