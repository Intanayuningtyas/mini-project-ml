import streamlit as st, pandas as pd, numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_squared_error

st.set_page_config(page_title="Prediksi Nilai Ujian", layout="centered")


@st.cache_resource(show_spinner="Menyiapkan model...")
def load_model():
    # Model dilatih ulang saat aplikasi dimulai (parameter terbaik hasil tuning),
    # sehingga tidak bergantung pada versi scikit-learn yang dipakai saat membuat model.joblib
    df = pd.read_csv("student_habits_performance.csv").drop(columns="student_id")
    df["parental_education_level"] = df["parental_education_level"].fillna("Unknown")
    df["screen_hours"] = df["social_media_hours"] + df["netflix_hours"]
    X, y = df.drop(columns="exam_score"), df["exam_score"]
    num_cols = X.select_dtypes("number").columns.tolist()
    cat_cols = X.select_dtypes(exclude="number").columns.tolist()
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)
    pre = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
        ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), cat_cols)])
    model = Pipeline([("pre", pre), ("m", GradientBoostingRegressor(
        n_estimators=200, learning_rate=0.1, max_depth=2, random_state=42))]).fit(Xtr, ytr)
    pred = model.predict(Xte)
    pi = permutation_importance(model, Xte, yte, n_repeats=10, random_state=42,
                                scoring="neg_root_mean_squared_error")
    imp = pd.Series(pi.importances_mean, index=X.columns).sort_values().tail(8)
    return {"model": model, "name": "Gradient Boosting", "num_cols": num_cols, "cat_cols": cat_cols,
            "defaults": {c: float(X[c].median()) for c in num_cols},
            "cats": {c: sorted(X[c].unique().tolist()) for c in cat_cols},
            "rmse": float(np.sqrt(mean_squared_error(yte, pred))),
            "y_test": yte.values, "y_pred": pred, "importance": imp}


a = load_model()
st.title("Prediksi Nilai Ujian Mahasiswa")
st.caption(f"Model: {a['name']} | Rata-rata galat (RMSE): {a['rmse']:.2f} poin")

# Catatan: di Streamlit, plt.show() tidak menampilkan gambar di halaman web.
# Gantinya adalah st.pyplot(fig).
tab1, tab2, tab3 = st.tabs(["Prediksi", "EDA", "Evaluasi"])

with tab1:
    inp, c, i = {}, st.columns(2), 0
    rng = {"age": (17, 30), "study_hours_per_day": (0.0, 12.0), "social_media_hours": (0.0, 12.0),
           "netflix_hours": (0.0, 12.0), "attendance_percentage": (0.0, 100.0), "sleep_hours": (0.0, 14.0),
           "exercise_frequency": (0, 7), "mental_health_rating": (1, 10)}
    for f in a["num_cols"]:
        if f == "screen_hours": continue
        lo, hi = rng.get(f, (0.0, 100.0)); d = a["defaults"][f]
        inp[f] = c[i % 2].slider(f, lo, hi, int(round(d)) if isinstance(lo, int) else float(d)); i += 1
    for f in a["cat_cols"]:
        inp[f] = c[i % 2].selectbox(f, a["cats"][f]); i += 1
    inp["screen_hours"] = inp["social_media_hours"] + inp["netflix_hours"]
    if st.button("Prediksi"):
        p = max(0.0, min(100.0, float(a["model"].predict(pd.DataFrame([inp]))[0])))
        st.subheader(f"Prediksi nilai: {p:.1f}")
        st.caption(f"Perkiraan rentang: {max(0, p - a['rmse']):.1f} - {min(100, p + a['rmse']):.1f}")

with tab2:
    df = pd.read_csv("student_habits_performance.csv")
    corr = df.select_dtypes("number").corr()["exam_score"].drop("exam_score").sort_values()
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].hist(df.exam_score, bins=25, color="skyblue"); ax[0].set_title("Distribusi exam_score")
    corr.plot(kind="barh", ax=ax[1], color="skyblue"); ax[1].set_title("Korelasi dgn exam_score")
    plt.tight_layout(); st.pyplot(fig)

with tab3:
    res = pd.read_csv("hasil_evaluasi.csv").drop(columns="Best Params")
    st.dataframe(res, hide_index=True)
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    xs, w = range(len(res)), 0.25
    for i, k in enumerate(["CV RMSE", "MAE", "RMSE"]):
        b = ax[0].bar([x + (i - 1) * w for x in xs], res[k], w, label=k, color=["lightblue", "skyblue", "cornflowerblue"][i])
        ax[0].bar_label(b, fmt="%.2f", fontsize=8)
    ax[0].set_xticks(list(xs)); ax[0].set_xticklabels(res["Model"]); ax[0].set_title("Perbandingan Galat"); ax[0].legend()
    b = ax[1].bar(res["Model"], res["R2"], color="skyblue"); ax[1].bar_label(b, fmt="%.3f")
    ax[1].set_ylim(0, 1); ax[1].set_title("Perbandingan R2")
    plt.tight_layout(); st.pyplot(fig)
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].scatter(a["y_test"], a["y_pred"], s=10, color="skyblue"); ax[0].plot([a["y_test"].min(), 100], [a["y_test"].min(), 100], "k--")
    ax[0].set_xlabel("Aktual"); ax[0].set_ylabel("Prediksi"); ax[0].set_title("Aktual vs Prediksi")
    a["importance"].plot(kind="barh", ax=ax[1], color="skyblue"); ax[1].set_title("Fitur Terpenting")
    plt.tight_layout(); st.pyplot(fig)
