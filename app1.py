"""
Aplikasi Streamlit: Analisis Suhu Maksimum Tahunan Australia
Dataset : AustralianAverageMaxTemp.csv (Kaggle)
Kolom   : lat, long, elev, name, Year, Temp

Cara menjalankan:
    pip install -r requirements.txt
    streamlit run app1.py

Letakkan AustralianAverageMaxTemp.csv di folder yang sama dengan app.py,
atau unggah file CSV lewat sidebar.
"""
import io
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import (mean_absolute_error, mean_squared_error, r2_score,
                             silhouette_score)
from sklearn.model_selection import (GridSearchCV, GroupKFold,
                                     cross_val_predict, train_test_split)
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

# --------------------------------------------------------------------------
# Konfigurasi
# --------------------------------------------------------------------------
st.set_page_config(page_title="Analisis Suhu Australia", page_icon="🌡️", layout="wide")
sns.set_theme(style="whitegrid")

NAMA_FILE = "AustralianAverageMaxTemp.csv"
KOLOM_WAJIB = ["lat", "long", "elev", "name", "Year", "Temp"]
FITUR = ["lat", "long", "elev", "Year"]
TARGET = "Temp"
RS = 42


# --------------------------------------------------------------------------
# Fungsi bantu: data
# --------------------------------------------------------------------------
@st.cache_data(show_spinner="Membaca data...")
def muat_data(isi_file: bytes | None, path: str | None) -> pd.DataFrame:
    sumber = io.BytesIO(isi_file) if isi_file is not None else path
    return pd.read_csv(sumber)


def cari_file_default() -> str | None:
    for folder in (Path(__file__).resolve().parent, Path.cwd()):
        kandidat = folder / NAMA_FILE
        if kandidat.exists():
            return str(kandidat)
    return None


@st.cache_data
def tabel_stasiun(df: pd.DataFrame, tahun_awal: int, tahun_akhir: int) -> pd.DataFrame:
    d = df[df["Year"].between(tahun_awal, tahun_akhir)]
    ringkas = (d.groupby("name")
                 .agg(lat=("lat", "first"), long=("long", "first"),
                      elev=("elev", "first"), temp_mean=("Temp", "mean"))
                 .reset_index())
    slope = {n: np.polyfit(g["Year"], g["Temp"], 1)[0] if g["Year"].nunique() > 1 else np.nan
             for n, g in d.groupby("name")}
    ringkas["tren_C_per_tahun"] = ringkas["name"].map(slope)
    return ringkas


def kemiringan(tahun, nilai) -> float:
    return float(np.polyfit(tahun, nilai, 1)[0])


# --------------------------------------------------------------------------
# Fungsi bantu: model
# --------------------------------------------------------------------------
def buat_model() -> dict:
    return {
        "Linear Regression": make_pipeline(StandardScaler(), LinearRegression()),
        "Ridge": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
        "KNN (k=5)": make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=5)),
        "Decision Tree": DecisionTreeRegressor(max_depth=8, random_state=RS),
        "Random Forest": RandomForestRegressor(n_estimators=200, random_state=RS, n_jobs=-1),
        "Gradient Boosting": GradientBoostingRegressor(n_estimators=200, random_state=RS),
    }


def metrik(y_true, y_pred) -> dict:
    return {"MAE": mean_absolute_error(y_true, y_pred),
            "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
            "R2": r2_score(y_true, y_pred)}


@st.cache_data(show_spinner="Melatih dan mengevaluasi model...")
def evaluasi(df: pd.DataFrame, skema: str, nama_model: tuple, test_size: float, tahun_batas: int):
    X, y, grup = df[FITUR], df[TARGET], df["name"]
    semua = buat_model()
    pilih = {n: semua[n] for n in nama_model}
    hasil, prediksi = {}, {}

    if skema == "Random split":
        idx_tr, idx_te = train_test_split(df.index, test_size=test_size, random_state=RS)
    elif skema == "Split temporal":
        idx_tr, idx_te = df.index[df["Year"] <= tahun_batas], df.index[df["Year"] > tahun_batas]
    else:  # GroupKFold: tiap stasiun hanya muncul di data latih ATAU data uji
        idx_tr, idx_te = None, df.index

    y_uji = y.loc[idx_te]
    for nama, model in pilih.items():
        if skema == "GroupKFold per stasiun":
            pred = cross_val_predict(model, X, y, cv=GroupKFold(n_splits=5), groups=grup)
        else:
            model.fit(X.loc[idx_tr], y.loc[idx_tr])
            pred = model.predict(X.loc[idx_te])
        prediksi[nama] = pred
        hasil[nama] = metrik(y_uji, pred)

    tabel = pd.DataFrame(hasil).T.sort_values("RMSE")
    info_uji = df.loc[idx_te, ["name", "Year"]]
    return tabel, y_uji, prediksi, info_uji


@st.cache_data(show_spinner="Menghitung feature importance...")
def feature_importance(df: pd.DataFrame) -> pd.Series:
    rf = RandomForestRegressor(n_estimators=300, random_state=RS, n_jobs=-1)
    rf.fit(df[FITUR], df[TARGET])
    return pd.Series(rf.feature_importances_, index=FITUR).sort_values()


@st.cache_data(show_spinner="Menjalankan GridSearchCV (bisa beberapa puluh detik)...")
def tuning(df: pd.DataFrame):
    grid = {"n_estimators": [200, 400], "max_depth": [2, 3, 5], "learning_rate": [0.05, 0.1]}
    gs = GridSearchCV(GradientBoostingRegressor(random_state=RS), grid,
                      cv=GroupKFold(n_splits=5), scoring="neg_root_mean_squared_error", n_jobs=-1)
    gs.fit(df[FITUR], df[TARGET], groups=df["name"])
    hasil = pd.DataFrame(gs.cv_results_)[["param_n_estimators", "param_max_depth",
                                          "param_learning_rate", "mean_test_score"]]
    hasil["RMSE"] = -hasil.pop("mean_test_score")
    hasil.columns = ["n_estimators", "max_depth", "learning_rate", "RMSE"]
    return gs.best_params_, float(-gs.best_score_), hasil.sort_values("RMSE").reset_index(drop=True)


@st.cache_resource(show_spinner="Melatih model prediksi...")
def model_prediksi(df: pd.DataFrame):
    gb = GradientBoostingRegressor(n_estimators=200, random_state=RS).fit(df[FITUR], df[TARGET])
    lin = make_pipeline(StandardScaler(), LinearRegression()).fit(df[FITUR], df[TARGET])
    return gb, lin


@st.cache_data(show_spinner=False)
def hitung_cluster(df_stasiun: pd.DataFrame, fitur: tuple, k: int):
    Xc = StandardScaler().fit_transform(df_stasiun[list(fitur)])
    km = KMeans(n_clusters=k, n_init=10, random_state=RS).fit(Xc)
    return km.labels_, float(silhouette_score(Xc, km.labels_))


@st.cache_data(show_spinner=False)
def elbow(df_stasiun: pd.DataFrame, fitur: tuple):
    Xc = StandardScaler().fit_transform(df_stasiun[list(fitur)])
    ks = list(range(2, 10))
    inersia, sil = [], []
    for k in ks:
        km = KMeans(n_clusters=k, n_init=10, random_state=RS).fit(Xc)
        inersia.append(km.inertia_)
        sil.append(silhouette_score(Xc, km.labels_))
    return ks, inersia, sil


def tampil(fig):
    st.pyplot(fig)
    plt.close(fig)


# --------------------------------------------------------------------------
# Sidebar: sumber data & navigasi
# --------------------------------------------------------------------------
st.sidebar.title("🌡️ Analisis Suhu Australia")
unggahan = st.sidebar.file_uploader("Unggah CSV (opsional)", type="csv",
                                    help=f"Jika kosong, aplikasi mencari {NAMA_FILE} di folder app.py.")

path_default = cari_file_default()
if unggahan is None and path_default is None:
    st.error(f"File **{NAMA_FILE}** tidak ditemukan. Letakkan di folder yang sama dengan "
             "`app.py` atau unggah lewat sidebar.")
    st.stop()

df = muat_data(unggahan.getvalue() if unggahan is not None else None,
               None if unggahan is not None else path_default)

kurang = [k for k in KOLOM_WAJIB if k not in df.columns]
if kurang:
    st.error(f"Kolom wajib tidak ditemukan di CSV: {', '.join(kurang)}")
    st.stop()

HALAMAN = ["Ringkasan Data", "Kualitas Data", "Eksplorasi (EDA)", "Pemodelan",
           "Prediksi Interaktif", "Clustering Stasiun"]
halaman = st.sidebar.radio("Menu", HALAMAN)
st.sidebar.caption(f"{len(df):,} baris · {df['name'].nunique()} stasiun · "
                   f"{int(df['Year'].min())}-{int(df['Year'].max())}")

TAHUN_MIN, TAHUN_MAX = int(df["Year"].min()), int(df["Year"].max())


# --------------------------------------------------------------------------
# 1. Ringkasan Data
# --------------------------------------------------------------------------
if halaman == "Ringkasan Data":
    st.title("Analisis Suhu Maksimum Tahunan Australia")
    st.write("Rata-rata suhu maksimum tahunan (°C) dari stasiun cuaca Australia. "
             "Gunakan menu di sidebar untuk berpindah antar tahap analisis.")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Jumlah baris", f"{len(df):,}")
    c2.metric("Jumlah stasiun", df["name"].nunique())
    c3.metric("Rentang tahun", f"{TAHUN_MIN}-{TAHUN_MAX}")
    c4.metric("Rata-rata suhu", f"{df['Temp'].mean():.2f} °C")

    st.subheader("Cuplikan data")
    st.dataframe(df.head(20))

    kiri, kanan = st.columns(2)
    with kiri:
        st.subheader("Statistik deskriptif")
        st.dataframe(df.describe().round(2))
    with kanan:
        st.subheader("Arti kolom")
        st.table(pd.DataFrame({
            "Kolom": KOLOM_WAJIB,
            "Arti": ["Lintang (negatif = belahan selatan)", "Bujur", "Ketinggian (m)",
                     "Nama stasiun", "Tahun pengamatan", "Rata-rata suhu maksimum tahunan (°C)"],
        }).set_index("Kolom"))

    st.subheader("Insight otomatis")
    tren = df.groupby("Year")["Temp"].mean()
    stn = tabel_stasiun(df, TAHUN_MIN, TAHUN_MAX)
    korelasi = df[["lat", "long", "elev", "Year", "Temp"]].corr()["Temp"].drop("Temp")
    kuat = korelasi.abs().idxmax()
    lompatan = tren.diff().dropna()
    th = stn.loc[stn["temp_mean"].idxmax()]
    td = stn.loc[stn["temp_mean"].idxmin()]
    st.markdown(
        f"- **Tren:** suhu rata-rata seluruh stasiun berubah **{kemiringan(tren.index, tren.values):+.3f} °C/tahun**; "
        f"{(stn['tren_C_per_tahun'] > 0).mean():.0%} stasiun punya tren naik.\n"
        f"- **Terpanas / terdingin:** {th['name']} ({th['temp_mean']:.1f} °C) dan "
        f"{td['name']} ({td['temp_mean']:.1f} °C).\n"
        f"- **Variabel paling berkorelasi dengan suhu:** `{kuat}` (r = {korelasi[kuat]:+.2f}).\n"
        f"- **Lonjakan terbesar antar tahun:** {int(lompatan.idxmax())} "
        f"({lompatan.max():+.2f} °C dibanding tahun sebelumnya). Cek di halaman EDA."
    )

# --------------------------------------------------------------------------
# 2. Kualitas Data
# --------------------------------------------------------------------------
elif halaman == "Kualitas Data":
    st.title("Pemeriksaan Kualitas Data")

    c1, c2, c3 = st.columns(3)
    c1.metric("Total missing value", int(df.isna().sum().sum()))
    c2.metric("Baris duplikat penuh", int(df.duplicated().sum()))
    c3.metric("Duplikat (stasiun, tahun)", int(df.duplicated(["name", "Year"]).sum()))

    with st.expander("Missing value per kolom"):
        st.dataframe(df.isna().sum().rename("jumlah_missing"))

    st.subheader("Kelengkapan per stasiun")
    ideal = df["Year"].nunique()
    per_stasiun = df.groupby("name").size().rename("jumlah_observasi")
    kurang_data = per_stasiun[per_stasiun < ideal]
    st.write(f"Idealnya tiap stasiun punya **{ideal}** observasi. "
             f"Stasiun yang kurang: **{len(kurang_data)}**.")
    if len(kurang_data):
        st.dataframe(kurang_data)

    st.subheader("Outlier (metode IQR)")
    q1, q3 = df["Temp"].quantile([0.25, 0.75])
    iqr = q3 - q1
    bawah, atas = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    st.caption(f"Batas normal: {bawah:.2f} s/d {atas:.2f} °C (Q1={q1:.2f}, Q3={q3:.2f})")
    outlier = df[(df["Temp"] < bawah) | (df["Temp"] > atas)].copy()
    outlier["median_stasiun"] = outlier["name"].map(df.groupby("name")["Temp"].median())
    outlier["selisih_dari_median_stasiun"] = outlier["Temp"] - outlier["median_stasiun"]
    st.dataframe(outlier)

    st.subheader("Penyimpangan terhadap kebiasaan stasiun itu sendiri")
    st.write("Outlier global belum tentu salah (stasiun pegunungan memang dingin). "
             "Cara yang lebih adil: bandingkan tiap nilai dengan **median stasiunnya sendiri**.")
    dev = df.copy()
    dev["median_stasiun"] = dev.groupby("name")["Temp"].transform("median")
    dev["selisih"] = dev["Temp"] - dev["median_stasiun"]
    dev["abs_selisih"] = dev["selisih"].abs()
    st.dataframe(dev.sort_values("abs_selisih", ascending=False).head(10)
                 .drop(columns="abs_selisih"))
    st.info("Nilai dengan selisih sangat besar (dan tampak 'bulat') pantas dicek ke sumber data. "
            "Dalam aplikasi ini data **tidak dihapus**; cukup dicatat sebagai keterbatasan.")

# --------------------------------------------------------------------------
# 3. EDA
# --------------------------------------------------------------------------
elif halaman == "Eksplorasi (EDA)":
    st.title("Eksplorasi Data")
    tab_dist, tab_tren, tab_stasiun, tab_peta, tab_korelasi = st.tabs(
        ["Distribusi", "Tren & Lonjakan", "Per Stasiun", "Peta Stasiun", "Korelasi"])

    with tab_dist:
        fig, ax = plt.subplots(1, 2, figsize=(12, 4))
        sns.histplot(df["Temp"], bins=40, kde=True, ax=ax[0], color="tomato")
        ax[0].set_title("Distribusi Suhu Maksimum Tahunan"); ax[0].set_xlabel("Temp (°C)")
        sns.boxplot(x=df["Temp"], ax=ax[1], color="lightsalmon")
        ax[1].set_title("Boxplot Temp"); ax[1].set_xlabel("Temp (°C)")
        fig.tight_layout()
        tampil(fig)
        st.caption(f"Rata-rata {df['Temp'].mean():.2f} · Median {df['Temp'].median():.2f} · "
                   f"Std {df['Temp'].std():.2f} °C")

    with tab_tren:
        semua_tahun = list(range(TAHUN_MIN, TAHUN_MAX + 1))
        dikecualikan = st.multiselect("Kecualikan tahun dari analisis tren (mis. tahun anomali)",
                                      semua_tahun)
        d = df[~df["Year"].isin(dikecualikan)]
        tren = d.groupby("Year")["Temp"].mean()
        k = kemiringan(tren.index, tren.values)

        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(tren.index, tren.values, marker="o", color="firebrick", label="Rata-rata seluruh stasiun")
        ax.plot(tren.index, np.polyval(np.polyfit(tren.index, tren.values, 1), tren.index),
                "--", color="gray", label=f"Tren linear: {k:+.3f} °C/tahun")
        ax.set_xlabel("Tahun"); ax.set_ylabel("Temp (°C)")
        ax.set_title("Rata-rata Suhu Maksimum Seluruh Stasiun per Tahun")
        ax.legend()
        fig.tight_layout()
        tampil(fig)

        st.subheader("Perubahan dari tahun ke tahun")
        selisih = df.groupby("Year")["Temp"].mean().diff().dropna()
        fig, ax = plt.subplots(figsize=(10, 3.5))
        warna = ["crimson" if t == selisih.abs().idxmax() else "steelblue" for t in selisih.index]
        ax.bar(selisih.index, selisih.values, color=warna)
        ax.axhline(0, color="k", linewidth=0.8)
        ax.set_ylabel("Δ rata-rata (°C)")
        fig.tight_layout()
        tampil(fig)
        t_maks = int(selisih.abs().idxmax())
        st.caption(f"Perubahan terbesar ada pada {t_maks} ({selisih[t_maks]:+.2f} °C). "
                   "Perubahan sebesar ini jauh di atas fluktuasi normal dan memengaruhi estimasi tren; "
                   "coba kecualikan tahun tersebut di atas.")

    with tab_stasiun:
        stn_all = sorted(df["name"].unique())
        stn = tabel_stasiun(df, TAHUN_MIN, TAHUN_MAX)
        default = stn.nlargest(2, "temp_mean")["name"].tolist() + stn.nsmallest(1, "temp_mean")["name"].tolist()
        pilih = st.multiselect("Bandingkan stasiun", stn_all, default=default)
        if pilih:
            fig, ax = plt.subplots(figsize=(10, 4.5))
            for n in pilih:
                g = df[df["name"] == n].sort_values("Year")
                garis, = ax.plot(g["Year"], g["Temp"], marker=".", label=n)
                ax.plot(g["Year"], np.polyval(np.polyfit(g["Year"], g["Temp"], 1), g["Year"]),
                        "--", color=garis.get_color(), alpha=0.6)
            ax.set_xlabel("Tahun"); ax.set_ylabel("Temp (°C)")
            ax.legend(fontsize=8)
            fig.tight_layout()
            tampil(fig)

        kiri, kanan = st.columns(2)
        with kiri:
            st.markdown("**5 stasiun terpanas**")
            st.dataframe(stn.nlargest(5, "temp_mean")[["name", "lat", "elev", "temp_mean"]].round(2),
                         hide_index=True)
        with kanan:
            st.markdown("**5 stasiun terdingin**")
            st.dataframe(stn.nsmallest(5, "temp_mean")[["name", "lat", "elev", "temp_mean"]].round(2),
                         hide_index=True)

        st.markdown("**Distribusi tren per stasiun**")
        fig, ax = plt.subplots(figsize=(8, 3.5))
        sns.histplot(stn["tren_C_per_tahun"].dropna(), bins=25, color="darkorange", ax=ax)
        ax.axvline(0, color="k", linestyle="--")
        ax.set_xlabel("°C per tahun")
        fig.tight_layout()
        tampil(fig)

    with tab_peta:
        a, b = st.slider("Rentang tahun", TAHUN_MIN, TAHUN_MAX, (TAHUN_MIN, TAHUN_MAX))
        warna_dari = st.radio("Warna titik berdasarkan",
                              ["Rata-rata suhu", "Tren (°C/tahun)", "Ketinggian (m)"], horizontal=True)
        kolom, cmap, label = {"Rata-rata suhu": ("temp_mean", "coolwarm", "Rata-rata Temp (°C)"),
                              "Tren (°C/tahun)": ("tren_C_per_tahun", "viridis", "Tren (°C/tahun)"),
                              "Ketinggian (m)": ("elev", "terrain", "Ketinggian (m)")}[warna_dari]
        stn = tabel_stasiun(df, a, b)
        fig, ax = plt.subplots(figsize=(9, 6))
        sc = ax.scatter(stn["long"], stn["lat"], c=stn[kolom], cmap=cmap, s=50,
                        edgecolor="k", linewidth=0.3)
        fig.colorbar(sc, ax=ax, label=label)
        ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude")
        ax.set_title(f"Sebaran Stasiun Cuaca ({a}-{b})")
        fig.tight_layout()
        tampil(fig)

    with tab_korelasi:
        kor = df[["lat", "long", "elev", "Year", "Temp"]].corr()
        kiri, kanan = st.columns([1, 1.3])
        with kiri:
            fig, ax = plt.subplots(figsize=(5.5, 4.5))
            sns.heatmap(kor, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
            fig.tight_layout()
            tampil(fig)
        with kanan:
            x = st.selectbox("Variabel sumbu-x terhadap Temp", ["lat", "long", "elev", "Year"])
            fig, ax = plt.subplots(figsize=(6.5, 4.5))
            sns.scatterplot(data=df.sample(min(2000, len(df)), random_state=RS),
                            x=x, y="Temp", alpha=0.4, ax=ax)
            ax.set_title(f"Temp vs {x} (r = {kor.loc[x, 'Temp']:+.2f})")
            fig.tight_layout()
            tampil(fig)
        st.caption("Catatan: lintang Australia bernilai negatif, jadi korelasi positif dengan `lat` "
                   "berarti makin ke utara makin panas.")

# --------------------------------------------------------------------------
# 4. Pemodelan
# --------------------------------------------------------------------------
elif halaman == "Pemodelan":
    st.title("Pemodelan Regresi: Memprediksi Suhu")
    st.write("Fitur: `lat`, `long`, `elev`, `Year`. Target: `Temp`.")

    with st.sidebar:
        st.markdown("---")
        st.subheader("Pengaturan model")
        skema = st.radio("Skema evaluasi",
                         ["Random split", "Split temporal", "GroupKFold per stasiun"])
        nama_model = st.multiselect("Algoritma", list(buat_model().keys()),
                                    default=list(buat_model().keys()))
        test_size = 0.2
        tahun_batas = min(2010, TAHUN_MAX - 1)
        if skema == "Random split":
            test_size = st.slider("Proporsi data uji", 0.1, 0.4, 0.2, 0.05)
        elif skema == "Split temporal":
            tahun_batas = st.slider("Latih sampai tahun", TAHUN_MIN + 5, TAHUN_MAX - 1, tahun_batas)

    penjelasan = {
        "Random split": "Data dibagi acak. Cenderung **optimis**, karena stasiun yang sama ada di data latih dan uji.",
        "Split temporal": f"Latih sampai {tahun_batas}, uji setelahnya. Mensimulasikan **memprediksi masa depan**.",
        "GroupKFold per stasiun": "5 lipatan berdasarkan stasiun. Menguji kemampuan pada **stasiun baru**.",
    }
    st.info(penjelasan[skema])

    if not nama_model:
        st.warning("Pilih minimal satu algoritma di sidebar.")
        st.stop()

    tabel, y_uji, prediksi, info_uji = evaluasi(df, skema, tuple(nama_model), test_size, tahun_batas)
    baseline = float(np.sqrt(np.mean((y_uji - df[TARGET].mean()) ** 2)))

    terbaik = tabel.index[0]
    c1, c2, c3 = st.columns(3)
    c1.metric("Model terbaik (RMSE terkecil)", terbaik)
    c2.metric("RMSE terbaik", f"{tabel.loc[terbaik, 'RMSE']:.3f} °C")
    c3.metric("RMSE baseline (tebak rata-rata)", f"{baseline:.3f} °C")

    kiri, kanan = st.columns([1, 1.2])
    with kiri:
        st.subheader("Hasil evaluasi")
        st.dataframe(tabel.round(4))
        st.caption("MAE/RMSE dalam °C (makin kecil makin baik). R² makin dekat 1 makin baik.")
    with kanan:
        fig, ax = plt.subplots(figsize=(7, 3.8))
        tabel["RMSE"].sort_values(ascending=False).plot(kind="barh", ax=ax, color="steelblue")
        ax.axvline(baseline, color="red", linestyle="--", label=f"Baseline ({baseline:.2f})")
        ax.set_xlabel("RMSE (°C)"); ax.legend()
        fig.tight_layout()
        tampil(fig)

    st.subheader("Aktual vs prediksi")
    model_lihat = st.selectbox("Model", tabel.index.tolist())
    pred = prediksi[model_lihat]
    kiri, kanan = st.columns(2)
    with kiri:
        fig, ax = plt.subplots(figsize=(6, 4.5))
        ax.scatter(y_uji, pred, alpha=0.4, s=12)
        lim = [df[TARGET].min(), df[TARGET].max()]
        ax.plot(lim, lim, "r--")
        ax.set_xlabel("Aktual (°C)"); ax.set_ylabel("Prediksi (°C)")
        fig.tight_layout()
        tampil(fig)
    with kanan:
        fig, ax = plt.subplots(figsize=(6, 4.5))
        sns.histplot(y_uji.values - pred, bins=40, kde=True, ax=ax, color="steelblue")
        ax.set_title("Distribusi residual (aktual - prediksi)"); ax.set_xlabel("°C")
        fig.tight_layout()
        tampil(fig)

    if skema == "Split temporal":
        st.subheader("Error per tahun uji")
        sel = pd.Series(y_uji.values - pred, index=info_uji["Year"].values)
        per_tahun = pd.DataFrame({
            "RMSE": sel.groupby(level=0).apply(lambda s: float(np.sqrt((s ** 2).mean()))),
            "Bias (aktual - prediksi)": sel.groupby(level=0).mean(),
        })
        kiri, kanan = st.columns(2)
        with kiri:
            fig, ax = plt.subplots(figsize=(6, 3.5))
            per_tahun["RMSE"].plot(kind="bar", ax=ax, color="slateblue")
            ax.set_ylabel("RMSE (°C)")
            fig.tight_layout()
            tampil(fig)
        with kanan:
            fig, ax = plt.subplots(figsize=(6, 3.5))
            per_tahun["Bias (aktual - prediksi)"].plot(kind="bar", ax=ax, color="indianred")
            ax.axhline(0, color="k", linewidth=0.8)
            ax.set_ylabel("°C")
            fig.tight_layout()
            tampil(fig)
        st.caption("Model pohon tidak bisa mengekstrapolasi `Year` di luar rentang data latih, "
                   "dan tahun anomali dapat mendominasi error. Bias positif = model menebak terlalu dingin.")

    st.subheader("Feature importance (Random Forest)")
    imp = feature_importance(df)
    kiri, kanan = st.columns([1, 1])
    with kiri:
        fig, ax = plt.subplots(figsize=(5.5, 3.2))
        imp.plot(kind="barh", ax=ax, color="seagreen")
        ax.set_xlabel("Kepentingan relatif")
        fig.tight_layout()
        tampil(fig)
    with kanan:
        lin = LinearRegression().fit(df[FITUR], df[TARGET])
        st.markdown("**Koefisien regresi linear** (perubahan Temp per 1 satuan fitur)")
        st.dataframe(pd.Series(lin.coef_, index=FITUR, name="koefisien").round(4))

    with st.expander("Tuning hyperparameter Gradient Boosting (GridSearchCV + GroupKFold)"):
        st.write("Grid: `n_estimators` [200, 400] x `max_depth` [2, 3, 5] x `learning_rate` [0.05, 0.1]. "
                 "Proses ini lebih lama, jadi dijalankan hanya jika tombol ditekan.")
        if st.button("Jalankan tuning"):
            param, skor, hasil = tuning(df)
            st.success(f"Parameter terbaik: {param} · RMSE CV = {skor:.4f} °C")
            st.dataframe(hasil.round(4))

# --------------------------------------------------------------------------
# 5. Prediksi Interaktif
# --------------------------------------------------------------------------
elif halaman == "Prediksi Interaktif":
    st.title("Prediksi Suhu Maksimum Tahunan")
    st.write("Masukkan lokasi dan tahun, lalu bandingkan prediksi **Gradient Boosting** "
             "(menangkap pola non-linear) dengan **Linear Regression** (bisa mengekstrapolasi tren).")

    stn = df.groupby("name").agg(lat=("lat", "first"), long=("long", "first"), elev=("elev", "first"))
    pilihan = st.selectbox("Lokasi", ["(Input manual)"] + sorted(stn.index.tolist()))

    kiri, kanan = st.columns(2)
    if pilihan == "(Input manual)":
        with kiri:
            lat = st.number_input("Lintang (lat)", -45.0, -9.0, -25.0, 0.1)
            lon = st.number_input("Bujur (long)", 110.0, 155.0, 135.0, 0.1)
        with kanan:
            elev = st.number_input("Ketinggian (m)", 0.0, 2300.0, 200.0, 10.0)
    else:
        lat, lon, elev = (float(stn.loc[pilihan, c]) for c in ["lat", "long", "elev"])
        kiri.metric("Koordinat", f"{lat:.2f}, {lon:.2f}")
        kanan.metric("Ketinggian", f"{elev:.0f} m")

    tahun = st.slider("Tahun prediksi", TAHUN_MIN, 2035, TAHUN_MAX)

    gb, lin = model_prediksi(df)
    baris = pd.DataFrame([{"lat": lat, "long": lon, "elev": elev, "Year": tahun}])[FITUR]
    p_gb, p_lin = float(gb.predict(baris)[0]), float(lin.predict(baris)[0])

    c1, c2, c3 = st.columns(3)
    c1.metric("Gradient Boosting", f"{p_gb:.2f} °C")
    c2.metric("Linear Regression", f"{p_lin:.2f} °C")
    if pilihan != "(Input manual)":
        c3.metric(f"Rata-rata historis {pilihan}", f"{df.loc[df['name'] == pilihan, 'Temp'].mean():.2f} °C")

    if tahun > TAHUN_MAX:
        st.warning(f"Tahun {tahun} berada di luar data latih (sampai {TAHUN_MAX}). Model pohon tidak "
                   "mengekstrapolasi tren, jadi prediksi Gradient Boosting akan mendatar; model linear "
                   "mengikuti tren rata-rata tetapi kurang akurat untuk pola lokasi. Anggap hasilnya perkiraan kasar.")

    rentang = np.arange(TAHUN_MIN, 2036)
    grid = pd.DataFrame({"lat": lat, "long": lon, "elev": elev, "Year": rentang})[FITUR]
    fig, ax = plt.subplots(figsize=(10, 4.2))
    ax.plot(rentang, gb.predict(grid), label="Gradient Boosting", color="darkorange")
    ax.plot(rentang, lin.predict(grid), label="Linear Regression", color="steelblue")
    if pilihan != "(Input manual)":
        g = df[df["name"] == pilihan].sort_values("Year")
        ax.scatter(g["Year"], g["Temp"], s=18, color="k", label=f"Data aktual {pilihan}")
    ax.axvline(TAHUN_MAX, color="gray", linestyle=":", label="Akhir data latih")
    ax.axvline(tahun, color="red", linestyle="--", alpha=0.6)
    ax.set_xlabel("Tahun"); ax.set_ylabel("Temp (°C)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    tampil(fig)

# --------------------------------------------------------------------------
# 6. Clustering
# --------------------------------------------------------------------------
else:
    st.title("Clustering Stasiun (K-Means)")
    st.write("Satu baris = satu stasiun. Stasiun dikelompokkan berdasarkan fitur yang dipilih "
             "(distandarisasi lebih dulu).")

    stn = tabel_stasiun(df, TAHUN_MIN, TAHUN_MAX)
    fitur = st.multiselect("Fitur clustering", ["lat", "long", "elev", "temp_mean", "tren_C_per_tahun"],
                           default=["lat", "long", "elev", "temp_mean"])
    if len(fitur) < 2:
        st.warning("Pilih minimal dua fitur.")
        st.stop()
    stn_c = stn.dropna(subset=fitur).reset_index(drop=True)

    ks, inersia, sil = elbow(stn_c, tuple(fitur))
    kiri, kanan = st.columns(2)
    with kiri:
        fig, ax = plt.subplots(figsize=(5.5, 3.6))
        ax.plot(ks, inersia, marker="o"); ax.set_title("Elbow (Inertia)"); ax.set_xlabel("k")
        fig.tight_layout()
        tampil(fig)
    with kanan:
        fig, ax = plt.subplots(figsize=(5.5, 3.6))
        ax.plot(ks, sil, marker="o", color="darkorange"); ax.set_title("Silhouette Score"); ax.set_xlabel("k")
        fig.tight_layout()
        tampil(fig)

    k_saran = ks[int(np.argmax(sil))]
    K = st.slider("Jumlah cluster (k)", 2, 9, k_saran)
    st.caption(f"Silhouette tertinggi pada k = {k_saran}.")

    label, skor = hitung_cluster(stn_c, tuple(fitur), K)
    stn_c["cluster"] = label

    kiri, kanan = st.columns([1.2, 1])
    with kiri:
        fig, ax = plt.subplots(figsize=(8, 5.5))
        sns.scatterplot(data=stn_c, x="long", y="lat", hue="cluster", palette="tab10",
                        s=70, edgecolor="k", ax=ax)
        ax.set_title(f"Cluster stasiun (k={K}, silhouette={skor:.3f})")
        fig.tight_layout()
        tampil(fig)
    with kanan:
        profil = stn_c.groupby("cluster")[["lat", "long", "elev", "temp_mean"]].mean().round(2)
        profil["jumlah_stasiun"] = stn_c.groupby("cluster").size()
        st.markdown("**Profil tiap cluster**")
        st.dataframe(profil)
        st.caption("Beri 'nama' tiap cluster dari profilnya, misalnya lintang kecil + suhu tinggi = wilayah "
                   "tropis/utara; ketinggian tinggi = dataran tinggi.")

    with st.expander("Daftar stasiun per cluster"):
        st.dataframe(stn_c.sort_values(["cluster", "name"])[["cluster", "name", "lat", "long", "elev", "temp_mean"]]
                     .round(2), hide_index=True)
