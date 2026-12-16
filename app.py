"""SkyAir — model penelitian Drive 15 Desember 2026 (sky masking)."""
from pathlib import Path
from io import BytesIO
import hmac
import hashlib
import csv
import json
import sklearn
import xgboost
from sky_features import extract_features as extract_masked_features, detect_sky as shared_detect_sky

import cv2
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from xgboost import XGBRegressor

st.set_page_config(page_title="SkyAir - Prediksi Kualitas Udara", page_icon="🌤️", layout="wide", initial_sidebar_state="expanded")
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"
EVAL_DIR = BASE_DIR / "evaluasi"
CONFIG = json.loads((MODEL_DIR / "konfigurasi_model.json").read_text(encoding="utf-8"))
CSV_PATH = DATA_DIR / "dataset_fitur_aqi.csv"

FEATURE_COLUMNS = [
    "R_mean", "R_std", "G_mean", "G_std", "B_mean", "B_std",
    "H_mean", "H_std", "S_mean", "S_std", "V_mean", "V_std",
    "brightness", "contrast", "contrast_brightness_ratio",
]


def decode_image(raw):
    """Validasi isi file dan gunakan decoder OpenCV seperti pada Colab."""
    if not raw or len(raw) > 20 * 1024 * 1024:
        raise ValueError("File kosong atau lebih dari 20 MB.")
    with Image.open(BytesIO(raw)) as probe:
        if probe.format not in {"JPEG", "PNG"}:
            raise ValueError("Isi file harus berupa JPEG atau PNG.")
        if probe.width * probe.height > 25_000_000:
            raise ValueError("Resolusi gambar melebihi 25 megapiksel.")
        probe.verify()
    bgr = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("Gambar tidak dapat dibaca.")
    return bgr


SKY_MODEL_ID = CONFIG["segformer_model_id"]
SKY_REVISION = CONFIG["segformer_revision"]
MIN_SKY_FRACTION = 0.20  # Aturan penerimaan sementara, bukan ambang pelatihan.
REVIEW_FRACTION = CONFIG["sky_review_coverage_pct"] / 100
if (CONFIG["feature_mode"] != "sky" or not CONFIG["masking"] or
        CONFIG["features"] != FEATURE_COLUMNS or CONFIG["image_size"] != [256, 256] or
        CONFIG["mask_grid_size"] != [256, 256]):
    raise ValueError("Konfigurasi model tidak sesuai dengan ekstraksi fitur website.")

@st.cache_resource
def load_sky_detector():
    from transformers import AutoImageProcessor, AutoModelForSemanticSegmentation
    processor = AutoImageProcessor.from_pretrained(SKY_MODEL_ID, revision=SKY_REVISION)
    model = AutoModelForSemanticSegmentation.from_pretrained(
        SKY_MODEL_ID, revision=SKY_REVISION, trust_remote_code=False, use_safetensors=True
    ).to("cpu").eval()
    sky_ids = [int(k) for k, label in model.config.id2label.items()
               if str(label).strip().casefold() == "sky"]
    if sky_ids != [CONFIG["sky_id"]]:
        raise ValueError("ID kelas langit tidak cocok dengan konfigurasi penelitian.")
    return processor, model, sky_ids[0]


def is_valid_sky(fraction):
    return bool(np.isfinite(fraction) and MIN_SKY_FRACTION <= fraction <= 1.0)


def detect_sky(bgr):
    return shared_detect_sky(bgr, load_sky_detector())


def sky_overlay(bgr, mask):
    """Overlay hanya untuk visualisasi, bukan masukan prediksi AQI."""
    h, w = bgr.shape[:2]
    scale = min(1.0, 768 / max(h, w))
    size = (max(1, round(w * scale)), max(1, round(h * scale)))
    rgb = cv2.cvtColor(cv2.resize(bgr, size, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    resized = cv2.resize(mask.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST).astype(bool)
    overlay = rgb.copy()
    overlay[resized] = (0.55 * rgb[resized] + 0.45 * np.array([0, 255, 120])).astype(np.uint8)
    return overlay


def show_sky_validation(bgr, fraction, mask):
    st.metric("Estimasi area langit", f"{fraction:.1%}")
    if not is_valid_sky(fraction):
        st.warning("Foto ditolak: area langit kurang dari 20% (aturan aplikasi sementara).")
    elif fraction < REVIEW_FRACTION:
        st.warning("Area langit di bawah 50%; periksa mask. Ambang ini untuk peninjauan, bukan bukti validitas.")
    else:
        st.success("Coverage memenuhi ambang peninjauan; segmentasi belum diverifikasi manual.")
    rgb = cv2.cvtColor(cv2.resize(bgr, (256,256), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    with st.expander("Lihat mask dan piksel yang dipakai model"):
        a,b = st.columns(2)
        a.image(mask.astype(np.uint8)*255, caption="Mask langit", use_container_width=True)
        b.image(np.where(mask[...,None], rgb, 0).astype(np.uint8), caption="Piksel langit", use_container_width=True)


@st.cache_resource
def load_research_models():
    paths = {name: MODEL_DIR / name for name in [
        "feature_columns.joblib", "model_svr_aqi.joblib",
        "scaler_xgboost_aqi.joblib", "model_xgboost_aqi.json",
    ]}
    missing = [name for name, path in paths.items() if not path.is_file()]
    if missing:
        raise FileNotFoundError("File model belum tersedia: " + ", ".join(missing))
    # Muat hanya artefak model penelitian yang dipercaya.
    columns = list(joblib.load(paths["feature_columns.joblib"]))
    if columns != FEATURE_COLUMNS:
        raise ValueError("Urutan fitur model berbeda dari kode ekstraksi penelitian.")
    svr = joblib.load(paths["model_svr_aqi.joblib"])
    scaler = joblib.load(paths["scaler_xgboost_aqi.joblib"])
    xgb = XGBRegressor()
    xgb.load_model(str(paths["model_xgboost_aqi.json"]))
    if not hasattr(svr, "named_steps") or not any(type(step).__name__ == "MinMaxScaler" for step in svr.named_steps.values()):
        raise ValueError("Model SVR bukan pipeline MinMaxScaler yang diharapkan.")
    for estimator in (svr, scaler, xgb):
        if estimator.n_features_in_ != len(columns):
            raise ValueError("Jumlah fitur model tidak cocok.")
        names = getattr(estimator, "feature_names_in_", None)
        if names is not None and list(names) != columns:
            raise ValueError("Nama fitur model tidak cocok.")
    return svr, xgb, scaler, columns


def predict_aqi(features):
    svr, xgb, scaler, columns = load_research_models()
    X = pd.DataFrame([features], columns=columns)
    pred_svr = float(svr.predict(X)[0])  # pipeline sudah melakukan scaling
    pred_xgb = float(xgb.predict(scaler.transform(X))[0])
    if not np.isfinite([pred_svr, pred_xgb]).all():
        raise ValueError("Hasil prediksi tidak valid.")
    return pred_svr, pred_xgb, X



def read_dataset(path):
    if not path.exists():
        return pd.DataFrame(columns=["filename", "wilayah", "aqi", *FEATURE_COLUMNS])
    df = pd.read_csv(path)
    required = [*FEATURE_COLUMNS, "aqi"]
    if not set(required).issubset(df.columns):
        raise ValueError("CSV harus memiliki 15 kolom fitur dan kolom aqi.")
    numeric = df[required].apply(pd.to_numeric, errors="raise")
    if not np.isfinite(numeric.to_numpy()).all() or not numeric["aqi"].between(0, 500).all():
        raise ValueError("CSV berisi fitur atau AQI yang tidak valid.")
    df[required] = numeric
    return df


MAX_CSV_BYTES = 20 * 1024 * 1024


def validate_research_dataset(raw):
    """Validasi CSV hasil Colab tanpa mengubah fitur, label, atau pembagian data."""
    if not raw or len(raw) > MAX_CSV_BYTES:
        raise ValueError("CSV kosong atau melebihi 20 MB.")
    text = raw.decode("utf-8-sig")
    reader = csv.reader(text.splitlines())
    header = next(reader, [])
    if not header or len(header) != len(set(header)):
        raise ValueError("Header CSV kosong atau mengandung kolom ganda.")
    df = pd.read_csv(BytesIO(raw), encoding="utf-8-sig")
    if df.empty:
        raise ValueError("CSV tidak memiliki baris data.")
    # Nama kolom dari berbagai versi notebook penelitian.
    for target, aliases in {
        "filename": ["Filename_Langit", "filename_langit", "filename"],
        "wilayah_dataset": ["group_lokasi", "wilayah_normalisasi", "lokasi_penelitian", "wilayah_dataset", "wilayah"],
        "aqi": ["aqi", "Nilai_AQI"],
    }.items():
        source = next((name for name in aliases if name in df.columns), None)
        if source is None:
            raise ValueError(f"Kolom {target} belum tersedia. Gunakan CSV hasil ekstraksi Colab.")
        df[target] = df[source]
    required = FEATURE_COLUMNS + ["aqi"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError("Kolom fitur tidak lengkap: " + ", ".join(missing))
    nums = df[required].apply(pd.to_numeric, errors="coerce")
    invalid = ~np.isfinite(nums.to_numpy()).all(axis=1)
    invalid |= ~nums["aqi"].between(0, 500).to_numpy()
    # Seluruh fitur selain rasio berada pada rentang 0–1.
    unit_cols = [c for c in FEATURE_COLUMNS if c != "contrast_brightness_ratio"]
    invalid |= ~((nums[unit_cols] >= 0) & (nums[unit_cols] <= 1)).all(axis=1).to_numpy()
    expected = nums["contrast"] / (nums["brightness"] + 1e-8)
    invalid |= ~np.isclose(nums["contrast_brightness_ratio"], expected, rtol=1e-4, atol=1e-5)
    if invalid.any():
        rows = (np.flatnonzero(invalid)[:10] + 2).tolist()
        raise ValueError(f"{int(invalid.sum())} baris memiliki fitur/AQI tidak valid atau rasio tidak cocok. Baris CSV: {rows}.")
    for name in ["filename", "wilayah_dataset"]:
        values = df[name].astype("string").str.strip()
        if (values.isna() | values.eq("")).any():
            raise ValueError(f"Kolom {name} memiliki nilai kosong.")
        df[name] = values
    names = df["filename"].str.casefold()
    if names.duplicated().any():
        raise ValueError("Nama foto duplikat ditemukan. Periksa pasangan foto dan label di Colab.")
    if names.str.fullmatch(r"sample_\d+\.jpg").any():
        raise ValueError("Nama foto dummy ditemukan. Impor dataset penelitian asli, bukan dataset.csv lama.")
    df[required] = nums
    return df


def load_research_dataset():
    if not CSV_PATH.is_file():
        return None
    return validate_research_dataset(CSV_PATH.read_bytes())


def read_split(df):
    manifest = pd.read_csv(DATA_DIR / "split_manifest.csv")
    key = ["Id_foto", "Filename_Langit", "group_lokasi", "aqi"]
    if manifest.Id_foto.duplicated().any() or df.Id_foto.duplicated().any():
        raise ValueError("ID foto ganda pada dataset atau manifest.")
    merged = df[key].merge(manifest, on=key, how="outer", indicator=True, validate="one_to_one")
    if not merged["_merge"].eq("both").all() or not merged.split.isin(["train","test"]).all():
        raise ValueError("Dataset dan split manifest tidak sesuai.")
    return manifest


def show_dataset_summary(df):
    manifest = read_split(df)
    c1, c2, c3 = st.columns(3)
    c1.metric("Jumlah sampel dataset", len(df))
    c2.metric("Rata-rata AQI aktual", f"{df['aqi'].mean():.1f}")
    c3.metric("Jumlah wilayah", df["wilayah_dataset"].nunique())
    st.caption("Rentang AQI aktual: " + f"{df['aqi'].min():.1f}–{df['aqi'].max():.1f}. Jumlah sampel mencakup seluruh CSV, bukan hanya data latih.")
    a,b = st.columns(2)
    a.metric("Data latih", int(manifest.split.eq("train").sum()))
    b.metric("Data uji", int(manifest.split.eq("test").sum()))
    counts = df["wilayah_dataset"].value_counts().rename("Jumlah sampel")
    st.bar_chart(counts)


def get_aqi_category(aqi):
    aqi = int(np.clip(np.floor(float(aqi) + 0.5), 0, 500))
    if aqi <= 50:
        return "🟢 Baik"
    if aqi <= 100:
        return "🟡 Sedang"
    if aqi <= 150:
        return "🟠 Tidak sehat bagi kelompok sensitif"
    if aqi <= 200:
        return "🔴 Tidak sehat"
    if aqi <= 300:
        return "🟣 Sangat tidak sehat"
    return "🟤 Berbahaya"


# NAVIGASI
if "logged_in" not in st.session_state:
    st.session_state.logged_in = False
st.sidebar.title("🌤️ SkyAir Monitor")
st.sidebar.markdown("Prediksi kualitas udara berbasis citra langit")
menu = ["Home", "Prediksi", "Evaluasi", "About"] + (["Admin", "Retraining"] if st.session_state.logged_in else ["Login"])
choice = st.sidebar.radio("Navigasi Halaman", menu)
if st.session_state.logged_in and st.sidebar.button("Logout"):
    st.session_state.logged_in = False
    for key in ("prediction_result", "sky_validation", "candidate_choice"):
        st.session_state.pop(key, None)
    st.rerun()

# HOME
if choice == "Home":
    st.title("🌤️ SkyAir | Prediksi Kualitas Udara")
    st.markdown("SkyAir memperkirakan indeks kualitas udara (AQI) menggunakan foto langit, SVR, dan XGBoost.")
    for col, msg in zip(st.columns(3), [
        "📸 Unggah foto langit terbuka", "⚙️ Ekstraksi 15 fitur citra", "📊 Bandingkan estimasi SVR dan XGBoost",
    ]):
        col.info(msg)
    st.divider()
    st.subheader("Ringkasan Dataset Penelitian")
    st.caption("Snapshot model dan data: 15 Desember 2026 WIB. Data tambahan tidak mengubah statistik ini.")
    try:
        df = load_research_dataset()
        if df is None:
            st.info("Dataset penelitian tidak tersedia. Pulihkan paket data dan model dari ekspor Drive yang sama.")
        else:
            show_dataset_summary(df)
    except (ValueError, OSError, KeyError) as exc:
        st.warning(f"Dataset belum dapat dibaca: {exc}")

# PREDIKSI
elif choice == "Prediksi":
    st.title("🔍 Prediksi Kualitas Udara dari Foto Langit")
    st.caption("Gunakan foto langit dalam kondisi pencahayaan yang sesuai dengan penelitian. SegFormer memeriksa area langit sebelum prediksi.")
    with st.expander("Panduan pengambilan foto"):
        st.markdown("- Foto langit terbuka pada siang hari, hindari pantulan kaca, filter dan pengeditan warna.\n- Jangan gunakan tangkapan layar AQI sebagai masukan prediksi.\n- Pastikan area langit cukup luas; cuaca dan kamera dapat memengaruhi hasil.")
    selected = "Penelitian asli"
    candidate_bundle = None
    if st.session_state.logged_in:
        try:
            from storage import open_store
            candidate_store = open_store(DATA_DIR)
            ids = [v['id'] for v in candidate_store.candidates()]
            selected = st.selectbox('Versi model (Admin)', ['Penelitian asli', *ids], key='candidate_choice')
            if selected != 'Penelitian asli':
                report,candidate_bundle = candidate_store.candidate(selected)
                from retraining import snapshot_hashes
                if report['source_hashes'] != snapshot_hashes(DATA_DIR,MODEL_DIR):
                    raise ValueError('Snapshot sumber berubah; kandidat tidak dapat digunakan.')
                st.warning('Mode eksperimen Admin — kandidat belum tervalidasi independen.')
        except Exception as exc:
            if selected != "Penelitian asli":
                st.error("Kandidat tidak tersedia atau tidak kompatibel."); st.stop()
            st.warning("Penyimpanan kandidat tidak tersedia; model penelitian asli tetap dapat digunakan.")
    st.info('Model aktif: '+selected+' | Sky masking 256 × 256')
    st.warning("Model penelitian asli belum mengungguli baseline median (R² negatif). Gunakan estimasi sebagai informasi penelitian, bukan pengganti pemantauan resmi.")
    uploaded = st.file_uploader("Pilih foto langit (JPG, JPEG, PNG)", type=["jpg", "jpeg", "png"])
    if uploaded is not None:
        raw = uploaded.getvalue()
        image_key = hashlib.sha256(raw).hexdigest() + selected
        try:
            bgr = decode_image(raw)
        except (ValueError, OSError, cv2.error, Image.DecompressionBombError) as exc:
            st.session_state.pop("prediction_result", None)
            st.session_state.pop("sky_validation", None)
            st.error(f"Gambar tidak valid: {exc}")
            st.stop()
        c_img, c_res = st.columns([1, 1.2])
        c_img.image(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), caption="Foto yang diunggah", use_container_width=True)
        with c_res:
            if st.button("Analisis & Prediksi Sekarang", type="primary"):
                st.session_state.pop("prediction_result", None)
                st.session_state.pop("sky_validation", None)
                try:
                    with st.spinner("Memeriksa area langit..."):
                        fraction, mask = detect_sky(bgr)
                    st.session_state.sky_validation = (image_key, fraction, mask)
                except Exception as exc:
                    st.error(f"Validasi langit gagal. Periksa dependensi, model dan koneksi internet: {exc}")
                else:
                    if is_valid_sky(fraction):
                        try:
                            with st.spinner("Mengekstrak fitur dan menjalankan model AQI..."):
                                features = extract_masked_features(bgr, mask)
                                if candidate_bundle is None:
                                    p_svr, p_xgb, X = predict_aqi(features)
                                else:
                                    from retraining import load_candidate
                                    models = load_candidate(candidate_bundle,CONFIG)
                                    X = pd.DataFrame([features],columns=FEATURE_COLUMNS)
                                    p_svr,p_xgb = [float(m.predict(X)[0]) for m in models]
                                    if not np.isfinite([p_svr,p_xgb]).all():
                                        raise ValueError('Prediksi kandidat tidak valid.')
                            st.session_state.prediction_result = (image_key, p_svr, p_xgb, X)
                        except Exception as exc:
                            st.error(f"Prediksi gagal. Periksa model AQI dan versi dependensi: {exc}")
            validation = st.session_state.get("sky_validation")
            if validation is not None and validation[0] == image_key:
                _, fraction, mask = validation
                show_sky_validation(bgr, fraction, mask)
            result = st.session_state.get("prediction_result")
            if result is not None and result[0] == image_key:
                _, p_svr, p_xgb, X = result
                for col, model, value in zip(st.columns(2), ["SVR", "XGBoost"], [p_svr, p_xgb]):
                    col.subheader(f"Prediksi {model}")
                    col.markdown(f"**{get_aqi_category(value)}**")
                st.caption("Kategori tampilan memakai enam rentang AQI (nilai dibulatkan). Estimasi penelitian, bukan pengukuran langsung. Gunakan data pemantauan resmi untuk keputusan kesehatan.")
                with st.expander("Lihat 15 fitur citra"):
                    st.dataframe(X.style.format("{:.6f}"))
    else:
        st.session_state.pop("prediction_result", None)
        st.session_state.pop("sky_validation", None)

# EVALUASI
elif choice == "Evaluasi":
    st.title("Evaluasi Model Penelitian")
    st.caption("Hasil ekspor Colab 15 Desember 2026; tidak dihitung dari unggahan pengguna.")
    metrics = pd.read_csv(EVAL_DIR / "evaluasi_data_uji_wilayah.csv")
    a,b,c = st.columns(3)
    a.metric('MAE SVR', f"{metrics.set_index('Model').loc['SVR','MAE']:.2f}")
    b.metric('MAE XGBoost', f"{metrics.set_index('Model').loc['XGBoost','MAE']:.2f}")
    c.metric('MAE baseline median', f"{metrics.set_index('Model').loc['Baseline_median','MAE']:.2f}")
    st.download_button('Unduh evaluasi regresi (CSV)', (EVAL_DIR/'evaluasi_data_uji_wilayah.csv').read_bytes(), 'evaluasi_data_uji_wilayah.csv', 'text/csv')
    st.subheader("Regresi — data uji wilayah")
    st.dataframe(metrics.style.format(precision=4), use_container_width=True, hide_index=True)
    metric = st.selectbox('Metrik untuk grafik', ['MAE','RMSE','R2','MAPE (%)'])
    st.bar_chart(metrics.set_index('Model')[[metric]])
    st.caption('MAE, RMSE, MAPE: lebih kecil lebih baik; R²: lebih besar lebih baik. MAPE mengabaikan target nol pada retraining.')
    st.warning("MAE baseline median lebih rendah daripada kedua model dan R² kedua model negatif. Hasil prediksi bukan pengukuran AQI langsung.")
    st.subheader("Perbandingan training, nested CV dan testing")
    st.dataframe(pd.read_csv(EVAL_DIR / "perbandingan_training_testing.csv").style.format(precision=4), use_container_width=True, hide_index=True)
    st.subheader("Evaluasi kategori AQI")
    st.dataframe(pd.read_csv(EVAL_DIR / "evaluasi_f1_kategori_aqi.csv").style.format(precision=4), use_container_width=True, hide_index=True)
    st.caption("Kategori pada tabel merupakan hasil evaluasi Colab, bukan evaluasi baru dari website. Accuracy yang tinggi tidak membuktikan regresi baik; baseline median juga memperoleh accuracy yang sama dengan SVR.")
    with st.expander("Hyperparameter final dan konfigurasi"):
        st.json(json.loads((MODEL_DIR / "parameter_final.json").read_text()))
        st.json(CONFIG)

# ABOUT
elif choice == "About":
    st.title("Tentang Aplikasi & Metodologi")
    st.markdown("""
    SkyAir memakai model SVR dan XGBoost hasil penelitian terbaru dengan sky segmentation.
    SegFormer-B0 menghasilkan mask boolean 256 × 256. RGB/HSV, brightness, contrast,
    dan rasio contrast/brightness dihitung hanya pada piksel langit.
    SVR menggunakan pipeline MinMaxScaler; XGBoost memakai scaler tersimpan terpisah.
    Model dilatih pada Cileungsi, Cibinong, SetuSari, dan SungaiLakam.
    Hasil tidak menggantikan pengukuran AQI resmi.
    """)

# LOGIN
elif choice == "Login":
    st.title("🔐 Login Administrator")
    st.caption("Gunakan password unik minimal 12 karakter. Jangan gunakan password contoh.")
    with st.form("login_form"):
        username = st.text_input("Username")
        password = st.text_input("Password", type="password")
        submit = st.form_submit_button("Masuk")
    if submit:
        try:
            admin = st.secrets["admin"]
            valid_user = hmac.compare_digest(username.encode(), str(admin["username"]).encode())
            valid_pass = hmac.compare_digest(password.encode(), str(admin["password"]).encode())
        except (KeyError, FileNotFoundError):
            st.error("Login belum dikonfigurasi. Buat file .streamlit/secrets.toml.")
            st.stop()
        if valid_user and valid_pass and password != "GANTI_DENGAN_PASSWORD_BARU" and len(password) >= 12:
            st.session_state.logged_in = True
            st.rerun()
        else:
            st.error("Username atau password salah.")

# ADMIN — DATA BARU DIPISAHKAN DARI DATA PENELITIAN
elif choice == "Admin":
    from admin_data import render_admin
    render_admin(data_dir=DATA_DIR, research_loader=load_research_dataset,
                 dataset_summary=show_dataset_summary, decode=decode_image,
                 detector=detect_sky, features=extract_masked_features,
                 sky_valid=is_valid_sky, show_validation=show_sky_validation, config=CONFIG)

# RETRAINING — hanya Admin
elif choice == "Retraining":
    from training_page import render_training
    render_training(DATA_DIR, MODEL_DIR, CONFIG, load_research_dataset)
