"""
app.py
Aplikasi web Streamlit untuk klasifikasi kerapian penataan sepatu.
Model: Extra Trees Classifier (extra_trees.joblib)

Penggunaan:
    streamlit run app.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

ROOT = Path(__file__).parent.resolve()
sys.path.insert(0, str(ROOT))

from src.image_features import (  # noqa: E402
    extract_feature_vector,
    generate_diagnostic_views,
    get_feature_names,
)

# ---------------------------------------------------------------------------
# JALUR FILE (PATHS)
# ---------------------------------------------------------------------------
MODEL_PATH: Path = ROOT / "models" / "extra_trees.joblib"
METRICS_PATH: Path = ROOT / "models" / "metrics.json"

# ---------------------------------------------------------------------------
# KONFIGURASI HALAMAN STREAMLIT
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Deteksi Kerapian Ruangan",
    page_icon="👟",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# GAYA TAMPILAN KHUSUS (CUSTOM CSS)
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
    .stApp { background-color: #F0F4F9; }
    header[data-testid="stHeader"] { background: transparent; }
    .block-container { max-width: 1200px; padding-top: 2rem; padding-bottom: 3rem; }

    .hero {
        background: linear-gradient(135deg, #0D1B2A 0%, #1B4F72 60%, #2E86C1 100%);
        border-radius: 18px; padding: 32px 28px; color: #fff; margin-bottom: 24px;
        box-shadow: 0 8px 24px rgba(46,134,193,0.20);
    }
    .hero h1 { font-size: 30px; font-weight: 800; margin: 0 0 6px; color: #fff; }
    .hero p  { font-size: 15px; color: #AED6F1; margin: 0; line-height: 1.6; }

    .card {
        background: #fff; border-radius: 16px; padding: 20px 22px;
        border: 1px solid #DCE9F5; box-shadow: 0 2px 8px rgba(0,0,0,0.04);
    }

    .result-rapi {
        background: linear-gradient(135deg,#E8F8F5,#D5F5E3);
        border: 2px solid #1ABC9C; border-radius: 16px; padding: 22px;
        text-align: center;
    }
    .result-rapi h2 { color: #0E6655; font-size: 28px; font-weight: 800; margin: 4px 0; }

    .result-berantakan {
        background: linear-gradient(135deg,#FEF9E7,#FDEBD0);
        border: 2px solid #E67E22; border-radius: 16px; padding: 22px;
        text-align: center;
    }
    .result-berantakan h2 { color: #784212; font-size: 28px; font-weight: 800; margin: 4px 0; }

    div.stButton > button {
        background: linear-gradient(90deg,#1A5276,#2E86C1);
        color: #fff; border: none; border-radius: 10px; height: 46px;
        font-weight: 700; font-size: 15px; width: 100%;
        box-shadow: 0 4px 10px rgba(46,134,193,0.30);
    }
    div.stButton > button:hover {
        background: linear-gradient(90deg,#154360,#1A5276);
        box-shadow: 0 6px 14px rgba(46,134,193,0.40);
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# MEMUAT MODEL & METADATA (DENGAN CACHE)
# ---------------------------------------------------------------------------

@st.cache_resource(show_spinner="Memuat model Extra Trees Classifier…")
def load_model_and_metrics() -> tuple | None:
    """Memuat file model Extra Trees (.joblib) dan metadata evaluasi (.json).

    Mengembalikan:
        Tuple (model, dict_metrik) atau None jika file belum tersedia.
    """
    if not MODEL_PATH.exists() or not METRICS_PATH.exists():
        return None
    model = joblib.load(MODEL_PATH)
    with open(METRICS_PATH, "r", encoding="utf-8") as f:
        metrics = json.load(f)
    return model, metrics


loaded = load_model_and_metrics()


# ---------------------------------------------------------------------------
# PANEL SAMPING (SIDEBAR)
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## ⚙️ Informasi Model")

    if loaded is None:
        st.warning(
            "Model belum tersedia. Jalankan:\n"
            "```\n"
            "python prepare_dataset.py\n"
            "python train_model.py\n"
            "```"
        )
    else:
        _, metrics = loaded
        agg = metrics.get("aggregate_metrics", {})
        algo = metrics.get("algorithm", "Extra Trees Classifier")
        st.markdown(f"**Algoritma:** `{algo}`")

        st.metric("Accuracy (OOF)", f"{agg.get('accuracy', 0):.2%}")
        st.metric("F1-Macro (OOF)", f"{agg.get('f1_macro', 0):.2%}")
        st.metric("ROC-AUC (OOF)", f"{agg.get('roc_auc', 0):.4f}")
        st.metric(
            "Accuracy (mean ± std per-fold)",
            f"{agg.get('accuracy_mean_per_fold', 0):.2%} ± {agg.get('accuracy_std_per_fold', 0):.2%}",
        )

        st.markdown("---")
        classes_list = metrics.get("classes", [])
        n_samples = metrics.get("n_samples", "?")
        st.markdown(f"**Kelas:** `{'`, `'.join(classes_list)}`")
        st.markdown(f"**Jumlah sampel:** {n_samples}")
        st.markdown(f"**Jumlah fitur:** {len(metrics.get('feature_names', []))}")

        with st.expander("🏆 Hyperparameter Terbaik"):
            best_p = metrics.get("best_params_final", {})
            if best_p:
                hp_df = pd.DataFrame(list(best_p.items()), columns=["Parameter", "Nilai"])
                st.dataframe(hp_df, hide_index=True, use_container_width=True)

        with st.expander("📊 Top 10 Feature Importance"):
            top_fi = metrics.get("top_feature_importance", [])
            if top_fi:
                fi_df = pd.DataFrame(top_fi)
                fi_df["importance"] = fi_df["importance"].round(4)
                st.dataframe(fi_df, hide_index=True, use_container_width=True)

        with st.expander("📋 Detail Tiap Fold"):
            fold_data = metrics.get("fold_metrics", [])
            if fold_data:
                fold_df = pd.DataFrame(fold_data)
                for col in ["accuracy", "f1_macro", "best_cv_f1_macro"]:
                    if col in fold_df.columns:
                        fold_df[col] = fold_df[col].round(4)
                st.dataframe(fold_df, hide_index=True, use_container_width=True)

    st.markdown("---")
    st.markdown("## 📥 Sumber Gambar")
    input_mode = st.radio(
        "Pilih sumber input:",
        ("Upload Gambar", "Ambil Foto via Webcam"),
        horizontal=False,
    )


# ---------------------------------------------------------------------------
# HEADER APLIKASI
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero">
        <h1>👟 Deteksi Kerapian Sepatu / Ruangan</h1>
        <p>
            Klasifikasi otomatis kondisi kerapian gambar (<strong>Rapi</strong> vs <strong>Berantakan</strong>)
            menggunakan <strong>Extra Trees Classifier</strong> + optimasi hyperparameter otomatis
            berbasis fitur Canny Edge, Tekstur GLCM, Statistik Warna RGB &amp; HSV, LBP Histogram,
            serta Analisis Tata Letak Spasial &amp; Kontur/Garis.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# FUNGSI UTILITAS & INFERENSI
# ---------------------------------------------------------------------------

def pil_to_rgb(pil_img: Image.Image) -> np.ndarray:
    """Mengonversi objek PIL Image ke array numpy RGB berformat uint8."""
    return np.asarray(pil_img.convert("RGB"), dtype=np.uint8)


def run_inference(image_rgb: np.ndarray, model, metrics: dict) -> None:
    """Mengekstraksi fitur, memprediksi probabilitas, dan menampilkan seluruh hasil analisis."""
    feature_names: list[str] = metrics.get("feature_names", get_feature_names())
    classes: list[str] = metrics.get("classes", ["berantakan", "rapi"])

    # Visualisasi citra perantara (grayscale dan deteksi tepi)
    views = generate_diagnostic_views(image_rgb)
    gray_img: np.ndarray = views["gray"]
    edge_img: np.ndarray = views["edges"]

    # Ekstraksi fitur citra
    with st.spinner("Mengekstraksi 42 fitur (Canny + GLCM + Warna + LBP + Spasial + Geometri)…"):
        vec: np.ndarray = extract_feature_vector(image_rgb)

    # Prediksi menggunakan model Extra Trees
    X_input = vec.reshape(1, -1)
    pred_idx: int = int(model.predict(X_input)[0])
    pred_label: str = classes[pred_idx]
    probas: np.ndarray = model.predict_proba(X_input)[0]

    # --- Banner hasil deteksi ------------------------------------------------
    st.markdown("---")
    st.markdown("### 📊 Hasil Klasifikasi")

    col_result, col_conf = st.columns([1.1, 1], gap="large")

    with col_result:
        if pred_label == "rapi":
            st.markdown(
                """
                <div class="result-rapi">
                    <span style="font-size:40px">✅</span>
                    <p style="color:#117A65;font-weight:600;font-size:13px;margin:4px 0">HASIL DETEKSI</p>
                    <h2>SEPATU RAPI</h2>
                    <p style="color:#0E6655;font-size:14px;margin-top:6px">
                        Susunan sepatu teratur dan terorganisir dengan baik.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                """
                <div class="result-berantakan">
                    <span style="font-size:40px">⚠️</span>
                    <p style="color:#935116;font-weight:600;font-size:13px;margin:4px 0">HASIL DETEKSI</p>
                    <h2>SEPATU BERANTAKAN</h2>
                    <p style="color:#784212;font-size:14px;margin-top:6px">
                        Susunan sepatu tidak teratur atau tersebar acak.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    with col_conf:
        st.subheader("Confidence Score")
        max_conf = float(np.max(probas)) * 100
        st.metric("Tingkat Keyakinan Tertinggi", f"{max_conf:.1f}%")
        for cls, prob in zip(classes, probas):
            st.write(f"**{cls.capitalize()}**  —  {prob * 100:.1f}%")
            st.progress(float(prob))

    # --- Perbandingan visual 3 panel -----------------------------------------
    st.markdown("---")
    st.markdown("### 🔬 Perbandingan Visual")
    viz1, viz2, viz3 = st.columns(3)
    with viz1:
        st.image(image_rgb, caption="📸 Gambar Asli (RGB)", use_container_width=True)
    with viz2:
        st.image(gray_img, caption="🌓 Grayscale (input GLCM & LBP)", use_container_width=True)
    with viz3:
        st.image(edge_img, caption="⚡ Deteksi Tepi Canny (threshold adaptif)", use_container_width=True)

    # --- Tabel rincian fitur -------------------------------------------------
    with st.expander("🔎 Lihat Detail 42 Nilai Fitur", expanded=False):
        def _group(name: str) -> str:
            if name.startswith("edge"):
                return "🔲 Canny Edge"
            if name.startswith("glcm"):
                return "🔳 GLCM Tekstur"
            if any(name.endswith(f"_{c}") for c in ("r", "g", "b")):
                return "🎨 Warna RGB"
            if any(name.endswith(f"_{c}") for c in ("h", "s", "v")):
                return "🌈 Warna HSV"
            if name.startswith("lbp"):
                return "🔡 LBP Histogram"
            if name.startswith("spatial"):
                return "📐 Tata Letak Spasial"
            if name.startswith("hough") or name.startswith("contour"):
                return "📏 Geometri & Kontur"
            return "Lainnya"

        feat_df = pd.DataFrame({"Nama Fitur": feature_names, "Nilai": vec.round(6)})
        feat_df.insert(1, "Kelompok", feat_df["Nama Fitur"].map(_group))
        st.dataframe(feat_df, use_container_width=True, hide_index=True)
        st.caption(
            "Total 42 fitur: Canny Edge (3) + GLCM Tekstur (6) + "
            "Warna RGB (9) + Warna HSV (6) + LBP Histogram (10) + "
            "Tata Letak Spasial (4) + Geometri Garis & Kontur (4)."
        )


# ---------------------------------------------------------------------------
# AREA MASUKAN UTAMA (MAIN INPUT AREA)
# ---------------------------------------------------------------------------

if loaded is None:
    st.info(
        "⚠️ **Model Extra Trees belum tersedia.** "
        "Jalankan `python prepare_dataset.py` kemudian `python train_model.py` terlebih dahulu."
    )
    st.stop()

model_obj, metrics_obj = loaded

col_left, col_right = st.columns([1, 1.4], gap="large")

image_rgb_input: np.ndarray | None = None

with col_left:
    if input_mode == "Upload Gambar":
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown("#### 📤 Unggah Gambar Sepatu")
        uploaded = st.file_uploader(
            "Pilih file gambar",
            type=["jpg", "jpeg", "png"],
            help="Format didukung: JPG, JPEG, PNG",
            label_visibility="collapsed",
        )
        st.caption("💡 Tips: Pastikan pencahayaan cukup dan gambar mencakup seluruh area rak sepatu.")
        st.markdown("</div>", unsafe_allow_html=True)

        if uploaded is not None:
            pil_img = Image.open(uploaded)
            image_rgb_input = pil_to_rgb(pil_img)

    else:  # Kamera / Webcam
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown("#### 📷 Ambil Foto via Webcam")
        camera_photo = st.camera_input("Arahkan kamera ke rak sepatu, lalu ambil foto:")
        st.markdown("</div>", unsafe_allow_html=True)

        if camera_photo is not None:
            pil_img = Image.open(camera_photo)
            image_rgb_input = pil_to_rgb(pil_img)

with col_right:
    if image_rgb_input is None:
        st.markdown(
            """
            <div style="min-height:280px;display:flex;flex-direction:column;justify-content:center;
                        align-items:center;text-align:center;color:#90A4AE;padding:20px">
                <div style="font-size:52px;margin-bottom:10px">🖼️</div>
                <h4 style="color:#607D8B;margin:0">Belum Ada Gambar</h4>
                <p style="font-size:13px;margin-top:6px">
                    Unggah gambar atau ambil foto via webcam untuk memulai klasifikasi.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.image(image_rgb_input, caption="Pratinjau gambar yang akan dianalisis", use_container_width=True)

if image_rgb_input is not None:
    st.write("")
    if st.button("🚀 Klasifikasikan Gambar Ini"):
        run_inference(image_rgb_input, model_obj, metrics_obj)

# ---------------------------------------------------------------------------
# FOOTER APLIKASI
# ---------------------------------------------------------------------------
st.write("")
st.markdown("---")
st.markdown(
    """
    <div style="text-align:center;color:#90A4AE;font-size:12px;padding-bottom:16px">
        <strong>Deteksi Kerapian Ruangan / Sepatu</strong> •
        Extra Trees Classifier + GridSearchCV • Canny Edge + GLCM + RGB/HSV + LBP<br>
        Python · Scikit-Learn · OpenCV · Scikit-Image · Streamlit
    </div>
    """,
    unsafe_allow_html=True,
)
