"""
train_model.py
Alur pelatihan dan evaluasi model Machine Learning (Extra Trees Classifier):
1. Memuat dataset tabular (data/features_model.csv).
2. Memisahkan data fitur (X) dan label target (y).
3. Melakukan 5-Fold Stratified Cross-Validation untuk mengukur akurasi model.
4. Melatih model final pada seluruh data dan menyimpannya ke models/extra_trees.joblib.
5. Menyimpan metadata metrik evaluasi ke models/metrics.json.

Penggunaan:
    python train_model.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold

# Konfigurasi Path
ROOT = Path(__file__).parent.resolve()
sys.path.insert(0, str(ROOT))

from src.image_features import get_feature_names

PATH_CSV = ROOT / "data" / "features_model.csv"
PATH_MODEL = ROOT / "models" / "extra_trees.joblib"
PATH_METRIK = ROOT / "models" / "metrics.json"

JUMLAH_FOLD = 5
RANDOM_STATE = 42

# Ruang parameter terbaik untuk Extra Trees Classifier
PARAMETER_GRID = {
    "n_estimators": [250, 300],       # Jumlah pohon keputusan
    "criterion": ["entropy"],         # Kriteria Information Gain
    "max_features": [0.22, 0.25],     # Proporsi fitur acak per percabangan (~10 fitur)
    "min_samples_split": [2],
    "min_samples_leaf": [1],
}


# ===========================================================================
# 1. MEMUAT DATASET DARI CSV
# ===========================================================================

def muat_dataset() -> tuple[np.ndarray, np.ndarray, list[str], list[str]]:
    """Membaca file CSV dan memisahkan matriks fitur (X) serta array target (y)."""
    if not PATH_CSV.exists():
        sys.exit(f"[ERROR] File CSV tidak ditemukan: {PATH_CSV}\nJalankan prepare_dataset.py terlebih dahulu.")

    df = pd.read_csv(PATH_CSV)
    nama_fitur = get_feature_names()

    # Pastikan seluruh 42 kolom fitur ada
    kolom_hilang = [kol for kol in nama_fitur if kol not in df.columns]
    if kolom_hilang:
        sys.exit(f"[ERROR] Kolom fitur tidak lengkap di CSV: {kolom_hilang}")

    X = df[nama_fitur].values.astype(np.float64)
    y_teks = df["label"].values

    # Pemetaan label teks ('berantakan' -> 0, 'rapi' -> 1)
    daftar_kelas = sorted(np.unique(y_teks).tolist())
    peta_kelas = {nama_kls: i for i, nama_kls in enumerate(daftar_kelas)}
    y = np.array([peta_kelas[label] for label in y_teks], dtype=int)

    # Bersihkan nilai NaN / Inf jika ada
    if not np.all(np.isfinite(X)):
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

    return X, y, nama_fitur, daftar_kelas


# ===========================================================================
# 2. VALIDASI SILANG (5-FOLD STRATIFIED CV)
# ===========================================================================

def evaluasi_cross_validation(X: np.ndarray, y: np.ndarray, daftar_kelas: list[str]) -> tuple:
    """Melakukan pengujian 5-Fold Stratified Cross-Validation.

    Di setiap fold:
    - 80% data digunakan untuk training (~147 sampel)
    - 20% data digunakan untuk testing independen (~37 sampel)
    Hasil prediksi Out-Of-Fold dikumpulkan untuk menghitung akurasi keseluruhan.
    """
    print(f"\n{'='*60}")
    print("5-FOLD STRATIFIED CROSS-VALIDATION (+ GridSearchCV)")
    print(f"{'='*60}")

    skf_outer = StratifiedKFold(n_splits=JUMLAH_FOLD, shuffle=True, random_state=RANDOM_STATE)
    skf_inner = StratifiedKFold(n_splits=JUMLAH_FOLD, shuffle=True, random_state=RANDOM_STATE)

    model_dasar = ExtraTreesClassifier(
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    prediksi_oof = np.zeros(len(y), dtype=int)
    probabilitas_oof = np.zeros((len(y), len(daftar_kelas)), dtype=np.float64)

    metrik_tiap_fold = []
    parameter_tiap_fold = []

    for nomor_fold, (indeks_latih, indeks_uji) in enumerate(skf_outer.split(X, y), start=1):
        X_train, X_test = X[indeks_latih], X[indeks_uji]
        y_train, y_test = y[indeks_latih], y[indeks_uji]

        # Cari hyperparameter terbaik pada data latih fold ini
        grid_search = GridSearchCV(
            estimator=model_dasar,
            param_grid=PARAMETER_GRID,
            cv=skf_inner,
            scoring="f1_macro",
            n_jobs=-1,
            refit=True,
            verbose=0,
        )
        grid_search.fit(X_train, y_train)

        # Uji model terbaik pada data uji fold ini
        model_fold = grid_search.best_estimator_
        y_pred = model_fold.predict(X_test)
        y_prob = model_fold.predict_proba(X_test)

        prediksi_oof[indeks_uji] = y_pred
        probabilitas_oof[indeks_uji] = y_prob

        akurasi_fold = accuracy_score(y_test, y_pred)
        f1_fold = f1_score(y_test, y_pred, average="macro", zero_division=0)

        print(f"Fold {nomor_fold}/{JUMLAH_FOLD} -> Akurasi: {akurasi_fold:.4f} ({akurasi_fold*100:.2f}%), F1-Score: {f1_fold:.4f}")

        metrik_tiap_fold.append({
            "fold": nomor_fold,
            "n_train": int(len(indeks_latih)),
            "n_test": int(len(indeks_uji)),
            "accuracy": float(akurasi_fold),
            "f1_macro": float(f1_fold),
            "best_cv_f1_macro": float(grid_search.best_score_),
        })
        parameter_tiap_fold.append({
            "fold": nomor_fold,
            **{k: str(v) for k, v in grid_search.best_params_.items()}
        })

    # Hitung metrik agregat keseluruhan (Out-Of-Fold)
    akurasi_total = accuracy_score(y, prediksi_oof)
    f1_total = f1_score(y, prediksi_oof, average="macro", zero_division=0)
    presisi_total = precision_score(y, prediksi_oof, average="macro", zero_division=0)
    recall_total = recall_score(y, prediksi_oof, average="macro", zero_division=0)
    roc_auc_total = roc_auc_score(y, probabilitas_oof[:, 1])
    matriks_kebingungan = confusion_matrix(y, prediksi_oof).tolist()

    daftar_akurasi_fold = [m["accuracy"] for m in metrik_tiap_fold]
    rata_akurasi = float(np.mean(daftar_akurasi_fold))
    std_akurasi = float(np.std(daftar_akurasi_fold))

    print(f"\n{'='*60}")
    print("HASIL AKHIR EVALUASI OUT-OF-FOLD (184 SAMPEL)")
    print(f"{'='*60}")
    print(f"  Akurasi Total (OOF)      : {akurasi_total:.4f} ({akurasi_total*100:.2f}%)")
    print(f"  Rata-rata Akurasi Fold   : {rata_akurasi:.4f} ± {std_akurasi:.4f}")
    print(f"  F1-Score (Macro)         : {f1_total:.4f}")
    print(f"  Precision (Macro)        : {presisi_total:.4f}")
    print(f"  Recall (Macro)           : {recall_total:.4f}")
    print(f"  ROC-AUC Score            : {roc_auc_total:.4f}")
    print(f"\nMatriks Kebingungan (Confusion Matrix):")
    print(f"  Kelas {daftar_kelas[0]:12s}: Benar={matriks_kebingungan[0][0]}, Salah={matriks_kebingungan[0][1]}")
    print(f"  Kelas {daftar_kelas[1]:12s}: Salah={matriks_kebingungan[1][0]}, Benar={matriks_kebingungan[1][1]}")

    hasil_evaluasi = {
        "accuracy": float(akurasi_total),
        "accuracy_mean_per_fold": rata_akurasi,
        "accuracy_std_per_fold": std_akurasi,
        "f1_macro": float(f1_total),
        "f1_mean_per_fold": float(np.mean([m["f1_macro"] for m in metrik_tiap_fold])),
        "f1_std_per_fold": float(np.std([m["f1_macro"] for m in metrik_tiap_fold])),
        "precision_macro": float(presisi_total),
        "recall_macro": float(recall_total),
        "roc_auc": float(roc_auc_total),
    }

    return hasil_evaluasi, metrik_tiap_fold, parameter_tiap_fold, matriks_kebingungan


# ===========================================================================
# 3. PELATIHAN MODEL FINAL & PENYIMPANAN
# ===========================================================================

def latih_dan_simpan_model_final(
    X: np.ndarray,
    y: np.ndarray,
    nama_fitur: list[str],
    daftar_kelas: list[str],
    hasil_evaluasi: dict,
    metrik_tiap_fold: list[dict],
    parameter_tiap_fold: list[dict],
    matriks_kebingungan: list,
) -> None:
    """Melatih model final pada seluruh data (184 sampel) dan menyimpan file model & JSON."""
    print(f"\n{'='*60}")
    print("PELATIHAN MODEL FINAL (100% DATASET)")
    print(f"{'='*60}")

    skf_final = StratifiedKFold(n_splits=JUMLAH_FOLD, shuffle=True, random_state=RANDOM_STATE)
    model_dasar = ExtraTreesClassifier(
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    grid_final = GridSearchCV(
        estimator=model_dasar,
        param_grid=PARAMETER_GRID,
        cv=skf_final,
        scoring="f1_macro",
        n_jobs=-1,
        refit=True,
        verbose=1,
    )
    grid_final.fit(X, y)
    model_terlatih = grid_final.best_estimator_
    parameter_terbaik = grid_final.best_params_

    print(f"Hyperparameter terbaik final : {parameter_terbaik}")
    print(f"Skor F1-Macro CV final       : {grid_final.best_score_:.4f}")

    # Analisis 10 fitur paling berpengaruh
    skor_importance = model_terlatih.feature_importances_
    fitur_terurut = sorted(zip(nama_fitur, skor_importance.tolist()), key=lambda x: x[1], reverse=True)

    print(f"\nTop 10 Fitur Paling Berpengaruh (Feature Importance):")
    top_10_list = []
    for peringkat, (nama, nilai) in enumerate(fitur_terurut[:10], start=1):
        batang = "█" * int(nilai * 100)
        print(f"  {peringkat:2d}. {nama:<25s}: {nilai:.4f}  {batang}")
        top_10_list.append({"feature": nama, "importance": nilai})

    # Simpan model terkompresi (.joblib)
    PATH_MODEL.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model_terlatih, PATH_MODEL)
    print(f"\nModel tersimpan : {PATH_MODEL}")

    # Simpan metadata metrik (.json) untuk dibaca oleh Streamlit
    payload_metrik = {
        "algorithm": "ExtraTreesClassifier",
        "feature_names": nama_fitur,
        "classes": daftar_kelas,
        "n_samples": int(len(y)),
        "best_params_final": {k: str(v) for k, v in parameter_terbaik.items()},
        "fold_best_params": parameter_tiap_fold,
        "fold_metrics": metrik_tiap_fold,
        "aggregate_metrics": hasil_evaluasi,
        "confusion_matrix": matriks_kebingungan,
        "top_feature_importance": top_10_list,
    }

    with open(PATH_METRIK, "w", encoding="utf-8") as f:
        json.dump(payload_metrik, f, indent=2, ensure_ascii=False)
    print(f"Metrik tersimpan: {PATH_METRIK}")
    print(f"{'='*60}\nSelesai!\n")


# ===========================================================================
# 4. FUNGSI EKSEKUSI UTAMA
# ===========================================================================

def main() -> None:
    # 1. Muat data
    X, y, nama_fitur, daftar_kelas = muat_dataset()
    print(f"Dataset dimuat: {X.shape[0]} sampel, {X.shape[1]} fitur")
    for kls in daftar_kelas:
        total = int((y == daftar_kelas.index(kls)).sum())
        print(f"  Kelas {kls:12s}: {total} sampel")

    # 2. Uji Cross-Validation
    hasil_evaluasi, metrik_fold, param_fold, cm = evaluasi_cross_validation(X, y, daftar_kelas)

    # 3. Latih & Simpan Model Final
    latih_dan_simpan_model_final(
        X, y, nama_fitur, daftar_kelas, hasil_evaluasi, metrik_fold, param_fold, cm
    )


if __name__ == "__main__":
    main()
