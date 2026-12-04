"""
src/image_features.py
Modul ekstraksi fitur citra untuk klasifikasi kerapian sepatu (Rapi vs Berantakan).
Kode disusun secara modular agar mudah dibaca, dipahami, dan dipresentasikan.
"""

from __future__ import annotations

import cv2
import numpy as np
from scipy.stats import skew as scipy_skew
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern


# ===========================================================================
# 1. PRA-PEMROSESAN CITRA (PREPROCESSING)
# ===========================================================================

def preprocess_image(image_rgb: np.ndarray, size: tuple[int, int] = (256, 256)) -> np.ndarray:
    """Mengubah ukuran citra masukan menjadi ukuran standar 256x256 piksel.

    Ukuran diseragamkan agar perbandingan fitur tekstur dan spasial
    antar-gambar menjadi adil dan konsisten.
    """
    return cv2.resize(image_rgb, size, interpolation=cv2.INTER_AREA)


def hitung_ambang_canny(gray: np.ndarray) -> tuple[int, int]:
    """Menghitung batas ambang (threshold) Canny secara otomatis berbasis median.

    Tujuannya agar deteksi tepi tetap adaptif terhadap pencahayaan gambar:
    - Batas bawah = 67% dari median piksel
    - Batas atas  = 133% dari median piksel
    """
    sigma = 0.33
    median_val = float(np.median(gray))
    lower = int(max(0.0, (1.0 - sigma) * median_val))
    upper = int(min(255.0, (1.0 + sigma) * median_val))

    if lower >= upper:
        lower, upper = 50, 150
    return lower, upper


def _aman(nilai: float) -> float:
    """Mencegah nilai NaN atau Tak Hingga (Inf) agar model tidak error."""
    return float(nilai) if np.isfinite(nilai) else 0.0


# ===========================================================================
# 2. FUNGSI EKSTRAKSI FITUR PER KELOMPOK
# ===========================================================================

def ekstrak_fitur_canny(gray: np.ndarray) -> tuple[list[float], np.ndarray]:
    """Kelompok 1: Deteksi Tepi Canny (3 Fitur).

    Menghitung:
    1. edge_density : Kepadatan piksel tepi dibanding seluruh luas gambar.
    2. edge_mean    : Rata-rata kekuatan tepi.
    3. edge_std     : Sebaran/variasi kekuatan tepi.
    """
    lower, upper = hitung_ambang_canny(gray)
    edges = cv2.Canny(gray, lower, upper)  # Gambar biner: 0 atau 255

    mask_tepi = edges > 0
    densitas = float(mask_tepi.sum()) / float(mask_tepi.size)
    rata_rata = float(edges.mean())
    standar_deviasi = float(edges.std())

    fitur = [densitas, rata_rata, standar_deviasi]
    return fitur, edges


def ekstrak_fitur_glcm(gray: np.ndarray) -> list[float]:
    """Kelompok 2: Tekstur GLCM (Gray-Level Co-occurrence Matrix) (6 Fitur).

    Menganalisis hubungan ketetanggaan derajat keabuan antar-piksel:
    1. Kontras (contrast)          : Tingkat perbedaan intensitas lokal.
    2. Perbedaan (dissimilarity)   : Variasi jarak pasangan piksel.
    3. Homogenitas (homogeneity)   : Keseragaman tekstur permukaan.
    4. Energi (energy)             : Keteraturan pola piksel berulang.
    5. Korelasi (correlation)      : Keterikatan linier antar-piksel bertetangga.
    6. Entropi (entropy)           : Tingkat keacakan susunan piksel (dihitung manual).
    """
    # Bentuk matriks GLCM untuk jarak 1 piksel dan 4 sudut (0, 45, 90, 135 derajat)
    glcm = graycomatrix(
        gray,
        distances=[1],
        angles=[0.0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
        levels=256,
        symmetric=True,
        normed=True,
    )

    kontras = _aman(np.mean(graycoprops(glcm, "contrast")))
    perbedaan = _aman(np.mean(graycoprops(glcm, "dissimilarity")))
    homogenitas = _aman(np.mean(graycoprops(glcm, "homogeneity")))
    energi = _aman(np.mean(graycoprops(glcm, "energy")))
    korelasi = _aman(np.mean(graycoprops(glcm, "correlation")))

    # Entropi: -Σ P * log2(P + ε)
    entropi_per_sudut = [
        float(-np.sum(glcm[:, :, 0, sudut] * np.log2(glcm[:, :, 0, sudut] + 1e-10)))
        for sudut in range(glcm.shape[3])
    ]
    entropi = float(np.mean(entropi_per_sudut))

    return [kontras, perbedaan, homogenitas, energi, korelasi, entropi]


def ekstrak_fitur_warna_rgb(img_rgb: np.ndarray) -> list[float]:
    """Kelompok 3: Statistik Warna RGB (9 Fitur).

    Menghitung Mean, Standar Deviasi, dan Skewness (kemencengan)
    pada masing-masing saluran: Red, Green, dan Blue (3 x 3 = 9 fitur).
    """
    fitur_rgb = []
    for indeks_saluran in range(3):  # 0: Red, 1: Green, 2: Blue
        saluran = img_rgb[:, :, indeks_saluran].flatten().astype(np.float64)
        mean_val = _aman(saluran.mean())
        std_val = _aman(saluran.std())
        skew_val = _aman(float(scipy_skew(saluran)))
        fitur_rgb.extend([mean_val, std_val, skew_val])
    return fitur_rgb


def ekstrak_fitur_warna_hsv(img_rgb: np.ndarray) -> list[float]:
    """Kelompok 4: Statistik Warna HSV (6 Fitur).

    Mengonversi gambar ke ruang HSV untuk memisahkan:
    - H (Hue)        : Corak warna dominan.
    - S (Saturation) : Kemurnian warna.
    - V (Value)      : Kecerahan.
    Masing-masing dihitung nilai Mean dan Standar Deviasinya (3 x 2 = 6 fitur).
    """
    img_hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV).astype(np.float64)
    fitur_hsv = []
    for indeks_saluran in range(3):  # 0: Hue, 1: Saturation, 2: Value
        saluran = img_hsv[:, :, indeks_saluran].flatten()
        fitur_hsv.extend([_aman(saluran.mean()), _aman(saluran.std())])
    return fitur_hsv


def ekstrak_fitur_lbp(gray: np.ndarray) -> list[float]:
    """Kelompok 5: Tekstur LBP (Local Binary Pattern) (10 Fitur).

    Menangkap pola tekstur mikro lokal di sekitar piksel (8 tetangga, radius 1).
    Menghasilkan histogram ternormalisasi dengan 10 bin pola seragam (uniform).
    """
    titik_tetangga = 8
    radius = 1
    jumlah_bin = titik_tetangga + 2  # 10 bin untuk metode uniform

    peta_lbp = local_binary_pattern(gray, titik_tetangga, radius, method="uniform")
    histogram, _ = np.histogram(peta_lbp, bins=jumlah_bin, range=(0, jumlah_bin), density=True)

    return [_aman(float(val)) for val in histogram]


def ekstrak_fitur_spasial(edges: np.ndarray) -> list[float]:
    """Kelompok 6: Tata Letak Spasial Horizontal (4 Fitur).

    Membagi gambar secara horizontal menjadi 3 bagian (pita atas, tengah, bawah):
    - Sepatu yang tertata rapi di rak memiliki pola horizontal teratur.
    - Sepatu yang berantakan memiliki sebaran tepi acak antar-zona.
    Menghasilkan densitas pita 1, 2, 3, dan standar deviasi antar-pita.
    """
    tinggi = edges.shape[0]
    pita_atas = edges[: tinggi // 3, :] > 0
    pita_tengah = edges[tinggi // 3 : 2 * tinggi // 3, :] > 0
    pita_bawah = edges[2 * tinggi // 3 :, :] > 0

    densitas_atas = _aman(float(pita_atas.sum()) / float(pita_atas.size))
    densitas_tengah = _aman(float(pita_tengah.sum()) / float(pita_tengah.size))
    densitas_bawah = _aman(float(pita_bawah.sum()) / float(pita_bawah.size))
    standar_deviasi_spasial = _aman(float(np.std([densitas_atas, densitas_tengah, densitas_bawah])))

    return [densitas_atas, densitas_tengah, densitas_bawah, standar_deviasi_spasial]


def ekstrak_fitur_geometri(edges: np.ndarray) -> list[float]:
    """Kelompok 7: Geometri Garis & Kontur Objek (4 Fitur).

    1. Garis lurus (Hough Lines) : Mengukur keteraturan sudut garis.
       - Sepatu rapi memiliki sudut garis terarah (variansi sudut kecil).
       - Sepatu berantakan memiliki sudut garis bersilangan acak (variansi sudut besar).
    2. Kontur Objek             : Menghitung jumlah kontur dan area kontur terbesar.
    """
    # Deteksi segmen garis lurus
    garis_terdeteksi = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=40, minLineLength=25, maxLineGap=10)

    if garis_terdeteksi is not None and len(garis_terdeteksi) > 0:
        jumlah_garis = float(len(garis_terdeteksi))
        daftar_sudut = []
        for garis in garis_terdeteksi:
            x1, y1, x2, y2 = garis.reshape(4)
            sudut = float(np.degrees(np.arctan2(float(y2 - y1), float(x2 - x1))) % 180)
            daftar_sudut.append(sudut)
        std_sudut_garis = _aman(float(np.std(daftar_sudut)))
    else:
        jumlah_garis = 0.0
        std_sudut_garis = 0.0

    # Deteksi kontur tepi
    kontur, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    jumlah_kontur = float(len(kontur))
    luas_maks_kontur = float(max([cv2.contourArea(c) for c in kontur])) if kontur else 0.0

    return [_aman(jumlah_garis), _aman(std_sudut_garis), _aman(jumlah_kontur), _aman(luas_maks_kontur)]


# ===========================================================================
# 3. FUNGSI UTAMA PENGGABUNG SELURUH FITUR (42 FITUR)
# ===========================================================================

def get_feature_names() -> list[str]:
    """Mengembalikan daftar 42 nama fitur secara berurutan."""
    nama_canny = ["edge_density", "edge_mean", "edge_std"]
    nama_glcm = ["glcm_contrast", "glcm_dissimilarity", "glcm_homogeneity", "glcm_energy", "glcm_correlation", "glcm_entropy"]
    nama_rgb = [f"{stat}_{ch}" for stat in ("mean", "std", "skew") for ch in ("r", "g", "b")]
    nama_hsv = [f"{stat}_{ch}" for stat in ("mean", "std") for ch in ("h", "s", "v")]
    nama_lbp = [f"lbp_{i}" for i in range(10)]
    nama_spasial = ["spatial_band_top_density", "spatial_band_mid_density", "spatial_band_bot_density", "spatial_band_density_std"]
    nama_geometri = ["hough_line_count", "hough_line_angle_std", "contour_count", "contour_max_area"]

    return nama_canny + nama_glcm + nama_rgb + nama_hsv + nama_lbp + nama_spasial + nama_geometri


def extract_feature_vector(image_rgb: np.ndarray) -> np.ndarray:
    """Mengekstraksi seluruh 42 fitur dari citra RGB menjadi vektor 1D float64.

    Alur proses:
    1. Resize gambar ke 256x256 piksel.
    2. Konversi ke Grayscale.
    3. Hitung fitur Canny, GLCM, RGB, HSV, LBP, Spasial, dan Geometri.
    4. Gabungkan semua nilai ke dalam array 1 dimensi berisi 42 angka.
    """
    # 1. Pra-pemrosesan
    img = preprocess_image(image_rgb)
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

    # 2. Ekstraksi masing-masing kelompok fitur
    fitur_canny, edges = ekstrak_fitur_canny(gray)
    fitur_glcm = ekstrak_fitur_glcm(gray)
    fitur_rgb = ekstrak_fitur_warna_rgb(img)
    fitur_hsv = ekstrak_fitur_warna_hsv(img)
    fitur_lbp = ekstrak_fitur_lbp(gray)
    fitur_spasial = ekstrak_fitur_spasial(edges)
    fitur_geometri = ekstrak_fitur_geometri(edges)

    # 3. Gabungkan seluruh fitur secara teratur
    vektor_gabungan = (
        fitur_canny
        + fitur_glcm
        + fitur_rgb
        + fitur_hsv
        + fitur_lbp
        + fitur_spasial
        + fitur_geometri
    )

    return np.asarray(vektor_gabungan, dtype=np.float64)


def generate_diagnostic_views(image_rgb: np.ndarray) -> dict[str, np.ndarray]:
    """Menghasilkan gambar grayscale dan peta tepi Canny untuk ditampilkan di Streamlit."""
    img = preprocess_image(image_rgb)
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    lower, upper = hitung_ambang_canny(gray)
    edges = cv2.Canny(gray, lower, upper)
    return {"gray": gray, "edges": edges}
