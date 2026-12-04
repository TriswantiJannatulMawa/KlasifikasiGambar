"""
prepare_dataset.py
Alur pra-pemrosesan dataset citra:
1. Membaca gambar dari folder data/raw (rapi dan berantakan).
2. Membersihkan duplikasi gambar menggunakan hash SHA-256.
3. Mengekstraksi 42 fitur citra untuk setiap gambar.
4. Menyimpan dataset tabular ke file data/features_model.csv.

Penggunaan:
    python prepare_dataset.py
"""

from __future__ import annotations

import hashlib
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

# Konfigurasi Path
ROOT = Path(__file__).parent.resolve()
sys.path.insert(0, str(ROOT))

from src.image_features import extract_feature_vector, get_feature_names

FOLDER_RAW = ROOT / "data" / "raw"
FILE_OUTPUT_CSV = ROOT / "data" / "features_model.csv"
EKSTENSI_VALID = (".jpg", ".jpeg", ".png", ".webp")
DAFTAR_KELAS = ["berantakan", "rapi"]


# ===========================================================================
# FUNGSI BANTUAN BACA GAMBAR DAN HASHING
# ===========================================================================

def hitung_sha256(file_path: Path) -> str:
    """Menghitung sidik jari digital (SHA-256) file untuk mendeteksi gambar duplikat."""
    penghitung_hash = hashlib.sha256()
    with file_path.open("rb") as f:
        while blok := f.read(65536):
            penghitung_hash.update(blok)
    return penghitung_hash.hexdigest()


def baca_gambar_rgb(file_path: Path) -> np.ndarray | None:
    """Membaca file citra dari disk secara aman (kompatibel dengan path Windows).

    Mengembalikan array numpy format RGB (uint8) atau None jika file tidak terbaca.
    """
    try:
        raw_bytes = np.fromfile(str(file_path), dtype=np.uint8)
        bgr = cv2.imdecode(raw_bytes, cv2.IMREAD_COLOR)
        if bgr is None:
            return None
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    except Exception:
        return None


# ===========================================================================
# ALUR UTAMA PERSIAPAN DATASET
# ===========================================================================

def main() -> None:
    print(f"\n{'='*60}")
    print("LANGKAH 1: PEMINDAIAN FILE GAMBAR")
    print(f"{'='*60}")

    # 1. Kumpulkan seluruh file gambar dari direktori data/raw/
    file_kandidat: dict[str, list[Path]] = {}
    total_file = 0

    for kelas in DAFTAR_KELAS:
        folder_kelas = FOLDER_RAW / kelas
        if not folder_kelas.is_dir():
            print(f"[PERINGATAN] Folder tidak ditemukan: {folder_kelas}")
            file_kandidat[kelas] = []
            continue

        daftar_file = [
            f for f in folder_kelas.glob("*.*")
            if f.suffix.lower() in EKSTENSI_VALID
        ]
        file_kandidat[kelas] = daftar_file
        total_file += len(daftar_file)
        print(f"  Kelas {kelas:12s}: {len(daftar_file)} gambar ditemukan")

    print(f"Total file dipindai  : {total_file} file")

    # 2. Deteksi gambar duplikat dan konflik menggunakan hash SHA-256
    print(f"\n{'='*60}")
    print("LANGKAH 2: DETEKSI DUPLIKASI (SHA-256)")
    print(f"{'='*60}")

    registry_hash: dict[str, list[tuple[str, Path]]] = defaultdict(list)
    for kelas, list_path in file_kandidat.items():
        for path_file in list_path:
            nilai_hash = hitung_sha256(path_file)
            registry_hash[nilai_hash].append((kelas, path_file))

    hash_diterima: set[str] = set()
    daftar_file_bersih: list[tuple[str, Path]] = []
    jumlah_duplikat = 0
    jumlah_konflik = 0

    for nilai_hash, daftar_entri in registry_hash.items():
        kelas_terlibat = {kelas for kelas, _ in daftar_entri}

        # Kasus A: Gambar identik ada di dua kelas berbeda (Konflik label)
        if len(kelas_terlibat) > 1:
            jumlah_konflik += len(daftar_entri)
            continue  # Buang seluruhnya agar tidak mengacaukan model

        # Kasus B: Gambar duplikat di kelas yang sama
        if len(daftar_entri) > 1:
            jumlah_duplikat += len(daftar_entri) - 1

        # Ambil hanya 1 sampel pertama yang unik
        kelas_utama, path_utama = daftar_entri[0]
        if nilai_hash not in hash_diterima:
            hash_diterima.add(nilai_hash)
            daftar_file_bersih.append((kelas_utama, path_utama))

    print(f"Duplikat dalam kelas yang sama dibuang: {jumlah_duplikat}")
    print(f"Konflik antar-kelas yang dibuang      : {jumlah_konflik}")
    print(f"Total gambar bersih dan unik         : {len(daftar_file_bersih)}")

    # 3. Ekstraksi fitur citra untuk setiap gambar yang valid
    print(f"\n{'='*60}")
    print("LANGKAH 3: EKSTRAKSI FITUR CITRA (42 FITUR)")
    print(f"{'='*60}")

    nama_fitur = get_feature_names()
    baris_dataset: list[dict] = []
    gagal = 0

    for nomor, (kelas, path_file) in enumerate(daftar_file_bersih, start=1):
        print(
            f"\r  Mengekstrak [{nomor:>3}/{len(daftar_file_bersih)}] {path_file.name[:35]:<35}",
            end="",
            flush=True,
        )
        try:
            img_rgb = baca_gambar_rgb(path_file)
            if img_rgb is None:
                raise ValueError("Gambar tidak dapat didekode")

            vektor_fitur = extract_feature_vector(img_rgb)
            data_baris = dict(zip(nama_fitur, vektor_fitur.tolist()))
            data_baris["label"] = kelas
            baris_dataset.append(data_baris)
        except Exception as error:
            gagal += 1
            print(f"\n  [ERROR] {path_file.name}: {error}")

    print(f"\n\nEkstraksi selesai. Berhasil: {len(baris_dataset)}, Gagal: {gagal}")

    # 4. Simpan ke file CSV
    print(f"\n{'='*60}")
    print("LANGKAH 4: MENYIMPAN DATASET KE CSV")
    print(f"{'='*60}")

    FILE_OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(baris_dataset, columns=nama_fitur + ["label"])
    df.to_csv(FILE_OUTPUT_CSV, index=False)

    print(f"Dataset berhasil disimpan: {FILE_OUTPUT_CSV}")
    print(f"Dimensi dataset tabular  : {df.shape[0]} baris × {df.shape[1]} kolom")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
