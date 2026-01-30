import os
import shutil
import requests
import zipfile
from pathlib import Path
from tqdm import tqdm

# --- AYARLAR ---
# Proje ana dizini (Bu dosyanın 2 üst klasörü)
BASE_DIR = Path(__file__).resolve().parent.parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"

# CVC-ClinicDB Direkt İndirme Linki
CVC_URL = "https://www.dropbox.com/s/p5qe9e7oywulqgy/CVC-ClinicDB.zip?dl=1"


def create_structure():
    """Klasör yapısını oluşturur."""
    print(f"[INFO] Çalışma Dizini: {BASE_DIR}")

    dirs = [
        RAW_DIR,
        PROCESSED_DIR / "train" / "images",
        PROCESSED_DIR / "train" / "labels",
        PROCESSED_DIR / "val" / "images",
        PROCESSED_DIR / "val" / "labels",
        PROCESSED_DIR / "test" / "images",
        PROCESSED_DIR / "test" / "labels",
        BASE_DIR / "models" / "yolo11_weights",
        BASE_DIR / "models" / "tensorrt_engines",
    ]

    for d in dirs:
        d.mkdir(parents=True, exist_ok=True)
    print("[OK] Klasör yapısı doğrulandı.")


def download_file(url, dest_path):
    """Dosyayı ilerleme çubuğu ile indirir."""
    if dest_path.exists():
        print(f"[SKIP] Dosya zaten var: {dest_path.name}")
        return

    print(f"[INDIRILIYOR] {dest_path.name}...")
    response = requests.get(url, stream=True)
    total_size = int(response.headers.get("content-length", 0))

    with open(dest_path, "wb") as file, tqdm(
        desc=dest_path.name,
        total=total_size,
        unit="iB",
        unit_scale=True,
        unit_divisor=1024,
    ) as bar:
        for data in response.iter_content(chunk_size=1024):
            size = file.write(data)
            bar.update(size)
    print("[OK] İndirme tamamlandı.")


def extract_zip(zip_path, extract_to):
    """Zip dosyasını çıkarır."""
    print(f"[ACILIYOR] {zip_path.name}...")
    with zipfile.ZipFile(zip_path, "r") as zip_ref:
        zip_ref.extractall(extract_to)
    print(f"[OK] Çıkarma tamamlandı: {extract_to}")


if __name__ == "__main__":
    create_structure()

    cvc_zip = RAW_DIR / "CVC-ClinicDB.zip"
    print(f"[ISLEM] CVC-ClinicDB indiriliyor...")
    try:
        download_file(CVC_URL, cvc_zip)
    except Exception as e:
        print(f"[HATA] İndirme başarısız: {e}")

    if cvc_zip.exists():
        if not (RAW_DIR / "CVC-ClinicDB").exists():
            extract_zip(cvc_zip, RAW_DIR)
        else:
            print("[SKIP] CVC-ClinicDB zaten çıkarılmış.")

    print("\n=== KURULUM TAMAMLANDI ===")
