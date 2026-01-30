from __future__ import annotations

import random
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
from ultralytics import YOLO


BASE_DIR = Path(__file__).resolve().parent.parent.parent
RUNS_DIR = BASE_DIR / "runs"
TEST_IMAGES_DIR = BASE_DIR / "data" / "processed" / "test" / "images"
OUTPUT_PATH = BASE_DIR / "prediction_result.jpg"


def _find_latest_best_pt(runs_dir: Path) -> Path:
    """runs/ altındaki en güncel best.pt dosyasını bulur."""
    candidates = list(runs_dir.rglob("best.pt"))
    if not candidates:
        raise FileNotFoundError(f"[HATA] '{runs_dir}' altında best.pt bulunamadı.")

    # En son değiştirilene göre seç
    candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return candidates[0]


def _list_images(images_dir: Path) -> list[Path]:
    """Verilen klasördeki desteklenen görüntüleri listeler."""
    exts = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
    return sorted([p for p in images_dir.glob("*") if p.is_file() and p.suffix.lower() in exts])


def _imread_unicode(path: Path) -> np.ndarray:
    """Windows'ta Türkçe karakterli yollar için güvenli imread."""
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"[HATA] Görüntü okunamadı: {path}")
    return img


def _imwrite_unicode(path: Path, img_bgr: np.ndarray) -> None:
    """Windows'ta Türkçe karakterli yollar için güvenli imwrite."""
    suffix = path.suffix.lower()
    ext = suffix if suffix in {".jpg", ".jpeg", ".png"} else ".jpg"
    ok, buf = cv2.imencode(ext, img_bgr)
    if not ok:
        raise ValueError(f"[HATA] Görüntü encode edilemedi: {path}")
    buf.tofile(str(path))


def main() -> None:
    # 1) En güncel best.pt'yi bul
    best_pt = _find_latest_best_pt(RUNS_DIR)

    # 2) Testten rastgele bir resim seç
    images = _list_images(TEST_IMAGES_DIR)
    if not images:
        raise FileNotFoundError(f"[HATA] Test görüntüsü bulunamadı: {TEST_IMAGES_DIR}")
    img_path = random.choice(images)

    print(f"[MODEL] {best_pt}")
    print(f"[IMAGE] {img_path.name}")

    # 3) Modeli çalıştır (unicode path sorununu aşmak için görüntüyü ndarray olarak veriyoruz)
    model = YOLO(str(best_pt))
    img = _imread_unicode(img_path)
    results = model.predict(source=img, verbose=False)

    # 4) Sonuç görselini kaydet
    plotted = results[0].plot()  # numpy array (BGR)
    _imwrite_unicode(OUTPUT_PATH, plotted)
    print(f"[KAYIT] {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
