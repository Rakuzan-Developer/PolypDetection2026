from __future__ import annotations

import time
import tempfile
import shutil
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO


BASE_DIR = Path(__file__).resolve().parent.parent.parent
RUNS_DIR = BASE_DIR / "runs"
TEST_IMAGES_DIR = BASE_DIR / "data" / "processed" / "test" / "images"
OUTPUT_PATH = BASE_DIR / "simulation_output.mp4"


def _find_latest_best_pt(runs_dir: Path) -> Path:
    """runs/ altındaki en güncel best.pt dosyasını bulur."""
    candidates = list(runs_dir.rglob("best.pt"))
    if not candidates:
        raise FileNotFoundError(f"[HATA] '{runs_dir}' altında best.pt bulunamadı.")
    candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return candidates[0]


def _list_images_sorted(images_dir: Path) -> list[Path]:
    """Test görüntülerini ada göre sıralı listeler."""
    exts = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
    images = [p for p in images_dir.glob("*") if p.is_file() and p.suffix.lower() in exts]
    return sorted(images, key=lambda p: p.name)


def _imread_unicode(path: Path) -> np.ndarray:
    """Windows'ta Türkçe karakterli yollar için güvenli imread."""
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"[HATA] Görüntü okunamadı: {path}")
    return img


def _put_fps(frame_bgr: np.ndarray, fps: float) -> np.ndarray:
    """FPS yazısını frame üzerine basar."""
    text = f"FPS: {fps:.2f}"
    cv2.putText(
        frame_bgr,
        text,
        (15, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (0, 255, 0),
        2,
        cv2.LINE_AA,
    )
    return frame_bgr


def main() -> None:
    # 1) En güncel best.pt
    best_pt = _find_latest_best_pt(RUNS_DIR)
    print(f"[MODEL] {best_pt}")

    # 2) Tüm test resimleri (isme göre sıralı)
    images = _list_images_sorted(TEST_IMAGES_DIR)
    if not images:
        raise FileNotFoundError(f"[HATA] Test görüntüsü bulunamadı: {TEST_IMAGES_DIR}")
    print(f"[TEST] Toplam kare: {len(images)}")

    # Model yükle
    model = YOLO(str(best_pt))

    # İlk frame ile video writer ayarla
    first = _imread_unicode(images[0])
    h, w = first.shape[:2]
    fps_target = 30.0  # çıktı videosu için sabit fps

    # 6) VideoWriter (unicode sorunlarına karşı temp'e yaz, sonra proje köküne taşı)
    tmp_dir = Path(tempfile.gettempdir())
    tmp_out = tmp_dir / "simulation_output_tmp.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(tmp_out), fourcc, fps_target, (w, h))
    if not writer.isOpened():
        raise RuntimeError(f"[HATA] VideoWriter açılamadı: {tmp_out}")

    total_time_s = 0.0
    frame_count = 0

    # 3) Video akışı gibi sırayla işle
    for img_path in images:
        frame = _imread_unicode(img_path)

        # Boyut tutarlılığı (güvenlik)
        if frame.shape[0] != h or frame.shape[1] != w:
            frame = cv2.resize(frame, (w, h), interpolation=cv2.INTER_LINEAR)

        t0 = time.perf_counter()

        # 4) Tahmin (conf=0.25)
        results = model.predict(source=frame, conf=0.25, verbose=False)
        plotted = results[0].plot()  # BGR numpy array

        dt = max(time.perf_counter() - t0, 1e-9)
        inst_fps = 1.0 / dt

        # 5) FPS ve kutuları çiz (kutular plot() ile çizildi)
        plotted = _put_fps(plotted, inst_fps)

        writer.write(plotted)

        total_time_s += dt
        frame_count += 1

    writer.release()

    # 6) Çıktıyı proje köküne taşı
    try:
        if OUTPUT_PATH.exists():
            OUTPUT_PATH.unlink()
        shutil.move(str(tmp_out), str(OUTPUT_PATH))
    except Exception:
        # Son çare: kopyala + sil
        shutil.copyfile(str(tmp_out), str(OUTPUT_PATH))
        try:
            Path(tmp_out).unlink()
        except Exception:
            pass

    # 7) Ortalama FPS
    avg_fps = (frame_count / total_time_s) if total_time_s > 0 else 0.0
    print(f"Ortalama FPS: {avg_fps:.2f}")
    print(f"[KAYIT] {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
