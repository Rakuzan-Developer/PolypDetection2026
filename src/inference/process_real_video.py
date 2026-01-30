from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm
from ultralytics import YOLO


BASE_DIR = Path(__file__).resolve().parent.parent.parent
RUNS_DETECT_DIR = BASE_DIR / "runs" / "detect"
VIDEO_PATH = BASE_DIR / "test_video.mp4"
OUTPUT_PATH = BASE_DIR / "result_video.mp4"


def _find_latest_best_pt(runs_detect_dir: Path) -> Path:
    """runs/detect altındaki en güncel best.pt dosyasını bulur."""
    candidates = list(runs_detect_dir.rglob("best.pt"))
    if not candidates:
        raise FileNotFoundError(f"[HATA] '{runs_detect_dir}' altında best.pt bulunamadı.")
    candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return candidates[0]


def _draw_detections(frame: np.ndarray, boxes_tensor, confs_tensor, cls_tensor, fps: float) -> np.ndarray:
    """Polip kutularını ve FPS bilgisini kare üzerine çizer."""
    img = frame.copy()

    if boxes_tensor is not None and len(boxes_tensor) > 0:
        boxes = boxes_tensor.cpu().numpy()
        confs = confs_tensor.cpu().numpy()
        clss = cls_tensor.cpu().numpy()

        for (x1, y1, x2, y2), conf, cls_id in zip(boxes, confs, clss):
            # Sadece polip sınıfı (0) için kutu çiz
            if int(cls_id) != 0:
                continue

            pt1 = (int(x1), int(y1))
            pt2 = (int(x2), int(y2))

            # YEŞİL kutu
            cv2.rectangle(img, pt1, pt2, (0, 255, 0), 2)

            label = f"Polyp {conf:.2f}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
            text_bg_pt2 = (pt1[0] + tw + 6, pt1[1] - th - 6)
            cv2.rectangle(img, pt1, text_bg_pt2, (0, 255, 0), -1)
            cv2.putText(
                img,
                label,
                (pt1[0] + 3, pt1[1] - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 0),
                2,
                cv2.LINE_AA,
            )

    # Sol üst köşeye FPS (MAVİ)
    fps_text = f"FPS: {fps:.2f}"
    cv2.putText(
        img,
        fps_text,
        (15, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (255, 0, 0),  # BGR: Mavi
        2,
        cv2.LINE_AA,
    )

    return img


def main() -> None:
    if not VIDEO_PATH.exists():
        raise FileNotFoundError(f"[HATA] test_video.mp4 bulunamadı: {VIDEO_PATH}")

    # 1) Video yükle
    cap = cv2.VideoCapture(str(VIDEO_PATH))
    if not cap.isOpened():
        raise RuntimeError(f"[HATA] Video açılamadı: {VIDEO_PATH}")

    # 2) Modeli bul ve yükle
    best_pt = _find_latest_best_pt(RUNS_DETECT_DIR)
    print(f"[MODEL] {best_pt}")
    model = YOLO(str(best_pt))

    # Video özellikleri
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    fps_src = cap.get(cv2.CAP_PROP_FPS) or 30.0

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(OUTPUT_PATH), fourcc, fps_src, (width, height))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"[HATA] VideoWriter açılamadı: {OUTPUT_PATH}")

    total_time = 0.0
    processed_frames = 0

    pbar_total = total_frames if total_frames > 0 else None
    pbar = tqdm(total=pbar_total, desc="Video işleniyor", unit="frame")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            t0 = time.perf_counter()

            # 4) Model tahmini (conf=0.25)
            results = model.predict(source=frame, conf=0.25, verbose=False)
            r = results[0]
            boxes = r.boxes

            if boxes is not None and len(boxes) > 0:
                processed_frame = _draw_detections(
                    frame,
                    boxes.xyxy,
                    boxes.conf,
                    boxes.cls,
                    fps=0.0,  # şimdilik 0, birazdan gerçek FPS ile güncellenecek
                )
            else:
                processed_frame = frame.copy()

            dt = max(time.perf_counter() - t0, 1e-9)
            inst_fps = 1.0 / dt

            # FPS'i kareye tekrar yaz (MAVİ)
            processed_frame = _draw_detections(
                processed_frame,
                None,
                None,
                None,
                fps=inst_fps,
            )

            writer.write(processed_frame)

            total_time += dt
            processed_frames += 1
            pbar.update(1)
    finally:
        pbar.close()
        cap.release()
        writer.release()

    avg_fps = processed_frames / total_time if total_time > 0 else 0.0
    print(f"Ortalama FPS: {avg_fps:.2f}")
    print(f"[KAYIT] {OUTPUT_PATH}")


if __name__ == "__main__":
    main()

