from ultralytics import YOLO
from pathlib import Path
import torch

# --- AYARLAR ---
BASE_DIR = Path(__file__).resolve().parent.parent.parent
DATASET_YAML = BASE_DIR / "dataset.yaml"

def main():
    print("=== YOLOv11 EĞİTİM BAŞLIYOR ===\n")
    
    # GPU Kontrolü
    if torch.cuda.is_available():
        print(f"[GPU] CUDA kullanılabilir!")
        print(f"[GPU] Cihaz: {torch.cuda.get_device_name(0)}")
        print(f"[GPU] CUDA Versiyonu: {torch.version.cuda}")
        device = 0
    else:
        print("[UYARI] CUDA bulunamadı, CPU kullanılacak!")
        device = "cpu"
    
    print(f"\n[VERİ SETİ] YAML dosyası: {DATASET_YAML}")
    if not DATASET_YAML.exists():
        print(f"[HATA] Dataset YAML dosyası bulunamadı: {DATASET_YAML}")
        return
    
    # Model Yükleme
    print("\n[MODEL] yolo11n.pt yükleniyor...")
    model = YOLO("yolo11n.pt")
    
    # Eğitim Parametreleri
    print("\n[EĞİTİM] Parametreler:")
    print(f"  - Epochs: 50")
    print(f"  - Image Size: 640")
    print(f"  - Batch Size: 8")
    print(f"  - Device: {device}")
    print(f"  - Workers: 0 (Windows uyumluluğu)")
    print(f"  - Project: runs/detect")
    print(f"  - Name: polydetect_v1")
    
    # Eğitimi Başlat
    print("\n[EĞİTİM] Eğitim başlatılıyor...\n")
    results = model.train(
        data=str(DATASET_YAML),
        epochs=50,
        imgsz=640,
        batch=8,
        device=device,
        workers=0,  # Windows hatasını önlemek için kritik!
        project="runs/detect",
        name="polydetect_v1"
    )
    
    print("\n=== EĞİTİM TAMAMLANDI ===")
    print(f"Sonuçlar: runs/detect/polydetect_v1/")

if __name__ == "__main__":
    main()
