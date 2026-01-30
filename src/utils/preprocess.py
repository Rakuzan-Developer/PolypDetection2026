import os
import cv2
import numpy as np
import glob
import random
import shutil
from pathlib import Path
from tqdm import tqdm

# --- AYARLAR ---
BASE_DIR = Path(__file__).resolve().parent.parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"

# Veri Seti Alt Klasör İsimleri
IMG_DIR_NAME = "Original"
MASK_DIR_NAME = "Ground Truth"

def find_dataset_root(start_path):
    for path in Path(start_path).rglob(IMG_DIR_NAME):
        if path.is_dir():
            return path.parent
    return None

def mask_to_yolo(mask_path):
    """Siyah-beyaz maskeden YOLO kutu koordinatlarını çıkarır."""
    # Windows Türkçe karakter desteği için cv2.imdecode kullan
    mask = cv2.imdecode(np.fromfile(str(mask_path), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        return []
    
    # Görüntü boyutları
    h, w = mask.shape
    
    # Maskedeki beyaz alanları (polip) bul
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    bboxes = []
    for cnt in contours:
        if cv2.contourArea(cnt) < 100:  # Çok küçük gürültüleri atla
            continue
            
        x, y, bw, bh = cv2.boundingRect(cnt)
        
        # YOLO Normalizasyonu (0-1 arasına çekme)
        x_center = (x + bw / 2) / w
        y_center = (y + bh / 2) / h
        width = bw / w
        height = bh / h
        
        # Class ID her zaman 0 (Polip)
        bboxes.append(f"0 {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}")
        
    return bboxes

def process_dataset():
    # Temizlik: Önce eski processed klasörünü temizleyelim ki hatalı veri kalmasın
    if PROCESSED_DIR.exists():
        try:
            shutil.rmtree(PROCESSED_DIR)
        except:
            pass
            
    # Klasörleri yeniden oluştur
    for split in ['train', 'val', 'test']:
        (PROCESSED_DIR / split / "images").mkdir(parents=True, exist_ok=True)
        (PROCESSED_DIR / split / "labels").mkdir(parents=True, exist_ok=True)

    print("--- ÖN İŞLEME BAŞLIYOR (Unicode Fix) ---")
    
    dataset_root = find_dataset_root(RAW_DIR)
    if not dataset_root:
        print(f"[HATA] Veri bulunamadı!")
        return

    images = sorted(list((dataset_root / IMG_DIR_NAME).glob("*.*"))) # png ve tif hepsini al
    masks = sorted(list((dataset_root / MASK_DIR_NAME).glob("*.*")))
    
    # Sadece resim formatlarını filtrele
    images = [x for x in images if x.suffix.lower() in ['.png', '.tif', '.jpg']]
    masks = [x for x in masks if x.suffix.lower() in ['.png', '.tif', '.jpg']]

    print(f"[BİLGİ] {len(images)} görüntü bulundu.")
    
    data_pairs = list(zip(images, masks))
    random.shuffle(data_pairs)
    
    total = len(data_pairs)
    train_split = int(total * 0.8)
    val_split = int(total * 0.9)
    
    splits = {
        'train': data_pairs[:train_split],
        'val': data_pairs[train_split:val_split],
        'test': data_pairs[val_split:]
    }
    
    count = 0
    for split_name, pairs in splits.items():
        for img_path, mask_path in tqdm(pairs, desc=split_name.upper()):
            save_img_dir = PROCESSED_DIR / split_name / "images"
            save_lbl_dir = PROCESSED_DIR / split_name / "labels"
            
            bboxes = mask_to_yolo(mask_path)
            
            if bboxes:
                # Resmi kopyala - Türkçe karakter desteği için binary modda kopyala
                dest_img_path = save_img_dir / img_path.name
                try:
                    # Binary modda oku ve yaz (Türkçe karakter desteği)
                    with open(img_path, 'rb') as src, open(dest_img_path, 'wb') as dst:
                        shutil.copyfileobj(src, dst)
                except Exception as e:
                    print(f"[UYARI] Kopyalama hatası ({img_path.name}): {e}")
                    continue
                
                # Etiketi yaz (.txt)
                label_name = img_path.stem + ".txt"
                with open(save_lbl_dir / label_name, 'w', encoding='utf-8') as f:
                    f.write("\n".join(bboxes))
                count += 1

    print(f"\n[BAŞARILI] Toplam {count} görüntü işlendi ve kaydedildi!")

if __name__ == "__main__":
    process_dataset()