import cv2
import albumentations as A
import os
import glob
from tqdm import tqdm

# Klasörleri ayarla
IMAGE_DIR =  "D:/Projects/object_detect_v8/dataset/train/images"
LABEL_DIR = "D:/Projects/object_detect_v8/dataset/train/labels"
OUT_IMAGE_DIR = "D:/Projects/object_detect_v8/dataset/train/preprocess/images"
OUT_LABEL_DIR = "D:/Projects/object_detect_v8/dataset/train/preprocess/labels"

os.makedirs(OUT_IMAGE_DIR, exist_ok=True)
os.makedirs(OUT_LABEL_DIR, exist_ok=True)

# Albumentations pipeline
transform = A.Compose([
    A.Sharpen(alpha=(0.1, 0.3), lightness=(0.7, 1.3), p=0.4),
    A.GaussianBlur(blur_limit=(3, 7), p=0.2),
    A.RandomBrightnessContrast(p=0.3),
    A.GaussNoise(var_limit=(5.0, 20.0), p=0.2),
    A.HueSaturationValue(p=0.2),
    A.HorizontalFlip(p=0.5),
], bbox_params=A.BboxParams(format='yolo', label_fields=['class_labels']))

# Görüntüleri bul
image_paths = glob.glob(os.path.join(IMAGE_DIR, "*.jpg")) + glob.glob(os.path.join(IMAGE_DIR, "*.png"))

for img_path in tqdm(image_paths):
    img = cv2.imread(img_path)
    if img is None:
        continue
    base = os.path.splitext(os.path.basename(img_path))[0]
    label_path = os.path.join(LABEL_DIR, base + ".txt")
    if not os.path.exists(label_path):
        continue  # Label yoksa geç

    # Label dosyasını oku
    bboxes = []
    class_labels = []
    with open(label_path, "r") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) != 5:
                continue
            class_id = int(parts[0])
            xc, yc, bw, bh = map(float, parts[1:])
            bboxes.append([xc, yc, bw, bh])
            class_labels.append(class_id)

    # Augmentasyon uygula
    try:
        transformed = transform(image=img, bboxes=bboxes, class_labels=class_labels)
    except Exception:
        continue

    aug_img = transformed['image']
    aug_bboxes = transformed['bboxes']
    aug_labels = transformed['class_labels']

    # Augmentasyonlu dosyaları preprocess klasörüne, aynı isimle kaydet
    out_img_path = os.path.join(OUT_IMAGE_DIR, base + ".jpg")
    cv2.imwrite(out_img_path, aug_img)
    out_label_path = os.path.join(OUT_LABEL_DIR, base + ".txt")
    with open(out_label_path, "w") as f:
        for bbox, label in zip(aug_bboxes, aug_labels):
            xc, yc, bw, bh = bbox
            f.write(f"{label} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}\n")