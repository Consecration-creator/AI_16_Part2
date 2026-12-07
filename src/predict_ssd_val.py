"""SSD 가중치로 이미지를 예측해 evaluate.py가 읽는 CSV로 저장.

SSD 라벨(1~56)은 categories를 id 순으로 정렬한 번호라서, 같은 규칙으로 원래 category_id로 되돌린다.

사용법
  python src/predict_ssd_val.py --weights ~/Desktop/pill_weights/best_step4.pth --out runs/EXP-101/val_pred.csv
  python src/evaluate.py val --ann data/coco_clean --images splits/val_ids.txt --pred runs/EXP-101/val_pred.csv
"""
import argparse
import json
import os

import pandas as pd
import torch
from PIL import Image
import torchvision.transforms.functional as F

from mobile_SSD import build_mobile_ssd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--json", default="data/splits/val.json")
    ap.add_argument("--img-dir", default="data/train_images")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    with open(args.json, encoding="utf-8") as f:
        coco = json.load(f)
    cats = sorted(coco["categories"], key=lambda c: c["id"])
    label2cat = {i + 1: c["id"] for i, c in enumerate(cats)}  # 학습 때와 같은 규칙

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_mobile_ssd(len(cats))
    ckpt = torch.load(os.path.expanduser(args.weights), map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()

    rows = []
    with torch.no_grad():
        for img in coco["images"]:
            image = Image.open(os.path.join(args.img_dir, img["file_name"])).convert("RGB")
            out = model([F.to_tensor(image).to(device)])[0]  # 박스는 원본 크기 좌표
            for (x1, y1, x2, y2), lab, sc in zip(out["boxes"].tolist(), out["labels"].tolist(),
                                                 out["scores"].tolist()):
                rows.append({"image_id": img["id"], "category_id": label2cat[lab],
                             "bbox_x": x1, "bbox_y": y1, "bbox_w": x2 - x1, "bbox_h": y2 - y1,
                             "score": sc})

    df = pd.DataFrame(rows)
    df.insert(0, "annotation_id", range(1, len(df) + 1))
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"{len(coco['images'])}장, 예측 {len(df)}개 → {args.out}")


if __name__ == "__main__":
    main()
