"""YOLO 학습 + 표준 val 34장 대회 지표 채점 (kaggle 트랙 EXP-0xx).

학습은 ultralytics 기본값 그대로, 끝나면 best.pt로 val을 예측해
YOLO 번호(0~55)를 splits/class_map.csv로 원래 category_id로 되돌리고 evaluate.py로 채점합니다
ultralytics가 고르는 best.pt는 자기 지표(mAP50-95 위주) 기준이라 대회 지표와 조금 다를 수 있습니다

사용법
  python src/train_yolo.py --exp EXP-008 --model yolo11s.pt --epochs 140   # imgsz 960(기본)
  python src/train_yolo.py --exp EXP-001 --imgsz 640           # 640 기준 재현
  python src/train_yolo.py --exp EXP-004 --epochs 200 --patience 0   # 끝까지 학습
  python src/train_yolo.py --exp EXP-005 --epochs 140 --aug hsv_h=0   # 증강 하나만 바꾸기
  python src/train_yolo.py --exp EXP-001 --imgsz 640 --weights runs/EXP-001/weights/best.pt   # 채점
  python src/train_yolo.py --exp EXP-002 --weights runs/EXP-002/weights/best.pt --test   # 제출 CSV
"""
import argparse
import json
import os

import pandas as pd
from ultralytics import YOLO

from evaluate import load_gt, map_75_95

VAL_DIR = "data/yolo/images/val"
TEST_DIR = "data/test_images"


def predict_val(weights, imgsz, out_csv, src=VAL_DIR, max_det=300):
    yolo2cat = pd.read_csv("splits/class_map.csv", encoding="utf-8-sig") \
        .set_index("yolo_id")["category_id"].to_dict()
    with open("data/coco_clean/annotations.json", encoding="utf-8") as f:
        name2id = {im["file_name"]: im["id"] for im in json.load(f)["images"]}
    if src == TEST_DIR:  # test는 파일명 숫자가 image_id
        name2id = {f: int(os.path.splitext(f)[0]) for f in os.listdir(TEST_DIR)}

    rows = []
    for r in YOLO(weights).predict(src, imgsz=imgsz, conf=0.001, max_det=max_det,
                                   stream=True, verbose=False):
        img_id = name2id[os.path.basename(r.path)]
        for (x1, y1, x2, y2), c, s in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist(),
                                          r.boxes.conf.tolist()):
            rows.append({"image_id": img_id, "category_id": yolo2cat[int(c)], "bbox_x": x1,
                         "bbox_y": y1, "bbox_w": x2 - x1, "bbox_h": y2 - y1, "score": s})
    df = pd.DataFrame(rows)
    df.insert(0, "annotation_id", range(1, len(df) + 1))
    df.to_csv(out_csv, index=False)
    return df


def auto_device():
    """CUDA -> Apple MPS -> CPU 순으로 고른다 (ultralytics 기본은 MPS를 자동으로 안 고름)."""
    import torch
    if torch.cuda.is_available():
        return 0
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--model", default="yolo11n.pt")
    ap.add_argument("--imgsz", type=int, default=960)  # EXP-002부터 960 고정 (640·1280보다 높음)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--patience", type=int, default=100, help="early stopping 기다릴 에폭 (0이면 끔)")
    ap.add_argument("--aug", nargs="*", default=[], help="ultralytics 증강 덮어쓰기, 예: hsv_h=0 degrees=15")
    ap.add_argument("--device", default=None, help="cuda 번호(0), mps, cpu. 비우면 자동 선택")
    ap.add_argument("--weights", help="이미 학습한 가중치로 채점만")
    ap.add_argument("--test", action="store_true", help="test 이미지로 submissions/<exp>.csv 생성")
    args = ap.parse_args()

    out = os.path.join("runs", args.exp)
    weights = args.weights
    if not weights:
        YOLO(args.model).train(data="data/yolo/data.yaml", imgsz=args.imgsz, epochs=args.epochs,
                               batch=args.batch, seed=args.seed, patience=args.patience, deterministic=True,
                               device=args.device or auto_device(),
                               project=os.path.abspath("runs"), name=args.exp, exist_ok=True,
                               **{k: float(v) for k, v in (a.split("=") for a in args.aug)})
        weights = os.path.join(out, "weights", "best.pt")

    if args.test:  # 이미지당 박스 수 제한 없음. COCO 채점이 이미지당 100개까지 보므로 100개
        os.makedirs("submissions", exist_ok=True)
        df = predict_val(weights, args.imgsz, f"submissions/{args.exp}.csv", TEST_DIR, max_det=100)
        print(f"{args.exp} 제출 CSV: {len(df)}줄 -> submissions/{args.exp}.csv")
        return
    os.makedirs(out, exist_ok=True)
    df = predict_val(weights, args.imgsz, os.path.join(out, "val_pred.csv"))
    with open("splits/val_ids.txt", encoding="utf-8") as f:
        val_ids = [int(x) for x in f.read().split()]
    score = map_75_95(load_gt("data/coco_clean"), df, val_ids)
    print(f"{args.exp} val mAP@[0.75:0.95] = {score:.4f}  (예측 {len(df)}개 → {out}/val_pred.csv)")


if __name__ == "__main__":
    main()
