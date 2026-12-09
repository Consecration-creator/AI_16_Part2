import os
import csv
import importlib.util
import torch
from PIL import Image
import torchvision.transforms.functional as F

# 기존 학습 파일에서 클래스/함수 불러오기
spec = importlib.util.spec_from_file_location("train_mod", "src/mobile_ssd320_lite_model(최종본)(증강수정).py")
train_mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(train_mod)

@torch.no_grad()
def generate_submission():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    weights_dir = os.path.join(os.path.expanduser("~"), "Desktop", "pill_weights")
    weights_path = os.path.join(weights_dir, "best_step4.pth")
    out_csv_path = os.path.join(weights_dir, "submission.csv")

    img_dir = "data/raw/images"
    train_json = "data/splits/train.json"
    test_dir = "data/test_images"

    # 1. 학습 데이터셋에서 내부 라벨(1~56) -> 원래 약품 category_id(1900, 2483...) 역매핑 추출
    train_ds = train_mod.PillCocoDataset(img_dir, train_json, is_train=False)
    label2cat = {lbl: cid for cid, lbl in train_ds.cat2label.items()}
    n_cls = len(train_ds.cat2label)

    # 2. 모델 로드
    model = train_mod.build_mobile_ssd(n_cls, freeze_backbone=False)
    ckpt = torch.load(weights_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()

    test_files = sorted([f for f in os.listdir(test_dir) if f.endswith(".png")])
    print(f"총 {len(test_files)}장의 테스트 이미지 추론 시작 (장치: {device})...")

    rows = []
    ann_id = 1

    for fname in test_files:
        image_id = int(os.path.splitext(fname)[0])
        img_path = os.path.join(test_dir, fname)

        orig_img = Image.open(img_path).convert("RGB")
        w_img, h_img = orig_img.size
        img_tensor = F.to_tensor(orig_img).to(device)

        pred = model([img_tensor])[0]
        boxes = pred["boxes"].cpu()
        labels = pred["labels"].cpu()
        scores = pred["scores"].cpu()

        # score 내림차순 정렬
        order = torch.argsort(scores, descending=True)
        boxes = boxes[order]
        labels = labels[order]
        scores = scores[order]

        # score >= 0.3 이상 선택 (최대 4개), 만약 0개면 가장 높은 1개는 무조건 포함 (누락 방지)
        keep = scores >= 0.2
        if keep.sum() == 0 and len(scores) > 0:
            keep[0] = True

        sel_boxes = boxes[keep][:4]
        sel_labels = labels[keep][:4]
        sel_scores = scores[keep][:4]

        for box, lbl, scr in zip(sel_boxes, sel_labels, sel_scores):
            x1, y1, x2, y2 = box.tolist()
            # 이미지 경계 내로 안전 클리핑 및 x, y, w, h 변환
            x1 = max(0.0, min(float(w_img - 1), x1))
            y1 = max(0.0, min(float(h_img - 1), y1))
            x2 = max(x1 + 1.0, min(float(w_img), x2))
            y2 = max(y1 + 1.0, min(float(h_img), y2))

            bw = round(x2 - x1, 2)
            bh = round(y2 - y1, 2)
            bx = round(x1, 2)
            by = round(y1, 2)
            score_val = round(max(0.0, min(1.0, float(scr.item()))), 6)
            cat_id = label2cat[int(lbl.item())]

            rows.append([ann_id, image_id, cat_id, bx, by, bw, bh, score_val])
            ann_id += 1

    # 3. CSV 저장
    os.makedirs(weights_dir, exist_ok=True)
    with open(out_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["annotation_id", "image_id", "category_id", "bbox_x", "bbox_y", "bbox_w", "bbox_h", "score"])
        writer.writerows(rows)

    print(f"저장 완료! 총 {len(rows)}개 예측 박스 -> {out_csv_path}")

if __name__ == "__main__":
    generate_submission()
