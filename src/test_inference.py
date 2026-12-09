
from pathlib import Path
import importlib.util
import json

import torch
from torchvision.transforms.functional import to_tensor
from PIL import Image, ImageDraw


# 1. 경로 설정
PROJECT_DIR = Path(__file__).resolve().parent.parent

MODEL_FILE = PROJECT_DIR / "src" / "mobile_ssd320_lite_model(최종본).py"
CKPT_PATH = Path.home() / "weight" / "01_SSD" / "EXP-102" / "best_step3.pth"

VAL_JSON = PROJECT_DIR / "data" / "splits" / "val.json"
IMG_DIR = PROJECT_DIR / "data" / "train_images"

OUTPUT_DIR = PROJECT_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)


# 2. 기존 모델 코드 불러오기
spec = importlib.util.spec_from_file_location("ssd_model", MODEL_FILE)
ssd_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ssd_module)

build_mobile_ssd = ssd_module.build_mobile_ssd


# 3. 체크포인트 불러오기
checkpoint = torch.load(CKPT_PATH, map_location="cpu")

cat2label = {
    int(k): int(v)
    for k, v in checkpoint["cat2label"].items()
}

label2cat = {v: k for k, v in cat2label.items()}

print("체크포인트 클래스 수:", len(cat2label))
print("저장된 학습 Epoch:", checkpoint["epoch"])


# 4. 모델 생성 및 가중치 적용
device = torch.device("cpu")

model = build_mobile_ssd(
    num_pill_classes=len(cat2label),
    freeze_backbone=False
)

model.load_state_dict(checkpoint["model_state_dict"])
model.to(device)
model.eval()

print("모델 가중치 로드 완료!")


# 5. Validation 이미지 선택
with open(VAL_JSON, "r", encoding="utf-8") as f:
    coco = json.load(f)

categories = {
    int(c["id"]): c["name"]
    for c in coco["categories"]
}

selected_image = None
image_path = None

for img_info in coco["images"]:
    candidate = IMG_DIR / img_info["file_name"]

    if candidate.exists():
        selected_image = img_info
        image_path = candidate
        break

if selected_image is None:
    raise FileNotFoundError(
        "Validation 이미지 파일을 찾지 못했습니다. "
        "VAL_JSON과 IMG_DIR 경로를 확인하세요."
    )

print("테스트 이미지:", image_path.name)


# 6. 이미지 추론
image = Image.open(image_path).convert("RGB")
image_tensor = to_tensor(image).to(device)

with torch.no_grad():
    prediction = model([image_tensor])[0]


# 7. 예측 결과 확인 및 시각화
draw = ImageDraw.Draw(image)

SCORE_THRESHOLD = 0.3

boxes = prediction["boxes"].cpu()
labels = prediction["labels"].cpu()
scores = prediction["scores"].cpu()

detected_count = 0

for box, label, score in zip(boxes, labels, scores):

    if score.item() < SCORE_THRESHOLD:
        continue

    label = int(label.item())
    score = float(score.item())

    category_id = label2cat.get(label)
    category_name = categories.get(category_id, "Unknown")

    x1, y1, x2, y2 = box.tolist()

    draw.rectangle(
        [x1, y1, x2, y2],
        outline="red",
        width=3
    )

    draw.text(
        (x1, max(0, y1 - 15)),
        f"{category_name} {score:.2f}",
        fill="red"
    )

    detected_count += 1

    print(
        f"탐지 {detected_count}: "
        f"class={category_name}, "
        f"category_id={category_id}, "
        f"SSD_label={label}, "
        f"confidence={score:.4f}, "
        f"bbox={[round(x, 1) for x in [x1, y1, x2, y2]]}"
    )


# 8. 결과 저장
output_path = OUTPUT_DIR / "inference_test.png"
image.save(output_path)

print("\n추론 완료!")
print("탐지된 객체 수:", detected_count)
print("결과 이미지:", output_path)
