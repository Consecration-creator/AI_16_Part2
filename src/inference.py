"""
알약 탐지를 위한 추론 파이프라인입니다.

학습된 탐지 모델을 로드하고, 입력 이미지 또는 디렉토리 내의 모든 이미지에 대해 객체 탐지를 수행합니다.
"""

from pathlib import Path
import torch
from PIL import Image
import torchvision.transforms.functional as F
# 삼호님이 작성하신 Mobile SSD 모델을 불러옵니다.
from mobile_SSD import build_mobile_ssd

NUM_PILL_CLASSES = 56  # 탐지할 알약 클래스 수
WEIGHTS_PATH = Path("weights/ssd_model.pth")  # 학습된 SSD 모델의 가중치 경로
TEST_IMAGE_DIR = Path("test_images")  # 테스트 이미지가 저장된 디렉토리 경로


def load_model():
    """학습된 탐지 모델을 로드합니다."""

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    # Mobile SSD 모델 생성
    model = build_mobile_ssd(
        num_pill_classes=NUM_PILL_CLASSES
    )

    #학습된 가중치를 불러옵니다
    checkpoint = torch.load(
        WEIGHTS_PATH, map_location=device
    )

    #평가 모드 전환
    model.load_state_dict(checkpoint["model_state_dict"])

    model.to(device)
    model.eval()

    print(f"모델 로드 완료:{WEIGHTS_PATH}")
    print(f"사용 장치: {device}")

    return model, device


def predict(model, image):
    """단일 이미지에 대해 객체 탐지를 수행합니다."""
    # 이미지 전처리
    image = image.convert("RGB")

    #PIL 이미지를 텐서로 변환
    image_tensor = F.to_tensor(image).to(torch.device)  # 배치 차원 추가

    #모델 추론

    with torch.no_grad():
        predictions = model(image_tensor.unsqueeze(0))  # 배치 차원 추가
    predictions = predictions[0]  # 배치 차원 제거

    #bounding box, class, confidence score 추출

    boxes = predictions["boxes"].cpu().numpy()
    labels = predictions["labels"].cpu().numpy()
    scores = predictions["scores"].cpu().numpy()

    results = []
    for box, label, score in zip(boxes, labels, scores):
        results.append({
            "box": [int(x1), int(y1), int(x2), int(y2)],
            "label": int(label),
            "score": float(score)
        })
    return results


def run_inference(model, image_dir):
    """디렉토리 내의 모든 이미지에 대해 추론을 수행합니다."""
    image_paths = sorted([
        path for path in image_dir.iterdir()
        if path.suffix.lower() == ".png"
    ])

    print(f"전체 테스트 이미지: {len(image_paths)}개")
    for image_path in image_paths:
        print(f"현재 처리 중: {image_path.name}")

if __name__ == "__main__":
    pass
