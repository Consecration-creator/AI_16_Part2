"""
알약 탐지를 위한 추론 파이프라인입니다.

학습된 탐지 모델을 로드하고, 입력 이미지 또는 디렉토리 내의 모든 이미지에 대해 객체 탐지를 수행합니다.
"""

from pathlib import Path
import torch


def load_model():
    """학습된 탐지 모델을 로드합니다."""
    # 삼호님 이 제공한 학습된 SSD 모델의 가중치 경로를 지정합니다.
    weights_path = Path("weights/ssd_model.pth")
    #학습된 SSD모델을 로드합니다.
    #SSD 모델을 생성합니다.
    model = SSD(num_classes=NUM_CLASSES)

    #학습된 가중치를 불러옵니다
    checkpoint = torch.load(
        weights_path, map_location=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )

    #평가 모드 전환
    model.load_state_dict(checkpoint["model_state_dict"])

    model.to(torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
    model.eval()


def predict(model, image):
    """단일 이미지에 대해 객체 탐지를 수행합니다."""
    # 이미지 전처리
    


    #모델 추론
    #bounding box, class, confidence score 추출
    pass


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
