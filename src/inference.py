"""
알약 탐지를 위한 추론 파이프라인입니다.

학습된 탐지 모델을 로드하고, 입력 이미지 또는 디렉토리 내의 모든 이미지에 대해 객체 탐지를 수행합니다.
"""

from pathlib import Path

def load_model():
    """학습된 탐지 모델을 로드합니다."""
    # ssd 모델 구조 불러오기
    # 학습된 가중치 로드
    # 평가모드 설정
    pass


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
        if path.name.lower().endswith("000_200.png")
    ])

    print(f"전체 테스트 이미지: {len(image_paths)}개")
    for image_path in image_paths:
        print(f"현재 처리 중: {image_path.name}")

if __name__ == "__main__":
    pass
