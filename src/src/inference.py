from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent

# /Users/nayeon/weight/01_SSD
WEIGHT_DIR = PROJECT_DIR.parent / "weight" / "01_SSD"

# 실험별 가중치 경로
EXP101_WEIGHT = WEIGHT_DIR / "EXP-101" / "best_step4.pth"
EXP102_WEIGHT = WEIGHT_DIR / "EXP-102" / "best_step4.pth"

