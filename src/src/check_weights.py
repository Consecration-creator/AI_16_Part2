
from pathlib import Path
import torch

PROJECT_DIR = Path(__file__).resolve().parent.parent
WEIGHT_DIR = Path("/Users/nayeon/weight/01_SSD")

for exp in ["EXP-101", "EXP-102"]:
    print(f"\n===== {exp} =====")

    for step in range(1, 5):
        path = WEIGHT_DIR / exp / f"best_step{step}.pth"

        checkpoint = torch.load(path, map_location="cpu")

        print(f"\n파일: {path.name}")
        print("자료형:", type(checkpoint))

        if isinstance(checkpoint, dict):
            print("저장된 키:", list(checkpoint.keys()))

            if "step" in checkpoint:
                print("학습 단계:", checkpoint["step"])

            if "epoch" in checkpoint:
                print("Epoch:", checkpoint["epoch"])

            if "best_val_loss" in checkpoint:
                print("Best val loss:", checkpoint["best_val_loss"])

            if "val_mAP75_95" in checkpoint:
                print("Best val mAP75_95:", checkpoint["val_mAP75_95"])

            if "cat2label" in checkpoint:
                print("클래스 개수:", len(checkpoint["cat2label"]))
                print("클래스 매핑 일부:")
                print(list(checkpoint["cat2label"].items())[:5])

            state_dict = checkpoint.get(
                "model_state_dict", checkpoint
            )

            print("파라미터 개수:", len(state_dict))
