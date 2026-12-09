
from pathlib import Path
import torch
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent
WEIGHT_DIR = Path("/Users/nayeon/weight/01_SSD")
CLASS_MAP_PATH = Path("/Users/nayeon/AI_16_Part2/splits/class_map.csv")

checkpoint = torch.load(
    Path("/Users/nayeon/weight/01_SSD/EXP-102/best_step3.pth"),
    map_location="cpu"
)

# 체크포인트의 매핑: category_id -> SSD label
checkpoint_mapping = {
    int(k): int(v)
    for k, v in checkpoint["cat2label"].items()
}

# CSV의 매핑: category_id -> SSD label
df = pd.read_csv(CLASS_MAP_PATH)

# YOLO id(0~55)를 SSD label(1~56)로 변환
csv_mapping = dict(
    zip(
        df["category_id"].astype(int),
        df["yolo_id"].astype(int) + 1
    )
    
)


print("체크포인트 클래스 수:", len(checkpoint_mapping))
print("CSV 클래스 수:", len(csv_mapping))

print("매핑 일치 여부:", checkpoint_mapping == csv_mapping)

if checkpoint_mapping != csv_mapping:
    print("매핑이 다른 항목:")
    for category_id in sorted(set(checkpoint_mapping) | set(csv_mapping)):
        if checkpoint_mapping.get(category_id) != csv_mapping.get(category_id):
            print(
                category_id,
                "checkpoint:", checkpoint_mapping.get(category_id),
                "csv:", csv_mapping.get(category_id)
            )