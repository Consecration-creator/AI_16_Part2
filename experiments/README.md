# 🧪 실험 기록

모든 실험은 [`log.csv`](log.csv)에 **한 줄씩** 남깁니다. 실패한 실험도 꼭 적습니다. 보고서의 근거가 됩니다.

## 실험 규칙

1. **검증(val) 세트는 고정합니다.** 처음 나눈 분할을 끝까지 씁니다.
2. **시드는 42로 고정합니다.**
3. **한 번에 하나만 바꿉니다.** `base_id` 실험에서 `changed` 하나만 달라야 합니다.
4. **비교 기준은 `val_mAP75_95`입니다.** 대회 지표가 mAP@[0.75:0.95]라서 mAP@0.5가 높아도 박스가 덜 딱 맞으면 점수가 낮습니다.
5. **Kaggle 제출 전에 val 점수로 먼저 거릅니다.** 제출은 팀 전체가 하루 10회입니다.
6. 학습 결과 폴더(`runs/`)와 가중치는 GitHub에 올리지 않습니다. 실험 id로 폴더 이름을 맞춥니다. 예: `runs/EXP-003/`

## 컬럼 설명

| 컬럼 | 내용 | 예시 |
|---|---|---|
| id | 실험 번호 | EXP-003 |
| date | 날짜 | 2026-12-09 |
| owner | 실험한 사람 | 김동현 |
| base_id | 비교 기준 실험 | EXP-001 |
| changed | 기준에서 바꾼 것 하나 | imgsz 640→1024 |
| model | 모델 | yolov8s |
| imgsz | 입력 크기 | 1024 |
| epochs | 에폭 | 50 |
| batch | 배치 크기 | 16 |
| lr | 학습률 | 0.01 |
| augment | 증강 설정 | 기본 / flip 끔 / hue 0 |
| seed | 시드 | 42 |
| val_mAP75_95 | **대회 지표.** val mAP@[0.75:0.95] | 0.512 |
| val_mAP50 | 참고용. val mAP@0.5 (박스 위치가 대충 맞는지) | 0.812 |
| kaggle | Kaggle 점수 (제출 안 했으면 비움) | 0.598 |
| train_min | 학습 시간(분) | 35 |
| conclusion | 결론 한 줄 | +0.03, 채택 |

## 작성 예시

```csv
id,date,owner,base_id,changed,model,imgsz,epochs,batch,lr,augment,seed,val_mAP75_95,val_mAP50,kaggle,train_min,conclusion
EXP-001,2026-12-08,박삼호,,베이스라인,yolov8n,640,30,16,0.01,기본,42,0.420,0.700,0.410,20,기준점
EXP-002,2026-12-09,김동현,EXP-001,imgsz 640→1024,yolov8n,1024,30,16,0.01,기본,42,0.460,0.750,,38,+0.04 채택
```

> 위 숫자는 형식 예시일 뿐 실제 결과가 아닙니다.

## 기록 보는 법

```python
import pandas as pd

log = pd.read_csv("experiments/log.csv")
log.sort_values("val_mAP75_95", ascending=False).head()
```

> 엑셀로 열어도 한글이 깨지지 않도록 UTF-8(BOM)으로 저장되어 있습니다. 엑셀에서 저장할 때도 **CSV UTF-8** 형식을 고르세요.
