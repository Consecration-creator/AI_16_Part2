# 🧪 실험 기록

모든 실험은 [`log.csv`](log.csv)에 **한 줄씩** 남깁니다. 실패한 실험도 꼭 적습니다. 보고서의 근거가 됩니다.

## 실험 규칙

1. **검증(val) 세트는 고정합니다.** 처음 나눈 분할을 끝까지 씁니다.
2. **시드는 42로 고정합니다.**
3. **한 번에 하나만 바꿉니다.** `base_id` 실험에서 `changed` 하나만 달라야 합니다.
4. **비교 기준은 `val_mAP75_95`입니다.** 대회 지표가 mAP@[0.75:0.95]라서 박스가 딱 맞아야 점수가 납니다.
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
| data_version | 데이터 버전 (Git 태그와 같음) | DATA-V2 |
| imgsz | 입력 크기 | 1024 |
| epochs | 에폭 | 50 |
| batch | 배치 크기 | 16 |
| lr | 학습률 | 0.01 |
| augment | 증강 설정 | 기본 / flip 끔 / hue 0 |
| seed | 시드 | 42 |
| val_mAP75_95 | **대회 지표.** val mAP@[0.75:0.95] | 0.512 |
| kaggle | Kaggle 점수 (제출 안 했으면 비움) | 0.598 |
| train_min | 학습 시간(분) | 35 |
| conclusion | 결론 한 줄 | +0.03, 채택 |

## 작성 예시

```csv
id,date,owner,base_id,changed,model,data_version,imgsz,epochs,batch,lr,augment,seed,val_mAP75_95,kaggle,train_min,conclusion
EXP-001,2026-12-08,박삼호,,베이스라인,yolov8n,640,30,16,0.01,기본,42,0.420,0.410,20,기준점
EXP-002,2026-12-09,김동현,EXP-001,imgsz 640→1024,yolov8n,DATA-V1,1024,30,16,0.01,기본,42,0.460,,38,+0.04 채택
```

> 위 숫자는 형식 예시일 뿐 실제 결과가 아닙니다.

## 기록 보는 법

```python
import pandas as pd

log = pd.read_csv("experiments/log.csv")
log.sort_values("val_mAP75_95", ascending=False).head()
```

> 엑셀로 열어도 한글이 깨지지 않도록 UTF-8(BOM)으로 저장되어 있습니다. 엑셀에서 저장할 때도 **CSV UTF-8** 형식을 고르세요.
>
> ## 실험 번호 및 제출 규칙

- 모든 신규 실험은 `EXP-XXX` 형식의 고유 번호를 사용한다.
- 첫 번째 숫자는 모델 계열을, 나머지 두 자리는 개별 실험을 구분한다.
  - `EXP-0XX`: YOLO
  - `EXP-1XX`: SSD / SSDLite
  - `EXP-2XX`: Faster R-CNN
  - `EXP-3XX`: Cascade R-CNN
  - 기타 모델은 팀 협의 후 번호를 배정한다.
- 실험 시작 전 Notion 실험계획표에서 번호와 담당자를 확인하여 중복 실험을 방지한다.
- GitHub 실험 기록, 학습 결과 폴더, 가중치, 제출 CSV 및 Kaggle Description에 동일한 실험 번호를 사용한다.
- 동일 모델의 제출 조건만 변경하는 경우 제출 버전을 별도로 구분한다.
- 실험 완료 후 `experiments/log.csv`에 학습 조건, 검증 점수, Kaggle 점수 및 결론을 기록한다. 실패한 실험도 기록한다.
