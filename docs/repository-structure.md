# 저장소 구조 및 소스 경로 이전 안내

기준: DATA-V3 등록 PR #39 병합 후 main `41b6853`. PR #37은 팀 협업 규칙과 함께 기존 src 최상위 Python 파일 18개의 기능별 이동을 포함합니다. 기존 경로를 제거하므로 **병합 후 새 경로를 사용해야 합니다**. 모델 알고리즘, 평가 지표, 데이터 분할, 체크포인트 및 과거 Git 태그는 변경하지 않습니다.

## 폴더별 역할과 추가할 파일

| 폴더 | 뜻 | 무엇을 추가하는 곳인가 |
|---|---|---|
| src/data/ | 데이터 준비 | 데이터를 다운로드하거나 라벨/분할을 정제·변환하는 Python 코드 |
| src/data_aug/ | Data Augmentation, 데이터 증강 | 합성 이미지 생성, crop·mask 제작, 증강 검수·패키징 코드. DATA-V3 기존 코드 유지 |
| src/models/ | 모델 | YOLO, SSDlite, Faster R-CNN 등의 모델 정의 및 학습 코드 |
| src/evaluation/ | 평가 | mAP 계산, 검증 의사정답 비교, 평가 결과 시각화 코드 |
| src/inference/ | 추론 | 학습된 모델로 새 이미지를 예측하거나 제출 CSV를 만드는 코드 |
| src/deployment/ | 배포 준비 | 학습 가중치를 모바일용 ONNX 등 배포 형식으로 변환하는 코드 |
| src/drug_db/ | Drug Database, 의약품 DB | 의약품 정보를 수집·가공·조회하는 코드 |
| datasets/ | 데이터 버전 | DATA-V3 등의 명세, 검수 기록, SHA256 (실제 데이터 제외) |
| docs/ | 문서 | 기술 문서, 의사결정, 실행 안내 |
| experiments/ | 실험 | EXP별 실험 기록·결과·그래프 |
| notebooks/ | 노트북 | EDA·실험용 Jupyter 노트북 |
| configs/ | 설정 | 모델/실험의 재현 가능한 설정 파일 |
| splits/ | 분할 | 표준 train/val 분할 목록과 클래스 매핑 |
| submissions/ | 제출 | Kaggle 제출 CSV |
| assets/ | 리소스 | 프로젝트에서 사용하는 작은 정적 자료 |
| android/ | 앱 | Android 앱 코드 및 설정 |

주의: `src/data/`는 소스 코드 폴더입니다. 실제 이미지/라벨 데이터는 루트 `data/`에 두고 Git에 올리지 않습니다. 체크포인트/ZIP/대용량 산출물은 팀 Drive에 유지합니다.

## 이전 경로 → 새 경로 (PR #37)

| 이전 | 새 경로 |
|---|---|
| `src/download_data.py` | `src/data/download_data.py` |
| `src/convert_labels.py` | `src/data/convert_labels.py` |
| `src/label_restore.py` | `src/data/label_restore.py` |
| `src/make_coco_splits.py` | `src/data/make_coco_splits.py` |
| `src/make_synthetic.py` | `src/data_aug/make_synthetic.py` |
| `src/train_yolo.py` | `src/models/train_yolo.py` |
| `src/train_ssd_syn.py` | `src/models/train_ssd_syn.py` |
| `src/faster-Rcnnv2.py` | `src/models/train_faster_rcnn_v2.py` |
| `src/mobile_ssd320_lite_model(최종본)(증강수정).py` | `src/models/ssdlite_320.py` |
| `src/evaluate.py` | `src/evaluation/evaluate.py` |
| `src/eval_ssd.py` | `src/evaluation/eval_ssd.py` |
| `src/eval_val_submission.py` | `src/evaluation/eval_val_submission.py` |
| `src/test_visual.py` | `src/evaluation/visualize_ssd_predictions.py` |
| `src/make_submission.py` | `src/inference/make_submission.py` |
| `src/predict_yolo_test.py` | `src/inference/predict_yolo_test.py` |
| `src/build_drug_dict.py` | `src/drug_db/build_drug_dict.py` |
| `src/dict+final.py` | `src/deployment/export_ssdlite_onnx.py` |
| `src/play_fin.py` | `src/inference/predict_mobile_onnx.py` |

- SSD 모델 파일을 직접 불러오는 다섯 코드의 경로는 스크립트 위치 기준으로 수정했습니다.
- YOLO 학습 코드의 평가 모듈 import를 새 패키지 경로로 변경했습니다.
- 루트에서 실행하며 데이터 경로와 가중치 경로는 변경하지 않습니다.
- 기존 DATA-V1/V2/V2.1 Git 태그 및 당시 실험 기록은 이전 경로를 그대로 보존합니다. 이전 태그의 재현 명령은 당시 경로를 사용합니다.
- 이전 브랜치 또는 팀원 로컬 스크립트가 옛 경로를 참조하는 경우 위 표를 참고해 수정해야 합니다.

## 검증 및 제한

- Python 파일 42개 AST 문법 검사 통과. 기존 18개 모두 새 위치에 배치.
- SSD 동적 모델 로딩 경로 5개 모두 실제 새 파일로 연결 확인 (PyTorch 모델 로딩 자체는 미실행).
- YOLO의 평가 import는 누락된 제3자 라이브러리만 stub으로 대체해 실제 평가 모듈 연결을 확인 (학습 및 mAP 계산 미실행).
- convert_labels.py --help 실행 및 변경 전후의 라벨 보정 상수, 10개 시드 조합 분할, YOLO 좌표 변환 비교 통과.
- 작은 테스트용 COCO fixture에서 변경 전후 train/val JSON 바이트 일치.
- EDA 노트북 전체 텍스트 범위를 확인했고 이동 대상의 소스 경로 참조가 없어 수정하지 않았습니다.
- 실제 학습/가중치 로딩/ONNX export/표준 실제 val 34장 mAP 및 제출 생성은 현 환경에 원본 데이터·가중치·GPU 및 일부 라이브러리가 없어 미실시. 팀 환경에서 검증한 후 병합 권장.

## 병합 후 팀원 작업

1. 기존 작업 브랜치의 미커밋 변경을 먼저 커밋하거나 안전하게 백업합니다.
2. 최신 main을 받은 후 작업 브랜치에 반영하고 이동 충돌을 해결합니다.
3. 이전 경로를 참조하는 자기 스크립트/노트북/명령은 위 표에 맞게 업데이트합니다.
4. 새 경로에서 학습/추론/평가를 실행하고 기존 결과와 비교합니다.

## Notion / GitHub / Drive의 역할

- Notion: 팀 운영, 일정, 의사결정, 회의록, 역할 및 작업 현황.
- GitHub: 실행 코드, 재현 가능한 설정, 협업 규칙, 실험 로그, 데이터 버전 메타데이터.
- Drive: 원본·파생 이미지, 대용량 모델, 검수용 시각 자료.
- README: 위 세 곳의 진입점. 동일 원문을 반복 복사하지 않고 필요한 문서와 기록을 연결합니다.
