# 저장소 구조 개선 제안

기준: DATA-V3 등록 PR #39 병합 후 main `41b6853`. 이 PR은 규칙과 계획만 추가하며 기존 소스 이동/이름 변경은 하지 않습니다.

## 현재 문제
- src 최상위에 데이터 전처리, 모델 학습, 평가, 추론, UI 관련 스크립트가 섞여 있습니다.
- `dict+final.py`, `faster-Rcnnv2.py`, `mobile_ssd320_lite_model(최종본)(증강수정).py` 같이 표기 방식이 혼재합니다.
- `train_ssd_syn.py`와 `eval_val_submission.py`에서 SSD 파일명에 직접 의존합니다. 경로 변경은 실행 실패로 이어질 수 있습니다.
- README의 train.py/predict.py 및 baseline.yaml은 현재 존재하지 않습니다.
- 기존 Git 커밋·태그는 재작성하지 않습니다.

## 목표 구조 (향후 단계)

PR #39로 `src/data_aug/`와 `datasets/DATA-V3-AUG150/`는 이미 도입되었습니다. 해당 경로는 유지하며, 나머지 기존 소스만 단계적으로 정리할 계획입니다.

| 영역 | 책임 |
|---|---|
| src/data/ | 다운로드, 라벨 정제, COCO 분할 |
| src/data_aug/ | 합성/증강, QC, 패키징 (현재 존재; 유지) |
| src/models/ | 모델별 학습·모델 정의 |
| src/evaluation/ | 공식 평가 및 검증 |
| src/inference/ | 예측, 제출, 후처리 |
| src/drug_db/ | 의약품 데이터베이스 (현 경로 유지) |
| datasets/ | 데이터 카드, QC 기록, 해시; 이미지 원본 제외 (현재 존재; 유지) |
| docs/ | 기술 문서, 의사결정 및 구조 안내 |
| experiments/ | 실험 로그, EXP별 결과 |
| notebooks/ | 탐색·학습 노트북 |
| android/ | Android 앱 |
| submissions/ | 제출 CSV |

## 기존 파일 이동 후보 (미적용)

| 기존 파일 | 후보 경로 |
|---|---|
| src/download_data.py | src/data/download_data.py |
| src/convert_labels.py | src/data/convert_labels.py |
| src/label_restore.py | src/data/label_restore.py |
| src/make_coco_splits.py | src/data/make_coco_splits.py |
| src/make_synthetic.py | src/data_aug/make_synthetic.py |
| src/train_yolo.py | src/models/train_yolo.py |
| src/train_ssd_syn.py | src/models/train_ssd_syn.py |
| src/faster-Rcnnv2.py | src/models/train_faster_rcnn_v2.py |
| src/mobile_ssd320_lite_model(최종본)(증강수정).py | src/models/ssdlite_320.py |
| src/evaluate.py | src/evaluation/evaluate.py |
| src/eval_ssd.py | src/evaluation/eval_ssd.py |
| src/eval_val_submission.py | src/evaluation/eval_val_submission.py |
| src/make_submission.py | src/inference/make_submission.py |
| src/predict_yolo_test.py | src/inference/predict_yolo_test.py |

`src/build_drug_dict.py`, `src/dict+final.py`, `src/play_fin.py`, `src/test_visual.py`는 사용 경로 및 담당자 확인 후 이동/이름 결정. `src/drug_db/` 유지.

## 이동 순서 / 통과 요건

1. 활성 브랜치 및 팀원 작업 확인. 데이터 정제와 평가 기준 고정.
2. 파이썬·노트북·설정·문서·Android 경로 참조 조사. 기존 실행 명령 목록 작성.
3. 하위 폴더별 작은 PR에서 이동 및 참조 업데이트, 필요한 기존 진입점 호환 유지.
4. python compileall, 기존 CLI --help, evaluate.py selftest, 표준 val 34장 평가 및 대표 제출 생성 회귀 점검. 데이터·가중치가 있어야 실행 가능한 검사는 실제 환경에서 실행.
5. 팀원 리뷰 및 병합 후 README 실행 명령 갱신. 호환 진입점 삭제는 별도 합의 후 수행.

## Notion / GitHub / Drive의 역할

- Notion: 팀 운영, 일정, 의사결정, 회의록, 역할 및 작업 현황.
- GitHub: 실행 코드, 재현 가능한 설정, 협업 규칙, 실험 로그, 데이터 버전 메타데이터.
- Drive: 원본·파생 이미지, 대용량 모델, 검수용 시각 자료.
- README: 위 세 곳의 진입점. 동일 원문을 반복 복사하지 않고 필요한 문서와 기록을 연결합니다.
