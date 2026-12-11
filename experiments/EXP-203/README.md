# EXP-203 EXP-202 박스 + ResNet34 임베딩 56종 분류

- 날짜: 2026-12-11
- 담당: 박삼호 (Model Architect)
- 기준: EXP-202 (박스는 그대로, 종류 판정만 변경)
- 코드: [`src/models/train_embedder_v1.py`](../../src/models/train_embedder_v1.py), [`src/data/build_pill_catalog.py`](../../src/data/build_pill_catalog.py), 제출 파일: [`src/inference/make_submission_exp203.py`](../../src/inference/make_submission_exp203.py)

## 바꾼 것
EXP-202가 찾은 박스를 잘라 256차원 벡터로 바꾸고, 대회 56종 사전에서 가장 가까운 약을 종류로 정한다.

## 방법
- 모델: ResNet34 → Dropout → Linear 256 → BN → L2 정규화, 헤드는 Sub-center ArcFace (k=2, s=30, m=0.3)
- 학습 데이터: 대회 56종 크롭(8% 여백) + 식약처 낱알 사진의 같은 56종 앞/뒤
- 사전(갤러리): 56종 식약처 사진 + 클래스당 train 크롭 40장, 클래스별 최대 유사도 → softmax(×30)
- 안정화: 헤드 가중치를 사진 임베딩으로 초기화, 백본 AdamW / 헤드 SGD, margin 0 → 0.3 (2에폭 warmup)
- 제출 방식 G~K: 임베딩 단독, 박스 점수와 곱, 2등 클래스 보험, SSD 클래스와 평균, 점수 0.05·최대 15개
- 공통 후처리: 테스트셋 미학습 15종 박스 제거 (EXP-105 목록, IoU 0.5 이상), 사진마다 최소 1개 유지

## 결과
- 학습: 결과 입력 예정 (30에폭)
- 실제 val 클래스 구분 mAP75-95: 결과 입력 예정
- Kaggle: 제출 후 기록

## 실패한 시도 (번호 없이 기록)
- 식약처 낱알 사진 2만 5천 종 전체를 클래스로 학습: 품목당 사진이 2장(앞/뒤)뿐이라 학습 정답률이 약 10%에서 멈춤. 헤드 초기화와 margin warmup을 더해도 개선 폭이 작아 56종으로 줄임
- 2만 5천 종 확장은 대회 이후 앱 작업으로 넘김 (각인 OCR + 색·모양 필터로 후보 축소, 합성 데이터로 품목당 사진 수 보강)
