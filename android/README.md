# 알약 검출 안드로이드 앱

팀 프로젝트 이 저장소(AI_16_Part2)의 SSDLite320 MobileNetV3 알약 탐지 모델을 폰에서 직접 실행하는 앱입니다. 서버 없이 ONNX Runtime으로 온디바이스 추론합니다.

## 기능
- 사진 촬영 또는 갤러리에서 선택
- 알약 최대 4개 검출, 박스·번호 표시, 신뢰도 표시
  - 0.50 미만 제외, 0.85 이상 "확정", 그 사이 "재확인"(각인 확인 안내)
- 알약 카드 탭 시 식약처 정보(제조사, 성분, 구분, 각인, 모양·색, 효능, 복용법, 병용 금기)
- 검출된 약끼리 병용 금기 문구 교차 확인

## 모델
| 항목 | 값 |
|---|---|
| 파일 | `app/src/main/assets/pill_mobile.onnx` (11.7 MB) |
| 원본 | `best_step4.pth` (step 4, epoch 4, best_val_loss 2.16) |
| 입력 | `image` float32 [1, 3, 320, 320], RGB, /255, 긴 변 320 비율 유지 + 좌상단 정렬 검은 패딩 |
| 출력 | `boxes` [N,4] (320 입력 좌표), `labels` [N] int64 (1~56), `scores` [N] |
| 클래스 | `class_map.json` (= `splits/class_map.csv`의 `ssd_label`) |
| 약 정보 | `drug_full_dictionary.json` (`assets/`) |

전처리와 후처리는 `src/play_fin.py`와 동일합니다. 정규화와 NMS는 모델 내부에 포함되어 있습니다.

### 모델 교체
새 가중치로 다시 변환한 뒤 `app/src/main/assets/pill_mobile.onnx`만 바꾸면 됩니다. 변환할 때는 학습 코드와 같은 구조가 되도록 `ssdlite320_mobilenet_v3_large(weights=None, weights_backbone=None)`로 모델을 만들어야 합니다. `weights_backbone`을 빼면 reduced tail 구조가 달라져 `size mismatch` 오류가 납니다.

## 빌드
- Android Studio에서 `android/` 폴더를 열고 Run을 누르면 됩니다. JDK 17, compileSdk 35, minSdk 24.
- 명령줄: `cd android && ./gradlew assembleDebug` → `app/build/outputs/apk/debug/app-debug.apk`
- GitHub Actions(`Android APK`)가 `android/` 변경 시 APK를 빌드해 Artifacts에 올립니다.

## 주의
검출 결과는 참고용이며 의학적 판단을 대신하지 않습니다.
