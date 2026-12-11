# DATA-V3 AUG150 증강 코드

첨부된 20개 스크립트의 원본 파일명과 바이트를 보존했습니다. 기존 파일을 수정하지 않으며, 이 폴더는 루트에서 실행하는 스크립트 모음입니다. 서로 직접 import하는 파일이 있어 pilot 파일도 함께 둡니다. 일부는 과거 실험용으로 최종 패키징의 필수 단계가 아닙니다.

## 단계별 역할 (실행 순서의 참고, 완전한 재현 명령은 아님)

| 단계 | 주요 스크립트 |
|---|---|
| crop 준비/검수 | prepare_pill_crops.py, audit_pill_crops_v1.py, make_crop_second_qc_sheets.py, make_crop_class_qc_sheets.py, finalize_pill_crop_qc.py |
| mask 생성/검수 | prepare_pill_masks.py, prepare_pill_masks_sam_v2.py, make_mask_qc_contact_sheets.py, prepare_full_mask_qc.py |
| pilot 및 사전 검증 | make_pill_synthetic_pilot_v1.py, make_pill_synthetic_pilot_v1_1.py, make_pill_synthetic_pilot_v2.py, make_pill_synthetic_pilot_v3.py, audit_pill_v3_training.py |
| 합성 | make_pill_synthetic_full_v3.py, prepare_pill_aug150.py, make_pill_synthetic_aug150.py, resume_pill_aug150.py |
| 최종 표본 QC/패키징 | make_aug150_sample_qc.py, package_data_v3_aug150.py |

## 실행 환경

Python 3.10+와 기존 requirements.txt의 numpy, Pillow, torch 등 외에 scipy (milp 사용으로 1.9 이상 필요), SAM segment_anything 및 해당 체크포인트가 필요합니다. 정확한 환경 버전 및 SAM 설치 방법은 원 작업 환경에서 추가 확인해야 합니다. 기존 공통 requirements는 수정하지 않습니다.

반드시 저장소 루트에서 실행합니다. 여러 코드가 현재 작업 디렉터리 기준의 data/, external_data/, splits/를 참조합니다. 기존 로직의 경로·해시 검증을 건드리지 않기 위해 일부 QC CSV는 로컬 루트로 복사합니다.

```bash
python -c "from pathlib import Path; import shutil; [shutil.copy2(p, Path.cwd()/p.name) for p in Path('datasets/DATA-V3-AUG150/qc').glob('*.csv') if not (Path.cwd()/p.name).exists()]"
python src/data_aug/package_data_v3_aug150.py --help
# 기존 생성 산출물과 사전 검증 자료가 갖춰진 환경에서만 읽기 전용 검사
python src/data_aug/package_data_v3_aug150.py
# 새 output 경로에만 패키지 생성 (검수 승인/업로드와 별개)
# python src/data_aug/package_data_v3_aug150.py --build
```

기존 루트에 있는 QC CSV는 덮어쓰지 않습니다. 해시가 같은지 확인 후 실행합니다.

## 아직 없는 재현 입력

이 PR에는 원본/합성 이미지, 사전 검증 JSON(`external_data/synthetic/training_preflight_v3.json`), leakage screen 결과, crop/mask manifest, SAM checkpoint, 합성 계획과 이전 중단 산출물, 최종 표본 review CSV가 없습니다. 사용자 로컬 git status에 있었으나 첨부에 없는 `src/data_aug/prepare_pill_crops.py` (별도 버전 여부 미확인), `src/data_aug/prepare_pill_masks_sam.py`, `src/data_aug/screen_aihub_leakage.py`도 별도로 대조해야 합니다. 첨부의 루트 prepare_pill_crops.py만 이동한 상태입니다.

검증: 20개 Python AST 파싱, 6개 CSV 파싱 통과. 전체 실행, GPU 학습, 원본 해시 검증은 하지 않았습니다. [데이터 카드](../../datasets/DATA-V3-AUG150/README.md)를 참고하세요.
