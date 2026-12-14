# PBE

MIMIC-CXR 영상과 판독문에서 세부 문장 정보와 14개 소견의 상태 조합을 함께 학습하는 연구 코드.

## 학습 구조

- Stage 1: 고정된 CLEAR 문장 벡터를 변환하고, 소견별 문장 집계와 공유 classifier chain으로 14개 소견의 4상태를 학습한다. 문장 벡터 복원 손실을 함께 사용한다.
- Stage 2: 고정된 Stage 1 판독문 표현에 영상 표현을 맞춘다. 표현 정렬 MSE, 판독문 문장 벡터 복원 MSE, 소견 조합 NLL을 사용한다.

`code/stage1_best.py`는 256차원, dropout 0.2 설정이다. `code/STAGE2_TEMP.py`는 `ckpt/stage1_best.pt`를 사용한다. `results/`에는 집계 지표와 그래프를 보관한다.

## 로컬 데이터 배치

모든 프로젝트 경로는 스크립트 위치에서 계산한 프로젝트 루트를 기준으로 해석한다.

```text
data/
  mimic-cxr-jpg-2.1.0-archives/  # p10-jxl.parquet ~ p19-jxl.parquet
  mimic_cxr_study_metadata/
    studies.parquet
    evaluation_labels.parquet
cache/
  clear_text/                  # inputs.pt, sentences.npy 등
  clear_images_448/            # 전처리된 영상 캐시
ckpt/
  CLEAR/best_model.pt
  stage1_best.pt
third_party/
  CLEAR/
  dinov2/
```

`studies.parquet`의 `images[].parquet_path`는 `data/mimic-cxr-jpg-2.1.0-archives/p10-jxl.parquet` 형태의 상대경로다. 데이터 스키마는 `data/mimic_cxr_study_metadata/schema.txt`에 있다. 외부 드라이브의 영상은 위 데이터 디렉터리에 로컬 junction 또는 symbolic link로 연결할 수 있다.

원본 영상·판독문·개별 라벨, 임베딩 캐시, 가중치는 로컬에서 준비한다. Git에는 코드, 스키마, 집계 결과를 포함한다.

## 실행 환경

CUDA 지원 PyTorch와 NumPy, pandas, PyArrow, Pillow, imagecodecs, matplotlib가 필요하다. CLEAR와 DINOv2의 의존성은 각 저장소의 설치 안내를 따른다.

```sh
git clone https://github.com/peterhan91/CLEAR.git third_party/CLEAR
git clone https://github.com/facebookresearch/dinov2.git third_party/dinov2
python code/stage1_best.py
python code/STAGE2_TEMP.py
```

학습에는 위 로컬 데이터와 캐시 및 가중치가 필요하다. `code/cache_stage2_images.py`는 원본 영상에서 448×448 캐시를 생성한다. Stage 1 문장 캐시 준비는 기존 로컬 산출물을 사용한다.
