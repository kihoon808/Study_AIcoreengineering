# Day3. NLP 실습 환경 및 한국어 감성 분류 프로젝트 (NSMC)

Notion `Day3. NLP 실습` 페이지와 스터디 논의 내용을 바탕으로, **공통 Part 1 LSTM Baseline 보존**과 **실제 한국어 공개 데이터셋(NSMC) 기반 비교 실험 프로젝트**를 함께 구성한 디렉터리입니다.

---

## 1. 디렉터리 구성

```text
Day3/
├── README.md                              # Day3 전체 안내, 데이터셋 소개, 실행 가이드
├── PROJECT_PLAN_TEMPLATE.md               # 개인별 프로젝트 계획서 공용 양식 및 채경민님 예시
├── PROJECT_PLAN.md                        # NSMC 한국어 영화 리뷰 감성 분류 프로젝트 계획서
├── REPORT.md                              # NSMC 토크나이저·배치·모델 비교 실험 기술 보고서
├── DISCUSSION.md                          # NLP 기초 개념부터 오분류·Part 2 연계까지 토론용 설명서
├── part1_lstm_baseline/                   # [Part 1] 강의 공통 LSTM Text Classification Baseline
│   ├── README.md
│   ├── configs/default.yaml
│   ├── data/raw/sample_*.csv              # 동작 검증용 샘플 데이터
│   ├── notebooks/nlp_part1_lstm_baseline.ipynb
│   ├── scripts/{train.py,evaluate.py,predict.py}
│   └── src/{data.py,model.py,engine.py}
└── nsmc_sentiment_project/                # [개인 실습] NSMC 한국어 감성 분류 확장 프로젝트
    ├── configs/default.yaml
    ├── scripts/
    │   ├── prepare_data.py                # NSMC 다운로드, 정제, EDA 차트, Stratified Split
    │   ├── run_experiments.py             # 토크나이저 / Batch Size / BiLSTM 비교 및 오분류 분석
    │   └── predict.py                     # 학습된 체크포인트 기반 단일 문장 추론
    ├── src/
    │   ├── tokenizer.py                   # whitespace / char_bigram / kiwi_morph 비교 모듈
    │   ├── data.py                        # Train 전용 Vocab, OOV 측정, Dataset, FastSequenceLoader
    │   ├── model.py                       # LSTM / BiLSTM 분류기 (pack_padded_sequence)
    │   └── engine.py                      # 샘플 가중 Loss, GPU 메모리 추적, Early Stopping
    ├── tests/
    │   └── test_pipeline.py               # 토크나이저, Vocab 누수 방지, 모델 Shape 단위 테스트
    └── outputs/
        ├── figures/                       # EDA, 토크나이저, 배치, 학습곡선, Confusion Matrix PNG
        └── results/                       # 실험 결과 비교 CSV 및 대표 오분류 사례 CSV
```

---

## 2. 선정 데이터셋 및 실습 결과 요약

### 데이터셋: NSMC (Naver Sentiment Movie Corpus)
- **출처**: [e9t/nsmc](https://github.com/e9t/nsmc) (`ratings_train.txt` 150,000건 / `ratings_test.txt` 50,000건)
- **정제 및 분할 결과**:
  - Train 결측(`5`건) 및 중복(`3,813`건) 제거 후 `146,182`건을 80:20 계층적 분할 -> **`Train 116,945건` / `Valid 29,237건`** (긍정 비율 `0.4983`)
  - Test 결측(`3`건) 제거 -> **`Test 49,997건`** (긍정 비율 `0.5035`)

### 주요 실험 결과 하이라이트 (RTX 4080 Laptop GPU)
1. **토크나이저 개선 효과** (`LSTM hidden=128, BS=32`):
   - 공백 `split()` Baseline: Test OOV **`36.52%`** -> Test Accuracy **`0.7811`**, Macro F1 **`0.7811`**
   - 음절+바이그램(`char_bigram`): Test OOV **`2.24%`** -> Test Accuracy **`0.8568`**, Macro F1 **`0.8568`**
   - Kiwi 형태소 분석(`kiwi_morph`): Test OOV **`1.61%`** -> Test Accuracy **`0.8714`**, Macro F1 **`0.8713`** (+9.03%p 상승)
2. **Batch Size 비교** (`kiwi_morph`, `16` vs `32` vs `64`):
   - `BS=16`: Epoch당 `115.51s`, GPU `76.7 MB`, Test F1 `0.8704`
   - `BS=32`: Epoch당 `72.15s`, GPU `79.8 MB`, Test F1 **`0.8713`** (속도-성능 균형 최적)
   - `BS=64`: Epoch당 `51.99s`, GPU `85.6 MB`, Test F1 `0.8702`
3. **BiLSTM 및 정규화 실험**:
   - `exp8_kiwi_bilstm_2layer_drop03` (2층 BiLSTM, Dropout 0.3)이 **Validation Macro F1 `0.8784`**, Test Loss **`0.3138`**, Test Accuracy **`0.8751`**, Test Macro F1 **`0.8751`** 로 검증·평가 모두 1위를 기록하며 최적 모델로 선정되었습니다.
   - 1층 BiLSTM에 Dropout `0.4`를 적용한 `exp7_kiwi_bilstm_drop04` 역시 Test Accuracy **`0.8745`** 로 높은 일반화 성능을 확인했습니다.

---

## 3. 환경 세팅 및 실행 방법

루트 폴더(`c:\Projects\Study\.venv`)의 Python 3.12 가상환경(`torch 2.11.0+cu128`, `kiwipiepy 0.25.1`, `pandas`, `scikit-learn`, `PyYAML` 등)을 사용합니다.

### 3-1. 공통 Part 1 Baseline 스모크 테스트
```powershell
cd Day3\part1_lstm_baseline
..\..\.venv\Scripts\python.exe scripts/train.py --train data/raw/sample_train.csv --valid data/raw/sample_valid.csv
..\..\.venv\Scripts\python.exe scripts/evaluate.py --data data/raw/sample_test.csv
..\..\.venv\Scripts\python.exe scripts/predict.py --text "오늘 정말 행복하고 기분이 좋다"
```

### 3-2. NSMC 개인 프로젝트 전체 실행
```powershell
# 1. 데이터 다운로드, 정제, EDA 시각화 및 Train/Valid/Test 분할
.\.venv\Scripts\python.exe Day3\nsmc_sentiment_project\scripts\prepare_data.py

# 2. 파이프라인 단위 테스트 (6개 테스트)
.\.venv\Scripts\python.exe -m unittest discover -s Day3\nsmc_sentiment_project\tests -v

# 3. 전체 비교 실험 일괄 실행 (토크나이저 / Batch Size / BiLSTM / Error Analysis)
.\.venv\Scripts\python.exe -u Day3\nsmc_sentiment_project\scripts\run_experiments.py

# 4. 단일 문장 감성 추론
.\.venv\Scripts\python.exe Day3\nsmc_sentiment_project\scripts\predict.py --text "스토리도 탄탄하고 배우들 연기가 미쳤네요"
```

---

## 4. 문서 안내

- **프로젝트 계획서**: [PROJECT_PLAN.md](PROJECT_PLAN.md)
- **실험 결과 기술 보고서**: [REPORT.md](REPORT.md)
- **기초 개념 및 팀원 발표·토론 가이드**: [DISCUSSION.md](DISCUSSION.md)
- **계획서 공용 양식 및 채경민님 참고 예시**: [PROJECT_PLAN_TEMPLATE.md](PROJECT_PLAN_TEMPLATE.md)
- **Day3 NLP 실습 Notion**: https://victorious-phlox-01e.notion.site/Day3-NLP-429cd3769dbc80248991d5f374359593
- **Part 1 Baseline Code 페이지**: https://victorious-phlox-01e.notion.site/Part-1-Baseline-Code-429cd3769dbc8016ad3cc9d2a80d7b37
