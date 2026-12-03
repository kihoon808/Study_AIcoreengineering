# Day3. NLP 실습 환경 및 한국어 감성 분류 프로젝트 (NSMC)

Notion `Day3. NLP 실습` 페이지와 스터디 논의 내용을 바탕으로, **공통 Part 1 LSTM Baseline 보존**과 **실제 한국어 공개 데이터셋(NSMC) 기반 비교 실험 프로젝트**를 함께 구성한 디렉터리입니다.

---

## 1. 디렉터리 구성

```text
Day3/
├── README.md                              # Day3 전체 안내, 데이터셋 소개, 실행 가이드
├── PROJECT_PLAN_TEMPLATE.md               # 개인별 프로젝트 계획서 공용 양식 및 채경민님 예시
├── PROJECT_PLAN.md                        # NSMC 한국어 영화 리뷰 감성 분류 프로젝트 계획서
├── REPORT.md                              # NSMC 토크나이저·배치·모델 비교 실험 기술 보고서 (실습 후 작성)
├── DISCUSSION.md                          # NLP 기초 개념 및 팀원 발표·토론 가이드 (실습 후 작성)
├── part1_lstm_baseline/                   # [Part 1] 강의 공통 LSTM Text Classification Baseline
│   ├── README.md
│   ├── configs/default.yaml
│   ├── data/raw/sample_*.csv              # 동작 검증용 샘플 데이터 (3행-10행)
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
    │   ├── data.py                        # Train 전용 Vocab, OOV 측정, Dataset/collate_batch
    │   ├── model.py                       # LSTM / BiLSTM 분류기 (pack_padded_sequence)
    │   └── engine.py                      # 샘플 가중 Loss, GPU 메모리 추적, Early Stopping
    ├── tests/
    │   └── test_pipeline.py               # 토크나이저, Vocab 누수 방지, 모델 Shape 단위 테스트
    └── outputs/                           # 실험 결과 CSV 및 시각화 PNG 저장소
```

---

## 2. 선정 데이터셋 및 실습 목표

### 데이터셋: NSMC (Naver Sentiment Movie Corpus)
- **출처**: [e9t/nsmc](https://github.com/e9t/nsmc) (`ratings_train.txt` 15만 건, `ratings_test.txt` 5만 건)
- **입력 / 타깃**: 한국어 영화 리뷰(`document`) -> 감성 이진 라벨(`0`: 부정, `1`: 긍정)
- **선정 이유**:
  - 별도 로그인·승인 없이 즉시 다운로드 가능하며, 학습 12만 / 검증 3만 / 평가 5만 규모의 대용량 실전 코퍼스를 제공합니다.
  - 강의 Baseline의 공백 `split()` 토크나이저가 한국어 교착어 특성(조사·어미 변화) 때문에 겪는 **OOV(`<unk>`) 문제**를 가장 명확한 수치로 증명할 수 있습니다.
  - 다음 주차 Part 2(Transformer / 한국어 BERT)와 동일 데이터셋에서 성능을 직관적으로 비교할 수 있습니다.

### 프로젝트 실험 과제
1. **공통 Baseline 동작 확인**: `part1_lstm_baseline`에서 `sample_*.csv`로 기본 파이프라인 동작을 검증합니다.
2. **토크나이저 개선 검증**: `whitespace`(공백 분리) vs `char_bigram`(음절+바이그램) vs `kiwi_morph`(Kiwi 형태소 분석)의 OOV 비율과 Test Accuracy / Macro F1 차이를 비교합니다.
3. **Batch Size 비교**: `16` vs `32` vs `64` 배치 크기에 따른 학습 속도, GPU 메모리 사용량, 검증 성능 안정성을 비교합니다.
4. **모델 구조 및 학습 안정화**: 단방향 LSTM vs 양방향 BiLSTM, Dropout 비율, 샘플 수 기반 Loss 평균, Early Stopping 효과를 실험하고 대표 오분류 문장(Error Analysis)을 정리합니다.

---

## 3. 환경 세팅 및 실행 방법

루트 폴더(`c:\Projects\Study\.venv`)의 Python 3.12 가상환경(`torch 2.11.0+cu128`, `pandas`, `scikit-learn`, `PyYAML`, `kiwipiepy` 등)을 사용합니다.

### 3-1. 공통 Part 1 Baseline 스모크 테스트
```powershell
cd Day3\part1_lstm_baseline
..\..\.venv\Scripts\python.exe scripts/train.py --train data/raw/sample_train.csv --valid data/raw/sample_valid.csv
..\..\.venv\Scripts\python.exe scripts/evaluate.py --data data/raw/sample_test.csv
..\..\.venv\Scripts\python.exe scripts/predict.py --text "오늘 정말 행복하고 기분이 좋다"
```

### 3-2. NSMC 개인 프로젝트 실습 실행 (구현 후)
```powershell
# 1. 데이터 다운로드, 정제, EDA 시각화 및 Train/Valid/Test 분할
.\.venv\Scripts\python.exe Day3\nsmc_sentiment_project\scripts\prepare_data.py

# 2. 파이프라인 단위 테스트
.\.venv\Scripts\python.exe -m unittest discover -s Day3\nsmc_sentiment_project\tests -v

# 3. 전체 비교 실험 일괄 실행 (토크나이저 / Batch Size / BiLSTM / Error Analysis)
.\.venv\Scripts\python.exe Day3\nsmc_sentiment_project\scripts\run_experiments.py

# 4. 단일 문장 감성 추론
.\.venv\Scripts\python.exe Day3\nsmc_sentiment_project\scripts\predict.py --text "스토리도 탄탄하고 배우들 연기가 미쳤네요"
```

---

## 4. 공통 Baseline 코드 점검 및 수정 이력

공유된 원본 Baseline 코드(`part1_lstm_baseline/scripts/`, `src/`) 검증 과정에서 아래 2가지 버그를 사전 수정했습니다.
1. **`scripts/*.py` 모듈 import 오류 수정**: `python scripts/train.py` 실행 시 `ModuleNotFoundError: No module named 'src'`가 발생해 실행 스크립트 상단에 프로젝트 루트를 `sys.path`에 추가했습니다.
2. **`scripts/evaluate.py` 클래스 불일치 방어**: `classification_report` 및 `confusion_matrix` 호출 시 일부 클래스가 누락되어도 오류가 나지 않도록 `labels=list(range(len(labels)))`를 명시했습니다.

---

## 5. 참고 문서 및 스터디 링크

- **프로젝트 계획서**: [PROJECT_PLAN.md](PROJECT_PLAN.md)
- **계획서 양식 및 채경민님 참고 예시**: [PROJECT_PLAN_TEMPLATE.md](PROJECT_PLAN_TEMPLATE.md)
- **Day3 NLP 실습 Notion**: https://victorious-phlox-01e.notion.site/Day3-NLP-429cd3769dbc80248991d5f374359593
- **Part 1 Baseline Code 페이지**: https://victorious-phlox-01e.notion.site/Part-1-Baseline-Code-429cd3769dbc8016ad3cc9d2a80d7b37
