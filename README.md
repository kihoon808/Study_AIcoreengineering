# AI Core Engineering Study

AI Core Engineering 커리큘럼을 따라 **머신러닝**(Day1)에서 **딥러닝 기초 및 정형 데이터 적용**(Day2), 그리고 **자연어 처리**(Day3 NLP)까지 단계별로 구현하고 실험 결과를 문서화한 스터디 저장소입니다.

---

## 1. 주차별 프로젝트 구성

| 주차 | 주제 | 핵심 데이터셋 | 주요 산출물 |
| :--- | :--- | :--- | :--- |
| **Day 1** | 정형 데이터 회귀 머신러닝 파이프라인 | UCI Bike Sharing (`hour.csv`, 17,379행) | [Day1/README.md](Day1/README.md), [Day1/REPORT.md](Day1/REPORT.md), [Day1/DISCUSSION_GUIDE.md](Day1/DISCUSSION_GUIDE.md) |
| **Day 2** | NumPy 신경망 직접 구현, PyTorch 회귀, ML vs DL 공정 비교 | 2차 곡선 합성 데이터 & UCI Bike Sharing | [Day2/README.md](Day2/README.md), [Day2/REPORT.md](Day2/REPORT.md), [Day2/DISCUSSION.md](Day2/DISCUSSION.md) |
| **Day 3** | NLP 텍스트 분류 Baseline 및 한국어 감성 분석 실험 | **NSMC** (네이버 영화 리뷰 20만 건) | [Day3/README.md](Day3/README.md), [Day3/PROJECT_PLAN.md](Day3/PROJECT_PLAN.md), [Day3/REPORT.md](Day3/REPORT.md), [Day3/DISCUSSION.md](Day3/DISCUSSION.md) |

---

## 2. Day 3 프로젝트 및 데이터셋 요약

### 프로젝트 주제
- **한국어 영화 리뷰 감성 분류**: 네이버 영화 리뷰(**NSMC**)를 입력으로 받아 긍정(`1`)과 부정(`0`)을 분류하는 **Part 1 LSTM 기반 텍스트 분류** 프로젝트를 수행합니다.
- **실험 목표**:
  1. 강의에서 제공된 공통 Baseline([Day3/part1_lstm_baseline](Day3/part1_lstm_baseline))은 원본 그대로 보존해 동작 기준점으로 활용합니다.
  2. 실제 프로젝트 폴더(`Day3/nsmc_sentiment_project/`)에서 **공백 `split()` 토크나이저 vs 한국어 형태소 분석기(`kiwipiepy`)**, **Batch Size (`16` vs `32` vs `64`)**, **단방향 LSTM vs 양방향 BiLSTM**, **Dropout 및 Early Stopping** 효과를 정량 비교합니다.
  3. 한국어 텍스트 특유의 조사·어미 활용, 신조어, 띄어쓰기 오류, 반어법이 모델의 OOV 비율과 오분류에 미치는 영향을 분석해 팀원과 공유합니다.

### 사용 데이터셋: NSMC (Naver Sentiment Movie Corpus)
- **출처**: [e9t/nsmc GitHub 저장소](https://github.com/e9t/nsmc) (공개 데이터셋, 별도 인증 없이 TSV 다운로드 가능)
- **원본 규모**: 총 200,000건 (학습용 `ratings_train.txt` 150,000건 / 평가용 `ratings_test.txt` 50,000건)
- **컬럼 구조**: `id` (리뷰 ID), `document` (영화 리뷰 원문), `label` (`0`: 부정, `1`: 긍정)
- **전처리 및 분할 전략**:
  - 결측치(`NaN`/공백 문자열) 및 중복 리뷰를 제거합니다.
  - 데이터 누수 방지를 위해 Train 정제 데이터에서 계층적 분할(Stratified Split 80:20)로 `train.csv`와 `valid.csv`를 분리하고, Vocabulary는 오직 `train.csv` 텍스트만으로 구축합니다.

---

## 3. 공통 실행 환경 세팅

```powershell
# 1. 가상환경 생성 및 활성화 (Windows PowerShell)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. 의존성 설치 (PyTorch CUDA 환경은 로컬 GPU 사양에 맞게 설치)
pip install -r requirements.txt
```

각 주차별 상세 실행 명령과 실험 결과는 해당 디렉터리의 `README.md` 및 `REPORT.md`를 참고하세요.
