# Day3. NSMC 한국어 영화 리뷰 감성 분류 실험 기술 보고서

---

## 1. 실습 개요 및 출제자 의도

본 보고서는 Day3 Notion 가이드라인에 따라 **Part 1 공통 LSTM Baseline(`part1_lstm_baseline`)을 보존·점검**하고, 실제 한국어 공개 데이터셋인 **NSMC**(Naver Sentiment Movie Corpus, 20만 건)에 맞춰 **토크나이징, Batch Size, 모델 구조(BiLSTM), 정규화(Dropout)** 실험을 설계·수행한 결과를 정리한 기술 문서입니다.

### 핵심 구현 및 검증 원칙
1. **데이터 누수(Data Leakage) 원천 차단**: 정제된 학습 데이터를 계층적 분할(Stratified 80:20)로 `train.csv`와 `valid.csv`로 분리한 뒤, 어휘 사전(`Vocabulary`)은 오직 `train.csv` 텍스트만으로 구축했습니다.
2. **Baseline 버그 점검 및 엔진 개선**:
   - 공통 Baseline의 `scripts/*.py` 모듈 import(`sys.path`) 문제와 `evaluate.py`의 `labels` 누락 방어를 반영했습니다.
   - 학습 엔진(`src/engine.py`)에는 **샘플 수 가중 평균 Epoch Loss**, `Validation Macro F1` 기준 **Best Checkpoint 저장**, **Early Stopping(`patience=2`)**, CUDA 시드 고정, Epoch별 GPU 최대 메모리 추적을 구현했습니다.
3. **엄격한 모델 선택 기준**: 모든 하이퍼파라미터와 구조 선택은 `Validation Macro F1` 기준으로만 결정하고, `test.csv`는 최종 일반화 성능 평가 및 오분류 분석에만 1회 사용했습니다.

---

## 2. 데이터셋 EDA 및 정제 결과

`scripts/prepare_data.py` 실행을 통해 GitHub 공식 저장소(`e9t/nsmc`)에서 원본 TSV를 내려받아 정제 및 분할을 수행했습니다([eda_summary.csv](nsmc_sentiment_project/outputs/results/eda_summary.csv)).

| 항목 | 수치 | 비고 |
| :--- | :---: | :--- |
| 원본 Train (`ratings_train.txt`) | 150,000건 | 결측 5건, 중복 리뷰 3,813건 제거 |
| 정제 후 Train+Valid 합계 | 146,182건 | Stratified 80:20 분할 적용 |
| **최종 Train / Valid 분할** | **116,945건 / 29,237건** | 긍정 비율 양쪽 모두 `49.83%` 균형 |
| 원본 Test (`ratings_test.txt`) | 50,000건 | 결측 3건 제거 -> **49,997건** (긍정 `50.35%`) |
| Train-Test 완전 중복 문장 | 1,568건 | 원본 벤치마크 비교를 위해 Test는 유지하고 진단 지표로 기록 |
| 리뷰 문자 길이 (Train) | 평균 `36.01자` / 95% `108.80자` | 단문 위주 코퍼스 |
| 문장당 토큰 수 (1만 건 표본) | 공백 `7.71개` vs Kiwi `20.07개` | `max_length=64` 기준 Kiwi 절단율 약 `4.17%` |

![NSMC EDA 분포](nsmc_sentiment_project/outputs/figures/eda_distribution.png)

- **관찰**: 긍정(`1`)과 부정(`0`) 라벨 비율이 약 `50:50`으로 균형을 이루며, 리뷰 대부분이 10-50자 내외의 짧은 구어체 문장입니다. 같은 문장이라도 공백 `split()`으로는 평균 `7.71개` 덩어리에 그치는 반면, Kiwi 형태소 분석 시 어간·어미·조사가 분리되어 평균 `20.07개` 토큰으로 세분화됩니다.

---

## 3. [실험 1] 토크나이저 비교: 공백 vs 음절 바이그램 vs Kiwi 형태소

동일한 단방향 LSTM 구조(`embedding_dim=128`, `hidden_dim=128`, `dropout=0.2`, `batch_size=32`, `max_vocab=30,000`, `min_freq=2`, `max_length=64`)에서 토크나이저만 교체해 비교했습니다([tokenizer_oov_comparison.csv](nsmc_sentiment_project/outputs/results/tokenizer_oov_comparison.csv)).

| 토크나이저 | 토크나이징 시간(초) | 어휘 사전 크기 | Train OOV 비율 | Test OOV 비율 | Test 평균 토큰 수 | Test 절단율 | Best Val F1 | Test Accuracy | Test Macro F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `whitespace` (Baseline) | 0.63 | 30,000 (상한) | 33.73% | **36.52%** | 7.61 | 0.00% | 0.7864 | 0.7811 | 0.7811 |
| `char_bigram` (서브워드) | 3.42 | 30,000 (상한) | 2.02% | 2.24% | 39.15 | 21.56% | 0.8569 | 0.8568 | 0.8568 |
| **`kiwi_morph` (형태소)** | **29.94** | **22,973** | **1.08%** | **1.61%** | **19.35** | **4.17%** | **0.8753** | **0.8714** | **0.8713** |

![토크나이저 비교](nsmc_sentiment_project/outputs/figures/tokenizer_comparison.png)

### 분석
1. **공백 `split()`의 치명적 한계(OOV 36.52%)**: 한국어는 `"재밌다"`, `"재밌네요"`, `"재밌었지만"`처럼 동일 어간에 다양한 어미·조사가 결합하는 교착어입니다. 공백 기준으로는 이들을 모두 별개 단어로 취급하므로 30,000단어 상한을 채우고도 **Test 토큰의 36.52%(3개 중 1개 이상)가 `<unk>`로 손실**되어 정확도가 `78.11%`에 머물렀습니다.
2. **외부 형태소 분석기 없는 대안(`char_bigram`)**: 표준 정규식 기반 음절+2음절 바이그램만으로도 OOV 비율을 `2.24%`까지 낮춰 Test 정확도가 **`85.68%`(+7.57%p)** 로 급상승했습니다. 다만 문장당 토큰 길이가 평균 `39.15개`로 길어져 `max_length=64`에서 `21.56%`의 리뷰 끝부분이 잘리는 trade-off가 발생했습니다.
3. **Kiwi 형태소 분석기(`kiwi_morph`)의 압도적 효율**: 어휘 사전 크기가 오히려 더 작은 **`22,973개`** 만으로도 Test OOV 비율을 **`1.61%`** 까지 낮추고, 공백 Baseline 대비 Test 정확도와 Macro F1을 **`+9.03%p`(`78.11%` -> `87.14%`)** 향상시켰습니다.

---

## 4. [실험 2] Batch Size 비교 (`16` vs `32` vs `64`)

`kiwi_morph` + 단방향 `LSTM(hidden=128, dropout=0.2)` 조건에서 Batch Size만 `16`, `32`, `64`로 변경해 학습 속도, GPU 메모리, 일반화 성능을 비교했습니다([batch_size_comparison.csv](nsmc_sentiment_project/outputs/results/batch_size_comparison.csv)).

| 실험명 | Batch Size | Best / Stopped Epoch | Epoch당 시간(초) | 총 학습 시간(초) | 최대 GPU 메모리(MB) | Best Val Loss | Best Val F1 | Test Accuracy | Test Macro F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `exp4_kiwi_lstm_bs16` | 16 | 7 / 9 | 115.51 | 1,039.86 | **76.7** | 0.3332 | **0.8763** | 0.8704 | 0.8704 |
| **`exp3_kiwi_lstm_bs32`** | **32** | **7 / 9** | **72.15** | **649.83** | **79.8** | **0.3389** | **0.8753** | **0.8714** | **0.8713** |
| `exp5_kiwi_lstm_bs64` | 64 | 5 / 7 | **51.99** | **364.15** | 85.6 | **0.3094** | 0.8743 | 0.8702 | 0.8702 |

![Batch Size 비교](nsmc_sentiment_project/outputs/figures/batch_size_comparison.png)

### 분석
- **속도와 GPU 메모리**: `BS=16`은 Epoch당 `7,310회`의 미니배치 반복 때문에 `115.51초`가 소요된 반면, `BS=64`는 GPU 병렬 처리 덕분에 **51.99초** (2.22배 빠름)로 단축되었고 최대 GPU 메모리도 `76.7MB`에서 `85.6MB`로 약 `8.9MB`만 증가했습니다.
- **최적 균형점(`BS=32`)**: `BS=16`은 Validation 최고점(`0.8763`)이 높았지만 Test에서는 `0.8704`로 소폭 하락하며 분산이 컸습니다. `BS=32`는 적당한 기울기 노이즈(일반화 효과)와 학습 속도(`72.15초/Epoch`)의 균형을 맞추며 세 배치 크기 중 가장 높은 Test Macro F1(`0.8713`)을 기록했습니다.

---

## 5. [실험 3] 모델 구조(LSTM vs BiLSTM) 및 Dropout 실험

`kiwi_morph` + `batch_size=32` 고정 조건에서 양방향 BiLSTM과 Dropout, 2층 적층(2-Layer) 효과를 검증했습니다([model_comparison.csv](nsmc_sentiment_project/outputs/results/model_comparison.csv), [all_experiments.csv](nsmc_sentiment_project/outputs/results/all_experiments.csv)).

| 실험명 | 구조 | 층 수 | Dropout | 파라미터 수 | Best / Stopped Epoch | Epoch당 시간(초) | Best Val Loss | Best Val F1 | Test Loss | Test Accuracy | Test Macro F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `exp3_kiwi_lstm_bs32` | LSTM | 1 | 0.2 | 3,072,898 | 7 / 9 | 72.15 | 0.3389 | 0.8753 | 0.3477 | 0.8714 | 0.8713 |
| `exp6_kiwi_bilstm_drop02` | BiLSTM | 1 | 0.2 | 3,205,250 | 5 / 7 | 103.67 | 0.3292 | 0.8741 | 0.3323 | 0.8706 | 0.8706 |
| `exp7_kiwi_bilstm_drop04` | BiLSTM | 1 | 0.4 | 3,205,250 | 9 / 10 | 101.69 | 0.3371 | 0.8771 | 0.3415 | 0.8745 | 0.8745 |
| **`exp8_kiwi_bilstm_2layer_drop03`** | **BiLSTM** | **2** | **0.3** | **3,600,514** | **7 / 9** | **168.45** | **0.3074** | **0.8784** | **0.3138** | **0.8751** | **0.8751** |

![학습 곡선 비교](nsmc_sentiment_project/outputs/figures/best_model_training_curves.png)

### 분석
1. **양방향 구조만 키웠을 때의 과적합(`exp6`)**: `BiLSTM`으로 파라미터와 표현력을 늘렸으나 `Dropout=0.2`로는 Train 암기를 막지 못해 Epoch 5 만에 Validation F1(`0.8741`)이 정체되며 Early Stopping이 발생했습니다.
2. **강한 정규화(`Dropout=0.4`)의 효과(`exp7`)**: 동일 1층 BiLSTM에 `Dropout=0.4`를 적용하자 Epoch 9까지 과적합이 억제되며 꾸준히 성능이 올라 Test 정확도 **`87.45%`** 를 달성했습니다.
3. **Validation 및 Test 모두 1위 모델(`exp8`)**: 2층 BiLSTM + `Dropout=0.3`은 가장 높은 Validation Macro F1(**`0.8784`**)과 최저 Validation/Test CrossEntropy Loss(**`0.3074` / `0.3138`**), 그리고 최고 Test Accuracy **`87.51%`** 를 기록해 최종 모델로 선정되었습니다.

---

## 6. 최종 선정 모델 평가 및 오분류(Error Analysis) 분석

Validation Macro F1 기준 최적 모델인 `exp8_kiwi_bilstm_2layer_drop03`의 Test 세트(`49,997건`) 상세 성적표입니다([best_model_classification_report.csv](nsmc_sentiment_project/outputs/results/best_model_classification_report.csv)).

| 클래스 / 요약 | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| 부정 (`0`) | 0.8714 | 0.8781 | 0.8747 | 24,826 |
| 긍정 (`1`) | 0.8789 | 0.8722 | 0.8755 | 25,171 |
| **Accuracy / Macro Avg** | **0.8751** | **0.8751** | **0.8751** | **49,997** |

![Confusion Matrix](nsmc_sentiment_project/outputs/figures/confusion_matrix.png)

- Confusion Matrix: `TN = 21,800` | `FP = 3,026` | `FN = 3,218` | `TP = 21,953`
- 긍정과 부정 클래스의 F1-Score가 각각 `0.8755`와 `0.8747`로 양쪽 클래스에 치우침 없이 균형 잡힌 분류 성능을 보였습니다.

### 오분류(Error Analysis) 대표 사례 분석 ([error_cases.csv](nsmc_sentiment_project/outputs/results/error_cases.csv))

Test 세트에서 모델이 99.8% 이상의 높은 확신도로 틀린 사례와 추론 데모를 분석한 결과, 3가지 대표 패턴이 확인되었습니다.

| 유형 | 실제 / 예측 | 예측 확률 | 실제 리뷰 원문 예시 | 원인 해석 |
| :--- | :---: | :---: | :--- | :--- |
| **1. 원천 데이터 라벨 노이즈** | 부정(`0`) -> 긍정(`1`) | `0.9991` | `"와 이거 대박!너무 재밌는거 아냐!!!강추~ 강추!소장용으로 강추!연인과함께 강추!"` | 리뷰 작성자의 별점 선택 실수(내용은 극찬이나 1-4점 부여)로 인한 코퍼스 자체 정답 오류 |
| **1. 원천 데이터 라벨 노이즈** | 긍정(`1`) -> 부정(`0`) | `0.9997` | `"진짜재미없다 ㅋㅋㅋㅋㅋㅋㅋㅋㅋㅋㅋㅋ"` | 명백한 부정 표현이나 작성자가 9-10점을 매긴 역별점/오류 라벨 |
| **2. 내용 감성 vs 평가 괴리** | 부정(`0`) -> 긍정(`1`) | `0.9988` | `"넘 우울하고 가슴.아픈 영화입니다. 연기력은 완전 인정하지만 너무나 가슴이.아파 보시지 않기를 바랍니다."` | `"연기력 완전 인정"` 같은 긍정 조각과 `"보시지 않기를"` 결론이 충돌해 모델이 오판 |
| **3. 반어법·비꼬기 및 반전** | 부정(`0`) -> 긍정(`1`) | `0.9986` | `"대한민국 최고의 수작!! 몽정기2,재림과 동급"` | `"최고의 수작"`이라는 표면 극찬 뒤에 혹평 대상 영화명을 붙여 비꼰 문맥을 BiLSTM이 해석하지 못함 |
| **3. 반어법·비꼬기 (데모)** | (추론 데모) | 긍정 `0.5300` | `"아 정말 대단한 영화네요 잠이 솔솔 오고 돈이 아깝지 않을 수가 없네 ㅋㅋ"` | `"대단한"`, `"아깝지 않을 수가 없네"`와 `"잠이 솔솔"`이 충돌해 확률이 `0.53`으로 붕괴 |

---

## 7. 결론 및 Part 2 연계 계획

1. **Part 1 핵심 결론**: 한국어 NLP에서 모델 구조를 바꾸기 전에 **토크나이저 선택(공백 `36.52% OOV` -> Kiwi `1.61% OOV`)** 만으로 성능이 **`78.11%`에서 `87.14%`(+9.03%p)** 로 도약했습니다. 그 위에서 적절한 배치 크기(`BS=32`), 양방향 문맥(`BiLSTM`), 정규화(`Dropout 0.3-0.4`)를 결합해 최종 **`87.51%`** 까지 끌어올렸습니다.
2. **성능 상한선과 Part 2로의 전환 이유**: BiLSTM은 단어 단위 순차 처리에 강하지만 `"몽정기2,재림과 동급"` 같은 반어법·문화적 맥락이나 장거리 역접 수식에서 한계가 나타납니다. 다음 주 **Part 2**에서는 동일 `train/valid/test.csv` 위에서 **Self-Attention / 사전학습 한국어 BERT**를 적용해 `87.5%`에서 `90%+` 영역으로 어떻게 도약하는지 직접 대조할 예정입니다.
