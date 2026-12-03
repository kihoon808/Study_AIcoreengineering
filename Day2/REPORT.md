# Day2. 딥러닝 기초 실습 및 Bike Sharing 수요 예측 기술 보고서

---

## 1. 실습 개요 및 출제자 의도

본 보고서는 Notion Day2 커리큘럼에 따라 **인공신경망의 수학적 원리(NumPy)** 에서 출발해 **PyTorch 모듈형 학습 파이프라인**, 그리고 **실제 Bike Sharing 데이터셋 적용 및 Day1 머신러닝 모델과의 공정 비교**까지 수행한 실험 결과를 정리한 문서입니다.

### 핵심 구현 및 검증 원칙
1. **원리에서 프레임워크로의 단계적 이해**: NumPy로 순전파·역전파·경사하강법을 직접 행렬 연산으로 구현한 뒤, PyTorch의 `Dataset`, `DataLoader`, `nn.Module`, `loss.backward()`, `optimizer.step()`으로 대응시켜 학습 구조를 체득합니다.
2. **데이터 누수(Data Leakage) 차단**: 모든 실험에서 표준화 통계량과 인코더를 Train 데이터에만 `fit`하고 Validation/Test에는 `transform`만 적용했으며, Bike Sharing의 `casual`, `registered` 등 사후 집계 변수를 배제했습니다.
3. **Validation 기반 모델 선택 및 Early Stopping**: 구조·옵티마이저·정규화 선택은 Validation 손실을 기준으로 수행하고, Test 세트는 최종 성능 평가용으로만 1회 사용했습니다.
4. **동일 조건 ML vs DL 공정 비교**: Day1과 완전히 동일한 날짜 분할 경계(`Fit` 11,083행 / `Val` 2,808행 / `Test` 3,488행) 및 전처리 조건 위에서 트리 기반 머신러닝과 PyTorch MLP를 정량 비교했습니다.

---

## 2. [실습1] NumPy 기반 인공신경망 구현 결과

비선형 함수 `y = 0.5 * x^2 + 2 * x + 1 + noise` 데이터에 대해 프레임워크 없이 ReLU 은닉층과 MSE 손실의 역전파를 직접 구현했습니다([01_numpy_neural_network/main.py](01_numpy_neural_network/main.py)).

### 2-1. 기본 모델 학습 결과 (`HIDDEN_DIM = 8`, `EPOCHS = 3000`, `LR = 0.01`)
- **Train MSE**: `0.038465`
- **Test MSE**: `0.042665`

| 학습 손실 곡선 | Test 예측 결과 |
| :---: | :---: |
| ![NumPy Loss](01_numpy_neural_network/outputs/figures/training_loss.png) | ![NumPy Pred](01_numpy_neural_network/outputs/figures/prediction_result.png) |

### 2-2. 학습률 및 은닉층 크기 추가 실험 (`experiment.py`, 300샘플, 표준화 + He 초기화)

| 실험명 | 은닉층 구성 | 학습률(LR) | Validation MAE | Validation RMSE |
| :--- | :---: | :---: | :---: | :---: |
| `LR_0.05_32x16` | `(32, 16)` | `0.05` | **0.1632** | **0.2068** |
| `Arch_64x32_LR_0.01` | `(64, 32)` | `0.01` | 0.1693 | 0.2101 |
| `LR_0.01_32x16` | `(32, 16)` | `0.01` | 0.1669 | 0.2109 |
| `LR_0.001_32x16` | `(32, 16)` | `0.001` | 0.1824 | 0.2245 |
| `Arch_8_LR_0.01` | `(8,)` | `0.01` | 0.1881 | 0.2303 |

![NumPy Ablation](01_numpy_neural_network/outputs/figures/numpy_ablation_comparison.png)

- 단일 은닉층 `(8,)`보다 2층 구조 `(32, 16)`, `(64, 32)`가 비선형 곡선을 더 정밀하게 근사했습니다.
- 표준화된 입력/타깃 환경에서는 `LR = 0.001`의 수렴이 느린 반면 `LR = 0.05`가 3000 Epoch 내 가장 낮은 오차에 도달했습니다.

---

## 3. [실습2] PyTorch 회귀 모델 및 하이퍼파라미터 실험 결과

동일 계열 비선형 데이터(`N_SAMPLES = 1000`, `Train 600 / Val 200 / Test 200`)에서 모듈형 PyTorch 파이프라인을 구축하고 3가지 비교 실험을 수행했습니다([02_pytorch_regression](02_pytorch_regression)).

### 3-1. 기본 모델(`64 -> 32`, `Adam lr=0.001`, `Patience=30`) 결과
- Early Stopping 발생: **Epoch 84** (Best Epoch: **54**, Best Validation MSE: `0.007320`)
- Test 평가(원래 Y 단위 복원): **MAE `0.1657`**, **RMSE `0.2069`**, **R2 `0.9932`**

| 학습 곡선 | Test 실제값 vs 예측값 |
| :---: | :---: |
| ![PyTorch History](02_pytorch_regression/outputs/figures/training_history.png) | ![PyTorch Pred](02_pytorch_regression/outputs/figures/prediction_result.png) |

### 3-2. Part 2-2: 은닉층 구조 비교 (`experiment.py`)

| 모델 | 은닉층 구성 | Best Validation MSE | Best Epoch | 비고 |
| :--- | :---: | :---: | :---: | :--- |
| `Model_A` | `[32]` | 0.007458 | 283 | 단순 모델, 수렴에 많은 Epoch 소요 |
| **`Model_B`** | **`[64, 32]`** | **0.007320** | **54** | **Validation 최저 손실로 최적 선정** |
| `Model_C` | `[128, 64]` | 0.007410 | 25 | 빠른 수렴, 용량 대비 추가 이득 없음 |
| `Model_D` | `[128, 64, 32]` | 0.007348 | 70 | 3층 구조, `Model_B`와 유사 |

### 3-3. Part 2-3: Optimizer 및 Learning Rate 비교 (`optimizer_experiment.py`)

| 순위 | 실험명 | Optimizer | Learning Rate | Best Validation MSE | Best Epoch |
| :---: | :--- | :---: | :---: | :---: | :---: |
| **1** | **`Adam_001`** | **Adam** | **0.001** | **0.007320** | **54** |
| 2 | `Adam_01` | Adam | 0.01 | 0.007352 | 79 |
| 3 | `Adam_0001` | Adam | 0.0001 | 0.007374 | 221 |
| 4 | `SGD_01` | SGD | 0.01 | 0.007570 | 168 |
| 5 | `SGD_001` | SGD | 0.001 | 0.008938 | 500 |

- **관찰**: `Adam(0.001)`이 54 Epoch 만에 가장 안정적으로 수렴했으며, `SGD(0.001)`는 500 Epoch까지도 충분히 수렴하지 못해 모멘텀/적응형 학습률의 효율 차이를 명확히 확인했습니다.

### 3-4. Part 2-4: 정규화(Dropout vs Weight Decay) 비교 (`regularization_experiment.py`)

| 순위 | 실험명 | Dropout | Weight Decay | Best Validation MSE | Best Epoch |
| :---: | :--- | :---: | :---: | :---: | :---: |
| **1** | **`Weight_Decay`** | **0.0** | **0.0001** | **0.007298** | **66** |
| 2 | `Baseline` | 0.0 | 0.0 | 0.007320 | 54 |
| 3 | `Dropout_01` | 0.1 | 0.0 | 0.007439 | 73 |
| 4 | `Combined` | 0.1 | 0.0001 | 0.007490 | 33 |
| 5 | `Dropout_02` | 0.2 | 0.0 | 0.007569 | 114 |

| 아키텍처 비교 | 옵티마이저 비교 | 정규화 비교 |
| :---: | :---: | :---: |
| ![Arch](02_pytorch_regression/outputs/figures/architecture_comparison.png) | ![Opt](02_pytorch_regression/outputs/figures/optimizer_comparison.png) | ![Reg](02_pytorch_regression/outputs/figures/regularization_comparison.png) |

- 1차원 단순 비선형 회귀 문제에서는 `Dropout` 적용 시 오히려 뉴런 정보 손실로 손실이 높아졌으며, 약한 L2 정규화(`Weight Decay 0.0001`)가 가장 좋은 일반화 성능을 보였습니다.

---

## 4. [실습3] Bike Sharing 딥러닝 적용 및 ML vs DL 공정 비교

### 4-1. Notion Baseline 파이프라인 결과 (`03_bike_sharing_deep_learning/main.py`)
- **분할 방식**: 고유 날짜 60% / 20% / 20% (`Train 10,389행` / `Val 3,502행` / `Test 3,488행`)
- **전처리**: 수치형 표준화 + 범주형 8개(`hr`, `mnth` 포함) 전체 One-Hot Encoding -> **입력 60차원**
- **모델 및 학습**: `BikeSharingMLP(60 -> 128 -> 64 -> 1)`, GPU(`cuda`, RTX 4080) 학습, Epoch 57 Early Stopping (Best Epoch 37)
- **Test 성능**: **MAE `51.57`**, **RMSE `74.32`**, **RMSLE `0.5720`**, **R2 `0.8864`**

| Baseline 학습 곡선 | Baseline Test 실제값 vs 예측값 |
| :---: | :---: |
| ![Bike Base Hist](03_bike_sharing_deep_learning/outputs/figures/pytorch_mlp_training_history.png) | ![Bike Base Pred](03_bike_sharing_deep_learning/outputs/figures/pytorch_mlp_predictions.png) |

### 4-2. Day1 동일 분할(Cyclical 28차원) 기반 은닉층 및 타깃 변환 비교 (`compare_ml_vs_dl.py`)
Day1과 완전히 동일한 분할(`Fit 11,083행`, `Val 2,808행`, `Test 3,488행`)과 Cyclical 삼각함수 전처리(28차원) 위에서 은닉층 4종(`A`, `B`, `C`, `D`)과 Dropout, `log1p` 타깃 변환을 비교했습니다.

| 모델명 | 은닉층 | Dropout | 타깃 스케일 | Best Epoch | Val MAE | Val RMSE | Val RMSLE | Val R2 | 학습시간(초) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`MLP_D_64_32_16 (Std)`** | `[64, 32, 16]` | 0.0 | StandardScaler | 24 | 46.29 | **66.14** | 0.5437 | **0.9068** | 13.85 |
| `MLP_C_128_64 (Std)` | `[128, 64]` | 0.0 | StandardScaler | 51 | 45.40 | 66.39 | 0.6336 | 0.9061 | 25.28 |
| `MLP_C_Dropout01 (Std)` | `[128, 64]` | 0.1 | StandardScaler | 54 | **44.97** | 67.12 | 0.4482 | 0.9040 | 22.85 |
| `MLP_B_64_32 (Std)` | `[64, 32]` | 0.0 | StandardScaler | 53 | 45.46 | 67.88 | 0.5043 | 0.9018 | 37.17 |
| `MLP_A_32 (Std)` | `[32]` | 0.0 | StandardScaler | 150 | 59.56 | 79.61 | 0.7672 | 0.8650 | 95.01 |
| `MLP_C_128_64 (Log1p)` | `[128, 64]` | 0.0 | `log1p` | 58 | 70.95 | 105.88 | **0.3921** | 0.7611 | 22.76 |

![DL Architecture Comparison](03_bike_sharing_deep_learning/outputs/figures/dl_architecture_comparison.png)

- **은닉층 용량의 영향**: 1층 32뉴런(`MLP_A`)은 표현력이 부족해 `RMSE 79.61`에 그쳤으나, 2-3층 구조(`B`, `C`, `D`)로 확장하자 `RMSE 66.14-67.88`, `R2 > 0.90`으로 성능이 크게 향상되었습니다.
- **타깃 변환 트레이드오프**: `log1p` 변환 모델은 **RMSLE(`0.3921`)** 에서 압도적 최강이었으나, 고수요 구간 오차가 `expm1` 역변환 시 증폭되어 **RMSE(`105.88`)** 가 악화되었습니다. 반대로 `StandardScaler` 모델은 RMSE는 낮지만 저수요 구간의 상대 오차(RMSLE `0.54-0.63`)가 컸습니다.

### 4-3. Day1 머신러닝 vs Day2 딥러닝 일대일 공정 비교 (Validation & Test)

#### (1) Validation 세트 비교 (동일 Fit 11,083행 학습 -> Val 2,808행 평가)
| 순위 | 모델 | 계열 | MAE | RMSE | RMSLE | R2 | 학습시간(초) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | **Hist Gradient Boosting** | **ML** | **38.97** | **61.21** | **0.2916** | **0.9202** | **1.23** |
| 2 | `MLP_D_64_32_16 (Std)` | DL | 46.29 | 66.14 | 0.5437 | 0.9068 | 13.85 |
| 3 | `MLP_C_128_64 (Std)` | DL | 45.40 | 66.39 | 0.6336 | 0.9061 | 25.28 |
| 4 | `Random Forest` | ML | 51.10 | 77.61 | 0.3524 | 0.8717 | 0.74 |
| 5 | `MLP_A_32 (Std)` | DL | 59.56 | 79.61 | 0.7672 | 0.8650 | 95.01 |
| 6 | `Ridge Regression` | ML | 165.25 | 249.89 | 0.9169 | -0.3305 | 0.05 |

#### (2) 최종 Test 세트 비교 (2012-08-07에서 2012-12-31, 3,488행)
| 순위 | 모델 | 계열 | Test MAE | Test RMSE | Test RMSLE | Test R2 | 학습시간(초) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | **`Hist Gradient Boosting (Dev)`** | **ML** | **44.87** | **69.61** | **0.3722** | **0.9003** | **1.34** |
| 2 | `MLP_D_64_32_16 (Std) (Fit)` | DL | 51.84 | 79.37 | 0.5505 | 0.8704 | - |
| 3 | `PyTorch MLP Best (Dev, Std)` | DL | 55.00 | 82.59 | 0.5961 | 0.8597 | 14.07 |
| 4 | `Random Forest (Dev)` | ML | 54.22 | 82.75 | 0.4148 | 0.8592 | 0.74 |
| 5 | `PyTorch MLP Best (Dev, Log1p)` | DL | 54.58 | 83.89 | 0.3908 | 0.8552 | 20.93 |

*(참고: Notion Baseline `main.py`의 One-Hot 60차원 + 60/20/20 분할에서는 `PyTorch MLP`가 Test RMSE `74.32`, R2 `0.8864`를 기록해 Cyclical 28차원보다 60차원 원핫인코딩이 MLP의 출퇴근 피크 분리에 유리할 수 있음을 시사했습니다.)*

| ML vs DL 성능 비교 | Test 첫 1주일 시계열 비교 | 잔차 및 예측 산점도 |
| :---: | :---: | :---: |
| ![ML vs DL](03_bike_sharing_deep_learning/outputs/figures/ml_vs_dl_comparison.png) | ![First Week](03_bike_sharing_deep_learning/outputs/figures/test_first_week_ml_vs_dl.png) | ![Residuals](03_bike_sharing_deep_learning/outputs/figures/residuals_ml_vs_dl.png) |

---

## 5. 최종 결론 및 모델 선정

1. **최종 선정 모델**: **Hist Gradient Boosting** (Day1 모델)
   - 동일 Test 세트에서 **RMSE `69.61`**, **MAE `44.87`**, **RMSLE `0.3722`**, **R2 `0.9003`** 으로 모든 딥러닝 MLP 실험군을 앞섰으며, 학습 시간도 **1.34초**로 PyTorch MLP(13-37초) 대비 10배 이상 빠릅니다.
2. **딥러닝 MLP의 의의와 한계**:
   - PyTorch MLP는 Validation 기준 `Random Forest`(`RMSE 77.61`)를 크게 앞서는 `RMSE 66.14`를 달성해 비선형 패턴 학습 능력을 입증했으나, 1.7만 건 규모의 정형 테이블 데이터에서는 직교 분할 기반 트리 부스팅 모델의 성능과 효율을 넘기 어려웠습니다.
   - 따라서 본 데이터셋에는 **Hist Gradient Boosting**을 최적 모델로 채택하고, 딥러닝 모델은 향후 대용량 비정형(텍스트/이미지) 또는 다변량 시계열 시퀀스 문제에서 활용하는 전략이 합리적입니다.
