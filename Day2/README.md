# Day2. 딥러닝 기초 실습 및 Bike Sharing 수요 예측 확장

Notion Day2 가이드라인에 따라 **NumPy 신경망 직접 구현**, **PyTorch 회귀 및 하이퍼파라미터 실험**, **Bike Sharing 실제 데이터 딥러닝 적용 및 Day1 머신러닝 모델과의 공정 비교**를 단계별로 구현한 프로젝트입니다.

---

## 1. 디렉터리 구조

```text
Day2/
├── README.md                              # Day2 전체 개요 및 실행 가이드
├── REPORT.md                              # Day2 실험 결과 기술 보고서
├── DISCUSSION.md                          # 기초 개념부터 ML vs DL 비교까지 토론용 설명서
├── notebooks/                             # 강의 원본 참고 노트북 3종
│   ├── 01_numpy_neural_network.ipynb
│   ├── 02_pytorch_regression.ipynb
│   └── 03_bike_sharing_pytorch_baseline.ipynb
├── 01_numpy_neural_network/               # [실습1] NumPy 인공신경망 직접 구현
│   ├── config.py
│   ├── main.py                            # 기본 1-은닉층(8뉴런) 학습 및 시각화
│   ├── experiment.py                      # 학습률/은닉층 비교 실험
│   └── src/
├── 02_pytorch_regression/                 # [실습2] PyTorch 회귀 모델 및 비교 실험
│   ├── config.py
│   ├── main.py                            # 기본 64->32 MLP 학습/평가
│   ├── experiment.py                      # 아키텍처(32, 64->32, 128->64, 128->64->32) 비교
│   ├── optimizer_experiment.py            # Adam vs SGD 및 Learning Rate 비교
│   ├── regularization_experiment.py       # Dropout vs Weight Decay 비교
│   └── src/
└── 03_bike_sharing_deep_learning/         # [실습3] 실제 Bike Sharing 딥러닝 적용
    ├── config.py
    ├── main.py                            # Notion Baseline (60/20/20, One-Hot 60차원)
    ├── compare_ml_vs_dl.py                # Day1 동일 분할 기준 아키텍처 및 ML vs DL 공정 비교
    ├── data/hour.csv
    └── src/
```

---

## 2. 실행 방법

루트 폴더(`c:\Projects\Study`)의 `.venv` 가상환경(Python 3.12 + PyTorch CUDA 12.8 포함)을 사용해 각 실습 폴더로 이동한 뒤 실행합니다.

### [실습1] NumPy 인공신경망
```powershell
cd Day2\01_numpy_neural_network
..\..\.venv\Scripts\python.exe main.py
..\..\.venv\Scripts\python.exe experiment.py
```

### [실습2] PyTorch 회귀 모델 및 하이퍼파라미터 실험
```powershell
cd Day2\02_pytorch_regression
..\..\.venv\Scripts\python.exe main.py
..\..\.venv\Scripts\python.exe experiment.py
..\..\.venv\Scripts\python.exe optimizer_experiment.py
..\..\.venv\Scripts\python.exe regularization_experiment.py
```

### [실습3] Bike Sharing 딥러닝 Baseline 및 ML vs DL 비교
```powershell
cd Day2\03_bike_sharing_deep_learning
..\..\.venv\Scripts\python.exe main.py
..\..\.venv\Scripts\python.exe compare_ml_vs_dl.py
```

---

## 3. 문서 안내
- **실험 결과 요약**: [REPORT.md](REPORT.md)
- **기초 개념 및 토론 대비 가이드**: [DISCUSSION.md](DISCUSSION.md)
