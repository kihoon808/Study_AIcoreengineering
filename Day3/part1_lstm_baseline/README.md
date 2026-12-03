# NLP Part 1: LSTM Text Classification Baseline

공통 예시용 Baseline이며 개인 프로젝트 주제를 Text Classification으로 제한하지 않습니다.

## 데이터
CSV 파일에 `text`, `label` 컬럼을 준비합니다.

## 실행
```bash
pip install -r requirements.txt
python scripts/train.py --train data/raw/train.csv --valid data/raw/valid.csv
python scripts/evaluate.py --data data/raw/test.csv
python scripts/predict.py --text "분류할 문장"
```

## 흐름
텍스트 정제/토큰화 → Vocabulary/Token ID → Dataset/DataLoader/Padding
→ Embedding → LSTM → Linear 분류기 → 학습/평가/추론

기본 토크나이저는 공백 기준입니다. 한국어 형태소 분석 등은 데이터 특성에 맞게 교체하세요.
