from pathlib import Path

# 프로젝트 경로
PROJECT_DIR = Path(__file__).resolve().parent

DATA_DIR = PROJECT_DIR / "data"
OUTPUT_DIR = PROJECT_DIR / "outputs"
FIGURE_DIR = OUTPUT_DIR / "figures"

DATA_PATH = DATA_DIR / "sample_data.csv"

# 재현성
RANDOM_STATE = 42

# 데이터 설정
N_SAMPLES = 200
TEST_SIZE = 0.2

# 신경망 설정
INPUT_DIM = 1
HIDDEN_DIM = 8
OUTPUT_DIM = 1

# 학습 설정
LEARNING_RATE = 0.01
EPOCHS = 3000
