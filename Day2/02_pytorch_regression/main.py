import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from config import (
    BATCH_SIZE,
    DATA_DIR,
    EPOCHS,
    FIGURE_DIR,
    HIDDEN_DIMS,
    INPUT_DIM,
    LEARNING_RATE,
    MODEL_DIR,
    N_SAMPLES,
    OUTPUT_DIM,
    PATIENCE,
    RANDOM_STATE,
    RESULT_DIR,
    TEST_SIZE,
    VALIDATION_SIZE,
)
from src.data_loader import generate_data, split_data, standardize_data
from src.dataset import RegressionDataset
from src.evaluator import Evaluator
from src.model import RegressionModel
from src.trainer import Trainer


def main():
    torch.manual_seed(RANDOM_STATE)

    for directory in [DATA_DIR, FIGURE_DIR, MODEL_DIR, RESULT_DIR]:
        directory.mkdir(parents=True, exist_ok=True)

    # 1. 데이터 생성 및 분할
    X, y = generate_data(n_samples=N_SAMPLES, random_state=RANDOM_STATE)
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(
        X, y, test_size=TEST_SIZE, validation_size=VALIDATION_SIZE, random_state=RANDOM_STATE
    )

    print("Train:", X_train.shape)
    print("Validation:", X_val.shape)
    print("Test:", X_test.shape)

    # 2. 데이터 표준화
    X_train, X_val, X_test, y_train, y_val, y_test, scaler = standardize_data(
        X_train, X_val, X_test, y_train, y_val, y_test
    )

    # 3. Dataset 및 모델 생성
    train_dataset = RegressionDataset(X_train, y_train)
    val_dataset = RegressionDataset(X_val, y_val)

    model = RegressionModel(
        input_dim=INPUT_DIM, hidden_dims=HIDDEN_DIMS, output_dim=OUTPUT_DIM
    )

    # 4. 학습
    trainer = Trainer(
        model=model,
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        learning_rate=LEARNING_RATE,
        batch_size=BATCH_SIZE,
        patience=PATIENCE,
    )

    model_path = MODEL_DIR / "best_model.pth"
    history = trainer.fit(epochs=EPOCHS, model_path=model_path)

    # 5. Test 평가
    evaluator = Evaluator(model=trainer.model, device=trainer.device)
    actual, predictions, metrics = evaluator.evaluate(X_test, y_test, scaler)

    metrics_path = RESULT_DIR / "baseline_test_metrics.csv"
    with open(metrics_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=["MAE", "RMSE", "R2", "Best_Epoch"])
        writer.writeheader()
        best_epoch = history["val_loss"].index(min(history["val_loss"])) + 1
        writer.writerow({**metrics, "Best_Epoch": best_epoch})

    # 6. 결과 시각화
    evaluator.plot_history(history, FIGURE_DIR / "training_history.png")
    evaluator.plot_predictions(X_test, actual, predictions, FIGURE_DIR / "prediction_result.png")

    print("\nSaved model:", model_path)
    print("Saved figures:", FIGURE_DIR)


if __name__ == "__main__":
    main()
