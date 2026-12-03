import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from config import (
    DATA_DIR,
    DATA_PATH,
    FIGURE_DIR,
    INPUT_DIM,
    HIDDEN_DIM,
    OUTPUT_DIM,
    LEARNING_RATE,
    EPOCHS,
    N_SAMPLES,
    TEST_SIZE,
    RANDOM_STATE,
)
from src.data_loader import generate_data, split_data
from src.loss import mse_loss
from src.neural_network import NeuralNetwork


def main():
    # 1. 디렉터리 생성
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    # 2. 데이터 생성 및 저장
    X, y = generate_data(n_samples=N_SAMPLES, random_state=RANDOM_STATE)

    np.savetxt(
        DATA_PATH,
        np.column_stack([X.ravel(), y.ravel()]),
        delimiter=",",
        header="X,y",
        comments="",
    )

    # 3. Train / Test 분할
    X_train, X_test, y_train, y_test = split_data(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )

    print("Train shape:", X_train.shape)
    print("Test shape:", X_test.shape)

    # 4. 모델 생성
    model = NeuralNetwork(
        input_dim=INPUT_DIM,
        hidden_dim=HIDDEN_DIM,
        output_dim=OUTPUT_DIM,
        learning_rate=LEARNING_RATE,
        random_state=RANDOM_STATE,
    )

    # 5. 모델 학습
    model.train(X_train, y_train, epochs=EPOCHS)

    # 6. 예측
    train_pred = model.predict(X_train)
    test_pred = model.predict(X_test)

    # 7. 성능 평가
    train_loss = mse_loss(y_train, train_pred)
    test_loss = mse_loss(y_test, test_pred)

    print("\n===== Final Evaluation =====")
    print(f"Train MSE: {train_loss:.6f}")
    print(f"Test MSE:  {test_loss:.6f}")

    # 8. 학습 손실 그래프
    plt.figure(figsize=(8, 5))
    plt.plot(model.loss_history)
    plt.title("Training Loss (NumPy MLP)")
    plt.xlabel("Epoch")
    plt.ylabel("MSE Loss")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "training_loss.png", dpi=150)
    plt.close()

    # 9. 예측 결과 그래프
    sort_idx = np.argsort(X_test[:, 0])

    plt.figure(figsize=(8, 5))
    plt.scatter(X_test[:, 0], y_test[:, 0], label="Actual", alpha=0.6)
    plt.plot(
        X_test[sort_idx, 0],
        test_pred[sort_idx, 0],
        color="red",
        label="Predicted",
        linewidth=2,
    )
    plt.title("NumPy Neural Network Prediction")
    plt.xlabel("X")
    plt.ylabel("Y")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "prediction_result.png", dpi=150)
    plt.close()

    print("\nSaved figures:", FIGURE_DIR)


if __name__ == "__main__":
    main()
