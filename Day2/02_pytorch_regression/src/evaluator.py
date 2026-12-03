import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


class Evaluator:
    """표준화 역변환 및 회귀 평가 지표/시각화 담당 클래스"""

    def __init__(self, model, device="cpu"):
        self.model = model
        self.device = device

    def predict(self, X):
        self.model.eval()
        X_tensor = torch.tensor(X, dtype=torch.float32).to(self.device)

        with torch.no_grad():
            predictions = self.model(X_tensor).cpu().numpy()

        return predictions

    def evaluate(self, X_test, y_test, scaler):
        predictions_scaled = self.predict(X_test)

        predictions = predictions_scaled * scaler["y_std"] + scaler["y_mean"]
        actual = y_test * scaler["y_std"] + scaler["y_mean"]

        mae = float(mean_absolute_error(actual, predictions))
        rmse = float(np.sqrt(mean_squared_error(actual, predictions)))
        r2 = float(r2_score(actual, predictions))

        print("\n===== Test Evaluation =====")
        print(f"MAE:  {mae:.4f}")
        print(f"RMSE: {rmse:.4f}")
        print(f"R2:   {r2:.4f}")

        return actual, predictions, {"MAE": mae, "RMSE": rmse, "R2": r2}

    @staticmethod
    def plot_history(history, save_path):
        plt.figure(figsize=(8, 5))
        plt.plot(history["train_loss"], label="Train Loss")
        plt.plot(history["val_loss"], label="Validation Loss")
        plt.xlabel("Epoch")
        plt.ylabel("MSE Loss")
        plt.title("Training History (PyTorch MLP)")
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(save_path, dpi=150)
        plt.close()

    @staticmethod
    def plot_predictions(X_test, actual, predictions, save_path):
        order = np.argsort(X_test[:, 0])

        plt.figure(figsize=(8, 5))
        plt.scatter(X_test[order, 0], actual[order, 0], label="Actual", alpha=0.6)
        plt.plot(
            X_test[order, 0],
            predictions[order, 0],
            color="red",
            label="Predicted",
            linewidth=2,
        )
        plt.xlabel("X (standardized)")
        plt.ylabel("Y")
        plt.title("Actual vs Predicted (PyTorch MLP)")
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(save_path, dpi=150)
        plt.close()
