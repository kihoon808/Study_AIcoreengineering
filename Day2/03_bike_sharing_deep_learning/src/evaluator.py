import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


class BikeSharingEvaluator:
    """예측값 역변환(StandardScaler / log1p), 평가지표 산출 및 시각화 담당"""

    def __init__(self, model, device="cpu"):
        self.model = model
        self.device = device

    def predict(self, X):
        self.model.eval()
        X_tensor = torch.tensor(X, dtype=torch.float32).to(self.device)
        with torch.no_grad():
            predictions = self.model(X_tensor)
        return predictions.cpu().numpy()

    def evaluate(self, X_test, y_test, y_scaler, target_mode="standard", clip_non_negative=False):
        predictions_scaled = self.predict(X_test)

        if target_mode == "standard":
            predictions = y_scaler.inverse_transform(predictions_scaled).ravel()
            actual = y_scaler.inverse_transform(y_test.reshape(-1, 1)).ravel()
        elif target_mode == "log1p":
            predictions = np.expm1(predictions_scaled).ravel()
            actual = np.expm1(y_test.reshape(-1, 1)).ravel()
        else:
            raise ValueError(f"Unsupported target_mode: {target_mode}")

        if clip_non_negative:
            predictions = np.clip(predictions, 0, None)

        predictions_clipped = np.clip(predictions, 0, None)
        actual_clipped = np.clip(actual, 0, None)

        metrics = {
            "Algorithm": "PyTorch MLP",
            "MAE": float(mean_absolute_error(actual, predictions)),
            "RMSE": float(np.sqrt(mean_squared_error(actual, predictions))),
            "RMSLE": float(
                np.sqrt(mean_squared_error(np.log1p(actual_clipped), np.log1p(predictions_clipped)))
            ),
            "R2": float(r2_score(actual, predictions)),
        }

        return metrics, actual, predictions

    @staticmethod
    def plot_history(history, save_path):
        plt.figure(figsize=(9, 5))
        plt.plot(history["train_loss"], label="Train Loss")
        plt.plot(history["val_loss"], label="Validation Loss")
        plt.xlabel("Epoch")
        plt.ylabel("MSE Loss")
        plt.title("PyTorch MLP Training History")
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(save_path, dpi=150)
        plt.close()

    @staticmethod
    def plot_predictions(actual, predictions, save_path):
        plt.figure(figsize=(7, 7))
        plt.scatter(actual, predictions, alpha=0.3, s=14)
        min_value = min(actual.min(), predictions.min())
        max_value = max(actual.max(), predictions.max())
        plt.plot([min_value, max_value], [min_value, max_value], "r--", linewidth=2)
        plt.xlabel("Actual Count")
        plt.ylabel("Predicted Count")
        plt.title("Actual vs Predicted (PyTorch MLP Baseline)")
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(save_path, dpi=150)
        plt.close()
