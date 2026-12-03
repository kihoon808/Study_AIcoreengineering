import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from config import FIGURE_DIR, OUTPUT_DIR, RANDOM_STATE
from src.data_loader import generate_data, split_data
from src.loss import mse_loss
from src.neural_network import NeuralNetwork


class MultiLayerNumpyMLP:
    """노트북(01_numpy_neural_network.ipynb) 기반 다층 NumPy MLP (He 초기화 + 표준화)"""

    def __init__(self, input_dim=1, hidden_dims=(32, 16), output_dim=1, seed=42):
        rng = np.random.default_rng(seed)
        dims = [input_dim, *hidden_dims, output_dim]
        self.params = {}

        for layer in range(1, len(dims)):
            fan_in, fan_out = dims[layer - 1], dims[layer]
            self.params[f"W{layer}"] = rng.normal(0, np.sqrt(2 / fan_in), size=(fan_in, fan_out))
            self.params[f"b{layer}"] = np.zeros((1, fan_out))

        self.num_layers = len(dims) - 1

    def forward(self, X):
        self.cache = {"A0": X}
        A = X
        for layer in range(1, self.num_layers + 1):
            Z = A @ self.params[f"W{layer}"] + self.params[f"b{layer}"]
            self.cache[f"Z{layer}"] = Z
            A = np.maximum(0, Z) if layer < self.num_layers else Z
            self.cache[f"A{layer}"] = A
        return A

    def backward(self, y_true, y_pred):
        m = y_true.shape[0]
        dZ = (2 / m) * (y_pred - y_true)
        grads = {}
        for layer in range(self.num_layers, 0, -1):
            A_prev = self.cache[f"A{layer - 1}"]
            grads[f"W{layer}"] = A_prev.T @ dZ
            grads[f"b{layer}"] = np.sum(dZ, axis=0, keepdims=True)
            if layer > 1:
                dA_prev = dZ @ self.params[f"W{layer}"].T
                dZ = dA_prev * (self.cache[f"Z{layer - 1}"] > 0).astype(float)
        return grads

    def update(self, grads, learning_rate):
        for key in self.params:
            self.params[key] -= learning_rate * grads[key]


def run_ablation():
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    result_dir = OUTPUT_DIR / "results"
    result_dir.mkdir(parents=True, exist_ok=True)

    X, y = generate_data(n_samples=300, random_state=RANDOM_STATE)
    X_train, X_val, y_train, y_val = split_data(X, y, test_size=0.2, random_state=RANDOM_STATE)

    x_mean, x_std = X_train.mean(axis=0), X_train.std(axis=0)
    y_mean, y_std = y_train.mean(axis=0), y_train.std(axis=0)

    X_train_s = (X_train - x_mean) / x_std
    X_val_s = (X_val - x_mean) / x_std
    y_train_s = (y_train - y_mean) / y_std

    configs = [
        ("LR_0.001_32x16", (32, 16), 0.001),
        ("LR_0.01_32x16", (32, 16), 0.01),
        ("LR_0.05_32x16", (32, 16), 0.05),
        ("Arch_8_LR_0.01", (8,), 0.01),
        ("Arch_64x32_LR_0.01", (64, 32), 0.01),
    ]

    rows = []
    plt.figure(figsize=(10, 5))

    for name, hidden_dims, lr in configs:
        model = MultiLayerNumpyMLP(input_dim=1, hidden_dims=hidden_dims, output_dim=1, seed=RANDOM_STATE)
        val_losses = []
        for _ in range(3000):
            pred_tr = model.forward(X_train_s)
            grads = model.backward(y_train_s, pred_tr)
            model.update(grads, lr)

            val_pred_orig = model.forward(X_val_s) * y_std + y_mean
            val_losses.append(mse_loss(y_val, val_pred_orig))

        final_pred = model.forward(X_val_s) * y_std + y_mean
        final_rmse = float(np.sqrt(mse_loss(y_val, final_pred)))
        final_mae = float(np.mean(np.abs(y_val - final_pred)))
        rows.append({
            "Experiment": name,
            "Hidden_Dims": str(hidden_dims),
            "Learning_Rate": lr,
            "Final_Val_MAE": round(final_mae, 4),
            "Final_Val_RMSE": round(final_rmse, 4),
        })
        plt.plot(val_losses, label=name)
        print(f" - {name:20s} | Val MAE: {final_mae:.4f} | Val RMSE: {final_rmse:.4f}")

    plt.xlabel("Epoch")
    plt.ylabel("Validation MSE (Original Scale)")
    plt.title("NumPy MLP Learning Rate & Architecture Comparison")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "numpy_ablation_comparison.png", dpi=150)
    plt.close()

    with open(result_dir / "numpy_ablation.csv", "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(
            f, fieldnames=["Experiment", "Hidden_Dims", "Learning_Rate", "Final_Val_MAE", "Final_Val_RMSE"]
        )
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    run_ablation()
