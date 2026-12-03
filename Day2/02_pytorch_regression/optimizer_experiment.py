import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from config import (
    BATCH_SIZE,
    DATA_DIR,
    EPOCHS,
    FIGURE_DIR,
    INPUT_DIM,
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
from src.model import RegressionModel
from src.trainer import Trainer


EXPERIMENTS = [
    {"name": "Adam_001", "optimizer": "Adam", "lr": 0.001},
    {"name": "Adam_01", "optimizer": "Adam", "lr": 0.01},
    {"name": "Adam_0001", "optimizer": "Adam", "lr": 0.0001},
    {"name": "SGD_01", "optimizer": "SGD", "lr": 0.01},
    {"name": "SGD_001", "optimizer": "SGD", "lr": 0.001},
]


def prepare_data():
    X, y = generate_data(n_samples=N_SAMPLES, random_state=RANDOM_STATE)
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(
        X, y, test_size=TEST_SIZE, validation_size=VALIDATION_SIZE, random_state=RANDOM_STATE
    )
    X_train, X_val, X_test, y_train, y_val, y_test, _ = standardize_data(
        X_train, X_val, X_test, y_train, y_val, y_test
    )
    return RegressionDataset(X_train, y_train), RegressionDataset(X_val, y_val)


def run_experiments():
    for directory in [DATA_DIR, FIGURE_DIR, MODEL_DIR, RESULT_DIR]:
        directory.mkdir(parents=True, exist_ok=True)

    train_dataset, val_dataset = prepare_data()

    results = []
    histories = {}

    for experiment in EXPERIMENTS:
        name = experiment["name"]
        optimizer_name = experiment["optimizer"]
        learning_rate = experiment["lr"]

        print(f"\n===== {name} =====")
        torch.manual_seed(RANDOM_STATE)

        model = RegressionModel(
            input_dim=INPUT_DIM, hidden_dims=[64, 32], output_dim=OUTPUT_DIM
        )
        trainer = Trainer(
            model=model,
            train_dataset=train_dataset,
            val_dataset=val_dataset,
            learning_rate=learning_rate,
            batch_size=BATCH_SIZE,
            patience=PATIENCE,
            optimizer_name=optimizer_name,
        )

        history = trainer.fit(epochs=EPOCHS)
        best_val_loss = min(history["val_loss"])
        best_epoch = history["val_loss"].index(best_val_loss) + 1
        histories[name] = history

        results.append({
            "Experiment": name,
            "Optimizer": optimizer_name,
            "Learning_Rate": learning_rate,
            "Best_Validation_MSE": round(best_val_loss, 6),
            "Best_Epoch": best_epoch,
        })

        print(f"Best Validation MSE: {best_val_loss:.6f} (Epoch {best_epoch})")
        torch.save(trainer.model.state_dict(), MODEL_DIR / f"{name}.pth")

    results.sort(key=lambda x: x["Best_Validation_MSE"])

    csv_path = RESULT_DIR / "optimizer_comparison.csv"
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(
            f, fieldnames=["Experiment", "Optimizer", "Learning_Rate", "Best_Validation_MSE", "Best_Epoch"]
        )
        writer.writeheader()
        writer.writerows(results)

    plt.figure(figsize=(10, 6))
    for name, history in histories.items():
        plt.plot(history["val_loss"], label=name)
    plt.xlabel("Epoch")
    plt.ylabel("Validation MSE")
    plt.title("Optimizer and Learning Rate Comparison")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "optimizer_comparison.png", dpi=150)
    plt.close()

    print("\n===== Experiment Ranking =====")
    for r in results:
        print(f" - {r['Experiment']:10s} | Val MSE: {r['Best_Validation_MSE']:.6f} | Best Epoch: {r['Best_Epoch']}")


if __name__ == "__main__":
    run_experiments()
