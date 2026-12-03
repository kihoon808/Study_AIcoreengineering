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
from src.model import RegressionModel
from src.trainer import Trainer


EXPERIMENTS = [
    {"name": "Baseline", "dropout": 0.0, "weight_decay": 0.0},
    {"name": "Dropout_01", "dropout": 0.1, "weight_decay": 0.0},
    {"name": "Dropout_02", "dropout": 0.2, "weight_decay": 0.0},
    {"name": "Weight_Decay", "dropout": 0.0, "weight_decay": 0.0001},
    {"name": "Combined", "dropout": 0.1, "weight_decay": 0.0001},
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

    for exp in EXPERIMENTS:
        name = exp["name"]
        print(f"\n===== {name} =====")
        torch.manual_seed(RANDOM_STATE)

        model = RegressionModel(
            input_dim=INPUT_DIM,
            hidden_dims=[64, 32],
            output_dim=OUTPUT_DIM,
            dropout=exp["dropout"],
        )
        trainer = Trainer(
            model=model,
            train_dataset=train_dataset,
            val_dataset=val_dataset,
            learning_rate=LEARNING_RATE,
            batch_size=BATCH_SIZE,
            patience=PATIENCE,
            optimizer_name="Adam",
            weight_decay=exp["weight_decay"],
        )

        history = trainer.fit(epochs=EPOCHS)
        best_val_loss = min(history["val_loss"])
        best_epoch = history["val_loss"].index(best_val_loss) + 1
        histories[name] = history

        results.append({
            "Experiment": name,
            "Dropout": exp["dropout"],
            "Weight_Decay": exp["weight_decay"],
            "Best_Validation_MSE": round(best_val_loss, 6),
            "Best_Epoch": best_epoch,
        })

        torch.save(trainer.model.state_dict(), MODEL_DIR / f"{name}.pth")
        print(f"Best Validation MSE: {best_val_loss:.6f} (Epoch {best_epoch})")

    results.sort(key=lambda x: x["Best_Validation_MSE"])

    csv_path = RESULT_DIR / "regularization_comparison.csv"
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(
            f, fieldnames=["Experiment", "Dropout", "Weight_Decay", "Best_Validation_MSE", "Best_Epoch"]
        )
        writer.writeheader()
        writer.writerows(results)

    plt.figure(figsize=(10, 6))
    for name, history in histories.items():
        plt.plot(history["val_loss"], label=name)
    plt.xlabel("Epoch")
    plt.ylabel("Validation MSE")
    plt.title("Regularization Comparison")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "regularization_comparison.png", dpi=150)
    plt.close()

    print("\n===== Result Ranking =====")
    for r in results:
        print(f" - {r['Experiment']:14s} | Val MSE: {r['Best_Validation_MSE']:.6f} | Best Epoch: {r['Best_Epoch']}")


if __name__ == "__main__":
    run_experiments()
