import copy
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
from src.evaluator import Evaluator
from src.model import RegressionModel
from src.trainer import Trainer


EXPERIMENTS = {
    "Model_A": [32],
    "Model_B": [64, 32],
    "Model_C": [128, 64],
    "Model_D": [128, 64, 32],
}


def prepare_data():
    X, y = generate_data(n_samples=N_SAMPLES, random_state=RANDOM_STATE)
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(
        X, y, test_size=TEST_SIZE, validation_size=VALIDATION_SIZE, random_state=RANDOM_STATE
    )
    X_train, X_val, X_test, y_train, y_val, y_test, scaler = standardize_data(
        X_train, X_val, X_test, y_train, y_val, y_test
    )
    return RegressionDataset(X_train, y_train), RegressionDataset(X_val, y_val), X_test, y_test, scaler


def run_experiments():
    for directory in [DATA_DIR, FIGURE_DIR, MODEL_DIR, RESULT_DIR]:
        directory.mkdir(parents=True, exist_ok=True)

    train_dataset, val_dataset, X_test, y_test, scaler = prepare_data()

    results = []
    loss_histories = {}
    best_val_loss = float("inf")
    best_model = None
    best_name = None
    best_hidden_dims = None
    best_device = None

    for name, hidden_dims in EXPERIMENTS.items():
        print(f"\n===== {name}: {hidden_dims} =====")
        torch.manual_seed(RANDOM_STATE)

        model = RegressionModel(
            input_dim=INPUT_DIM, hidden_dims=hidden_dims, output_dim=OUTPUT_DIM
        )
        trainer = Trainer(
            model=model,
            train_dataset=train_dataset,
            val_dataset=val_dataset,
            learning_rate=LEARNING_RATE,
            batch_size=BATCH_SIZE,
            patience=PATIENCE,
        )

        model_path = MODEL_DIR / f"{name}.pth"
        history = trainer.fit(epochs=EPOCHS, model_path=model_path)

        min_val_loss = min(history["val_loss"])
        best_epoch = history["val_loss"].index(min_val_loss) + 1
        loss_histories[name] = history["val_loss"]

        results.append({
            "Model": name,
            "Hidden_Dims": str(hidden_dims),
            "Best_Validation_MSE": round(min_val_loss, 6),
            "Best_Epoch": best_epoch,
        })

        print(f"Best Validation MSE: {min_val_loss:.6f} (Epoch {best_epoch})")

        if min_val_loss < best_val_loss:
            best_val_loss = min_val_loss
            best_model = copy.deepcopy(trainer.model)
            best_name = name
            best_hidden_dims = hidden_dims
            best_device = trainer.device

    print("\n===== Selected Model =====")
    print(f"Model: {best_name} | Hidden dimensions: {best_hidden_dims} | Val MSE: {best_val_loss:.6f}")

    csv_path = RESULT_DIR / "architecture_comparison.csv"
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(
            f, fieldnames=["Model", "Hidden_Dims", "Best_Validation_MSE", "Best_Epoch"]
        )
        writer.writeheader()
        writer.writerows(results)

    plt.figure(figsize=(9, 5))
    for name, losses in loss_histories.items():
        plt.plot(losses, label=name)
    plt.xlabel("Epoch")
    plt.ylabel("Validation MSE")
    plt.title("Architecture Comparison")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "architecture_comparison.png", dpi=150)
    plt.close()

    selected_model_path = MODEL_DIR / "best_model_arch.pth"
    torch.save(best_model.state_dict(), selected_model_path)

    evaluator = Evaluator(model=best_model, device=best_device)
    _, _, test_metrics = evaluator.evaluate(X_test, y_test, scaler)

    print("\nSaved comparison:", csv_path)


if __name__ == "__main__":
    run_experiments()
