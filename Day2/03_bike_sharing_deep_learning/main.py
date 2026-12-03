import json
import random
import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler

from config import (
    BATCH_SIZE,
    CATEGORICAL_FEATURES,
    DATA_PATH,
    DATE_COL,
    DROPOUT,
    EPOCHS,
    FIGURE_DIR,
    HIDDEN_DIMS,
    LEARNING_RATE,
    MODEL_DIR,
    NUMERIC_FEATURES,
    PATIENCE,
    RANDOM_STATE,
    RESULT_DIR,
    SPECIAL_MISSING_VALUES,
    TARGET_COL,
    TRAIN_SIZE,
    VALIDATION_SIZE,
    WEIGHT_DECAY,
)
from src.dataset import BikeSharingDataset
from src.evaluator import BikeSharingEvaluator
from src.model import BikeSharingMLP
from src.preprocessing import build_preprocessing_pipeline
from src.trainer import BikeSharingTrainer


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def chronological_split(df):
    """날짜 단위로 Train / Validation / Test 분할 (60 / 20 / 20)."""
    dates = np.sort(df[DATE_COL].unique())
    train_end = int(len(dates) * TRAIN_SIZE)
    val_end = int(len(dates) * (TRAIN_SIZE + VALIDATION_SIZE))

    train_dates = dates[:train_end]
    val_dates = dates[train_end:val_end]
    test_dates = dates[val_end:]

    train_df = df[df[DATE_COL].isin(train_dates)].copy()
    val_df = df[df[DATE_COL].isin(val_dates)].copy()
    test_df = df[df[DATE_COL].isin(test_dates)].copy()

    return train_df, val_df, test_df


def main():
    set_seed(RANDOM_STATE)

    for directory in [FIGURE_DIR, MODEL_DIR, RESULT_DIR]:
        directory.mkdir(parents=True, exist_ok=True)

    # 1. 데이터 로드
    df = pd.read_csv(DATA_PATH)
    df[DATE_COL] = pd.to_datetime(df[DATE_COL])
    df = df.replace(SPECIAL_MISSING_VALUES, np.nan)
    df = df.sort_values([DATE_COL, "hr"], kind="stable").reset_index(drop=True)

    # 2. 시간 순서 기반 데이터 분할 (60 / 20 / 20)
    train_df, val_df, test_df = chronological_split(df)

    print("Train:", train_df.shape, train_df[DATE_COL].min().date(), "~", train_df[DATE_COL].max().date())
    print("Validation:", val_df.shape, val_df[DATE_COL].min().date(), "~", val_df[DATE_COL].max().date())
    print("Test:", test_df.shape, test_df[DATE_COL].min().date(), "~", test_df[DATE_COL].max().date())

    # 3. 입력 변수와 타깃 분리
    feature_cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    X_train, X_val, X_test = train_df[feature_cols], val_df[feature_cols], test_df[feature_cols]

    y_train = train_df[TARGET_COL].to_numpy().reshape(-1, 1)
    y_val = val_df[TARGET_COL].to_numpy().reshape(-1, 1)
    y_test = test_df[TARGET_COL].to_numpy().reshape(-1, 1)

    # 4. 전처리 파이프라인 생성 (Train에만 fit)
    preprocessor = build_preprocessing_pipeline(
        numeric_features=NUMERIC_FEATURES,
        categorical_features=CATEGORICAL_FEATURES,
        imputer_strategy="median",
        scaler_strategy="standard",
        encoder_strategy="onehot",
        random_state=RANDOM_STATE,
    )

    X_train_processed = preprocessor.fit_transform(X_train)
    X_val_processed = preprocessor.transform(X_val)
    X_test_processed = preprocessor.transform(X_test)

    if hasattr(X_train_processed, "toarray"):
        X_train_processed = X_train_processed.toarray()
        X_val_processed = X_val_processed.toarray()
        X_test_processed = X_test_processed.toarray()

    X_train_processed = np.asarray(X_train_processed, dtype=np.float32)
    X_val_processed = np.asarray(X_val_processed, dtype=np.float32)
    X_test_processed = np.asarray(X_test_processed, dtype=np.float32)

    print("Processed feature dimension:", X_train_processed.shape[1])

    # 5. 타깃 표준화
    y_scaler = StandardScaler()
    y_train_scaled = y_scaler.fit_transform(y_train)
    y_val_scaled = y_scaler.transform(y_val)
    y_test_scaled = y_scaler.transform(y_test)

    # 6. Dataset 생성
    train_dataset = BikeSharingDataset(X_train_processed, y_train_scaled)
    val_dataset = BikeSharingDataset(X_val_processed, y_val_scaled)

    # 7. 모델 생성 및 학습
    input_dim = X_train_processed.shape[1]
    model = BikeSharingMLP(input_dim=input_dim, hidden_dims=HIDDEN_DIMS, dropout=DROPOUT)
    print(model)

    trainer = BikeSharingTrainer(
        model=model,
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        learning_rate=LEARNING_RATE,
        batch_size=BATCH_SIZE,
        weight_decay=WEIGHT_DECAY,
        patience=PATIENCE,
    )
    print("Using device:", trainer.device)

    model_path = MODEL_DIR / "pytorch_mlp_baseline.pth"
    history = trainer.fit(epochs=EPOCHS, model_path=model_path)

    best_val_loss = min(history["val_loss"])
    best_epoch = history["val_loss"].index(best_val_loss) + 1

    # 8. 최종 평가
    evaluator = BikeSharingEvaluator(model=trainer.model, device=trainer.device)
    metrics, actual, predictions = evaluator.evaluate(X_test_processed, y_test_scaled, y_scaler)
    metrics["Best_Epoch"] = best_epoch
    metrics["Epochs_Run"] = len(history["val_loss"])

    print("\n===== Test Performance (Baseline 60/20/20) =====")
    for metric, value in metrics.items():
        print(f"{metric}: {value}")

    # 9. 결과 및 아티팩트 저장
    pd.DataFrame([metrics]).to_csv(
        RESULT_DIR / "pytorch_mlp_metrics.csv", index=False, encoding="utf-8-sig"
    )
    evaluator.plot_history(history, FIGURE_DIR / "pytorch_mlp_training_history.png")
    evaluator.plot_predictions(actual, predictions, FIGURE_DIR / "pytorch_mlp_predictions.png")

    joblib.dump(preprocessor, MODEL_DIR / "pytorch_preprocessor.joblib")
    joblib.dump(y_scaler, MODEL_DIR / "pytorch_target_scaler.joblib")

    artifact_config = {
        "input_dim": input_dim,
        "hidden_dims": HIDDEN_DIMS,
        "dropout": DROPOUT,
        "features": feature_cols,
        "target": TARGET_COL,
        "best_epoch": best_epoch,
        "epochs_run": len(history["val_loss"]),
        "best_val_loss": float(best_val_loss),
    }
    with open(MODEL_DIR / "model_config.json", "w", encoding="utf-8") as f:
        json.dump(artifact_config, f, ensure_ascii=False, indent=4)

    print("\n===== Completed =====")


if __name__ == "__main__":
    main()
