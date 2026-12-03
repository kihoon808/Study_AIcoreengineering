import copy
import time
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.compose import TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from config import (
    BATCH_SIZE,
    DATA_PATH,
    DATE_COL,
    EPOCHS,
    FIGURE_DIR,
    LEARNING_RATE,
    MODEL_DIR,
    PATIENCE,
    RANDOM_STATE,
    RESULT_DIR,
    SPECIAL_MISSING_VALUES,
    TARGET_COL,
    WEIGHT_DECAY,
)
from src.dataset import BikeSharingDataset
from src.evaluator import BikeSharingEvaluator
from src.model import BikeSharingMLP
from src.preprocessing import (
    build_day1_cyclical_preprocessor,
    split_data_by_date_day1,
)
from src.trainer import BikeSharingTrainer


def set_seed(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_metrics(name, y_true, y_pred, extra=None):
    y_true = np.asarray(y_true).ravel()
    y_pred_clipped = np.clip(np.asarray(y_pred).ravel(), 0, None)
    metrics = {
        "Model": name,
        "MAE": round(float(mean_absolute_error(y_true, y_pred_clipped)), 2),
        "RMSE": round(float(np.sqrt(mean_squared_error(y_true, y_pred_clipped))), 2),
        "RMSLE": round(
            float(np.sqrt(mean_squared_error(np.log1p(y_true), np.log1p(y_pred_clipped)))), 4
        ),
        "R2": round(float(r2_score(y_true, y_pred_clipped)), 4),
    }
    if extra:
        metrics.update(extra)
    return metrics


def train_mlp_variant(
    name,
    X_tr,
    y_tr_raw,
    X_va,
    y_va_raw,
    hidden_dims,
    dropout=0.0,
    target_mode="standard",
    epochs=EPOCHS,
    patience=PATIENCE,
):
    set_seed(RANDOM_STATE)
    start_time = time.perf_counter()

    y_tr_arr = np.asarray(y_tr_raw, dtype=np.float32).reshape(-1, 1)
    y_va_arr = np.asarray(y_va_raw, dtype=np.float32).reshape(-1, 1)

    if target_mode == "standard":
        y_scaler = StandardScaler()
        y_tr_scaled = y_scaler.fit_transform(y_tr_arr)
        y_va_scaled = y_scaler.transform(y_va_arr)
    elif target_mode == "log1p":
        y_scaler = None
        y_tr_scaled = np.log1p(y_tr_arr)
        y_va_scaled = np.log1p(y_va_arr)
    else:
        raise ValueError(f"Unknown target_mode: {target_mode}")

    train_ds = BikeSharingDataset(X_tr, y_tr_scaled)
    val_ds = BikeSharingDataset(X_va, y_va_scaled)

    model = BikeSharingMLP(
        input_dim=X_tr.shape[1],
        hidden_dims=hidden_dims,
        dropout=dropout,
    )
    trainer = BikeSharingTrainer(
        model=model,
        train_dataset=train_ds,
        val_dataset=val_ds,
        learning_rate=LEARNING_RATE,
        batch_size=BATCH_SIZE,
        weight_decay=WEIGHT_DECAY,
        patience=patience,
    )

    history = trainer.fit(epochs=epochs)
    elapsed = time.perf_counter() - start_time

    best_val_loss = min(history["val_loss"])
    best_epoch = history["val_loss"].index(best_val_loss) + 1

    evaluator = BikeSharingEvaluator(model=trainer.model, device=trainer.device)
    val_metrics, _, val_pred = evaluator.evaluate(
        X_va, y_va_scaled, y_scaler, target_mode=target_mode, clip_non_negative=True
    )

    info = {
        "name": name,
        "hidden_dims": str(list(hidden_dims)),
        "dropout": dropout,
        "target_mode": target_mode,
        "best_epoch": best_epoch,
        "epochs_run": len(history["val_loss"]),
        "train_loss_at_best": round(history["train_loss"][best_epoch - 1], 5),
        "val_loss_at_best": round(best_val_loss, 5),
        "val_mae": round(val_metrics["MAE"], 2),
        "val_rmse": round(val_metrics["RMSE"], 2),
        "val_rmsle": round(val_metrics["RMSLE"], 4),
        "val_r2": round(val_metrics["R2"], 4),
        "train_time_sec": round(elapsed, 2),
    }

    return trainer, evaluator, y_scaler, history, info, val_pred


def main():
    for d in [FIGURE_DIR, MODEL_DIR, RESULT_DIR]:
        d.mkdir(parents=True, exist_ok=True)

    # 1. 데이터 로드 및 Day1과 100% 동일한 시계열 날짜 분할
    df = pd.read_csv(DATA_PATH)
    df[DATE_COL] = pd.to_datetime(df[DATE_COL])
    df = df.replace(SPECIAL_MISSING_VALUES, np.nan)
    df = df.sort_values([DATE_COL, "hr"], kind="stable").reset_index(drop=True)

    dev_df, fit_df, val_df, test_df = split_data_by_date_day1(df, test_size=0.20, val_size_within_train=0.20)
    print(f"[Day1 동일 분할] Fit: {len(fit_df):,} | Val: {len(val_df):,} | Dev: {len(dev_df):,} | Test: {len(test_df):,}")

    feature_cols = ["temp", "hum", "windspeed", "hr", "mnth", "season", "yr", "holiday", "weekday", "workingday", "weathersit"]
    X_fit_df, y_fit = fit_df[feature_cols], fit_df[TARGET_COL].to_numpy()
    X_val_df, y_val = val_df[feature_cols], val_df[TARGET_COL].to_numpy()
    X_dev_df, y_dev = dev_df[feature_cols], dev_df[TARGET_COL].to_numpy()
    X_test_df, y_test = test_df[feature_cols], test_df[TARGET_COL].to_numpy()

    # 2. Day1 Cyclical 전처리기로 피처 변환 (Fit 기준 fit)
    preprocessor = build_day1_cyclical_preprocessor()
    X_fit_proc = preprocessor.fit_transform(X_fit_df)
    X_val_proc = preprocessor.transform(X_val_df)
    X_test_proc_fit = preprocessor.transform(X_test_df)

    if hasattr(X_fit_proc, "toarray"):
        X_fit_proc = X_fit_proc.toarray()
        X_val_proc = X_val_proc.toarray()
        X_test_proc_fit = X_test_proc_fit.toarray()

    X_fit_proc = np.asarray(X_fit_proc, dtype=np.float32)
    X_val_proc = np.asarray(X_val_proc, dtype=np.float32)
    X_test_proc_fit = np.asarray(X_test_proc_fit, dtype=np.float32)
    print("Cyclical 전처리 후 입력 차원:", X_fit_proc.shape[1])

    # 3. [실습3] 은닉층 구조 및 정규화/타깃변환 비교 실험 (Hidden layer 서브페이지 A/B/C/D + Dropout + log1p)
    dl_configs = [
        ("MLP_A_32 (Std)", (32,), 0.0, "standard"),
        ("MLP_B_64_32 (Std)", (64, 32), 0.0, "standard"),
        ("MLP_C_128_64 (Std)", (128, 64), 0.0, "standard"),
        ("MLP_D_64_32_16 (Std)", (64, 32, 16), 0.0, "standard"),
        ("MLP_C_Dropout01 (Std)", (128, 64), 0.1, "standard"),
        ("MLP_C_128_64 (Log1p)", (128, 64), 0.0, "log1p"),
    ]

    arch_rows = []
    arch_histories = {}
    trained_dl = {}

    print("\n=== [실습3] PyTorch MLP 아키텍처 & 타깃 변환 비교 (Fit -> Val) ===")
    for name, hdims, drop, tmode in dl_configs:
        trainer, evaluator, y_scaler, history, info, val_pred = train_mlp_variant(
            name, X_fit_proc, y_fit, X_val_proc, y_val, hdims, dropout=drop, target_mode=tmode
        )
        arch_rows.append(info)
        arch_histories[name] = history["val_loss"]
        trained_dl[name] = (trainer, evaluator, y_scaler, tmode)
        print(
            f" - {name:22s} | Val MAE: {info['val_mae']:6.2f} | Val RMSE: {info['val_rmse']:6.2f} | "
            f"RMSLE: {info['val_rmsle']:.4f} | R2: {info['val_r2']:.4f} | BestEp: {info['best_epoch']:3d} | {info['train_time_sec']}s"
        )

    arch_df = pd.DataFrame(arch_rows).sort_values("val_rmse").reset_index(drop=True)
    arch_df.to_csv(RESULT_DIR / "dl_architecture_comparison.csv", index=False, encoding="utf-8-sig")

    # 아키텍처 비교 차트 저장
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    for name, losses in arch_histories.items():
        if "(Std)" in name:
            axes[0].plot(losses, label=name)
    axes[0].set_title("Validation Loss Curves (Standardized Target)")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("MSE Loss (Standardized)")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.3)

    arch_sorted = arch_df.sort_values("val_rmse", ascending=True)
    axes[1].barh(arch_sorted["name"], arch_sorted["val_rmse"], color="#1f77b4")
    axes[1].set_title("Validation RMSE by MLP Configuration (Original cnt)")
    axes[1].set_xlabel("Validation RMSE (Lower is Better)")
    axes[1].invert_yaxis()
    axes[1].grid(axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "dl_architecture_comparison.png", dpi=160)
    plt.close()

    # 4. Validation 세트 공정 비교: Day1 ML 5종 vs Day2 최적 DL (동일 Fit -> Val)
    print("\n=== Validation 세트 공정 비교: Day1 ML vs Day2 PyTorch MLP ===")
    ml_estimators = {
        "Dummy (Mean)": DummyRegressor(strategy="mean"),
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(alpha=1.0, random_state=RANDOM_STATE),
        "Random Forest": RandomForestRegressor(n_estimators=100, max_depth=18, random_state=RANDOM_STATE, n_jobs=-1),
        "Hist Gradient Boosting": HistGradientBoostingRegressor(max_iter=150, learning_rate=0.1, random_state=RANDOM_STATE),
    }

    val_comp_rows = []
    for ml_name, est in ml_estimators.items():
        t0 = time.perf_counter()
        if ml_name == "Dummy (Mean)":
            pipe = Pipeline([("prep", build_day1_cyclical_preprocessor()), ("model", est)])
        else:
            pipe = TransformedTargetRegressor(
                regressor=Pipeline([("prep", build_day1_cyclical_preprocessor()), ("model", est)]),
                func=np.log1p,
                inverse_func=np.expm1,
            )
        pipe.fit(X_fit_df, y_fit)
        pred_val = np.clip(pipe.predict(X_val_df), 0, None)
        elapsed = time.perf_counter() - t0
        val_comp_rows.append(compute_metrics(ml_name, y_val, pred_val, {"Family": "Machine Learning", "Train_Time_Sec": round(elapsed, 2)}))

    for _, row in arch_df.iterrows():
        val_comp_rows.append({
            "Model": row["name"],
            "MAE": row["val_mae"],
            "RMSE": row["val_rmse"],
            "RMSLE": row["val_rmsle"],
            "R2": row["val_r2"],
            "Family": "Deep Learning (MLP)",
            "Train_Time_Sec": row["train_time_sec"],
        })

    val_comp_df = pd.DataFrame(val_comp_rows).sort_values("RMSE").reset_index(drop=True)
    val_comp_df.to_csv(RESULT_DIR / "validation_ml_vs_dl.csv", index=False, encoding="utf-8-sig")
    print(val_comp_df.to_string(index=False))

    # 5. 최종 Test 세트 공정 비교 (3,488행, 2012-08-07 ~ 2012-12-31)
    print("\n=== 최종 Test 세트 공정 비교 (Development 재학습 ML & Best DL) ===")
    test_comp_rows = []
    test_preds_dict = {}

    # 5-1. ML 모델 (Development 전체 재학습 — Day1과 동일)
    for ml_name in ["Random Forest", "Hist Gradient Boosting"]:
        est = ml_estimators[ml_name]
        pipe = TransformedTargetRegressor(
            regressor=Pipeline([("prep", build_day1_cyclical_preprocessor()), ("model", est)]),
            func=np.log1p,
            inverse_func=np.expm1,
        )
        t0 = time.perf_counter()
        pipe.fit(X_dev_df, y_dev)
        pred_test = np.clip(pipe.predict(X_test_df), 0, None)
        elapsed = time.perf_counter() - t0
        test_comp_rows.append(compute_metrics(f"{ml_name} (Dev)", y_test, pred_test, {"Family": "Machine Learning", "Train_Time_Sec": round(elapsed, 2)}))
        test_preds_dict[ml_name] = pred_test

    # 5-2. Fit 기준 최적 DL 모델들 (Test 직접 평가)
    best_std_name = arch_df[arch_df["target_mode"] == "standard"].iloc[0]["name"]
    best_log_name = arch_df[arch_df["target_mode"] == "log1p"].iloc[0]["name"]

    for dl_name in [best_std_name, best_log_name]:
        trainer, evaluator, y_scaler, tmode = trained_dl[dl_name]
        y_test_dummy_scaled = (
            y_scaler.transform(y_test.reshape(-1, 1)) if tmode == "standard" else np.log1p(y_test.reshape(-1, 1))
        )
        _, _, pred_test = evaluator.evaluate(
            X_test_proc_fit, y_test_dummy_scaled, y_scaler, target_mode=tmode, clip_non_negative=True
        )
        test_comp_rows.append(
            compute_metrics(f"{dl_name} (Fit)", y_test, pred_test, {"Family": "Deep Learning (MLP)", "Train_Time_Sec": "-"})
        )
        test_preds_dict[dl_name] = pred_test

    # 5-3. Development 전체(13,891행) 활용 재학습 DL 모델 (Dev 내부 마지막 15% 날짜를 Early Stopping 검증용으로 사용)
    dev_dates = np.sort(dev_df[DATE_COL].unique())
    inner_split = int(len(dev_dates) * 0.85)
    inner_tr_df = dev_df[dev_df[DATE_COL] < pd.Timestamp(dev_dates[inner_split])].copy()
    inner_va_df = dev_df[dev_df[DATE_COL] >= pd.Timestamp(dev_dates[inner_split])].copy()

    dev_prep = build_day1_cyclical_preprocessor()
    X_in_tr = dev_prep.fit_transform(inner_tr_df[feature_cols])
    X_in_va = dev_prep.transform(inner_va_df[feature_cols])
    X_te_dev = dev_prep.transform(X_test_df)
    if hasattr(X_in_tr, "toarray"):
        X_in_tr, X_in_va, X_te_dev = X_in_tr.toarray(), X_in_va.toarray(), X_te_dev.toarray()
    X_in_tr = np.asarray(X_in_tr, dtype=np.float32)
    X_in_va = np.asarray(X_in_va, dtype=np.float32)
    X_te_dev = np.asarray(X_te_dev, dtype=np.float32)

    best_std_row = arch_df[arch_df["target_mode"] == "standard"].iloc[0]
    best_hdims = tuple(eval(best_std_row["hidden_dims"]))
    best_drop = float(best_std_row["dropout"])

    for tmode, label in [("standard", "PyTorch MLP Best (Dev, Std)"), ("log1p", "PyTorch MLP Best (Dev, Log1p)")]:
        hdims_use = best_hdims if tmode == "standard" else (128, 64)
        drop_use = best_drop if tmode == "standard" else 0.0
        trainer_d, eval_d, y_sc_d, hist_d, info_d, _ = train_mlp_variant(
            label,
            X_in_tr,
            inner_tr_df[TARGET_COL].to_numpy(),
            X_in_va,
            inner_va_df[TARGET_COL].to_numpy(),
            hdims_use,
            dropout=drop_use,
            target_mode=tmode,
        )
        y_te_sc = y_sc_d.transform(y_test.reshape(-1, 1)) if tmode == "standard" else np.log1p(y_test.reshape(-1, 1))
        _, _, pred_te = eval_d.evaluate(X_te_dev, y_te_sc, y_sc_d, target_mode=tmode, clip_non_negative=True)
        test_comp_rows.append(
            compute_metrics(label, y_test, pred_te, {"Family": "Deep Learning (MLP)", "Train_Time_Sec": info_d["train_time_sec"]})
        )
        test_preds_dict[label] = pred_te

        if tmode == "log1p":
            torch.save(trainer_d.model.state_dict(), MODEL_DIR / "best_bike_sharing_mlp_day1split.pth")
            joblib.dump(dev_prep, MODEL_DIR / "best_day1_cyclical_preprocessor.joblib")

    test_comp_df = pd.DataFrame(test_comp_rows).sort_values("RMSE").reset_index(drop=True)
    test_comp_df.to_csv(RESULT_DIR / "ml_vs_dl_test_comparison.csv", index=False, encoding="utf-8-sig")
    print(test_comp_df.to_string(index=False))

    # 6. 시각화 1: Test ML vs DL 성능 비교 차트
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    colors = ["#2ca02c" if f == "Machine Learning" else "#1f77b4" for f in test_comp_df["Family"]]
    axes[0].barh(test_comp_df["Model"], test_comp_df["RMSE"], color=colors)
    axes[0].set_title("Test RMSE: Machine Learning vs PyTorch MLP")
    axes[0].set_xlabel("Test RMSE (Lower is Better)")
    axes[0].invert_yaxis()
    axes[0].grid(axis="x", alpha=0.3)

    axes[1].barh(test_comp_df["Model"], test_comp_df["R2"], color=colors)
    axes[1].set_title("Test R2 Score: Machine Learning vs PyTorch MLP")
    axes[1].set_xlabel("Test R2 (Higher is Better)")
    axes[1].set_xlim(0.75, 0.95)
    axes[1].invert_yaxis()
    axes[1].grid(axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "ml_vs_dl_comparison.png", dpi=160)
    plt.close()

    # 7. 시각화 2: Test 첫 1주일 시계열 예측 비교 (HistGB vs PyTorch MLP Best Dev Log1p vs Actual)
    ts = pd.to_datetime(test_df[DATE_COL]) + pd.to_timedelta(test_df["hr"], unit="h")
    n_week = 24 * 7
    plt.figure(figsize=(14, 5))
    plt.plot(ts.iloc[:n_week], y_test[:n_week], label="Actual", color="black", linewidth=2)
    plt.plot(ts.iloc[:n_week], test_preds_dict["Hist Gradient Boosting"][:n_week], label="Hist Gradient Boosting (ML)", linestyle="--", alpha=0.9)
    plt.plot(ts.iloc[:n_week], test_preds_dict["PyTorch MLP Best (Dev, Log1p)"][:n_week], label="PyTorch MLP (DL, Log1p)", alpha=0.85)
    plt.xticks(rotation=25)
    plt.ylabel("Hourly Rentals (cnt)")
    plt.title("First Week of Test Period: Actual vs ML vs DL")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "test_first_week_ml_vs_dl.png", dpi=160)
    plt.close()

    # 8. 시각화 3: 잔차 분포 비교
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    res_ml = y_test - test_preds_dict["Hist Gradient Boosting"]
    res_dl = y_test - test_preds_dict["PyTorch MLP Best (Dev, Log1p)"]
    axes[0].hist(res_ml, bins=40, alpha=0.6, label=f"HistGB (std={res_ml.std():.1f})", color="#2ca02c")
    axes[0].hist(res_dl, bins=40, alpha=0.5, label=f"PyTorch MLP (std={res_dl.std():.1f})", color="#1f77b4")
    axes[0].axvline(0, color="red", linestyle="--")
    axes[0].set_title("Residual Distribution Comparison (Test Set)")
    axes[0].set_xlabel("Residual (Actual - Predicted)")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].scatter(y_test, test_preds_dict["PyTorch MLP Best (Dev, Log1p)"], alpha=0.3, s=12, color="#1f77b4", label="PyTorch MLP (Log1p)")
    max_v = max(y_test.max(), test_preds_dict["PyTorch MLP Best (Dev, Log1p)"].max())
    axes[1].plot([0, max_v], [0, max_v], "r--", linewidth=2)
    axes[1].set_title("Actual vs Predicted (PyTorch MLP Best Dev Log1p)")
    axes[1].set_xlabel("Actual Rentals")
    axes[1].set_ylabel("Predicted Rentals")
    axes[1].grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "residuals_ml_vs_dl.png", dpi=160)
    plt.close()

    print("\n[+] Day1 vs Day2 공정 비교 및 아키텍처 실험 완료!")


if __name__ == "__main__":
    main()
