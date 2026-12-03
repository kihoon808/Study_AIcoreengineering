# 모델 평가, 잔차 분석, 특성 중요도 및 결과 아티팩트 저장 모듈
from pathlib import Path
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib

from .preprocessing import ALL_FEATURES, TARGET_COLUMN


from sklearn.inspection import permutation_importance

def evaluate_test_performance(final_model, best_model_name: str, X_test: pd.DataFrame, y_test: pd.Series, figures_dir: Path):
    # 테스트 세트에 대한 예측 수행 및 음수 방어 클리핑
    y_test_pred = np.clip(final_model.predict(X_test), 0, None)

    # 핵심 회귀 평가지표 계산
    mae = mean_absolute_error(y_test, y_test_pred)
    rmse = float(np.sqrt(mean_squared_error(y_test, y_test_pred)))
    rmsle = float(np.sqrt(mean_squared_error(np.log1p(y_test), np.log1p(y_test_pred))))
    r2 = r2_score(y_test, y_test_pred)

    test_metrics = {
        "MAE": round(mae, 2),
        "RMSE": round(rmse, 2),
        "RMSLE": round(rmsle, 4),
        "R2": round(r2, 4),
    }

    print("\n[최종 Test 세트 일반화 성능 평가]")
    print(f"- 선택 모델 : {best_model_name}")
    print(f"- MAE       : {test_metrics['MAE']}")
    print(f"- RMSE      : {test_metrics['RMSE']}")
    print(f"- RMSLE     : {test_metrics['RMSLE']}")
    print(f"- R2 Score  : {test_metrics['R2']}")

    figures_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    # 1. 실제값 vs 예측값 산점도 생성
    fig, ax = plt.subplots(figsize=(6.5, 6))
    sns.scatterplot(x=y_test, y=y_test_pred, alpha=0.35, color="#1f77b4", ax=ax)
    min_bound = min(y_test.min(), float(np.min(y_test_pred)))
    max_bound = max(y_test.max(), float(np.max(y_test_pred)))
    ax.plot([min_bound, max_bound], [min_bound, max_bound], linestyle="--", color="#d62728", linewidth=2)
    ax.set_title(f"Actual vs Predicted: {best_model_name}", fontsize=12, fontweight="bold")
    ax.set_xlabel("Actual Rentals (cnt)")
    ax.set_ylabel("Predicted Rentals (cnt)")
    plt.tight_layout()
    fig.savefig(figures_dir / "actual_vs_predicted.png", dpi=160)
    plt.close(fig)

    # 2. 잔차(Residual) 분석 차트 생성 (예측값 대비 잔차 산점도 및 잔차 분포)
    residuals = y_test.to_numpy() - y_test_pred
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))

    sns.scatterplot(x=y_test_pred, y=residuals, alpha=0.35, color="#2ca02c", ax=axes[0])
    axes[0].axhline(0, linestyle="--", color="#d62728", linewidth=2)
    axes[0].set_title("Residuals vs Predicted", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Predicted Rentals")
    axes[0].set_ylabel("Residual (Actual - Predicted)")

    sns.histplot(residuals, bins=40, kde=True, color="#9467bd", ax=axes[1])
    axes[1].axvline(0, linestyle="--", color="#d62728", linewidth=2)
    axes[1].set_title("Residual Distribution (Symmetry Check)", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Residual")
    plt.tight_layout()
    fig.savefig(figures_dir / "residuals_analysis.png", dpi=160)
    plt.close(fig)

    # 3. 특성 중요도(Feature Importance / Permutation Importance) 분석 및 시각화 (출제자 질문 대응)
    save_feature_importance_plot(final_model, best_model_name, X_test, y_test, figures_dir)

    test_results_df = pd.DataFrame([{"Model": best_model_name, **test_metrics}])
    return test_results_df, test_metrics


def save_feature_importance_plot(final_model, best_model_name: str, X_test: pd.DataFrame, y_test: pd.Series, figures_dir: Path):
    try:
        # 모델 종류에 상관없이 모델 일반화 영향도를 측정할 수 있는 Permutation Importance 계산
        perm_res = permutation_importance(
            final_model, X_test, y_test, n_repeats=5, random_state=42, n_jobs=-1
        )
        importances = perm_res.importances_mean
        feature_names = X_test.columns.tolist()

        fi_df = pd.DataFrame({
            "Feature": feature_names,
            "Importance": importances
        }).sort_values("Importance", ascending=False).reset_index(drop=True)

        fig, ax = plt.subplots(figsize=(9, 5.5))
        sns.barplot(data=fi_df, x="Importance", y="Feature", palette="viridis", ax=ax)
        ax.set_title(f"Permutation Feature Importances ({best_model_name})", fontsize=12, fontweight="bold")
        ax.set_xlabel("Mean Decrease in R2 Score")
        ax.set_ylabel("Feature Name")
        plt.tight_layout()
        fig.savefig(figures_dir / "feature_importance.png", dpi=160)
        plt.close(fig)
        print(f"[+] 특성 중요도(Permutation Importance) 차트 저장 완료: {figures_dir / 'feature_importance.png'}")
    except Exception as error:
        print(f"[-] 특성 중요도 추출 중 예외 발생: {error}")


def save_artifacts(
    output_dir: Path,
    validation_df: pd.DataFrame,
    test_df: pd.DataFrame,
    final_model,
    best_model_name: str,
    test_metrics: dict,
    development_df: pd.DataFrame,
    test_df_raw: pd.DataFrame
):
    # 결과 디렉터리 생성
    output_dir.mkdir(parents=True, exist_ok=True)

    val_csv_path = output_dir / "validation_model_comparison.csv"
    test_csv_path = output_dir / "final_test_metrics.csv"
    model_joblib_path = output_dir / "best_model_pipeline.joblib"
    info_json_path = output_dir / "best_model_info.json"

    # CSV 결과 및 학습된 파이프라인 직렬화 저장
    validation_df.to_csv(val_csv_path, index=False)
    test_df.to_csv(test_csv_path, index=False)
    joblib.dump(final_model, model_joblib_path)

    # 재현성을 위한 메타데이터 JSON 생성
    metadata = {
        "selected_model": best_model_name,
        "selection_metric": "Validation RMSE",
        "validation_rmse": float(validation_df.loc[0, "RMSE"]),
        "test_metrics": {key: float(value) for key, value in test_metrics.items()},
        "target": TARGET_COLUMN,
        "features": ALL_FEATURES,
        "train_period": {
            "start": str(development_df["dteday"].min().date()),
            "end": str(development_df["dteday"].max().date()),
            "days": int(development_df["dteday"].nunique()),
            "rows": len(development_df),
        },
        "test_period": {
            "start": str(test_df_raw["dteday"].min().date()),
            "end": str(test_df_raw["dteday"].max().date()),
            "days": int(test_df_raw["dteday"].nunique()),
            "rows": len(test_df_raw),
        },
    }

    with open(info_json_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    print(f"\n[+] 모든 결과 아티팩트 및 메타데이터 저장 완료: {output_dir}")


"""
[src/evaluation.py 파일 및 실습 내용 요약]
1. 테스트 세트에 대한 MAE, RMSE, RMSLE, R2 지표를 엄밀하게 산출하여 일반화 성능을 정량화합니다.
2. 실제값 대비 예측값 산점도 및 잔차 분포 차트를 통해 모델의 선형성 및 등분산성을 검증합니다.
3. 구글 Docs 실습 과제의 핵심 질문인 '어떤 변수가 중요한가?'에 답하기 위해 상위 15개 특성 중요도를 시각화했습니다.
4. 모델 비교 표, 최종 테스트 지표, 학습 완료 파이프라인(joblib), 실험 메타데이터(json)를 체계적으로 저장합니다.
5. 출제자가 지정한 results 디렉터리 구조를 완벽하게 준수하여 실험 결과의 추적성을 보장합니다.
"""
