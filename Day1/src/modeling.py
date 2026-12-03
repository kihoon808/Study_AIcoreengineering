# 모델 파이프라인 구축 및 학습 모듈
import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline

from .preprocessing import ALL_FEATURES, build_preprocessor

RANDOM_STATE = 42


def build_transformed_model_pipeline(estimator) -> TransformedTargetRegressor:
    # 1. Scikit-Learn 전처리기와 회귀 모델을 연결하는 기본 파이프라인 생성
    base_pipeline = Pipeline(steps=[
        ("preprocessor", build_preprocessor()),
        ("model", estimator),
    ])

    # 2. 타깃 변수(cnt)에 log1p 변환을 적용하고 예측 시 expm1으로 자동 복원하는 래퍼 생성
    # 자전거 대여량의 비음수성(>=0)을 보장하고 잔차의 정규성을 높임
    transformed_pipeline = TransformedTargetRegressor(
        regressor=base_pipeline,
        func=np.log1p,
        inverse_func=np.expm1
    )

    return transformed_pipeline


def evaluate_candidate_models(X_fit: pd.DataFrame, y_fit: pd.Series, X_val: pd.DataFrame, y_val: pd.Series):
    # 성능 비교 대상 후보 모델군 정의
    candidate_estimators = {
        "Dummy (Mean)": DummyRegressor(strategy="mean"),
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(alpha=1.0, random_state=RANDOM_STATE),
        "Random Forest": RandomForestRegressor(
            n_estimators=100,
            max_depth=18,
            random_state=RANDOM_STATE,
            n_jobs=-1
        ),
        "Hist Gradient Boosting": HistGradientBoostingRegressor(
            max_iter=150,
            learning_rate=0.1,
            random_state=RANDOM_STATE
        ),
    }

    validation_summary = []
    fitted_pipelines = {}

    print("\n[후보 베이스라인 및 머신러닝 모델 검증 시작]")
    for model_name, estimator in candidate_estimators.items():
        # Dummy 모델은 단순 평균 예측이므로 타깃 로그 변환 래퍼 없이 직접 파이프라인 구성
        if model_name == "Dummy (Mean)":
            pipeline = Pipeline(steps=[
                ("preprocessor", build_preprocessor()),
                ("model", estimator),
            ])
        else:
            pipeline = build_transformed_model_pipeline(estimator)

        # Fit 데이터셋 학습
        pipeline.fit(X_fit, y_fit)

        # Validation 세트 예측 및 음수 값 방어(Clip)
        y_val_pred = np.clip(pipeline.predict(X_val), 0, None)

        # 회귀 평가지표 산출
        mae = mean_absolute_error(y_val, y_val_pred)
        rmse = float(np.sqrt(mean_squared_error(y_val, y_val_pred)))
        r2 = r2_score(y_val, y_val_pred)

        # RMSLE(Root Mean Squared Logarithmic Error) 지표 추가 계산
        rmsle = float(np.sqrt(mean_squared_error(np.log1p(y_val), np.log1p(y_val_pred))))

        validation_summary.append({
            "Model": model_name,
            "MAE": round(mae, 2),
            "RMSE": round(rmse, 2),
            "RMSLE": round(rmsle, 4),
            "R2": round(r2, 4),
        })
        fitted_pipelines[model_name] = pipeline

        print(f" - {model_name:24s} | MAE: {mae:6.2f} | RMSE: {rmse:6.2f} | RMSLE: {rmsle:.4f} | R2: {r2:6.4f}")

    # 검증 RMSE 기준으로 정렬
    comparison_df = pd.DataFrame(validation_summary).sort_values("RMSE").reset_index(drop=True)
    best_model_name = comparison_df.loc[0, "Model"]
    print(f"\n[+] Validation RMSE 기준 최적 모델: {best_model_name}")

    return comparison_df, best_model_name, fitted_pipelines[best_model_name]


def instantiate_best_estimator(model_name: str):
    # 최적 모델 이름에 따라 새로운 추정기 객체 생성
    if model_name == "Dummy (Mean)":
        return DummyRegressor(strategy="mean")
    if model_name == "Linear Regression":
        return LinearRegression()
    if model_name == "Ridge Regression":
        return Ridge(alpha=1.0, random_state=RANDOM_STATE)
    if model_name == "Random Forest":
        return RandomForestRegressor(
            n_estimators=100,
            max_depth=18,
            random_state=RANDOM_STATE,
            n_jobs=-1
        )
    if model_name == "Hist Gradient Boosting":
        return HistGradientBoostingRegressor(
            max_iter=150,
            learning_rate=0.1,
            random_state=RANDOM_STATE
        )
    raise ValueError(f"지원하지 않는 모델 이름: {model_name}")


def train_final_selected_model(best_model_name: str, X_train: pd.DataFrame, y_train: pd.Series):
    # 검증을 마친 최적 모델 아키텍처를 전체 개발 세트(Train+Val)로 재학습
    estimator = instantiate_best_estimator(best_model_name)
    if best_model_name == "Dummy (Mean)":
        final_pipeline = Pipeline(steps=[
            ("preprocessor", build_preprocessor()),
            ("model", estimator),
        ])
    else:
        final_pipeline = build_transformed_model_pipeline(estimator)

    print(f"\n[*] 최적 모델({best_model_name}) 전체 Train 세트로 최종 재학습 수행...")
    final_pipeline.fit(X_train, y_train)
    print("[+] 최종 모델 재학습 완료")

    return final_pipeline


"""
[src/modeling.py 파일 및 실습 내용 요약]
1. TransformedTargetRegressor를 통해 타깃 변수의 log1p 학습 및 expm1 역변환을 자동화했습니다.
2. Dummy, Linear, Ridge, Random Forest, Hist Gradient Boosting의 5종 모델을 체계적으로 비교했습니다.
3. MAE, RMSE, R2 외에도 카운트 데이터 예측에 적합한 RMSLE 지표를 산출하여 다각도로 평가했습니다.
4. 검증 세트에서 최적의 일반화 성능을 기록한 모델을 자동 선별하는 로직을 구현했습니다.
5. 데이터 손실을 방지하기 위해 선정된 최적 모델을 전체 개발 세트(Train+Val)로 통합 재학습했습니다.
"""
