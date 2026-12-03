import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


class CyclicalFeatureTransformer(BaseEstimator, TransformerMixin):
    """시간(hr)과 월(mnth)의 순환 특성을 sin/cos 삼각함수로 변환하는 변환기"""

    def fit(self, X, y=None):
        self.n_features_in_ = X.shape[1] if hasattr(X, "shape") else 2
        return self

    def get_feature_names_out(self, input_features=None):
        return np.array(["hr_sin", "hr_cos", "mnth_sin", "mnth_cos"])

    def transform(self, X):
        if isinstance(X, pd.DataFrame):
            hr = X["hr"].to_numpy(dtype=float)
            mnth = X["mnth"].to_numpy(dtype=float)
        else:
            hr = X[:, 0].astype(float)
            mnth = X[:, 1].astype(float)

        hr_sin = np.sin(2.0 * np.pi * hr / 24.0)
        hr_cos = np.cos(2.0 * np.pi * hr / 24.0)
        mnth_sin = np.sin(2.0 * np.pi * (mnth - 1.0) / 12.0)
        mnth_cos = np.cos(2.0 * np.pi * (mnth - 1.0) / 12.0)
        return np.column_stack([hr_sin, hr_cos, mnth_sin, mnth_cos])


def build_preprocessing_pipeline(
    numeric_features,
    categorical_features,
    imputer_strategy="median",
    scaler_strategy="standard",
    encoder_strategy="onehot",
    random_state=42,
):
    """Notion [실습3] API 호환 전처리 파이프라인 생성 함수"""
    num_steps = [("imputer", SimpleImputer(strategy=imputer_strategy))]
    if scaler_strategy == "standard":
        num_steps.append(("scaler", StandardScaler()))
    numeric_pipeline = Pipeline(steps=num_steps)

    cat_steps = [("imputer", SimpleImputer(strategy="most_frequent"))]
    if encoder_strategy == "onehot":
        cat_steps.append(("encoder", OneHotEncoder(handle_unknown="ignore")))
    categorical_pipeline = Pipeline(steps=cat_steps)

    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric_features),
            ("categorical", categorical_pipeline, categorical_features),
        ]
    )


def build_day1_cyclical_preprocessor():
    """Day1과 동일한 순환형(sin/cos) + 수치형 + 범주형 전처리 파이프라인"""
    numeric_features = ["temp", "hum", "windspeed"]
    cyclical_features = ["hr", "mnth"]
    categorical_features = ["season", "yr", "holiday", "weekday", "workingday", "weathersit"]

    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    cyclical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("cyclical_transform", CyclicalFeatureTransformer()),
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])

    return ColumnTransformer([
        ("numeric", numeric_pipe, numeric_features),
        ("cyclical", cyclical_pipe, cyclical_features),
        ("categorical", categorical_pipe, categorical_features),
    ])


def split_data_by_date_day1(dataframe: pd.DataFrame, test_size: float = 0.20, val_size_within_train: float = 0.20):
    """Day1과 100% 동일한 날짜 경계 기반 시계열 분할"""
    unique_dates = np.sort(dataframe["dteday"].unique())
    test_split_index = int(len(unique_dates) * (1.0 - test_size))
    test_start_date = pd.Timestamp(unique_dates[test_split_index])

    development_df = dataframe[dataframe["dteday"] < test_start_date].copy()
    test_df = dataframe[dataframe["dteday"] >= test_start_date].copy()

    dev_unique_dates = np.sort(development_df["dteday"].unique())
    val_split_index = int(len(dev_unique_dates) * (1.0 - val_size_within_train))
    val_start_date = pd.Timestamp(dev_unique_dates[val_split_index])

    fit_df = development_df[development_df["dteday"] < val_start_date].copy()
    val_df = development_df[development_df["dteday"] >= val_start_date].copy()

    assert fit_df["dteday"].max() < val_df["dteday"].min()
    assert val_df["dteday"].max() < test_df["dteday"].min()

    return development_df, fit_df, val_df, test_df
