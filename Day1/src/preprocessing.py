# 데이터 전처리 및 시계열 분할 모듈
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# 타깃 및 특성 정의
TARGET_COLUMN = "cnt"

# 다중공선성을 방지하기 위해 atemp(체감온도)를 제외하고 temp(실제온도)를 기본 수치형 변수로 채택
NUMERIC_FEATURES = ["temp", "hum", "windspeed"]

# 하루(24시간) 및 1년(12개월)의 주기성을 보존하기 위한 순환형 변수
CYCLICAL_FEATURES = ["hr", "mnth"]

# 계절, 연도, 공휴일, 요일, 근무일, 날씨 상태 범주형 변수
CATEGORICAL_FEATURES = ["season", "yr", "holiday", "weekday", "workingday", "weathersit"]

# 전체 입력 피처 목록 (타깃 누수 방지를 위해 casual, registered 및 단순 식별자 instant, dteday 제외)
ALL_FEATURES = NUMERIC_FEATURES + CYCLICAL_FEATURES + CATEGORICAL_FEATURES


class CyclicalFeatureTransformer(BaseEstimator, TransformerMixin):
    # 시간(hr) 및 월(mnth)의 순환 특성을 삼각함수(sin, cos)로 변환하는 Scikit-Learn 호환 변환기
    def __init__(self):
        pass

    def fit(self, X, y=None):
        # 학습 단계에서 피처 수 저장 (Scikit-Learn의 check_is_fitted 규약 준수)
        self.n_features_in_ = X.shape[1] if hasattr(X, "shape") else 2
        return self

    def get_feature_names_out(self, input_features=None):
        # 파이프라인 후속 단계 및 Feature Importance 해석을 위한 변환 컬럼명 반환
        return np.array(["hr_sin", "hr_cos", "mnth_sin", "mnth_cos"])

    def transform(self, X):
        # 데이터프레임 또는 넘파이 배열 입력 처리
        if isinstance(X, pd.DataFrame):
            hr = X["hr"].to_numpy(dtype=float)
            mnth = X["mnth"].to_numpy(dtype=float)
        else:
            # 넘파이 배열일 경우 첫 번째 열을 hr, 두 번째 열을 mnth로 간주
            hr = X[:, 0].astype(float)
            mnth = X[:, 1].astype(float)

        # 24시간 주기 삼각함수 변환 (23시와 0시가 연속됨을 표현)
        hr_sin = np.sin(2.0 * np.pi * hr / 24.0)
        hr_cos = np.cos(2.0 * np.pi * hr / 24.0)

        # 12개월 주기 삼각함수 변환 (12월과 1월이 연속됨을 표현)
        mnth_sin = np.sin(2.0 * np.pi * (mnth - 1.0) / 12.0)
        mnth_cos = np.cos(2.0 * np.pi * (mnth - 1.0) / 12.0)

        # 4개의 순환 특성 열로 결합하여 반환
        return np.column_stack([hr_sin, hr_cos, mnth_sin, mnth_cos])


def split_data_by_date(dataframe: pd.DataFrame, test_size: float = 0.20, val_size_within_train: float = 0.20):
    # 시계열 순서 보존 및 미래 데이터 누수 방지를 위한 날짜 단위 정렬 및 순차 분할
    unique_dates = np.sort(dataframe["dteday"].unique())

    # 테스트 세트 분할 시점 산출 (마지막 20% 기간)
    test_split_index = int(len(unique_dates) * (1.0 - test_size))
    test_start_date = pd.Timestamp(unique_dates[test_split_index])

    development_df = dataframe[dataframe["dteday"] < test_start_date].copy()
    test_df = dataframe[dataframe["dteday"] >= test_start_date].copy()

    # 개발용 데이터 내에서 검증(Validation) 세트 분할 (개발 데이터의 마지막 20% 기간)
    dev_unique_dates = np.sort(development_df["dteday"].unique())
    val_split_index = int(len(dev_unique_dates) * (1.0 - val_size_within_train))
    val_start_date = pd.Timestamp(dev_unique_dates[val_split_index])

    fit_df = development_df[development_df["dteday"] < val_start_date].copy()
    val_df = development_df[development_df["dteday"] >= val_start_date].copy()

    # 분할 구간 무결성 검증 (순서 역전 및 데이터 중복 방지)
    assert fit_df["dteday"].max() < val_df["dteday"].min(), "Fit 세트와 Validation 세트 간 날짜 역전 오류"
    assert val_df["dteday"].max() < test_df["dteday"].min(), "Validation 세트와 Test 세트 간 날짜 역전 오류"

    print("\n[시계열 데이터 순차 분할 요약]")
    print(f"- Train/Fit  : {fit_df['dteday'].min().date()} ~ {fit_df['dteday'].max().date()} | {len(fit_df):,}행 ({fit_df['dteday'].nunique():,}일)")
    print(f"- Validation : {val_df['dteday'].min().date()} ~ {val_df['dteday'].max().date()} | {len(val_df):,}행 ({val_df['dteday'].nunique():,}일)")
    print(f"- Test       : {test_df['dteday'].min().date()} ~ {test_df['dteday'].max().date()} | {len(test_df):,}행 ({test_df['dteday'].nunique():,}일)")

    return development_df, fit_df, val_df, test_df


def build_preprocessor() -> ColumnTransformer:
    # 1. 수치형 변수 파이프라인: 결측치 중앙값 대체 후 표준화 스케일링
    numeric_pipe = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    # 2. 순환형 변수 파이프라인: 결측치 최빈값 대체 후 sin/cos 변환
    cyclical_pipe = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("cyclical_transform", CyclicalFeatureTransformer()),
    ])

    # 3. 범주형 변수 파이프라인: 결측치 최빈값 대체 후 원핫인코딩(알 수 없는 범주 무시)
    categorical_pipe = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])

    # ColumnTransformer를 통해 특성 유형별 변환기를 통합
    preprocessor = ColumnTransformer(transformers=[
        ("numeric", numeric_pipe, NUMERIC_FEATURES),
        ("cyclical", cyclical_pipe, CYCLICAL_FEATURES),
        ("categorical", categorical_pipe, CATEGORICAL_FEATURES),
    ])

    return preprocessor


"""
[src/preprocessing.py 파일 및 실습 내용 요약]
1. 시계열 데이터 누수(Data Leakage)를 방지하기 위해 날짜 단위의 엄격한 순차 분할(Train/Val/Test)을 수행합니다.
2. 온도(temp)와 체감온도(atemp) 간의 다중공선성을 사전에 제거하여 모델의 안정성을 제고했습니다.
3. 시간(hr)과 월(mnth)의 주기적 성질을 sin/cos 삼각함수로 변환하는 커스텀 Cyclical 변환기를 구현했습니다.
4. 범주형 변수 원핫인코딩과 수치형 표준화를 결합한 Scikit-Learn 전처리 파이프라인을 구축했습니다.
5. 학습용 통계치가 검증 및 테스트 세트에 유출되지 않도록 전처리 흐름을 견고하게 캡슐화했습니다.
"""
