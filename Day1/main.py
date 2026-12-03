# 자전거 대여 수요 예측 메인 실행 스크립트
from pathlib import Path
import warnings

# src 내부 모듈 임포트
from src.data_collection import load_dataset
from src.eda import perform_eda_and_save_visualizations
from src.evaluation import evaluate_test_performance, save_artifacts
from src.modeling import evaluate_candidate_models, train_final_selected_model
from src.preprocessing import ALL_FEATURES, TARGET_COLUMN, split_data_by_date


def run_pipeline():
    # 경고 메시지 필터링
    warnings.filterwarnings("ignore")

    # 프로젝트 기준 디렉터리 및 결과 저장 경로 정의 (구글 Docs 가이드 구조 준수)
    base_dir = Path(__file__).resolve().parent
    data_dir = base_dir / "data"
    results_dir = base_dir / "results"
    figures_dir = results_dir / "figures"

    print("=" * 70)
    print(" 자전거 대여 수요 예측 (Bike Sharing Demand Regression Pipeline)")
    print("=" * 70)

    # 1. 원시 데이터셋 다운로드 및 로드
    # UCI 머신러닝 저장소의 hour.csv를 로컬에 준비
    df = load_dataset(data_dir)

    # 2. 시계열 순서 보존을 위한 날짜 기준 순차 분할 (Train / Val / Test)
    # 미래 데이터 누수를 방지하기 위해 일자 단위 경계 분할 적용
    development_df, fit_df, val_df, test_df = split_data_by_date(df)

    # 3. 탐색적 데이터 분석(EDA) 수행 및 차트 저장
    # 테스트 세트의 사전 오염을 막기 위해 Fit 세트만을 대상으로 시각화
    perform_eda_and_save_visualizations(fit_df, figures_dir)

    # 4. 입력 특성(X) 및 타깃 변수(y) 추출
    X_fit, y_fit = fit_df[ALL_FEATURES], fit_df[TARGET_COLUMN]
    X_val, y_val = val_df[ALL_FEATURES], val_df[TARGET_COLUMN]
    X_train, y_train = development_df[ALL_FEATURES], development_df[TARGET_COLUMN]
    X_test, y_test = test_df[ALL_FEATURES], test_df[TARGET_COLUMN]

    # 5. 후보 베이스라인 및 머신러닝 모델 비교 평가 (Validation 세트 기준)
    # Dummy, Linear, Ridge, Random Forest, Hist Gradient Boosting 성능 비교
    val_comparison_df, best_model_name, _ = evaluate_candidate_models(X_fit, y_fit, X_val, y_val)

    # 6. 최적 모델을 전체 개발 세트(Train + Validation)로 재학습
    # 검증을 마친 최적 모델 아키텍처의 정보 손실을 최소화하기 위해 통합 재학습
    final_pipeline = train_final_selected_model(best_model_name, X_train, y_train)

    # 7. 최종 Test 세트 일반화 성능 평가 및 오차/특성 중요도 분석
    # 실제값 vs 예측값, 잔차 분석 차트 및 상위 15개 Feature Importance 생성
    test_results_df, test_metrics = evaluate_test_performance(
        final_pipeline, best_model_name, X_test, y_test, figures_dir
    )

    # 8. 최종 결과 아티팩트 및 메타데이터 저장
    # results 디렉터리에 모델 joblib, 지표 CSV, 메타데이터 JSON 저장
    save_artifacts(
        output_dir=results_dir,
        validation_df=val_comparison_df,
        test_df=test_results_df,
        final_model=final_pipeline,
        best_model_name=best_model_name,
        test_metrics=test_metrics,
        development_df=development_df,
        test_df_raw=test_df
    )

    print("\n" + "=" * 70)
    print(" 전체 머신러닝 파이프라인 수행 및 결과 저장이 성공적으로 완료되었습니다.")
    print("=" * 70)


if __name__ == "__main__":
    run_pipeline()


"""
[main.py 파일 및 실습 내용 요약]
1. 데이터 수집부터 전처리, EDA, 모델 학습, 평가 및 아티팩트 저장까지 전체 라이프사이클을 조율합니다.
2. 구글 Docs 실습 가이드에서 제시한 src 패키지 기반의 모듈화 구조를 완벽하게 반영했습니다.
3. 시계열 누수 차단, log1p 타깃 변환, 다중공선성 제어, Cyclical 인코딩의 개선 사항을 모두 통합 실행합니다.
4. 검증 세트에서 자동 선별된 최적 모델을 전체 Train 데이터로 재학습하여 일반화 능력을 극대화했습니다.
5. results 디렉터리 내에 모델 가중치, 평가지표 테이블, 시각화 차트 5종을 체계적으로 산출합니다.
"""
