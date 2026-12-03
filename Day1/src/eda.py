# 탐색적 데이터 분석(EDA) 및 시각화 모듈
from pathlib import Path
import matplotlib
matplotlib.use("Agg")  # 백그라운드 비대화형 백엔드 사용
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from .preprocessing import NUMERIC_FEATURES, TARGET_COLUMN


def perform_eda_and_save_visualizations(fit_df: pd.DataFrame, output_figures_dir: Path):
    # 차트 저장 디렉터리 생성 및 Seaborn 스타일 설정
    output_figures_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", font="sans-serif")

    # 1. 타깃 변수(cnt) 원본 분포 및 로그 변환(log1p) 분포 비교 차트 생성
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
    sns.histplot(fit_df[TARGET_COLUMN], bins=40, kde=True, color="#1f77b4", ax=axes[0])
    axes[0].set_title("Original Distribution of Hourly Rentals (cnt)", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Hourly Rentals (cnt)")
    axes[0].set_ylabel("Frequency")

    # 우측 꼬리가 긴 왜도를 완화하기 위한 log1p 변환 분포 시각화
    log_cnt = np.log1p(fit_df[TARGET_COLUMN])
    sns.histplot(log_cnt, bins=40, kde=True, color="#2ca02c", ax=axes[1])
    axes[1].set_title("Log-Transformed Distribution: log1p(cnt)", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("log1p(cnt)")
    axes[1].set_ylabel("Frequency")
    plt.tight_layout()
    fig.savefig(output_figures_dir / "target_distribution_comparison.png", dpi=160)
    plt.close(fig)

    # 2. 시간대별, 요일별, 날씨 등급별 평균 대여량 추이 차트 생성
    fig, axes = plt.subplots(1, 3, figsize=(18, 4.5))

    # 시간대별 패턴 (출퇴근 피크 시간대 확인)
    hourly_avg = fit_df.groupby("hr", as_index=False)[TARGET_COLUMN].mean()
    sns.lineplot(data=hourly_avg, x="hr", y=TARGET_COLUMN, marker="o", color="#d62728", ax=axes[0])
    axes[0].set_title("Average Rentals by Hour of Day", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Hour (0 - 23)")
    axes[0].set_ylabel("Average Rentals")
    axes[0].set_xticks(range(0, 24, 2))

    # 요일별 패턴 (0=일요일, 6=토요일)
    weekday_avg = fit_df.groupby("weekday", as_index=False)[TARGET_COLUMN].mean()
    sns.barplot(data=weekday_avg, x="weekday", y=TARGET_COLUMN, palette="Blues_d", ax=axes[1])
    axes[1].set_title("Average Rentals by Day of Week", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Day of Week (0: Sun - 6: Sat)")
    axes[1].set_ylabel("Average Rentals")

    # 날씨 등급별 패턴 (1: 맑음, 4: 폭우/폭설)
    weather_avg = fit_df.groupby("weathersit", as_index=False)[TARGET_COLUMN].mean()
    sns.barplot(data=weather_avg, x="weathersit", y=TARGET_COLUMN, palette="Reds_d", ax=axes[2])
    axes[2].set_title("Average Rentals by Weather Situation", fontsize=12, fontweight="bold")
    axes[2].set_xlabel("Weather Situation (1: Clear - 4: Heavy Rain/Snow)")
    axes[2].set_ylabel("Average Rentals")
    plt.tight_layout()
    fig.savefig(output_figures_dir / "demand_patterns_by_context.png", dpi=160)
    plt.close(fig)

    # 3. 수치형 기상 변수와 타깃 변수 간의 피어슨 상관관계 히트맵 생성
    # 다중공선성을 검증하기 위해 원본 temp와 atemp를 모두 포함하여 상관관계 측정
    fig, ax = plt.subplots(figsize=(8.5, 6.5))
    corr_columns = ["temp", "atemp", "hum", "windspeed", TARGET_COLUMN]
    corr_matrix = fit_df[corr_columns].corr()
    sns.heatmap(corr_matrix, annot=True, cmap="coolwarm", center=0, fmt=".2f", linewidths=0.5, ax=ax)
    ax.set_title("Correlation Heatmap (temp vs atemp Collinearity)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    fig.savefig(output_figures_dir / "correlation_heatmap.png", dpi=160)
    plt.close(fig)

    print(f"[+] EDA 고해상도 시각화 차트 3종 저장 완료: {output_figures_dir}")


"""
[src/eda.py 파일 및 실습 내용 요약]
1. Train/Fit 데이터만을 활용하여 테스트 세트의 사전 오염 없이 데이터의 핵심 특성을 시각화합니다.
2. 타깃 변수(cnt)의 원본 및 log1p 변환 분포를 비교하여 왜도 완화 및 정규성 개선 효과를 검증했습니다.
3. 시간대(출퇴근 피크), 요일, 날씨 등급별 평균 수요 패턴을 분석하여 비즈니스 인사이트를 도출했습니다.
4. temp와 atemp 간 상관계수가 0.99에 육박함을 시각적으로 증명하여 atemp 배제의 타당성을 확보했습니다.
5. 보고서(REPORT.md)에 즉시 임베딩할 수 있도록 모든 그래프를 160 DPI 고해상도 이미지로 저장합니다.
"""
