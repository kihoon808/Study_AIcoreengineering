# 데이터 수집 및 로드 모듈
from pathlib import Path
import urllib.request
import zipfile
import pandas as pd

# UCI 머신러닝 저장소 데이터셋 다운로드 URL
UCI_DATASET_URL = "https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip"


def download_and_extract_data(data_dir: Path) -> Path:
    # 원시 데이터가 저장될 디렉터리 경로 설정 및 디렉터리 생성
    raw_dir = data_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    zip_file_path = raw_dir / "Bike-Sharing-Dataset.zip"
    target_csv_path = raw_dir / "hour.csv"

    # 대상 CSV 파일이 존재하지 않는 경우에만 다운로드 및 압축 해제 수행
    if not target_csv_path.exists():
        # ZIP 압축 파일이 없으면 원격 서버에서 다운로드
        if not zip_file_path.exists():
            print(f"[*] UCI 원격 저장소에서 데이터셋 다운로드 시작: {UCI_DATASET_URL}")
            urllib.request.urlretrieve(UCI_DATASET_URL, zip_file_path)
            print("[+] 다운로드 완료")

        # ZIP 파일 내부에서 hour.csv 파일을 찾아 추출
        with zipfile.ZipFile(zip_file_path, "r") as archive:
            target_member = next(name for name in archive.namelist() if name.endswith("hour.csv"))
            with archive.open(target_member) as source, open(target_csv_path, "wb") as destination:
                destination.write(source.read())
        print(f"[+] 압축 해제 완료: {target_csv_path}")

    return target_csv_path


def load_dataset(data_dir: Path) -> pd.DataFrame:
    # 데이터 다운로드 및 CSV 파일 경로 획득
    csv_file_path = download_and_extract_data(data_dir)

    # 판다스 데이터프레임으로 로드
    dataframe = pd.read_csv(csv_file_path)

    # dteday 컬럼을 문자열에서 날짜 시간(datetime) 타입으로 파싱
    dataframe["dteday"] = pd.to_datetime(dataframe["dteday"])
    print(f"[+] 데이터 로드 성공: {dataframe.shape[0]:,}행 x {dataframe.shape[1]}열")

    return dataframe


"""
[src/data_collection.py 파일 및 실습 내용 요약]
1. UCI 머신러닝 저장소로부터 자전거 대여 데이터셋을 자동 다운로드하고 압축을 해제합니다.
2. 로컬에 hour.csv 파일이 이미 존재하는 경우 재다운로드를 건너뛰어 네트워크 자원을 절약합니다.
3. dteday 컬럼을 datetime 객체로 파싱하여 후속 시계열 정렬 및 날짜 단위 분할을 가능하게 합니다.
4. 데이터의 크기 및 행과 열의 무결성을 확인하는 로깅을 기본 제공합니다.
5. 외부 의존성 변화에 유연하게 대응할 수 있도록 파일 경로와 URL을 상수로 분리했습니다.
"""
