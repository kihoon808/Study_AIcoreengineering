import numpy as np


def generate_data(n_samples=200, random_state=42):
    """비선형 회귀용 가상 데이터 생성: y = 0.5x^2 + 2x + 1 + noise"""
    rng = np.random.default_rng(random_state)

    X = np.linspace(-2, 2, n_samples).reshape(-1, 1)
    noise = rng.normal(0, 0.2, size=(n_samples, 1))
    y = 0.5 * X**2 + 2 * X + 1 + noise

    return X, y


def split_data(X, y, test_size=0.2, random_state=42):
    """데이터를 Train과 Test로 분할"""
    rng = np.random.default_rng(random_state)

    indices = rng.permutation(len(X))
    test_count = int(len(X) * test_size)

    test_indices = indices[:test_count]
    train_indices = indices[test_count:]

    X_train = X[train_indices]
    y_train = y[train_indices]
    X_test = X[test_indices]
    y_test = y[test_indices]

    return X_train, X_test, y_train, y_test
