import numpy as np


def generate_data(n_samples=1000, random_state=42):
    """비선형 회귀 데이터 생성: y = 0.5x^2 + 2x + 1 + noise"""
    rng = np.random.default_rng(random_state)

    X = rng.uniform(-2, 2, size=(n_samples, 1))
    noise = rng.normal(0, 0.2, size=(n_samples, 1))
    y = 0.5 * X**2 + 2 * X + 1 + noise

    return X.astype(np.float32), y.astype(np.float32)


def split_data(X, y, test_size=0.2, validation_size=0.2, random_state=42):
    """Train / Validation / Test 분할"""
    rng = np.random.default_rng(random_state)
    indices = rng.permutation(len(X))

    n_test = int(len(X) * test_size)
    test_idx = indices[:n_test]

    remaining_idx = indices[n_test:]
    n_val = int(len(X) * validation_size)
    val_idx = remaining_idx[:n_val]
    train_idx = remaining_idx[n_val:]

    return (
        X[train_idx], X[val_idx], X[test_idx],
        y[train_idx], y[val_idx], y[test_idx],
    )


def standardize_data(X_train, X_val, X_test, y_train, y_val, y_test):
    """Train 데이터 통계량으로만 표준화 (데이터 누수 방지)"""
    x_mean = X_train.mean(axis=0)
    x_std = X_train.std(axis=0)
    y_mean = y_train.mean(axis=0)
    y_std = y_train.std(axis=0)

    x_std = np.where(x_std == 0, 1, x_std)
    y_std = np.where(y_std == 0, 1, y_std)

    X_train = (X_train - x_mean) / x_std
    X_val = (X_val - x_mean) / x_std
    X_test = (X_test - x_mean) / x_std

    y_train = (y_train - y_mean) / y_std
    y_val = (y_val - y_mean) / y_std
    y_test = (y_test - y_mean) / y_std

    scaler = {
        "x_mean": x_mean,
        "x_std": x_std,
        "y_mean": y_mean,
        "y_std": y_std,
    }

    return X_train, X_val, X_test, y_train, y_val, y_test, scaler
