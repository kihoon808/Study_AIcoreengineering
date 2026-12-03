import numpy as np


def mse_loss(y_true, y_pred):
    """평균 제곱 오차"""
    return np.mean((y_true - y_pred) ** 2)


def mse_derivative(y_true, y_pred):
    """예측값에 대한 MSE 미분"""
    return 2 * (y_pred - y_true) / y_true.size
