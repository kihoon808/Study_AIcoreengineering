import numpy as np


def relu(x):
    """ReLU 활성화 함수"""
    return np.maximum(0, x)


def relu_derivative(x):
    """ReLU 미분"""
    return (x > 0).astype(float)
