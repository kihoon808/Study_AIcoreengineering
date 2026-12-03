import numpy as np

from src.activation import relu, relu_derivative
from src.loss import mse_loss, mse_derivative


class NeuralNetwork:
    """NumPy로 직접 구현한 2층 신경망 (입력 -> 은닉 -> 출력)"""

    def __init__(
        self,
        input_dim=1,
        hidden_dim=8,
        output_dim=1,
        learning_rate=0.01,
        random_state=42,
    ):
        self.learning_rate = learning_rate
        rng = np.random.default_rng(random_state)

        # 가중치 초기화
        self.W1 = rng.normal(0, 0.1, size=(input_dim, hidden_dim))
        self.b1 = np.zeros((1, hidden_dim))

        self.W2 = rng.normal(0, 0.1, size=(hidden_dim, output_dim))
        self.b2 = np.zeros((1, output_dim))

        self.loss_history = []

    def forward(self, X):
        """순전파"""
        self.Z1 = X @ self.W1 + self.b1
        self.A1 = relu(self.Z1)

        self.Z2 = self.A1 @ self.W2 + self.b2
        y_pred = self.Z2

        return y_pred

    def backward(self, X, y_true, y_pred):
        """역전파 및 경사하강법 가중치 업데이트"""
        # 출력층 기울기
        dZ2 = mse_derivative(y_true, y_pred)

        dW2 = self.A1.T @ dZ2
        db2 = np.sum(dZ2, axis=0, keepdims=True)

        # 은닉층으로 기울기 전달
        dA1 = dZ2 @ self.W2.T
        dZ1 = dA1 * relu_derivative(self.Z1)

        dW1 = X.T @ dZ1
        db1 = np.sum(dZ1, axis=0, keepdims=True)

        # 경사하강법으로 파라미터 업데이트
        self.W2 -= self.learning_rate * dW2
        self.b2 -= self.learning_rate * db2

        self.W1 -= self.learning_rate * dW1
        self.b1 -= self.learning_rate * db1

    def train(self, X, y, epochs=3000):
        """전체 학습 과정 (Full-Batch Gradient Descent)"""
        for epoch in range(epochs):
            # 1. 순전파
            y_pred = self.forward(X)

            # 2. 손실 계산
            loss = mse_loss(y, y_pred)

            # 3. 역전파 및 가중치 업데이트
            self.backward(X, y, y_pred)

            self.loss_history.append(loss)

            if (epoch + 1) % 500 == 0:
                print(f"Epoch [{epoch + 1}/{epochs}] Loss: {loss:.6f}")

    def predict(self, X):
        """예측"""
        return self.forward(X)
