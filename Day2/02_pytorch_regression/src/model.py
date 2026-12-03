import torch.nn as nn


class RegressionModel(nn.Module):
    """가변 은닉층과 Dropout을 지원하는 PyTorch 회귀 MLP"""

    def __init__(self, input_dim=1, hidden_dims=(64, 32), output_dim=1, dropout=0.0):
        super().__init__()

        layers = []
        previous_dim = input_dim

        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(previous_dim, hidden_dim))
            layers.append(nn.ReLU())
            if dropout > 0:
                layers.append(nn.Dropout(p=dropout))
            previous_dim = hidden_dim

        layers.append(nn.Linear(previous_dim, output_dim))
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)
