import torch
import torch.nn as nn
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor


class ArticleCNN(BaseFeaturesExtractor):
    """
    Duckietown论文同款 CNN 特征提取器
    输入: (84, 84, 9)
    输出: flattened 特征向量
    """

    def __init__(self, observation_space, features_dim=256):
        super(ArticleCNN, self).__init__(observation_space, features_dim)
        shape = observation_space.shape
        if shape[0] <= 9:  # (C,H,W)
            n_input_channels = shape[0]
        else:  # (H,W,C)
            n_input_channels = shape[2]

        print("observation_space:",observation_space.shape)

        # n_input_channels = observation_space.shape[2]  # 这里是 9
        print("n_input_channels: ", n_input_channels)
        self.cnn = nn.Sequential(
            nn.Conv2d(n_input_channels, 32, kernel_size=8, stride=4, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Flatten(),
        )

        # 计算CNN输出shape
        with torch.no_grad():
            sample_input = torch.zeros(1, n_input_channels, 84, 84)
            n_flatten = self.cnn(sample_input).shape[1]

        # 全连接层
        self.linear = nn.Sequential(
            nn.Linear(n_flatten, features_dim),
            nn.ReLU()
        )

    def forward(self, observations):
        if observations.shape[1] != 9:  # 如果是 HWC
            observations = observations.permute(0, 3, 1, 2)  # → N,C,H,W
        return self.linear(self.cnn(observations))
