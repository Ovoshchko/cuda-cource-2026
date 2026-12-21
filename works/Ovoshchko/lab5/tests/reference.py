import torch
from torch import nn

ACTIVATIONS = {
    **{f"stage{i + 1}": f"features.{i}" for i in range(5)},
    "hidden1": "relu1",
    "hidden2": "relu2",
}


class AlexNetReference(nn.Module):
    def __init__(self):
        super().__init__()
        stages = []
        in_channels = 3
        for channels, kernel, padding, pool in (
            (64, 3, 1, True),
            (192, 5, 2, True),
            (384, 3, 1, False),
            (256, 3, 1, False),
            (256, 3, 1, True),
        ):
            layers = [
                nn.Conv2d(in_channels, channels, kernel, padding=padding),
                nn.ReLU(),
            ]
            if pool:
                layers.append(nn.MaxPool2d(2))
            stages.append(nn.Sequential(*layers))
            in_channels = channels
        self.features = nn.Sequential(*stages)
        self.linear1 = nn.Linear(4096, 512)
        self.linear2 = nn.Linear(512, 256)
        self.linear3 = nn.Linear(256, 100)
        self.norm = nn.LayerNorm(512, eps=1e-5)
        self.relu1 = nn.ReLU()
        self.relu2 = nn.ReLU()

    def forward(self, images):
        features = self.features(images).flatten(1)
        hidden1 = self.relu1(self.norm(self.linear1(features)))
        hidden2 = self.relu2(self.linear2(hidden1))
        return self.linear3(hidden2)


def build_model(parameters):
    model = AlexNetReference()
    torch.nn.utils.vector_to_parameters(parameters, model.parameters())
    return model
