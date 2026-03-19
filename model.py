import torch
import torch.nn as nn

class LipModel(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()

        self.cnn = nn.Sequential(
            nn.Conv3d(3, 32, 3, padding=1),
            nn.BatchNorm3d(32),
            nn.ReLU(),
            nn.MaxPool3d((1,2,2)),

            nn.Conv3d(32, 64, 3, padding=1),
            nn.BatchNorm3d(64),
            nn.ReLU(),
            nn.MaxPool3d((1,2,2)),

            nn.Conv3d(64, 128, 3, padding=1),
            nn.BatchNorm3d(128),
            nn.ReLU(),
            nn.MaxPool3d((1,2,2))
        )

        self.projection = nn.Linear(128 * 12 * 12, 512)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=512,
            nhead=8,
            batch_first=True,
            dim_feedforward=2048,
            dropout=0.1
        )


        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=2)

        self.fc = nn.Linear(512, vocab_size + 1)

    def forward(self, x):

        x = self.cnn(x)

        B, C, T, H, W = x.shape

        x = x.permute(0, 2, 1, 3, 4)
        x = x.reshape(B, T, C * H * W)

        x = self.transformer(x)

        x = self.fc(x)

        return x