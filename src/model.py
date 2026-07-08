import torch
import torch.nn as nn

class EEGNet(nn.Module):
    def __init__(self, n_classes=4, channels=22, samples=513,
                 dropout_rate=0.5, kernel_length=64, F1=8, D=2, F2=16):
        super(EEGNet, self).__init__()

        self.firstconv = nn.Sequential(
            nn.Conv2d(1, F1, (1, kernel_length), padding=(0, kernel_length // 2), bias=False),
            nn.BatchNorm2d(F1)
        )

        self.depthwiseConv = nn.Sequential(
            nn.Conv2d(F1, F1 * D, (channels, 1), groups=F1, bias=False),
            nn.BatchNorm2d(F1 * D),
            nn.ELU(),
            nn.AvgPool2d((1, 4)),
            nn.Dropout(dropout_rate)
        )

        self.separableConv = nn.Sequential(
            nn.Conv2d(F1 * D, F1 * D, (1, 16), padding=(0, 8), groups=F1 * D, bias=False),
            nn.Conv2d(F1 * D, F2, (1, 1), bias=False),
            nn.BatchNorm2d(F2),
            nn.ELU(),
            nn.AvgPool2d((1, 8)),
            nn.Dropout(dropout_rate)
        )

        with torch.no_grad():
            dummy = torch.zeros(1, 1, channels, samples)
            out = self._forward_features(dummy)
            flat_size = out.shape[1] * out.shape[2] * out.shape[3]

        self.classify = nn.Linear(flat_size, n_classes)

    def _forward_features(self, x):
        x = self.firstconv(x)
        x = self.depthwiseConv(x)
        x = self.separableConv(x)
        return x

    def forward(self, x):
        x = self._forward_features(x)
        x = x.flatten(start_dim=1)
        x = self.classify(x)
        return x

if __name__ == "__main__":
    model = EEGNet(n_classes=4, channels=22, samples=513)
    dummy_input = torch.randn(16, 1, 22, 513)
    output = model(dummy_input)
    print("Output shape:", output.shape)