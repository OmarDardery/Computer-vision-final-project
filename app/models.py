"""The networks, copied from each notebook so the trained weights can be loaded."""
import torch
import torch.nn as nn
from torchvision.models import resnet18


# ---------- Masking (masking.ipynb) ----------
class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        model = resnet18(weights=None)  # our own trained weights are loaded over this
        self.register_buffer("mean", torch.zeros(1, 3, 1, 1))  # both come from the weights file
        self.register_buffer("std", torch.ones(1, 3, 1, 1))

        self.stem = nn.Sequential(model.conv1, model.bn1, model.relu)
        self.stage1 = nn.Sequential(nn.MaxPool2d(kernel_size=3, stride=2, padding=1), model.layer1)
        self.stage2 = model.layer2
        self.stage3 = model.layer3
        self.stage4 = model.layer4

    def forward(self, x):
        x = (x - self.mean) / self.std
        skip1 = x = self.stem(x)
        skip2 = x = self.stage1(x)
        skip3 = x = self.stage2(x)
        skip4 = x = self.stage3(x)
        x = self.stage4(x)
        return x, skip1, skip2, skip3, skip4


class AttentionGate(nn.Module):
    def __init__(self, inx, ing, out):
        super().__init__()
        self.XConv = nn.Conv2d(inx, out, kernel_size=1, stride=2, bias=False)
        self.GConv = nn.Conv2d(ing, out, kernel_size=1, stride=1, bias=False)
        self.resConv = nn.Conv2d(out, 1, kernel_size=1, stride=1, bias=False)
        self.normx = nn.BatchNorm2d(out)
        self.normg = nn.BatchNorm2d(out)
        self.norm2 = nn.BatchNorm2d(1)

    def forward(self, x, g):
        res = torch.relu(self.normx(self.XConv(x)) + self.normg(self.GConv(g)))
        res = torch.sigmoid(self.norm2(self.resConv(res)))
        alpha = nn.functional.interpolate(res, scale_factor=2, mode="bilinear")
        return alpha * x


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)

        self.att4 = AttentionGate(256, 512, 128)
        self.att3 = AttentionGate(128, 256, 64)
        self.att2 = AttentionGate(64, 128, 32)
        self.att1 = AttentionGate(64, 64, 32)

        self.layer4 = self._layer(512 + 256, 256)
        self.layer3 = self._layer(256 + 128, 128)
        self.layer2 = self._layer(128 + 64, 64)
        self.layer1 = self._layer(64 + 64, 64)

        self.final_layer = self._layer(64, 32)
        self.head = nn.Conv2d(32, 1, kernel_size=1)

    def _layer(self, inc, outc):
        return nn.Sequential(
            nn.Conv2d(inc, outc, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(outc),
            nn.ReLU(inplace=True),
            nn.Conv2d(outc, outc, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(outc),
            nn.ReLU(inplace=True),
        )

    def forward(self, b, skip4, skip3, skip2, skip1):
        d4 = self.layer4(torch.cat([self.up(b), self.att4(skip4, b)], dim=1))
        d3 = self.layer3(torch.cat([self.up(d4), self.att3(skip3, d4)], dim=1))
        d2 = self.layer2(torch.cat([self.up(d3), self.att2(skip2, d3)], dim=1))
        d1 = self.layer1(torch.cat([self.up(d2), self.att1(skip1, d2)], dim=1))
        return self.head(self.final_layer(self.up(d1)))


class AttentionUNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = Encoder()
        self.decoder = Decoder()

    def forward(self, x):
        x, skip1, skip2, skip3, skip4 = self.encoder(x)
        return self.decoder(x, skip4, skip3, skip2, skip1)


# ---------- Sharpening (Possibly_good(edited).ipynb) ----------
class SimpleSRCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 64, kernel_size=5, padding=2)
        self.conv2 = nn.Conv2d(64, 64, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(64, 64, kernel_size=3, padding=1)
        self.conv4 = nn.Conv2d(64, 32, kernel_size=3, padding=1)
        self.conv5 = nn.Conv2d(32, 3, kernel_size=3, padding=1)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        feat = self.relu(self.conv1(x))
        feat = self.relu(self.conv2(feat))
        feat = self.relu(self.conv3(feat))
        feat = self.relu(self.conv4(feat))
        return x + self.conv5(feat)
