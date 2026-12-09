import torch
from torch import nn
from torch.nn import functional as F
from torchvision import models


def cbr(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True)
    )



class DoubleConv(nn.Sequential):

    def __init__(self, cin, cout):
        super().__init__(
            cbr(cin, cout),
            cbr(cout, cout)
        )

class UpBlock(nn.Module):

    def __init__(self, cin, cskip, cout):
        super().__init__()
        self.conv = DoubleConv(cin + cskip, cout)

    def forward(self, x, skip):

        x = F.interpolate(
            x,
            size=skip.shape[-2:],
            mode="bilinear",
            align_corners=False
        )

        x = torch.cat([x, skip], dim=1)

        return self.conv(x)


class EffNetUNet(nn.Module):
    def __init__(self, n_out=4):
        super().__init__()

        net = models.efficientnet_b0(weights=None)

        feats = net.features

       
        old = feats[0][0]
        new = nn.Conv2d(1, 32, 3, 2, 1, bias=False)
        new.weight.data = old.weight.data.sum(1, keepdim=True)
        feats[0][0] = new

        self.feats = nn.Sequential(*list(feats.children())[:8])

        self.take = {1, 2, 3, 5, 7}

        self.d4 = UpBlock(320, 112, 128)
        self.d3 = UpBlock(128, 40, 64)
        self.d2 = UpBlock(64, 24, 48)
        self.d1 = UpBlock(48, 16, 32)

        self.head = nn.Conv2d(32, n_out, 1)

    def forward(self, x):
        skips = []
        h = x

        for i, m in enumerate(self.feats):
            h = m(h)

            if i in self.take:
                skips.append(h)

        d = self.d4(skips[4], skips[3])
        d = self.d3(d, skips[2])
        d = self.d2(d, skips[1])
        d = self.d1(d, skips[0])

        return F.interpolate(
            self.head(d),
            size=x.shape[-2:],
            mode='bilinear',
            align_corners=False
        )

