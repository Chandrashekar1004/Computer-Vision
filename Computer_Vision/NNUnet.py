import torch
from torch import nn
from torch.nn import functional as F



class Block3D(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, bias=False):
        super().__init__()

        self.conv1 = nn.Conv3d(
            in_channels, out_channels, kernel_size, stride, padding, bias=bias
        )
        self.conv2 = nn.Conv3d(
            out_channels, out_channels, kernel_size, stride, padding, bias=bias
        )

        self.norm1 = nn.InstanceNorm3d(out_channels, affine=True)
        self.norm2 = nn.InstanceNorm3d(out_channels, affine=True)

        self.act = nn.LeakyReLU(0.01, inplace=True)

    def forward(self, x):
        x = self.conv1(x)
        x = self.norm1(x)
        x = self.act(x)

        x = self.conv2(x)
        x = self.norm2(x)
        x = self.act(x)

        return x


class Encoder(nn.Module):

    def __init__(self, channels):
        super().__init__()

        in_channels = channels[:-1]
        out_channels = channels[1:]
        self.channels = channels

        self.encoder = []
        self.feats = []

        for i in range(len(channels)-1):
            self.encoder.append(
                Block3D(
                    in_channels[i], out_channels[i],
                    kernel_size=3, stride=1, padding=1
                )
            )
            self.feats.append(out_channels[i])

        self.encoder = nn.ModuleList(self.encoder)
        self.pool = nn.MaxPool3d(kernel_size=2, stride=2)

    def forward(self, x):

        feats = []

        for i in range(len(self.encoder)):
            x = self.encoder[i](x)

            if i < len(self.encoder)-1:
                feats.append(x)
                x = self.pool(x)

        return x, feats


class Decoder(nn.Module):

    def __init__(self, channels):
        super().__init__()

        self.channels = channels

        in_channels = list(reversed(channels[1:]))
        out_channels = list(reversed(channels[1:-1]))

        self.decoder = []
        self.up = []

        current_channels = channels[-1]

        for i in range(len(out_channels)):
            self.up.append(
                nn.ConvTranspose3d(
                    current_channels, out_channels[i],
                    kernel_size=2, stride=2
                )
            )

            self.decoder.append(
                Block3D(
                    out_channels[i] * 2, out_channels[i],
                    kernel_size=3, stride=1, padding=1
                )
            )

            current_channels = out_channels[i]

        self.decoder = nn.ModuleList(self.decoder)
        self.up = nn.ModuleList(self.up)

    def forward(self, x, feats):

        for i in range(len(self.decoder)):
            x = self.up[i](x)
            x = torch.cat([x, feats[-i-1]], dim=1)
            x = self.decoder[i](x)

        return x


class UNet(nn.Module):

    def __init__(self, channels):
        super().__init__()

        self.encoder = Encoder(channels)
        self.decoder = Decoder(channels)

        self.final = nn.Conv3d(
            channels[1], 1,
            kernel_size=1, stride=1, padding=0
        )

    def forward(self, x):

        x, feats = self.encoder(x)
        x = self.decoder(x, feats)
        x = self.final(x)

        return x

