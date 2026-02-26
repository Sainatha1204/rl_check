import torch
import torch.nn as nn
import torch.nn.functional as F

# --------------------------
# Dense Layer (2D)
# --------------------------
class DenseLayer2D(nn.Module):
    def __init__(self, in_channels, growth_rate):
        super(DenseLayer2D, self).__init__()
        self.bn1 = nn.BatchNorm2d(in_channels)
        self.conv1 = nn.Conv2d(in_channels, 4 * growth_rate, kernel_size=1, stride=1, bias=False)
        self.bn2 = nn.BatchNorm2d(4 * growth_rate)
        self.conv2 = nn.Conv2d(4 * growth_rate, growth_rate, kernel_size=3, stride=1, padding=1, bias=False)

    def forward(self, x):
        out = self.conv1(F.relu(self.bn1(x)))
        out = self.conv2(F.relu(self.bn2(out)))
        out = torch.cat([x, out], dim=1)
        return out


# --------------------------
# Dense Block
# --------------------------
class DenseBlock2D(nn.Module):
    def __init__(self, num_layers, in_channels, growth_rate):
        super(DenseBlock2D, self).__init__()
        layers = []
        channels = in_channels
        for _ in range(num_layers):
            layers.append(DenseLayer2D(channels, growth_rate))
            channels += growth_rate
        self.block = nn.Sequential(*layers)
        self.out_channels = channels

    def forward(self, x):
        return self.block(x)


# --------------------------
# Transition Layer
# --------------------------
class TransitionLayer2D(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(TransitionLayer2D, self).__init__()
        self.bn = nn.BatchNorm2d(in_channels)
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, bias=False)
        self.pool = nn.AvgPool2d(kernel_size=2, stride=2)

    def forward(self, x):
        out = self.conv(F.relu(self.bn(x)))
        out = self.pool(out)
        return out


# --------------------------
# Channel Attention
# --------------------------
class ChannelAttention2D(nn.Module):
    def __init__(self, in_channels, reduction=16):
        super(ChannelAttention2D, self).__init__()
        self.fc1 = nn.Linear(in_channels, in_channels // reduction)
        self.fc2 = nn.Linear(in_channels // reduction, in_channels)

    def forward(self, x):
        b, c, h, w = x.size()
        avg_pool = F.adaptive_avg_pool2d(x, 1).view(b, c)
        out = F.relu(self.fc1(avg_pool))
        out = torch.sigmoid(self.fc2(out)).view(b, c, 1, 1)
        return x * out.expand_as(x)


# --------------------------
# Spatial Attention
# --------------------------
class SpatialAttention2D(nn.Module):
    def __init__(self, kernel_size=7):
        super(SpatialAttention2D, self).__init__()
        padding = (kernel_size - 1) // 2
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=padding, bias=False)

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        concat = torch.cat([avg_out, max_out], dim=1)
        attn = torch.sigmoid(self.conv(concat))
        return x * attn


# --------------------------
# Combined Channel + Spatial Attention
# --------------------------
class SpatialAwareModule2D(nn.Module):
    def __init__(self, in_channels):
        super(SpatialAwareModule2D, self).__init__()
        self.ca = ChannelAttention2D(in_channels)
        self.sa = SpatialAttention2D()

    def forward(self, x):
        x = self.ca(x)
        x = self.sa(x)
        return x


# --------------------------
# FlexSANet2D_Poly Model
# --------------------------
class FlexSANet2D_Poly(nn.Module):
    """
    Predicts 4 polynomial coefficients [a3, a2, a1, a0]
    describing the probe curvature from RF data.
    """
    def __init__(self, growth_rate=16, block_config=(6, 12, 24, 16)):
        super(FlexSANet2D_Poly, self).__init__()
        num_channels = 1
        self.stages = nn.ModuleList()

        for i, num_layers in enumerate(block_config):
            block = DenseBlock2D(num_layers, num_channels, growth_rate)
            num_channels = block.out_channels
            sam = SpatialAwareModule2D(num_channels)
            if i != len(block_config) - 1:
                trans = TransitionLayer2D(num_channels, num_channels // 2)
                num_channels = num_channels // 2
                self.stages.append(nn.Sequential(block, sam, trans))
            else:
                self.stages.append(nn.Sequential(block, sam))

        self.bn_final = nn.BatchNorm2d(num_channels)
        self.gap = nn.AdaptiveAvgPool2d((1, 1))
        self.head_poly = nn.Linear(num_channels, 4)


    def forward(self, x):
        for stage in self.stages:
            x = stage(x)
        x = F.relu(self.bn_final(x))
        x = self.gap(x).view(x.size(0), -1)
        
        coeffs_raw = self.head_poly(x)
        
        return coeffs_raw
