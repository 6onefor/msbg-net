import torch
from torch import nn
import torch.nn.functional as F


# 改进后的CGLU，去掉layer2,layer3后面+GBconv，layer1后加CoordAttMeanMax,,,,,加边界引导，修改融合输入的位置，，，修改CGLU，，修改bottleneck


def pair(val):
    return (val, val) if not isinstance(val, tuple) else val


def check_sizes(image_size, patch_size):
    image_height, image_width = pair(image_size)
    patch_height, patch_width = pair(patch_size)
    assert (image_height % patch_height) == 0 and (
            image_width % patch_width) == 0, 'image height and width must be divisible by patch size'
    num_patches = (image_height // patch_height) * (image_width // patch_width)
    return num_patches


class PreNormResidual(nn.Module):
    def __init__(self, dim, fn):
        super().__init__()
        self.fn = fn
        self.norm = nn.LayerNorm(dim)

    def forward(self, x):
        return self.fn(self.norm(x)) + x


class FeedForward(nn.Module):
    def __init__(self, dim, hidden_dim, dropout=0., dense=nn.Linear):
        super().__init__()
        self.net = nn.Sequential(
            dense(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            dense(hidden_dim, dim),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        x = self.net(x)
        return self.net(x)


# 可学习的多尺度 DWConv 融合：将 3x3 和 5x3 卷积的简单平均改为可学习权重融合，增强感受野适应性。
# 通道注意力增强：在 DWConv 后加入轻量级通道注意力，突出关键通道特征。
# 门控融合机制：将 x 与 v 的相乘改为动态门控融合，提升特征选择能力。
class DWConv(nn.Module):
    def __init__(self, dim=768):
        super(DWConv, self).__init__()
        # self.dwconv1 = nn.Conv2d(dim, dim, kernel_size=1, stride=1, padding=0, bias=True, groups=dim)
        self.dwconv3 = nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, bias=True, groups=dim)
        self.dwconv5 = nn.Conv2d(dim, dim, kernel_size=5, stride=1, padding=2, bias=True, groups=dim)

    def forward(self, x, H, W):
        B, N, C = x.shape
        x = x.transpose(1, 2).view(B, C, H, W).contiguous()
        x5 = self.dwconv5(x)
        x3 = self.dwconv3(x)
        x = (x5 + x3) / 2
        x = x.flatten(2).transpose(1, 2)

        return x


class ConvolutionalGLU(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        hidden_features = int(2 * hidden_features / 3)
        self.fc1 = nn.Linear(in_features, hidden_features * 2)

        # 多尺度DWConv
        self.dwconv3 = nn.Conv2d(hidden_features, hidden_features, 3, 1, 1, groups=hidden_features)
        self.dwconv5 = nn.Conv2d(hidden_features, hidden_features, 5, 1, 2, groups=hidden_features)
        self.dw_weight = nn.Parameter(torch.ones(2))

        # 修复后的通道注意力模块
        self.channel_att = nn.Sequential(
            nn.Linear(hidden_features, hidden_features // 4),
            act_layer(),
            nn.Linear(hidden_features // 4, hidden_features),
            nn.Sigmoid()
        )

        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)
        self.gate = nn.Linear(hidden_features * 2, hidden_features)

    def forward(self, x, H, W):
        x, v = self.fc1(x).chunk(2, dim=-1)  # (B,N,C)
        B, N, C = x.shape

        # 多尺度DWConv融合
        x_2d = x.transpose(1, 2).view(B, C, H, W)
        x3 = self.dwconv3(x_2d).flatten(2).transpose(1, 2)
        x5 = self.dwconv5(x_2d).flatten(2).transpose(1, 2)
        weights = F.softmax(self.dw_weight, dim=0)
        x = weights[0] * x3 + weights[1] * x5

        # 修复后的通道注意力计算
        x_att = self.channel_att(x)  # 直接对(B,N,C)进行线性变换
        x = x * x_att

        # 门控融合
        gate = torch.sigmoid(self.gate(torch.cat([x, v], dim=-1)))
        x = self.act(x) * gate + v * (1 - gate)

        x = self.drop(x)
        x = self.fc2(x)
        return self.drop(x)


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_channel, out_channel, stride=1, downsample=None, **kwargs):
        super(BasicBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels=in_channel, out_channels=out_channel,
                               kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channel)
        self.relu = nn.ReLU()
        self.conv2 = nn.Conv2d(in_channels=out_channel, out_channels=out_channel,
                               kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channel)
        self.downsample = downsample

    def forward(self, x):
        identity = x
        if self.downsample is not None:
            identity = self.downsample(x)

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        out += identity
        out = self.relu(out)

        return out


class Bottleneck(nn.Module):
    expansion = 4  #

    def __init__(self, in_channel, out_channel, stride=1, downsample=None,
                 groups=1, width_per_group=64):
        super(Bottleneck, self).__init__()

        width = int(out_channel * (width_per_group / 64.)) * groups  #

        self.conv1 = nn.Conv2d(in_channels=in_channel, out_channels=width,
                               kernel_size=1, stride=1, bias=False)  # squeeze channels
        self.bn1 = nn.BatchNorm2d(width)
        # -----------------------------------------
        self.conv2 = nn.Conv2d(in_channels=width, out_channels=width, groups=groups,
                               kernel_size=3, stride=stride, bias=False, padding=1)
        self.bn2 = nn.BatchNorm2d(width)
        # -----------------------------------------
        self.conv3 = nn.Conv2d(in_channels=width, out_channels=out_channel * self.expansion,
                               kernel_size=1, stride=1, bias=False)  # unsqueeze channels
        self.bn3 = nn.BatchNorm2d(out_channel * self.expansion)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample

    def forward(self, x):
        identity = x
        if self.downsample is not None:
            identity = self.downsample(x)

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        out = self.conv3(out)
        out = self.bn3(out)

        out += identity
        out = self.relu(out)

        return out


class BottConv(nn.Module):
    def __init__(self, in_channels, out_channels, mid_channels, kernel_size, stride=1, padding=0, bias=True):
        super(BottConv, self).__init__()
        self.pointwise_1 = nn.Conv2d(in_channels, mid_channels, 1, bias=bias)
        self.depthwise = nn.Conv2d(mid_channels, mid_channels, kernel_size, stride, padding, groups=mid_channels,
                                   bias=False)
        self.pointwise_2 = nn.Conv2d(mid_channels, out_channels, 1, bias=False)

    def forward(self, x):
        x = self.pointwise_1(x)
        x = self.depthwise(x)
        x = self.pointwise_2(x)
        return x


def get_norm_layer(norm_type, channels, num_groups):
    if norm_type == 'GN':
        return nn.GroupNorm(num_groups=num_groups, num_channels=channels)
    else:
        return nn.InstanceNorm3d(channels)


class GBConv(nn.Module):
    def __init__(self, in_channels, norm_type='GN'):
        super(GBConv, self).__init__()

        self.block1 = nn.Sequential(
            BottConv(in_channels, in_channels, in_channels // 8, 3, 1, 1),
            get_norm_layer(norm_type, in_channels, in_channels // 16),
            nn.ReLU()
        )
        self.block2 = nn.Sequential(
            BottConv(in_channels, in_channels, in_channels // 8, 3, 1, 1),
            get_norm_layer(norm_type, in_channels, in_channels // 16),
            nn.ReLU()
        )
        self.block3 = nn.Sequential(
            BottConv(in_channels, in_channels, in_channels // 8, 1, 1, 0),
            get_norm_layer(norm_type, in_channels, in_channels // 16),
            nn.ReLU()
        )
        self.block4 = nn.Sequential(
            BottConv(in_channels, in_channels, in_channels // 8, 1, 1, 0),
            get_norm_layer(norm_type, in_channels, 16),
            nn.ReLU()
        )

    def forward(self, x):
        residual = x

        x1 = self.block1(x)
        x1 = self.block2(x1)
        x2 = self.block3(x)
        x = x1 * x2
        x = self.block4(x)

        return x + residual


class CoordAttMeanMax(nn.Module):
    def __init__(self, inp, oup, groups=32):
        super(CoordAttMeanMax, self).__init__()
        self.pool_h_mean = nn.AdaptiveAvgPool2d((None, 1))
        self.pool_w_mean = nn.AdaptiveAvgPool2d((1, None))
        self.pool_h_max = nn.AdaptiveMaxPool2d((None, 1))
        self.pool_w_max = nn.AdaptiveMaxPool2d((1, None))

        mip = max(8, inp // groups)

        self.conv1_mean = nn.Conv2d(inp, mip, kernel_size=1, stride=1, padding=0)
        self.bn1_mean = nn.BatchNorm2d(mip)
        self.conv2_mean = nn.Conv2d(mip, oup, kernel_size=1, stride=1, padding=0)

        self.conv1_max = nn.Conv2d(inp, mip, kernel_size=1, stride=1, padding=0)
        self.bn1_max = nn.BatchNorm2d(mip)
        self.conv2_max = nn.Conv2d(mip, oup, kernel_size=1, stride=1, padding=0)

        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        identity = x
        n, c, h, w = x.size()

        x_h_mean = self.pool_h_mean(x)
        x_w_mean = self.pool_w_mean(x).permute(0, 1, 3, 2)
        y_mean = torch.cat([x_h_mean, x_w_mean], dim=2)

        y_mean = self.conv1_mean(y_mean)
        y_mean = self.bn1_mean(y_mean)
        y_mean = self.relu(y_mean)

        x_h_mean, x_w_mean = torch.split(y_mean, [h, w], dim=2)
        x_w_mean = x_w_mean.permute(0, 1, 3, 2)

        x_h_max = self.pool_h_max(x)
        x_w_max = self.pool_w_max(x).permute(0, 1, 3, 2)
        y_max = torch.cat([x_h_max, x_w_max], dim=2)

        y_max = self.conv1_max(y_max)
        y_max = self.bn1_max(y_max)
        y_max = self.relu(y_max)

        x_h_max, x_w_max = torch.split(y_max, [h, w], dim=2)
        x_w_max = x_w_max.permute(0, 1, 3, 2)

        x_h_mean = self.conv2_mean(x_h_mean).sigmoid()
        x_w_mean = self.conv2_mean(x_w_mean).sigmoid()
        x_h_max = self.conv2_max(x_h_max).sigmoid()
        x_w_max = self.conv2_max(x_w_max).sigmoid()

        x_h_mean = x_h_mean.expand(-1, -1, h, w)
        x_w_mean = x_w_mean.expand(-1, -1, h, w)
        x_h_max = x_h_max.expand(-1, -1, h, w)
        x_w_max = x_w_max.expand(-1, -1, h, w)

        attention_mean = identity * x_w_mean * x_h_mean
        attention_max = identity * x_w_max * x_h_max

        return attention_mean + attention_max


class ImprovedCNNBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, use_separable=True, use_residual=True):
        super(ImprovedCNNBlock, self).__init__()

        self.use_residual = use_residual and (in_channels == out_channels)
        self.use_separable = use_separable

        # 基础模块：深度可分离卷积 + 残差连接
        if use_separable:
            # 深度可分离卷积
            self.conv = nn.Sequential(
                # 深度卷积
                nn.Conv2d(in_channels, in_channels, kernel_size=3, stride=stride, padding=1, groups=in_channels,
                          bias=False),
                nn.BatchNorm2d(in_channels),
                nn.ReLU(inplace=True),
                # 逐点卷积
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, padding=0, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True)
            )
        else:
            # 标准卷积
            self.conv = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True)
            )

        # 可选的残差连接
        if self.use_residual:
            self.shortcut = nn.Identity()

        # 可选的SE注意力机制
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(out_channels, out_channels // 16, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels // 16, out_channels, kernel_size=1),
            nn.Sigmoid()
        )

    def forward(self, x):
        out = self.conv(x)

        # 应用SE注意力
        out = out * self.se(out)

        # 添加残差连接
        if self.use_residual:
            out = out + self.shortcut(x)

        return out


class MultiScaleCNNBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(MultiScaleCNNBlock, self).__init__()

        # 多尺度分支
        self.branch1x1 = nn.Conv2d(in_channels, out_channels // 4, kernel_size=1)

        self.branch3x3_1 = nn.Conv2d(in_channels, out_channels // 4, kernel_size=1)
        self.branch3x3_2 = nn.Conv2d(out_channels // 4, out_channels // 4, kernel_size=3, padding=1)

        self.branch5x5_1 = nn.Conv2d(in_channels, out_channels // 4, kernel_size=1)
        self.branch5x5_2 = nn.Conv2d(out_channels // 4, out_channels // 4, kernel_size=5, padding=2)

        self.branch_pool = nn.Sequential(
            nn.MaxPool2d(kernel_size=3, stride=1, padding=1),
            nn.Conv2d(in_channels, out_channels // 4, kernel_size=1)
        )

        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        branch1x1 = self.branch1x1(x)

        branch3x3 = self.branch3x3_1(x)
        branch3x3 = self.branch3x3_2(branch3x3)

        branch5x5 = self.branch5x5_1(x)
        branch5x5 = self.branch5x5_2(branch5x5)

        branch_pool = self.branch_pool(x)

        # 连接所有分支
        out = torch.cat([branch1x1, branch3x3, branch5x5, branch_pool], 1)
        out = self.bn(out)
        out = self.relu(out)

        return out


# 替换后的ResNet模型
class ResNet(nn.Module):
    def __init__(self,
                 block,
                 blocks_num,
                 num_classes=1000,
                 include_top=True,
                 groups=1,
                 width_per_group=64):
        super(ResNet, self).__init__()
        self.include_top = include_top
        self.in_channel = 64

        self.groups = groups
        self.width_per_group = width_per_group

        self.conv1 = nn.Conv2d(3, self.in_channel, kernel_size=7, stride=2,
                               padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(self.in_channel)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        self.layer1 = self._make_layer(block, 64, blocks_num[0])
        self.att1 = CoordAttMeanMax(inp=64 * block.expansion, oup=64 * block.expansion)

        # 替换BoundaryAttentionModule为ImprovedCNNBlock
        self.b1 = ImprovedCNNBlock(64 * block.expansion, 64 * block.expansion)

        # 修改CGLU输入维度
        self.cglu = ConvolutionalGLU(in_features=64 * block.expansion)

        # 替换BoundaryAttentionModule为MultiScaleCNNBlock，捕获多尺度边界特征
        self.b3 = MultiScaleCNNBlock(64 * block.expansion, 64 * block.expansion)

        self.layer3 = self._make_layer(block, 256, blocks_num[2], stride=2)
        self.gbconv = GBConv(in_channels=256 * block.expansion, norm_type='GN')

        # 新增特征融合层，用于融合b3和gbconv的输出
        self.fusion = nn.Sequential(
            nn.Conv2d(64 * block.expansion + 256 * block.expansion, 1024, kernel_size=1),  # 调整输出通道数为1024
            nn.BatchNorm2d(1024),
            nn.ReLU(inplace=True)
        )

        # 重置in_channel为融合后的通道数
        self.in_channel = 1024
        self.layer4 = self._make_layer(block, 512, blocks_num[3], stride=2)

        if self.include_top:
            self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
            self.fc = nn.Linear(512 * block.expansion, num_classes)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')

    def _make_layer(self, block, channel, block_num, stride=1):
        downsample = None
        if stride != 1 or self.in_channel != channel * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(self.in_channel, channel * block.expansion, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(channel * block.expansion))

        layers = []
        layers.append(block(self.in_channel,
                            channel,
                            downsample=downsample,
                            stride=stride,
                            groups=self.groups,
                            width_per_group=self.width_per_group))
        self.in_channel = channel * block.expansion

        for _ in range(1, block_num):
            layers.append(block(self.in_channel,
                                channel,
                                groups=self.groups,
                                width_per_group=self.width_per_group))

        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        # layer1输出
        x = self.layer1(x)

        # 应用注意力机制
        att_output = self.att1(x)

        # 边界分支b1 (替换后)
        b1_enhanced = self.b1(x)

        # 融合att1和b1的输出
        fused = att_output + b1_enhanced

        # 展平并输入CGLU
        B, C, H, W = fused.shape
        fused_flattened = fused.flatten(2).transpose(1, 2)
        cglu_output = self.cglu(fused_flattened, H, W)
        cglu_output = cglu_output.transpose(1, 2).view(B, C, H, W).contiguous()

        # 边界分支b3 (替换后)
        b3_enhanced = self.b3(cglu_output)

        # layer3处理CGLU的输出
        x = self.layer3(cglu_output)
        x = self.gbconv(x)

        # 调整b3大小以匹配x的尺寸
        b3_resized = F.interpolate(b3_enhanced, size=x.shape[2:], mode='bilinear', align_corners=False)

        # 融合b3和gbconv的输出
        fused_input = torch.cat([b3_resized, x], dim=1)
        fused_output = self.fusion(fused_input)

        # layer4处理融合后的特征
        x = self.layer4(fused_output)

        if self.include_top:
            x = self.avgpool(x)
            x = torch.flatten(x, 1)
            x = self.fc(x)

        return x


def resnet34(num_classes=1000, include_top=True):
    # https://download.pytorch.org/models/resnet34-333f7ec4.pth
    return ResNet(BasicBlock, [3, 4, 6, 3], num_classes=num_classes, include_top=include_top)


def resnet50(num_classes=20, include_top=True):
    # https://download.pytorch.org/models/resnet50-19c8e357.pth
    return ResNet(Bottleneck, [3, 4, 6, 3], num_classes=num_classes, include_top=include_top)


def resnet101(num_classes=1000, include_top=True):
    # https://download.pytorch.org/models/resnet101-5d3b4d8f.pth
    return ResNet(Bottleneck, [3, 4, 23, 3], num_classes=num_classes, include_top=include_top)


def resnext50_32x4d(num_classes=1000, include_top=True):
    # https://download.pytorch.org/models/resnext50_32x4d-7cdf4587.pth
    groups = 32
    width_per_group = 4
    return ResNet(Bottleneck, [3, 4, 6, 3],
                  num_classes=num_classes,
                  include_top=include_top,
                  groups=groups,
                  width_per_group=width_per_group)


def resnext101_32x8d(num_classes=1000, include_top=True):
    # https://download.pytorch.org/models/resnext101_32x8d-8ba56ff5.pth
    groups = 32
    width_per_group = 8
    return ResNet(Bottleneck, [3, 4, 23, 3],
                  num_classes=num_classes,
                  include_top=include_top,
                  groups=groups,
                  width_per_group=width_per_group)