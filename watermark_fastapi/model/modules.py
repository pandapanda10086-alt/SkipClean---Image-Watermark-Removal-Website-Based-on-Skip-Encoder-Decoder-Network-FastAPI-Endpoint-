import torch
from torch import nn
import numpy as np


# 深度可分离卷积层（减少参数数量，提升训练效率）
class DepthwiseSeperableConv2d(nn.Module):
    def __init__(self, input_channels, output_channels, **kwargs):
        super(DepthwiseSeperableConv2d, self).__init__()
        # 深度卷积：每个输入通道单独卷积
        self.depthwise = nn.Conv2d(
            input_channels, input_channels, groups=input_channels, **kwargs
        )
        # 点卷积：1x1卷积融合通道
        self.pointwise = nn.Conv2d(input_channels, output_channels, kernel_size=1)

    def forward(self, x):
        x = self.depthwise(x)
        x = self.pointwise(x)
        return x


# 卷积块（含反射填充、深度可分离卷积、批归一化、LeakyReLU激活）
class Conv2dBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, bias=False):
        super(Conv2dBlock, self).__init__()
        self.model = nn.Sequential(
            # 反射填充：避免边缘信息丢失
            nn.ReflectionPad2d(int((kernel_size - 1) / 2)),
            DepthwiseSeperableConv2d(
                in_channels, out_channels,
                kernel_size=kernel_size, stride=stride, padding=0, bias=bias
            ),
            nn.BatchNorm2d(out_channels),  # 批归一化：加速训练，防止过拟合
            nn.LeakyReLU(0.2)  # LeakyReLU激活：解决梯度消失问题
        )

    def forward(self, x):
        return self.model(x)


# 连接模块（用于处理跳跃连接中不同尺寸的特征图）
class Concat(nn.Module):
    def __init__(self, dim, *args):
        super(Concat, self).__init__()
        self.dim = dim  # 连接维度（通常为通道维度，即dim=1）
        # 注册传入的模块（如skip分支、deeper分支）
        for idx, module in enumerate(args):
            self.add_module(str(idx), module)

    def forward(self, input):
        # 收集所有模块的输出（如skip分支输出、deeper分支输出）
        inputs = []
        for module in self._modules.values():
            inputs.append(module(input))

        # 检查所有输入特征图的尺寸，若不一致则调整为最小尺寸
        inputs_shapes2 = [x.shape[2] for x in inputs]  # 高度维度
        inputs_shapes3 = [x.shape[3] for x in inputs]  # 宽度维度

        if np.all(np.array(inputs_shapes2) == min(inputs_shapes2)) and np.all(
                np.array(inputs_shapes3) == min(inputs_shapes3)):
            inputs_ = inputs  # 尺寸一致，直接使用
        else:
            target_shape2 = min(inputs_shapes2)
            target_shape3 = min(inputs_shapes3)
            inputs_ = []
            for inp in inputs:
                # 计算裁剪偏移量（居中裁剪）
                diff2 = (inp.size(2) - target_shape2) // 2
                diff3 = (inp.size(3) - target_shape3) // 2
                # 裁剪特征图到目标尺寸
                inputs_.append(inp[:, :, diff2:diff2 + target_shape2, diff3:diff3 + target_shape3])

        # 在指定维度拼接特征图
        return torch.cat(inputs_, dim=self.dim)

    def __len__(self):
        return len(self._modules)  # 返回模块数量（用于后续网络构建）