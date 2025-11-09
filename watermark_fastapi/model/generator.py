import torch
from torch import nn
from .modules import Conv2dBlock, Concat  # 导入同目录下的基础模块


# Skip Encoder-Decoder模型（核心水印去除网络）
class SkipEncoderDecoder(nn.Module):
    def __init__(
            self,
            input_depth,  # 输入噪声的通道数（如32）
            num_channels_down=[128] * 5,  # 编码器各层输出通道数（5层，每层128通道）
            num_channels_up=[128] * 5,  # 解码器各层输出通道数（5层，每层128通道）
            num_channels_skip=[128] * 5  # 跳跃连接的通道数（5层，每层128通道）
    ):
        super(SkipEncoderDecoder, self).__init__()
        self.model = nn.Sequential()  # 整体网络容器
        model_tmp = self.model  # 临时变量，用于逐步构建网络

        # 构建编码器+解码器（循环5次，对应5层下采样和5层上采样）
        for i in range(len(num_channels_down)):
            deeper = nn.Sequential()  # 下一层网络（编码器分支）
            skip = nn.Sequential()  # 跳跃连接分支

            # 若跳跃连接通道数不为0，添加Concat模块（融合skip和deeper分支）
            if num_channels_skip[i] != 0:
                model_tmp.add_module(str(len(model_tmp) + 1), Concat(1, skip, deeper))
            else:
                model_tmp.add_module(str(len(model_tmp) + 1), deeper)

            # 批归一化层（输入通道数=跳跃连接通道数+下一层通道数（除最后一层））
            if i < (len(num_channels_down) - 1):
                bn_input_channels = num_channels_skip[i] + num_channels_up[i + 1]
            else:
                bn_input_channels = num_channels_skip[i] + num_channels_down[i]
            model_tmp.add_module(
                str(len(model_tmp) + 1),
                nn.BatchNorm2d(bn_input_channels)
            )

            # 构建跳跃连接分支（1x1卷积调整通道数）
            if num_channels_skip[i] != 0:
                skip.add_module(
                    str(len(skip) + 1),
                    Conv2dBlock(input_depth, num_channels_skip[i], 1, bias=False)
                )

            # 构建编码器分支（下采样：3x3卷积+步长2，减少特征图尺寸）
            deeper.add_module(
                str(len(deeper) + 1),
                Conv2dBlock(input_depth, num_channels_down[i], 3, 2, bias=False)
            )
            # 编码器分支：额外3x3卷积提取更复杂特征
            deeper.add_module(
                str(len(deeper) + 1),
                Conv2dBlock(num_channels_down[i], num_channels_down[i], 3, bias=False)
            )

            deeper_main = nn.Sequential()  # 解码器主分支（用于上采样）
            # 若不是最后一层，将deeper_main添加到deeper中（构建深层结构）
            if i != len(num_channels_down) - 1:
                deeper.add_module(str(len(deeper) + 1), deeper_main)

            # 确定上采样后的通道数（最后一层用编码器通道数，其他用解码器下一层通道数）
            if i == len(num_channels_down) - 1:
                k = num_channels_down[i]
            else:
                k = num_channels_up[i + 1]

            # 解码器分支：上采样（最近邻插值，恢复特征图尺寸）
            deeper.add_module(
                str(len(deeper) + 1),
                nn.Upsample(scale_factor=2, mode='nearest')
            )

            # 解码器分支：卷积块（融合跳跃连接特征和上采样特征）
            model_tmp.add_module(
                str(len(model_tmp) + 1),
                Conv2dBlock(num_channels_skip[i] + k, num_channels_up[i], 3, 1, bias=False)
            )
            # 解码器分支：1x1卷积（进一步调整通道数）
            model_tmp.add_module(
                str(len(model_tmp) + 1),
                Conv2dBlock(num_channels_up[i], num_channels_up[i], 1, bias=False)
            )

            # 更新输入通道数（下一层的输入=当前编码器输出通道数）
            input_depth = num_channels_down[i]
            # 更新model_tmp为deeper_main（用于下一层循环构建）
            model_tmp = deeper_main

        # 输出层：1x1卷积将通道数调整为3（RGB图像）
        self.model.add_module(
            str(len(self.model) + 1),
            nn.Conv2d(num_channels_up[0], 3, 1, bias=True)
        )
        # Sigmoid激活：将输出值映射到[0,1]（匹配图像像素范围）
        self.model.add_module(str(len(self.model) + 1), nn.Sigmoid())

    def forward(self, x):
        # 前向传播：输入x（噪声）经过网络输出去水印图像
        return self.model(x)


# 生成输入噪声（用于模型输入，通过学习优化噪声得到去水印图像）
def input_noise(input_depth, spatial_size, scale=1. / 10):
    # spatial_size：图像尺寸（高度，宽度）
    # scale：噪声幅度（控制初始噪声大小）
    shape = [1, input_depth, spatial_size[0], spatial_size[1]]  # [批次大小, 通道数, 高度, 宽度]
    return torch.rand(*shape) * scale  # 生成[0, scale)范围内的随机噪声