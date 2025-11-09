import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import torch
import io
from torchvision.utils import make_grid

# 取消matplotlib弹窗（FastAPI服务端无需显示图像）
plt.switch_backend('Agg')


# 将PIL图像转换为numpy数组（适配模型输入格式）
def pil_to_np_array(pil_image):
    ar = np.array(pil_image)  # PIL→numpy（[高度, 宽度, 通道数]）
    if len(ar.shape) == 3:
        ar = ar.transpose(2, 0, 1)  # 转置为[通道数, 高度, 宽度]（PyTorch格式）
    else:
        ar = ar[None, ...]  # 单通道添加通道维度
    return ar.astype(np.float32) / 255.  # 归一化到[0,1]


# 将numpy数组转换为PyTorch张量（添加批次维度）
def np_to_torch_array(np_array):
    return torch.from_numpy(np_array)[None, :]  # [通道数, H, W]→[1, 通道数, H, W]


# 将PyTorch张量转换为numpy数组（去除批次维度，转移到CPU）
def torch_to_np_array(torch_array):
    return torch_array.detach().cpu().numpy()[0]  # [1, 通道数, H, W]→[通道数, H, W]


# 调整图像大小（确保最大维度不超过max_dim，保持宽高比）
def max_dimension_resize(image_pil, mask_pil, max_dim):
    width, height = image_pil.size
    aspect_ratio = width / height  # 保持宽高比

    # 计算新尺寸
    if width > max_dim:
        new_width = max_dim
        new_height = int(new_width / aspect_ratio)
    elif height > max_dim:
        new_height = max_dim
        new_width = int(new_height * aspect_ratio)
    else:
        new_width, new_height = width, height

    # 调整图像和掩码（尺寸一致）
    resized_image = image_pil.resize((new_width, new_height))
    resized_mask = mask_pil.resize((new_width, new_height))
    return resized_image, resized_mask


# 图像预处理（整合格式转换、尺寸调整，适配FastAPI上传的PIL图像）
def preprocess_images(image_pil, mask_pil, max_dim):
    # 1. 转换为RGB格式（避免灰度图问题）
    image_pil = image_pil.convert('RGB')
    mask_pil = mask_pil.convert('RGB')

    # 2. 调整尺寸
    image_pil, mask_pil = max_dimension_resize(image_pil, mask_pil, max_dim)

    # 3. 转换为numpy数组（归一化）
    image_np = pil_to_np_array(image_pil)
    mask_np = pil_to_np_array(mask_pil)

    return image_np, mask_np  # 返回模型可输入的numpy数组


# numpy数组转换为PIL图像（用于返回结果）
def np_to_pil_image(np_array):
    # [通道数, H, W]→[H, W, 通道数]，并还原到[0,255]
    pil_array = (np_array.transpose(1, 2, 0) * 255.0).astype('uint8')
    return Image.fromarray(pil_array)


# PIL图像转换为字节流（用于FastAPI返回二进制图片）
def pil_to_byte_stream(pil_image, format='JPEG'):
    byte_stream = io.BytesIO()
    pil_image.save(byte_stream, format=format, quality=95)
    byte_stream.seek(0)  # 重置指针到开头
    return byte_stream