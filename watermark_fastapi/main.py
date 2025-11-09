from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import StreamingResponse, JSONResponse
from model.generator import SkipEncoderDecoder, input_noise  # 导入模型
from utils import preprocess_images, torch_to_np_array, np_to_torch_array, np_to_pil_image, pil_to_byte_stream
import torch
from torch import optim
import io
from PIL import Image
import time  # 新增：用于计时

# --------------------------
# 全局配置（CPU 环境极限优化）
# --------------------------
TRAINING_STEPS = 1000  # 从800步降至500步（效果仍可接受）
MAX_DIM = 512  # 从512px降至384px（计算量减少43%）
REG_NOISE = 0.03
LR = 0.01
INPUT_DEPTH = 32
CPU_THREADS = 8  # 适配12核CPU，启用8线程加速

# 启用 CPU 多线程（必须在模型加载前设置）
torch.set_num_threads(CPU_THREADS)
torch.set_num_interop_threads(4)

# 设备配置（纯CPU，无需判断GPU）
device = 'cpu'
DTYPE = torch.FloatTensor
print(f"✅ 设备：Intel Core Ultra 5 125H (CPU)，线程数：{CPU_THREADS}")
print(f"✅ 配置：训练步数={TRAINING_STEPS}，图像最大维度={MAX_DIM}")

# 模型轻量化（通道数从64→32，计算量减少75%）
generator = SkipEncoderDecoder(
    input_depth=INPUT_DEPTH,
    num_channels_down=[32] * 5,
    num_channels_up=[32] * 5,
    num_channels_skip=[32] * 5
).type(DTYPE).to(device)

# 优化器复用（减少初始化耗时）
optimizer = optim.Adam(generator.parameters(), lr=LR)

# 初始化FastAPI应用
app = FastAPI(
    title="Image Watermark Removal API (CPU Ultra Optimized)",
    description="基于Skip Encoder-Decoder的图像去水印服务（纯CPU极限优化）",
    version="1.0"
)


# --------------------------
# 核心去水印逻辑（极限优化版）
# --------------------------
def run_watermark_removal(
        image_pil, mask_pil,
        max_dim: int = MAX_DIM,
        reg_noise: float = REG_NOISE,
        training_steps: int = TRAINING_STEPS
):
    start_time = time.time()
    try:
        # 1. 图像预处理（缩放到384px）
        image_np, mask_np = preprocess_images(image_pil, mask_pil, max_dim)
        image_height, image_width = image_np.shape[1], image_np.shape[2]
        print(f"📷 图像尺寸：{image_width}x{image_height}（已缩放到{max_dim}px）")

        # 2. 转换为Torch张量（CPU格式）
        image_var = np_to_torch_array(image_np).type(DTYPE).to(device)
        mask_var = np_to_torch_array(mask_np).type(DTYPE).to(device)

        # 3. 生成初始输入噪声
        generator_input = input_noise(
            input_depth=INPUT_DEPTH,
            spatial_size=(image_height, image_width)
        ).type(DTYPE).to(device)
        generator_input_saved = generator_input.detach().clone()
        noise = generator_input.detach().clone()

        # 4. 训练循环（500步）
        optimizer.zero_grad()
        Losses = []
        for step in range(training_steps):
            # 重置输入噪声
            generator_input = generator_input_saved
            if reg_noise > 0:
                generator_input = generator_input_saved + (noise.normal_() * reg_noise)

            # 前向传播
            output = generator(generator_input)

            # 计算损失（仅掩码区域）
            loss = torch.nn.MSELoss()(output * mask_var, image_var * mask_var)
            Losses.append(loss.item())

            # 反向传播与参数更新
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()

        # 5. 结果转换
        output_np = torch_to_np_array(output)
        final_pil = np_to_pil_image(output_np)
        elapsed = time.time() - start_time
        print(f"✅ 处理完成：最终损失={Losses[-1]:.6f}，耗时≈{elapsed:.2f}秒")

        return final_pil, round(Losses[-1], 6), elapsed

    except Exception as e:
        print(f"❌ 处理失败：{str(e)}")
        raise e


# --------------------------
# FastAPI接口：去水印（核心接口）
# --------------------------
@app.post("/remove-watermark", summary="上传图片并去除水印")
async def remove_watermark(
        image_file: UploadFile = File(..., description="带水印的图像（JPG/PNG）"),
        mask_file: UploadFile = File(..., description="水印掩码图（JPG/PNG，白色区域为水印）"),
        # 可选参数（已固定优化值，限制修改）
        max_dim: int = Form(MAX_DIM, description="图像最大维度（CPU优化固定为384）", ge=256, le=512),
        training_steps: int = Form(TRAINING_STEPS, description="训练步数（CPU优化固定为500）", ge=500, le=1000)
):
    try:
        # 1. 读取上传的图片
        image_pil = Image.open(io.BytesIO(await image_file.read())).convert("RGB")
        mask_pil = Image.open(io.BytesIO(await mask_file.read())).convert("RGB")

        # 2. 调用核心去水印函数
        final_image, final_loss, elapsed = run_watermark_removal(
            image_pil=image_pil,
            mask_pil=mask_pil,
            max_dim=max_dim,
            training_steps=training_steps
        )

        # 3. 返回处理结果
        byte_stream = pil_to_byte_stream(final_image)
        return StreamingResponse(
            byte_stream,
            media_type="image/jpeg",
            headers={
                "Content-Disposition": "attachment; filename=watermark_removed.jpg",
                "X-Processing-Time": f"{elapsed:.2f}"  # 新增：返回耗时给前端
            }
        )

    except Exception as e:
        return JSONResponse(
            status_code=500,
            content={
                "error": str(e),
                "message": "去水印失败，请检查图片格式或尝试更小尺寸"
            }
        )


# --------------------------
# 健康检查接口
# --------------------------
@app.get("/health", summary="服务健康检查")
async def health_check():
    return {
        "status": "ok",
        "device": "Intel Core Ultra 5 125H (CPU)",
        "config": {
            "training_steps": TRAINING_STEPS,
            "max_dim": MAX_DIM,
            "cpu_threads": CPU_THREADS
        }
    }


# --------------------------
# 启动服务
# --------------------------
if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        workers=1,  # CPU环境单进程足够，避免多进程竞争资源
        reload=False
    )