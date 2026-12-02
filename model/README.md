# A 部分 · SAM 人像年龄变换

给一张单人人像生成 15、25、35、45、55、65 岁的模拟图像。输入照片和输出均在本地处理。每个目标年龄独立使用同一张对齐图，输出为 1024 × 1024 的 RGB 人像。

## 环境和权重

从仓库根目录执行。使用 Python 3.12、Git 和 curl。以下为 Windows PowerShell 命令，CUDA 示例使用 PyTorch 2.6.0 和 CUDA 12.6 wheel。

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r model/requirements.txt
.venv\Scripts\python.exe -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu126
.venv\Scripts\python.exe -m model.setup_sam
```

Linux/macOS 虚拟环境的 Python 路径为 `.venv/bin/python`。CUDA 驱动可用时默认选 GPU，CPU 可用 `--device cpu` 明确指定。没有 CUDA wheel 的环境可使用适合当前平台的 PyTorch 2.6.0 CPU 发行版。macOS 使用 CPU。dlib 依赖使用 `dlib-bin` 发行的 dlib wheel。

`model.setup_sam` 下载固定版本的作者代码，应用 `sam-runtime.patch`，并校验两个模型文件的 SHA-256。SAM 权重约 2.27 GB。可以把与作者发布文件字节一致的权重手动放到 `weights/sam_ffhq_aging.pt` 后重新执行，也可以用 `--sam-url` 指定同一权重的镜像地址。dlib 模型可提前下载并放入 `weights/shape_predictor_68_face_landmarks.dat.bz2`，脚本会解压和校验。已有本地文件会重新校验。

- SAM 代码和 StyleGAN2 组件遵循各自的 MIT 授权。检查点源于作者公开发布的 FFHQ 年龄编辑模型，安装脚本校验镜像给出的固定文件散列。本项目用于课程非商业实验。[SAM 作者仓库](https://github.com/yuval-alaluf/SAM) · [作者权重](https://drive.google.com/file/d/1XyumF6_fdAxFmxpFcmPf-q84LU_22EMC/view) · [发布镜像及散列](https://huggingface.co/aimi-models/sam-aging/blob/f05249c0faa14a1d0c0347fdc2cb8131503db74a/sam_ffhq_aging.pt)
- 68 点关键点权重使用 iBUG 300-W 训练，作者注明数据许可排除商业使用。[dlib 模型说明](https://github.com/davisking/dlib-models#shape_predictor_68_face_landmarksdatbz2)

## 独立试跑

```powershell
.venv\Scripts\python.exe -m model data/portrait.png --output-dir outputs/demo
```

输出目录内将得到 `15.png`、`25.png`、`35.png`、`45.png`、`55.png`、`65.png`。`--debug` 用于本地查看具体异常。评估方法和样本记录见 [实验说明](../experiments/README.md)。

## 推理模式

| 模式 | 调用方式 |
| --- | --- |
| `baseline` | 每个年龄调用一次完整 SAM 前向，保留逐档基线 |
| `cached`（默认） | 每个请求仅计算一次年龄无关的 RGB 基础编码，再逐档计算年龄条件并解码 |
| `batched` | 复用 RGB 基础编码，按同一照片的年龄小批次执行条件编码和解码 |

```powershell
.venv\Scripts\python.exe -m model data/portrait.png --output-dir outputs/demo --mode batched --batch-size 2
```

`PortraitGenerator(mode="batched", batch_size=2)` 可直接选择模式。未传入构造参数时，可使用 `AGE_PORTRAIT_MODE` 和 `AGE_PORTRAIT_BATCH_SIZE` 配置。批大小取值 1–6，默认 2，仅在 `batched` 模式使用。每个请求的基础编码只供本次请求的年龄档复用。

性能实验可将空字典作为 `timings` 参数传给 `generator.generate_ages()`，调用完成后读取对齐、基础编码、年龄编码、解码和输出转换各阶段的秒数。CUDA 网络阶段通过设备事件记录，输出转换测量涵盖像素转换和回读，CPU 模式通过墙钟记录。分段测量带有采集开销，适合与端到端耗时实验分开执行。

## B 部分调用方法

```python
from PIL import Image
from model import PortraitError, generate_ages

try:
    with Image.open("data/portrait.jpg") as portrait:
        results = generate_ages(portrait)
    results[35].save("35.png")
except PortraitError as exc:
    error = {"code": exc.code, "message": exc.message}
```

`generate_ages(image, ages)` 接收 Pillow 图像，自动处理 EXIF 方向并转为 RGB。默认生成全部目标年龄，也可传入六个约定年龄中任意不重复的子集。返回字典的键是整数年龄，插入顺序与请求一致。

| `PortraitError.code` | 条件 |
| --- | --- |
| `INVALID_IMAGE` | 无法解码，或传入的对象不是 Pillow 图像 |
| `INVALID_AGES` | 年龄列表为空、重复或不在约定范围内 |
| `NO_FACE` | 未检测到人脸 |
| `MULTIPLE_FACES` | 检测到多张脸 |
| `MODEL_UNAVAILABLE` | 依赖、权重或设备初始化失败 |
| `INFERENCE_FAILED` | 已开始处理，随后对齐或推理失败 |

默认入口在每个进程内按需加载并复用模型，同一实例串行推理。B 如需在服务启动时加载，可创建一个进程级别的 `PortraitGenerator()`，调用 `load()` 后持续使用该实例的 `generate_ages()`。异常的 `message` 可用作 API 显示消息，完整异常链用于本地日志。`AGE_PORTRAIT_DEVICE` 接受 `auto`、`cpu` 或 `cuda`，`AGE_PORTRAIT_WEIGHTS` 可指定权重目录。

## 模型原理

当 dlib 只找到一张脸时，沿用 SAM 的 FFHQ 对齐，将照片转成 256 × 256 的人脸图像。RGB 张量归一化到 `[-1, 1]`，作者的 `AgeTransformer` 把目标年龄除以 100 后填充为第四个通道。pSp 编码器把输入映射到 StyleGAN2 的扩展潜空间，SAM 对该表示施加年龄条件，生成器再把潜变量解码为人像。

编码端的卷积网络负责提取不同尺度的人脸特征，生成端使用预训练 GAN 的生成器。运行时使用 `eval()` 和 `torch.inference_mode()`，只执行前向推理。兼容补丁把 StyleGAN2 的自定义 CUDA 算子换成标准 PyTorch 算子，并复用作者的权重、对齐流程和年龄条件。每次生成固定解码噪声，方便比较同一输入的六个年龄。

> Alaluf, Patashnik, and Cohen-Or. *Only a Matter of Style: Age Transformation Using a Style-Based Regression Model*. SIGGRAPH 2021. [论文](https://arxiv.org/abs/2102.02754)
