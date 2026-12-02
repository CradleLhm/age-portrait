# A 部分 · 模型评估

从仓库根目录运行。输入目录只放本次实验中允许处理的 JPG 和 PNG。脚本按文件名排序处理，只在结果中记录样本序号、时间和分数。

```powershell
python -m experiments.evaluate data/portraits --output outputs/metrics.json --device cuda
```

## 独立年龄和身份评价

安装 `experiments/requirements.txt` 中的 OpenCV 依赖，将下列三个 ONNX 文件放到 `weights/`。也可用 `--metrics-dir` 指定其他本地目录。

| 文件 | 来源 | SHA-256 |
| --- | --- | --- |
| `face_detection_yunet_2023mar.onnx` | [OpenCV Zoo YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) | `8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4` |
| `genderage.onnx` | [InsightFace buffalo_s 镜像](https://huggingface.co/deepghs/insightface/blob/4e1f33d3fe0e50a0945f3a53ab94ae8977ae7ddb/buffalo_s/genderage.onnx) | `4fde69b1c810857b88c64a335084f1c3fe8f01246c9a191b48c7bb756d6652fb` |
| `w600k_mbf.onnx` | [InsightFace buffalo_s 镜像](https://huggingface.co/deepghs/insightface/blob/4e1f33d3fe0e50a0945f3a53ab94ae8977ae7ddb/buffalo_s/w600k_mbf.onnx) | `9cc6e4a75f0e2bf0b1aed94578f144d15175f357bdc05e815e5c4a02b319eb4f` |

InsightFace 的模型许可适用于非商业研究，详见[作者模型库](https://github.com/deepinsight/insightface/blob/master/python-package/docs/model_zoo.md)。评估只比较同一输入及其生成结果，脚本不保存人脸向量。

```powershell
python -m pip install -r experiments/requirements.txt
python -m experiments.evaluate data/portraits --output outputs/metrics.json --device cuda --quality-metrics
```

- **功能成功率**以单次完整返回六个 1024 × 1024 RGB 结果为成功。脚本记录失败类型。无脸、多脸和损坏图可用 `python -m model` 独立检查错误码。
- **性能**记录首次加载耗时。预热一次后记录单张输入生成六图的耗时分布及 CUDA 显存峰值。六图耗时包含预处理与输出像素转换，磁盘写图和质量评估在计时之外。
- **年龄趋势**用独立年龄估计器计算每个目标的平均绝对误差，并统计同一张脸相邻目标年龄的估计值严格递增的比例。分数衡量估计器读到的表观年龄偏差。
- **身份保持**用独立嵌入模型计算每张生成图与其输入之间的特征余弦相似度，并记录缺失值、均值及范围。检测或特征提取失败记为缺失。
- **主观质量**由同意参与的评审者逐项给 1–5 分，统计身份相似、年龄变化可辨认度和自然程度。1 表示低，3 表示一般，5 表示高。记录评审人数和样本数，并保留代表性的成功与失败案例。

## 同一人像的低亮度对照

```powershell
python -m experiments.robustness data/portraits --output outputs/brightness-robustness.json --device cuda --quality-metrics
```

默认比较原图和亮度系数 `0.35`、`0.12` 的图像。可用 `--brightness 0.5 0.25` 更换降亮度级别。命令会记录各条件的生成成功率和失败码。使用 `--quality-metrics` 时，还会比较全部条件都生成成功的样本，并对能够同时评分的同一目标输出做配对统计。身份相似度始终以同一张未降亮度原图为参照。结果 JSON 只含样本序号和各项指标。[低照度对照实测](低照度对照.md)

## 六档推理消融

```powershell
python -m experiments.benchmark_inference data/portraits --output outputs/inference.json --device cuda --batch-size 2 --repeats 2 --profile-requests 5
```

依次比较 `baseline`、`cached`、`batched`。三个模式使用同样的排序输入、SAM 权重、目标年龄和固定解码噪声。预热后记录从 `generate_ages` 入口到六图返回的时延与峰值显存，CUDA 计时前后同步。计时范围包括人脸对齐和像素转换，文件解码、PNG 写盘、模型首次加载各自独立。分段计时在额外请求中采集。逐像素比较在内存进行，JSON 只记录样本序号和匿名数值。

## HTTP 并发压测

先启动被测服务。为隔离调度方式的影响，两次测量保持设备、模型模式、输入、队列上限和轮询间隔一致。

```powershell
$env:AGE_PORTRAIT_DEVICE = 'cuda'
$env:AGE_PORTRAIT_MODE = 'cached'
python -m backend --port 8767 --schedule serial
```

在另一个终端运行压测。`--image` 使用本地测试样例。

```powershell
python -m experiments.load_test --base-url http://127.0.0.1:8767 --image data/portrait.png --output outputs/load-serial.json --label serial-cached --concurrency 1 2 4 8 --rounds 6 --warmup 3
```

停止第一组服务，用 `--schedule pipeline` 启动第二组，另存 JSON。每轮同时提交指定数量的请求，全部得到终态或错误后开始下一轮。吞吐量按完成任务数除以各轮耗时总和，端到端延迟从 HTTP 提交到轮询读到完成，图片下载另行验证。记录 HTTP 429、失败、超时以及各阶段的 P50/P95。

流水线回归测试用线程事件固定打包顺序，检查阶段重叠、交接背压和四任务上限。测试无需模型权重和 GPU。

```powershell
python -m unittest -v backend.test_tasks
```

参见 [RTX 4060 实测](性能优化实测.md) 和报告链接的匿名逐次记录。
