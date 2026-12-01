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
