# Age Portrait · 人像年龄变换

智能计算系统课程期末项目：上传一张单人人像，生成 **15 / 25 / 35 / 45 / 55 / 65 岁**的模拟人像，支持网页查看与下载。

本地版已接通 SAM 模型、FastAPI 和浏览器界面。网页支持照片预览、异步生成、六图浏览、单张 PNG 和整包 ZIP 下载。年龄标签表示生成所用的目标条件，结果用于模拟年龄外观。

## 技术方案

- 模型为基于 PyTorch 的 [SAM](https://github.com/yuval-alaluf/SAM) 预训练模型，复用同一张人像的基础编码后生成六个年龄。
- FastAPI 提供上传、任务状态、图片和下载接口。同一进程复用一个模型实例，并提供串行与推理打包流水线两种调度方式。
- 前端使用原生 HTML、CSS 和 JavaScript，支持桌面和手机布局，并由同一服务提供。
- 课程关联：CNN、GAN、模型推理、损失函数和计算图。

原始路线和课程知识点见 [项目总体方案](docs/项目总体方案.md)。验收和实验见 [初测记录](experiments/初测记录.md)、[低照度对照](experiments/低照度对照.md)、[网页联调验收](docs/联调验收.md) 和 [推理与并发性能实测](experiments/性能优化实测.md)。

## 本地运行

在仓库根目录，使用 Python 3.12 和 Git。先按 [模型环境与权重](model/README.md#环境和权重) 创建虚拟环境、安装 PyTorch 与模型依赖，再安装网页服务依赖和启动。以下为 Windows PowerShell 命令。

```powershell
.venv\Scripts\python.exe -m pip install -r backend/requirements.txt
.venv\Scripts\python.exe -m backend --port 8765
```

打开 `http://127.0.0.1:8765/`。Linux/macOS 使用 `.venv/bin/python` 运行相同的模块。服务默认绑定本机地址，按 `Ctrl+C` 结束。首个生成任务会加载权重。可通过 `AGE_PORTRAIT_DEVICE` 指定 `cpu`、`cuda` 或 `auto`。

默认使用 `cached` 推理和 `pipeline` 调度。可通过 `AGE_PORTRAIT_MODE` 选择 `baseline`、`cached` 或 `batched`，后者可用 `AGE_PORTRAIT_BATCH_SIZE` 调节批大小。`--schedule serial` 和 `--schedule pipeline` 用于切换服务调度。两组基准的运行方式见 [实验说明](experiments/README.md)。

网页接收单人 JPG 或 PNG，最大 10 MB、2400 万像素。输入与结果均在服务进程内存中处理。成功结果最多保留 30 分钟，服务结束或达到内存上限时可更早清理。下载后自行保存。

交付压缩包自带 7 张公开展示用的 WebP，取自同一张虚构人像和真实 SAM 输出。使用源码仓库时，可单独把这些文件放入 `frontend/assets/`。示例素材可选，上传和推理由本地模型运行。

## 两人分工

| 成员 | 主要负责 | 阶段交付 |
| --- | --- | --- |
| A：模型与实验 | 环境、预处理、模型推理、效果评估 | 一张授权照片生成六个年龄；可调用的 `generate_ages` 接口 |
| B：网页与系统 | 页面、后端 API、结果展示和下载 | 可运行的网页、任务接口、真实六图联调和下载 |
| 共同 | 联调、验收、报告和答辩 | 可复现的演示流程和实际贡献记录 |

具体姓名和 GitHub 账号在双方加入后填写到 [协作说明](docs/协作说明.md)。

## 仓库结构

```text
backend/        上传、状态、推理调度和结果下载
frontend/       发布页与交互工作区
model/          模型封装、权重管理和预处理
experiments/    质量评估、低亮度对照和实测记录
docs/           总体方案、协作约定、接口约定
.github/        Issue 和 Pull Request 模板
```

## 开始协作

1. 仓库所有者通过 GitHub **Settings → Collaborators → Add people** 邀请队友，队友接受邀请。
2. 两人各自克隆仓库，在自己的分支开发。
3. 先创建 Issue，写清任务、负责人和验收条件。
4. 通过 Pull Request 合并，由另一位成员检查。流程和命令见 [协作说明](docs/协作说明.md)。

接口字段、失败响应和清理约定见 [接口文档](docs/接口约定.md)。已有授权真人单张试跑和合成样本批量测试。真人批量评估和独立人工评分可作为下一阶段评估。

## 文件与使用约定

- 课件、个人照片、数据集、模型权重、生成图片和密钥不提交到 Git；相应目录和常见格式已加入 `.gitignore`。
- `.gitignore` 不能拦截所有私密文件。提交前检查 `git diff --cached` 和文件列表，确认没有敏感内容。
- 权重获取方法见 [模型环境与权重](model/README.md#环境和权重)。
- 引用第三方模型时保留原项目署名并遵守其许可证。本仓库暂未选定代码许可证，第三方组件继续遵守各自许可。
