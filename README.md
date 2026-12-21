# Course

两门课的 README 按单元列出了本地脚本和对应的 Hugging Face 教程。

| 本地课程 | Hugging Face 官方课程 | 实践入口 |
| --- | --- | --- |
| [AudioCourse](AudioCourse/README.md) | [Audio Course](https://huggingface.co/learn/audio-course/chapter0/introduction) | [微调 Whisper](https://huggingface.co/learn/audio-course/chapter5/fine-tuning) · [会议转录](https://huggingface.co/learn/audio-course/chapter7/transcribe-meeting) |
| [TrainAgentCourse](TrainAgentCourse/README.md) | [Training Agents Course](https://huggingface.co/learn/training-agents-course/unit0/introduction) | [基线评估](https://huggingface.co/learn/training-agents-course/unit1/hands-on) · [用 Agent 轨迹做 SFT](https://huggingface.co/learn/training-agents-course/unit2/hands-on) |

## AudioCourse 环境与安装

当前依赖版本对应 Python 3.12.3 和 NVIDIA PyTorch `2.10.0a0+b558c986e8.nv25.11`（CUDA 13.0）。训练脚本启用了 FP16，需要兼容的 GPU。`requirements.txt` 中的 NVIDIA PyTorch 和定制 TorchAudio 版本不能直接用普通 PyPI 构建替代。

在已有匹配 PyTorch 和本地 TorchAudio wheel 的环境中，从仓库根目录执行：

```bash
cd AudioCourse
python -m pip install -r requirements.txt
```

TorchAudio wheel 位于被 Git 忽略的 `AudioCourse/outputs/dependencies/wheels/`，不会随仓库下载。新环境应先准备同版本的 NVIDIA PyTorch，然后复制匹配 Python、平台的 wheel，或在 `AudioCourse/` 目录从源码编译。编译需要 C/C++ 编译器、CMake、Ninja、setuptools 和 wheel：

```bash
# 仅在目标源码目录尚不存在时克隆。
git clone --depth 1 --branch v2.9.1 https://github.com/pytorch/audio.git outputs/dependencies/torchaudio-2.9.1-src
BUILD_VERSION=2.9.1+nv25.11 PYTORCH_VERSION=2.10.0a0+b558c986e8.nv25.11 USE_CUDA=0 BUILD_CUDA_CTC_DECODER=0 CMAKE_BUILD_PARALLEL_LEVEL=4 python -m pip wheel --no-deps --no-build-isolation ./outputs/dependencies/torchaudio-2.9.1-src --wheel-dir ./outputs/dependencies/wheels
python -m pip install -r requirements.txt
```

构建使用的 TorchAudio v2.9.1 对应提交 `a224ab24a7f4797f6707051257265e223e12576f`。此构建未启用 TorchAudio 的原生 CUDA 解码扩展；PyTorch 自身的 CUDA 能力不受影响。

## AudioCourse 生成文件

模型、日志、图片和音频默认保存到 `AudioCourse/outputs/`，路径以脚本位置计算，整个目录已被 Git 忽略：

- Unit 4 的分类模型保存在 `outputs/unit4_distilhubert-finetuned-gtzan/`。
- Unit 5 的识别模型保存在 `outputs/unit5_whisper-small-dv/`。
- Unit 6 的合成模型保存在 `outputs/unit6_speecht5_finetuned_voxpopuli_nl/`。
- 训练日志分别保存在 `outputs/logs/` 下的 `unit4/`、`unit5/` 和 `unit6/`。
- 图片使用 `unit1_`、`unit6_` 等前缀。说话人模型和嵌入向量也保存在 `outputs/` 下。

`outputs/change_record_20261216/` 是本地修改备份、操作记录和验证产物，运行课程代码不需要它，可按需留档。`outputs/dependencies/` 是本地依赖构建缓存，已安装的库运行时不依赖它；建议保留 `wheels/` 供重装使用，其余源码和日志用于重建和排查。这些辅助文件均不提交 Git。
