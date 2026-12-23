# AudioCourse

[Hugging Face Audio Course](https://huggingface.co/learn/audio-course/chapter0/introduction) 从音频数据处理讲到语音应用。首次运行前可查看[本仓库的环境与安装说明](../README.md#audiocourse-环境与安装)和[依赖版本](requirements.txt)。

## 脚本与官方教程

| 单元 | 本地脚本与练习 | Hugging Face 对应章节 |
| --- | --- | --- |
| 1 | [unit1_datasets.py](unit1_datasets.py) 加载 MINDS-14、重采样并绘制波形和梅尔频谱 | [加载与探索音频](https://huggingface.co/learn/audio-course/chapter1/load_and_explore) · [预处理](https://huggingface.co/learn/audio-course/chapter1/preprocessing) |
| 2 | [unit2_overview.py](unit2_overview.py) 用 Transformers pipeline 体验三类任务 | [音频分类](https://huggingface.co/learn/audio-course/chapter2/audio_classification_pipeline) · [语音识别](https://huggingface.co/learn/audio-course/chapter2/asr_pipeline) · [语音合成](https://huggingface.co/learn/audio-course/chapter2/tts_pipeline) |
| 3 | 阅读单元，仓库没有独立脚本 | [音频 Transformer 架构](https://huggingface.co/learn/audio-course/chapter3/introduction) |
| 4 | [unit4_audio_classifier.py](unit4_audio_classifier.py) 在 GTZAN 上训练音乐流派分类器 | [微调 DistilHuBERT](https://huggingface.co/learn/audio-course/chapter4/fine-tuning) |
| 5 | [unit5_asr.py](unit5_asr.py) 在 Common Voice 上微调语音识别模型 | [微调 Whisper](https://huggingface.co/learn/audio-course/chapter5/fine-tuning) |
| 5 | [unit5_demo.py](unit5_demo.py) 用本地 Whisper 模型转录文件或麦克风录音 | [Gradio 演示](https://huggingface.co/learn/audio-course/chapter5/demo) |
| 6 | [unit6_tts.py](unit6_tts.py) 用荷兰语 VoxPopuli 数据训练语音合成模型 | [微调 SpeechT5](https://huggingface.co/learn/audio-course/chapter6/fine-tuning) |
| 6 | [unit6_train_speaker_emb.py](unit6_train_speaker_emb.py) 批量提取本地音频的说话人向量，属于扩展练习 | [说话人嵌入](https://huggingface.co/learn/audio-course/chapter6/fine-tuning#speaker-embeddings) |
| 7 | [unit7_ttst.py](unit7_ttst.py) 用 Whisper 翻译语音，再用 SpeechT5 朗读译文 | [语音到语音翻译](https://huggingface.co/learn/audio-course/chapter7/speech-to-speech) |
| 7 | [unit7_assistant.py](unit7_assistant.py) 串联麦克风输入、语音识别和语音合成 | [构建语音助手](https://huggingface.co/learn/audio-course/chapter7/voice-assistant) |
| 7 | [unit7_meeting_transcrible.py](unit7_meeting_transcrible.py) 将说话人分段与转录时间戳对齐 | [会议转录](https://huggingface.co/learn/audio-course/chapter7/transcribe-meeting) |

## Unit 5 和 Unit 6 操作指南

以下命令在 `AudioCourse/` 下运行。当前机器用 `source .venv/bin/activate` 进入课程环境。已有检查点和示例音频在本地 `outputs/` 下，Git 不包含这些文件。

### Unit 5 · 识别迪维希语

默认加载 `outputs/unit5_whisper-small-dv/checkpoint-500/`。可用 `--model-dir` 指定其他同任务的 Whisper 检查点。

```bash
python unit5_demo.py --audio outputs/unit5_dv_test.wav
python unit5_demo.py --demo
```

第二条命令启动本地页面 <http://127.0.0.1:7860>。远程开发时将服务器的 7860 端口转发到本机。选择麦克风录音或上传 WAV，再点「开始转录」。按 Ctrl+C 退出。命令行也支持 SoundFile 可解码的 MP3，Gradio 处理非 WAV 格式时可能需要系统 FFmpeg。

脚本沿用[官方演示](https://huggingface.co/learn/audio-course/chapter5/demo)的 30 秒分块、批大小 8、最多生成 256 个 token。Whisper 没有迪维希语标记，课程用相近的 `sinhalese` 作为语言提示。Gradio 3.50.2 的参数名为 `source`。

### Unit 6 · 使用现有模型

```bash
python unit6_tts.py infer
python unit6_tts.py infer --speaker-embedding outputs/unit6_test_304.npy \
  --text "goedemorgen, hoe gaat het met je?" --output outputs/unit6_groet.wav
```

第一条命令用原来的微调模型和 HiFi-GAN 生成 `outputs/unit6_generated_speech.wav`（单声道 16 kHz）。它从新划分的测试集取索引 304 的录音，保存 512 维说话人向量。第二条命令直接复用这个向量，跳过数据集加载和说话人提取。也可以传入[扩展脚本](unit6_train_speaker_emb.py)生成的 512 维 x-vector。

### Unit 6 · 按说话人筛选并重新训练

1. 运行 `python unit6_tts.py check`。检查筛选统计和 `outputs/unit6_speaker_distribution.png`，无需 GPU。
2. 在有空闲 CUDA 显存的机器上运行 `CUDA_VISIBLE_DEVICES=0 python unit6_tts.py train`。训练从 `microsoft/speecht5_tts` 开始，使用 FP16，每批 4 条、累积 8 批，学习率 1e-5，预热 500 步。共 4000 步，每 1000 步评估和保存一次。训练结束后导出评估损失最低的模型。
3. 用下面的命令试听新模型。复用同一向量和文本，可对照原模型的 WAV。

```bash
python unit6_tts.py infer --model-dir outputs/unit6_speecht5_voxpopuli_nl_filtered \
  --speaker-embedding outputs/unit6_test_304.npy --output outputs/unit6_filtered.wav
```

也可将 `--model-dir` 指向某个 `checkpoint-1000` 等子目录。新训练目录若非空，需用 `train --output-dir 新目录` 另存。TensorBoard 日志在新目录的 `logs/` 下。

**数据来源**　按[课程的 SpeechT5 教程](https://huggingface.co/learn/audio-course/chapter6/fine-tuning)，先保留每人 100～400 条录音的说话人，再保留文本小于 200 个 token 的样本。若荷兰语数据缺少 `speaker_id`，脚本按 [Meta 官方 VoxPopuli 脚本](https://github.com/facebookresearch/voxpopuli/blob/main/voxpopuli/get_asr_data.py)从[原始标注](https://dl.fbaipublicfiles.com/voxpopuli/annotations/asr/asr_nl.tsv.gz)拼接 `session_id-id_` 并匹配 `audio_id`。首次下载的标注缓存到 `outputs/asr_nl.tsv.gz`，未匹配的录音会报错。
