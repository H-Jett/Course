# Unit 5 · 语音识别

**训练完成**　2026-12-11 跑完 500 步（约 1.63 轮），耗时约 19 分钟。仅在第 500 步评估一次。

- **设计**　用 Common Voice 17.0 的迪维希语（`dv`）微调 Whisper Small。合并训练集和验证集，保留小于 30 秒的训练录音，在测试集上评估。
- **关键参数**　16 kHz，批大小 16，预热 50 步后学习率恒为 1e-5，FP16，生成长度上限 225 个 token。
- **结果**　评估损失 0.1751。原文词错误率（WER）为 **65.36%**，文本归一化并过滤空参考后为 **14.95%**。两者来自同一次评估。

**推理**　[官方教程](https://huggingface.co/learn/audio-course/chapter5/fine-tuning)用相近的僧伽罗语提示 `language="sinhalese"` 支持迪维希语，训练和推理均沿用该设置。本地已转录 Common Voice 测试样本 `common_voice_dv_18580463.mp3`，与标注有个别拼写和分词差异。

用 `python unit5_demo.py --audio outputs/unit5_dv_test.wav` 复测，原始标注见 `outputs/unit5_dv_test.txt`。用 `python unit5_demo.py --demo` 打开[录音和文件转录界面](../unit5_demo.py)。

[训练脚本](../unit5_asr.py) · 模型目录 `outputs/unit5_whisper-small-dv/checkpoint-500/`
