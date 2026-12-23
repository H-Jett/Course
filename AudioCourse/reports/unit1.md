# Unit 1 · 音频预处理

**结果**　已保存波形图 `outputs/unit1_waveform.png`。梅尔频谱绘图用 440 Hz 合成音频验证通过，未找到 MINDS-14 的频谱图。

- **设计**　读取 MINDS-14 澳大利亚英语训练集，绘制首条录音的波形，再用 Whisper Small 提取梅尔频谱。
- **关键参数**　重采样至 16 kHz，只保留时长小于 20 秒的录音。

[实验脚本](../unit1_datasets.py) · 本地验证记录 `outputs/change_record_20261216/smoke_check.log`
