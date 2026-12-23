# Unit 6 · 荷兰语语音合成

**训练完成，待试听**　2026-12-17 跑完 4000 步（约 8.06 轮），耗时约 72 分钟。评估损失持续下降，最低点在 `checkpoint-4000`。

- **设计**　用 VoxPopuli 荷兰语数据微调 SpeechT5，以文本和 512 维说话人向量预测梅尔频谱。音频为 16 kHz，文本少于 200 个 token，训练集 15,861 条，评估集 1,763 条。
- **关键参数**　每批 4 条，累积 8 批更新一次（有效批大小 32），学习率 1e-5，预热 500 步，FP16。

| 步数 | 1000 | 2000 | 3000 | 4000 |
| --- | ---: | ---: | ---: | ---: |
| 评估损失 | 0.4924 | 0.4783 | 0.4729 | **0.4709** |

**推理**　原模型已用 HiFi-GAN 生成 16 kHz WAV，文件为 `outputs/unit6_generated_speech.wav`（本次 3.39 秒），待人工试听。运行 `python unit6_tts.py infer` 可复测。

**新筛选流程，待训练**　旧实验因缺少 `speaker_id` 跳过了说话人筛选。[新脚本](../unit6_tts.py)按官方标注补齐了全部 20,968 条录音的说话人。每人保留条件为 100～400 条，筛后 42 人、9,973 条。文本长度过滤后本地为 8,281 条（训练 7,452，评估 829），[教程](https://huggingface.co/learn/audio-course/chapter6/fine-tuning)示例为 8,259 条。上表损失仍对应旧实验。

先执行 `python unit6_tts.py check`，再按 [README](../README.md) 的说明用 `train` 重新微调。

[说话人向量扩展练习](../unit6_train_speaker_emb.py)支持 x-vector（512 维）和 ECAPA（192 维），默认目录未见批量导出的 `.npy` 文件。

模型目录 `outputs/unit6_speecht5_finetuned_voxpopuli_nl/`
