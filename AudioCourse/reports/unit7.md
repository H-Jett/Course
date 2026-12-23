# Unit 7 · 语音应用

**进度**　已有 3 个应用脚本，未找到保存的译音、对话记录或会议转录文本，端到端效果待验证。

| 实验 | 设计与关键参数 | 验证重点 |
| --- | --- | --- |
| [语音翻译](../unit7_ttst.py) | Whisper Base 将 VoxPopuli 意大利语译成英语，最多生成 256 个 token，再用 SpeechT5 和 HiFi-GAN 合成 16 kHz 语音 | 核对译文并试听 |
| [语音助手](../unit7_assistant.py) | 唤醒词 `marvin`，置信度 > 0.5，依次调用 Whisper Base.en、Falcon 7B Instruct 和 SpeechT5 | 唤醒后能否听到完整回答 |
| [会议转录](../unit7_meeting_transcrible.py) | pyannote speaker-diarization 2.1 标记说话人分段，Whisper Base 转录，Speechbox 对齐时间戳 | 换人处的说话人标签与文本是否对应 |

建议先验证语音翻译。[依赖说明](../requirements.txt)记录了另外两项的兼容问题，包括 Transformers 4.55.2 缺少 `HfAgent`，以及 pyannote.audio 3.x 依赖旧版 TorchAudio 接口。
