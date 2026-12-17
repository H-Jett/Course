# 会议转录流程：说话人分段（谁在何时发言）→ Whisper 转录 → 时间戳对齐 → 格式化文本。
# 参考：https://huggingface.co/learn/audio-course/chapter7/transcribe-meeting
# 本文件按教程顺序执行，导入脚本时也会触发模型加载和推理。
import torch
from pyannote.audio import Pipeline
from IPython.display import Audio
from datasets import load_dataset
from speechbox import ASRDiarizationPipeline
from transformers import pipeline


# 1. 加载说话人分段管线，预测各段发言的起止时间和 SPEAKER_XX 编号。
# 使用前需接受 speaker-diarization 及其 segmentation 模型的访问条款；
# use_auth_token=True 使用已有的 Hugging Face 认证信息，@2.1 指定模型版本。
diarization_pipeline = Pipeline.from_pretrained(
    "pyannote/speaker-diarization@2.1", use_auth_token=True
)


# 2. 按需读取示例数据；streaming=True 创建可迭代数据集，不预先下载整个数据集。
# 示例音频由不同说话人的朗读拼接而成，下面仅取第一条用于演示。
concatenated_librispeech = load_dataset(
    "sanchit-gandhi/concatenated_librispeech", split="train", streaming=True
)
sample = next(iter(concatenated_librispeech))



# Notebook 中用于试听音频，不参与模型推理；普通 .py 脚本不会自动展示此对象。
Audio(sample["audio"]["array"], rate=sample["audio"]["sampling_rate"])


# pyannote 要求输入形状为（声道数, 采样点数）：[None, :] 将一维波形变为单声道输入。
# float() 将波形转为 float32；sample_rate 必须与波形的实际采样率一致。
input_tensor = torch.from_numpy(sample["audio"]["array"][None, :]).float()
outputs = diarization_pipeline(
    {"waveform": input_tensor, "sample_rate": sample["audio"]["sampling_rate"]}
)

# 此时 outputs 是 pyannote 的 Annotation；content 展示起止时间（秒）和说话人标签。
# SPEAKER_XX 是本段音频中的说话人编号，不代表真实姓名；这里尚无转录文本。
outputs.for_json()["content"]


# 3. Whisper 负责把语音转为文字，先单独运行一次以查看文本及时间戳。
asr_pipeline = pipeline(
    "automatic-speech-recognition",
    model="openai/whisper-base",
)
# 传入字典的浅拷贝，避免预处理时取出或删除字段，影响后续再次使用原始音频字典。
# max_new_tokens=256 限制本次生成的 token 数量；return_timestamps=True 返回片段级时间戳。
asr_pipeline(
    sample["audio"].copy(),
    generate_kwargs={"max_new_tokens": 256},
    return_timestamps=True,
)

# 4. Speechbox 组合两条管线：分别推理后，按最接近的 ASR 片段结束时间对齐说话人段结束时间，
# 默认将同一说话人的连续片段合并，输出包含 speaker、timestamp、text 的字典列表。
# 因此最终时间边界可能与 pyannote 的原始预测略有差异。
# 此处 pipeline 名称开始指向组合管线实例，覆盖上面导入的同名 Transformers 工厂函数。
pipeline = ASRDiarizationPipeline(
    asr_pipeline=asr_pipeline, diarization_pipeline=diarization_pipeline
)
# 先查看组合管线的原始结果；该调用会重新执行两条管线，不复用上面的独立推理结果。
# 上面单次 ASR 调用的 max_new_tokens=256 也不会自动传递到本次组合推理。
pipeline(sample["audio"].copy())

def tuple_to_string(start_end_tuple, ndigits=1):
    """将秒级起止时间元组转为字符串，时间值四舍五入到 ndigits 位小数。

    仅调整展示精度，不修改原始时间戳或模型预测的分段边界。
    """
    return str((round(start_end_tuple[0], ndigits), round(start_end_tuple[1], ndigits)))


def format_as_transcription(raw_segments):
    """将分段结果拼接为便于阅读的会议转录文本，各段之间用空行分隔。

    raw_segments 中每项包含 speaker（说话人编号）、timestamp（秒级起止时间）
    和 text（转录内容）；本函数仅负责展示，不再执行识别或时间戳对齐。
    """
    return "\n\n".join(
        [
            chunk["speaker"] + " " + tuple_to_string(chunk["timestamp"]) + chunk["text"]
            for chunk in raw_segments
        ]
    )

# 5. 再次运行组合管线以演示格式化输出，会重复推理；copy() 保护原始音频字典。
# outputs 在这里重新赋值为分段字典列表，与上面的 pyannote Annotation 类型不同。
outputs = pipeline(sample["audio"].copy())

# 返回格式化字符串：Notebook 可直接展示，普通 .py 脚本中需要 print() 才会打印。
format_as_transcription(outputs)
