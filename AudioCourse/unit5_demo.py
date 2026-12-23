"""用本地 Whisper 检查点转录迪维希语，支持命令行和 Gradio。

https://huggingface.co/learn/audio-course/chapter5/demo
https://huggingface.co/learn/audio-course/chapter5/fine-tuning
"""
import argparse
from pathlib import Path

import librosa
import soundfile as sf
import torch
from transformers import pipeline

CHECKPOINT = Path(__file__).resolve().parent / "outputs/unit5_whisper-small-dv/checkpoint-500"


def load_asr(model_dir):
    if not model_dir.is_dir():
        raise FileNotFoundError(f"找不到 Whisper 模型目录 {model_dir}")
    return pipeline(
        "automatic-speech-recognition",
        model=str(model_dir.resolve()),
        device=0 if torch.cuda.is_available() else -1,
    )


def transcribe_speech(pipe, filepath):
    if not filepath:
        raise ValueError("请先录音或上传音频。")
    # 直接传入单声道数组，避免 Transformers 读取文件时依赖系统 ffmpeg。
    samples, rate = sf.read(filepath, dtype="float32", always_2d=True)
    if not len(samples):
        raise ValueError("音频为空。")
    audio = librosa.resample(
        samples.mean(axis=1), orig_sr=rate, target_sr=pipe.feature_extractor.sampling_rate
    )
    # Whisper 没有迪维希语标记。沿用课程和微调时的僧伽罗语提示。
    result = pipe(
        audio,
        generate_kwargs={
            "task": "transcribe", "language": "sinhalese", "max_new_tokens": 256,
            "use_cache": True,
        },
        chunk_length_s=30,
        batch_size=8,
    )
    return result["text"].strip()


def build_demo(pipe):
    import gradio as gr

    def transcribe(filepath):
        try:
            return transcribe_speech(pipe, filepath)
        except (ValueError, sf.LibsndfileError) as exc:
            raise gr.Error(str(exc)) from exc

    # 课程新版用 sources，仓库固定的 Gradio 3.50.2 使用 source。
    with gr.Blocks(title="Whisper · 迪维希语转录", analytics_enabled=False) as demo:
        gr.Markdown("# 迪维希语转录\nWhisper Small · Common Voice 17.0 微调模型")
        for source, label in [("microphone", "麦克风录音"), ("upload", "上传音频")]:
            with gr.Tab(label):
                audio = gr.Audio(source=source, type="filepath", label=label)
                submit = gr.Button("开始转录", variant="primary")
                text = gr.Textbox(label="转录结果", lines=4, rtl=True)
                submit.click(transcribe, inputs=audio, outputs=text)
    return demo


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--audio", type=Path, help="转录本地音频文件")
    mode.add_argument("--demo", action="store_true", help="启动双标签页 Gradio 界面")
    parser.add_argument("--model-dir", type=Path, default=CHECKPOINT)
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    if args.audio and not args.audio.is_file():
        parser.error(f"找不到音频 {args.audio}")
    pipe = load_asr(args.model_dir)
    if args.demo:
        build_demo(pipe).launch(server_name="127.0.0.1", server_port=args.port, share=False)
    else:
        print(transcribe_speech(pipe, args.audio))


if __name__ == "__main__":
    main()
