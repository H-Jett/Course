"""荷兰语 SpeechT5 微调与推理。
https://huggingface.co/learn/audio-course/chapter6/fine-tuning
https://github.com/facebookresearch/voxpopuli/blob/main/voxpopuli/get_asr_data.py
"""
import argparse
import csv
import gzip
import io
import os
from collections import Counter
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, Dict, List, Union

# Configure caches before third-party imports read their environment variables.
CACHE_ROOT = Path("/volume/data/hjiang02/.cache/audio-course")
CACHE_DIRS = {
    "HF_HOME": CACHE_ROOT / "huggingface",
    "HF_HUB_CACHE": CACHE_ROOT / "huggingface" / "hub",
    "HF_DATASETS_CACHE": CACHE_ROOT / "huggingface" / "datasets",
    "HF_XET_CACHE": CACHE_ROOT / "huggingface" / "xet",
    "XDG_CACHE_HOME": CACHE_ROOT,
    "TORCH_HOME": CACHE_ROOT / "torch",
    "TMPDIR": CACHE_ROOT / "tmp",
}
for cache_name, cache_path in CACHE_DIRS.items():
    cache_path.mkdir(parents=True, exist_ok=True)
    os.environ[cache_name] = str(cache_path)

import numpy as np
import requests
import torch
import matplotlib.pyplot as plt
import soundfile as sf

from datasets import load_dataset, Audio
from transformers import (
    Seq2SeqTrainer, Seq2SeqTrainingArguments, SpeechT5ForTextToSpeech,
    SpeechT5HifiGan, SpeechT5Processor,
)

OUTPUTS_DIR = Path(__file__).resolve().parent / "outputs"
MODEL_DIR = OUTPUTS_DIR / "unit6_speecht5_finetuned_voxpopuli_nl"
FILTERED_DIR = OUTPUTS_DIR / "unit6_speecht5_voxpopuli_nl_filtered"
ANNOTATIONS = OUTPUTS_DIR / "asr_nl.tsv.gz"
ANNOTATION_URL = "https://dl.fbaipublicfiles.com/voxpopuli/annotations/asr/asr_nl.tsv.gz"
BASE_MODEL = "microsoft/speecht5_tts"
EXAMPLE_TEXT = "hallo allemaal, ik praat nederlands. groetjes aan iedereen!"
REPLACEMENTS = str.maketrans("àçèëíïöü", "aceeiiou")


def read_speakers(annotations):
    # Meta 的 get_asr_data.py 用 session_id 和 id_ 拼出音频文件名。
    download = not annotations.exists()
    if download:
        response = requests.get(ANNOTATION_URL, timeout=60)
        response.raise_for_status()
        content = response.content
    else:
        content = annotations.read_bytes()

    speakers = {}
    with gzip.open(io.BytesIO(content), "rt", encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream, delimiter="|"):
            if row["split"] != "train":
                continue
            key = f"{row['session_id']}-{row['id_']}"
            speaker = row["speaker_id"].strip()
            if not speaker or key in speakers:
                raise ValueError(f"说话人标注为空或录音 ID 重复: {key}")
            speakers[key] = speaker
    if not speakers:
        raise ValueError("VoxPopuli 标注中未找到训练集说话人。")
    if download:
        annotations.parent.mkdir(parents=True, exist_ok=True)
        annotations.write_bytes(content)
    return speakers


def filter_speakers(dataset):
    if "speaker_id" not in dataset.column_names:
        if "audio_id" not in dataset.column_names:
            raise ValueError("缺少 speaker_id 和 audio_id，无法按说话人筛选。")
        speakers = read_speakers(ANNOTATIONS)
        try:
            ids = [speakers[key] for key in dataset["audio_id"]]
        except KeyError as exc:
            raise ValueError(f"官方荷兰语训练集标注中找不到 audio_id {exc}") from exc
        dataset = dataset.add_column("speaker_id", ids)

    counts = Counter(dataset["speaker_id"])
    if any(key is None or not str(key).strip() for key in counts):
        raise ValueError("训练集中存在空 speaker_id。")
    keep = {key for key, count in counts.items() if 100 <= count <= 400}
    if not keep:
        raise ValueError("没有录音数在 100～400 条之间的说话人。")
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    plt.figure()
    plt.hist(list(counts.values()), bins=20)
    plt.ylabel("Speakers")
    plt.xlabel("Examples")
    plt.savefig(OUTPUTS_DIR / "unit6_speaker_distribution.png", dpi=150, bbox_inches="tight")
    plt.close()

    selected = dataset.filter(lambda key: key in keep, input_columns=["speaker_id"])
    print(f"说话人 {len(counts)} → {len(keep)}，录音 {len(dataset)} → {len(selected)}")
    return selected


def select_dataset(processor):
    dataset = load_dataset(
        "qmeeus/voxpopuli", "nl", split="train",
        cache_dir=str(CACHE_DIRS["HF_DATASETS_CACHE"]),
    )
    dataset = filter_speakers(dataset)

    # 在解码音频前按课程的 200 token 上限过滤，检查数据时也能复用。
    def is_not_too_long(text):
        tokens = processor.tokenizer(text.translate(REPLACEMENTS), verbose=False)
        return len(tokens.input_ids) < 200

    dataset = dataset.filter(is_not_too_long, input_columns=["text"])
    dataset = dataset.cast_column("audio", Audio(sampling_rate=16000))
    splits = dataset.train_test_split(test_size=0.1, seed=42)
    print(f"文本过滤后 {len(dataset)} 条，训练 {len(splits['train'])}，评估 {len(splits['test'])}")
    return splits


def load_speaker_model():
    from speechbrain.inference.classifiers import EncoderClassifier
    from speechbrain.utils.fetching import FetchConfig

    name = "speechbrain/spkrec-xvect-voxceleb"
    return EncoderClassifier.from_hparams(
        source=name,
        run_opts={"device": "cuda" if torch.cuda.is_available() else "cpu"},
        savedir=str(OUTPUTS_DIR / "unit6_speaker_models" / name.split("/")[-1]),
        fetch_config=FetchConfig(huggingface_cache_dir=str(CACHE_DIRS["HF_HUB_CACHE"])),
    )


@torch.no_grad()
def create_speaker_embedding(audio_array, speaker_model):
    waveform = torch.as_tensor(audio_array, dtype=torch.float32).unsqueeze(0)
    embeddings = speaker_model.encode_batch(waveform)
    return torch.nn.functional.normalize(embeddings, dim=2).squeeze().cpu().numpy()


def prepare_dataset(example, processor, speaker_model):
    audio = example["audio"]
    features = processor(
        text=example["text"].translate(REPLACEMENTS),
        audio_target=audio["array"],
        sampling_rate=audio["sampling_rate"],
        return_attention_mask=False,
    )
    features["labels"] = features["labels"][0]
    features["speaker_embeddings"] = create_speaker_embedding(audio["array"], speaker_model)
    return features


def process_dataset(processor):
    splits = select_dataset(processor)
    prepare = partial(prepare_dataset, processor=processor, speaker_model=load_speaker_model())
    features = prepare(splits["train"][0])
    plt.figure()
    plt.imshow(features["labels"].T)
    plt.savefig(OUTPUTS_DIR / "unit6_filtered_mel_spectrogram.png", dpi=150, bbox_inches="tight")
    plt.close()
    return splits.map(prepare, remove_columns=splits["train"].column_names)


@dataclass
class TTSDataCollatorWithPadding:
    processor: Any
    reduction_factor: int = 2

    def __call__(
        self, features: List[Dict[str, Union[List[int], torch.Tensor]]]
    ) -> Dict[str, torch.Tensor]:
        input_ids = [{"input_ids": feature["input_ids"]} for feature in features]
        label_features = [{"input_values": feature["labels"]} for feature in features]
        speaker_features = [feature["speaker_embeddings"] for feature in features]

        # collate the inputs and targets into a batch
        batch = self.processor.pad(
            input_ids=input_ids, labels=label_features, return_tensors="pt"
        )

        # replace padding with -100 to ignore loss correctly
        batch["labels"] = batch["labels"].masked_fill(
            batch.decoder_attention_mask.unsqueeze(-1).ne(1), -100
        )

        # not used during fine-tuning
        del batch["decoder_attention_mask"]

        # round down target lengths to multiple of reduction factor
        if self.reduction_factor > 1:
            target_lengths = torch.tensor(
                [len(feature["input_values"]) for feature in label_features]
            )
            target_lengths = target_lengths.new(
                [
                    length - length % self.reduction_factor
                    for length in target_lengths
                ]
            )
            max_length = max(target_lengths)
            batch["labels"] = batch["labels"][:, :max_length]

        # also add in the speaker embeddings
        batch["speaker_embeddings"] = torch.tensor(np.asarray(speaker_features), dtype=torch.float32)
        return batch


@torch.inference_mode()
def infer(model_dir, text, output, speaker_embedding=None):
    if not model_dir.is_dir():
        raise FileNotFoundError(f"找不到微调模型 {model_dir}")
    if not text.strip():
        raise ValueError("请输入荷兰语文本。")
    processor = SpeechT5Processor.from_pretrained(str(model_dir))
    inputs = processor(text=text.translate(REPLACEMENTS), return_tensors="pt")
    if speaker_embedding:
        vector = np.load(speaker_embedding, allow_pickle=False)
    else:
        # 与课程一样，选测试集第 305 条，只提取这一个 x-vector。
        example = select_dataset(processor)["test"][304]
        vector = create_speaker_embedding(example["audio"]["array"], load_speaker_model())
        print(f"参考录音 {example['audio_id']}，说话人 {example['speaker_id']}")
        np.save(OUTPUTS_DIR / "unit6_test_304.npy", vector)

    if vector.shape != (512,) or not np.isfinite(vector).all() or not np.linalg.norm(vector):
        raise ValueError("需要有效的 512 维 x-vector，请勿使用 192 维 ECAPA 向量。")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    speaker = torch.as_tensor(vector, dtype=torch.float32, device=device).unsqueeze(0)
    model = SpeechT5ForTextToSpeech.from_pretrained(str(model_dir)).to(device).eval()
    vocoder = SpeechT5HifiGan.from_pretrained(
        "microsoft/speecht5_hifigan", cache_dir=str(CACHE_DIRS["HF_HUB_CACHE"]),
    ).to(device).eval()
    speech = model.generate_speech(inputs.input_ids.to(device), speaker, vocoder=vocoder)
    output.parent.mkdir(parents=True, exist_ok=True)
    sf.write(output, speech.cpu().numpy(), 16000)
    print(f"已保存 {output}，{speech.numel() / 16000:.2f} 秒，16 kHz")


def train(output_dir):
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"{output_dir} 非空，请用 --output-dir 指定新目录。")
    if not torch.cuda.is_available():
        raise RuntimeError("FP16 微调需要可用的 CUDA GPU。")
    processor = SpeechT5Processor.from_pretrained(
        BASE_MODEL, cache_dir=str(CACHE_DIRS["HF_HUB_CACHE"]),
    )
    dataset = process_dataset(processor)
    model = SpeechT5ForTextToSpeech.from_pretrained(
        BASE_MODEL, cache_dir=str(CACHE_DIRS["HF_HUB_CACHE"]),
    )
    data_collator = TTSDataCollatorWithPadding(
        processor=processor, reduction_factor=model.config.reduction_factor
    )
    # disable cache during training since it's incompatible with gradient checkpointing
    model.config.use_cache = False

    training_args = Seq2SeqTrainingArguments(
        output_dir=str(output_dir),
        logging_dir=str(output_dir / "logs"),
        per_device_train_batch_size=4,
        gradient_accumulation_steps=8,
        learning_rate=1e-5,
        warmup_steps=500,
        max_steps=4000,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        fp16=True,
        eval_strategy="steps",
        per_device_eval_batch_size=2,
        save_steps=1000,
        eval_steps=1000,
        logging_steps=25,
        report_to=["tensorboard"],
        load_best_model_at_end=True,
        greater_is_better=False,
        label_names=["labels"],
        push_to_hub=False,
    )

    trainer = Seq2SeqTrainer(
        args=training_args,
        model=model,
        train_dataset=dataset["train"],
        eval_dataset=dataset["test"],
        data_collator=data_collator,
        processing_class=processor,
    )

    trainer.train()
    trainer.save_model()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("check", help="核对说话人筛选与数据划分，不训练")
    training = commands.add_parser("train", help="从微软的预训练模型开始微调")
    training.add_argument("--output-dir", type=Path, default=FILTERED_DIR)
    synthesis = commands.add_parser("infer", help="用本地微调模型生成荷兰语 WAV")
    synthesis.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    synthesis.add_argument("--text", default=EXAMPLE_TEXT)
    synthesis.add_argument("--speaker-embedding", type=Path, help="可选的 512 维 x-vector .npy")
    synthesis.add_argument("--output", type=Path, default=OUTPUTS_DIR / "unit6_generated_speech.wav")
    args = parser.parse_args()
    if args.command == "train":
        # 本课程用单进程训练，避免继承集群的多机 rank 导致 Trainer 等待其他节点。
        os.environ.update(WORLD_SIZE="1", RANK="0", LOCAL_RANK="-1", LOCAL_WORLD_SIZE="1")
        train(args.output_dir)
    elif args.command == "check":
        select_dataset(SpeechT5Processor.from_pretrained(BASE_MODEL))
    else:
        infer(args.model_dir, args.text, args.output, args.speaker_embedding)


if __name__ == "__main__":
    main()
