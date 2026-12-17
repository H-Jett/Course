import os
import logging
from pathlib import Path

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
import torch
import matplotlib.pyplot as plt
import soundfile as sf

from dataclasses import dataclass
from typing import Any, Dict, List, Union
from functools import partial
from collections import defaultdict
from IPython.display import Audio as IPythonAudio
from speechbrain.inference.classifiers import EncoderClassifier
from speechbrain.utils.fetching import FetchConfig
from datasets import load_dataset, Audio
from transformers import Seq2SeqTrainingArguments, SpeechT5ForTextToSpeech, Seq2SeqTrainer, SpeechT5HifiGan, SpeechT5Processor

OUTPUTS_DIR = Path(__file__).resolve().parent / "outputs"
MODEL_DIR = OUTPUTS_DIR / "unit6_speecht5_finetuned_voxpopuli_nl"
logger = logging.getLogger(__name__)


def filter_speakers(dataset):
    # Some VoxPopuli exports omit speaker metadata. Embeddings only need audio.
    if "speaker_id" not in dataset.column_names:
        logger.warning(
            "Dataset has no 'speaker_id' column; skipping speaker-count filtering "
            "and the speaker distribution plot. Keeping all %d examples; "
            "speaker embeddings will still be extracted from audio.",
            len(dataset),
        )
        return dataset

    speaker_counts = defaultdict(int)
    for speaker_id in dataset["speaker_id"]:
        speaker_counts[speaker_id] += 1

    plt.figure()
    plt.hist(speaker_counts.values(), bins=20)
    plt.ylabel("Speakers")
    plt.xlabel("Examples")
    plt.savefig(OUTPUTS_DIR / "unit6_speaker_distribution.png", dpi=150, bbox_inches="tight")
    plt.close()

    def select_speaker(speaker_id):
        return 100 <= speaker_counts[speaker_id] <= 400

    return dataset.filter(select_speaker, input_columns=["speaker_id"])


def prepare_dataset(example, processor, speaker_model):
    audio = example["audio"]
    example = processor(
        text=example["text"],
        audio_target=audio["array"],
        sampling_rate=audio["sampling_rate"],
        return_attention_mask=False,
    )

    # strip off the batch dimension
    example["labels"] = example["labels"][0]
    # use SpeechBrain to obtain x-vector
    with torch.no_grad():
        waveform = torch.as_tensor(audio["array"], dtype=torch.float32).unsqueeze(0)
        speaker_embeddings = speaker_model.encode_batch(waveform)
        speaker_embeddings = torch.nn.functional.normalize(speaker_embeddings, dim=2)
        example["speaker_embeddings"] = speaker_embeddings.squeeze().cpu().numpy()
    return example

def process_dataset(processor):
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    dataset = load_dataset(
        "qmeeus/voxpopuli", "nl", split="train",
        cache_dir=str(CACHE_DIRS["HF_DATASETS_CACHE"]),
    )
    dataset = dataset.cast_column("audio", Audio(sampling_rate=16000))

    tokenizer = processor.tokenizer
    print(len(dataset), dataset[0])

    def extract_all_chars(batch):
        all_text = " ".join(batch["text"])
        vocab = list(set(all_text))
        return {"vocab": [vocab], "all_text": [all_text]}

    vocabs = dataset.map(
        extract_all_chars,
        batched=True,
        batch_size=-1,
        keep_in_memory=True,
        remove_columns=dataset.column_names,
    )
    dataset_vocab = set(vocabs["vocab"][0])
    tokenizer_vocab = {k for k, _ in tokenizer.get_vocab().items()}

    print(dataset_vocab - tokenizer_vocab)

    replacements = [
        ("à", "a"),
        ("ç", "c"),
        ("è", "e"),
        ("ë", "e"),
        ("í", "i"),
        ("ï", "i"),
        ("ö", "o"),
        ("ü", "u"),
    ]


    def cleanup_text(inputs):
        for src, dst in replacements:
            inputs["text"] = inputs["text"].replace(src, dst)
        return inputs


    dataset = dataset.map(cleanup_text)
    dataset = filter_speakers(dataset)


    spk_model_name = "speechbrain/spkrec-xvect-voxceleb"

    device = "cuda" if torch.cuda.is_available() else "cpu"
    speaker_model = EncoderClassifier.from_hparams(
        source=spk_model_name,
        run_opts={"device": device},
        savedir=str(OUTPUTS_DIR / "unit6_speaker_models" / spk_model_name.split("/")[-1]),
        fetch_config=FetchConfig(huggingface_cache_dir=str(CACHE_DIRS["HF_HUB_CACHE"])),
    )

    prepare_example = partial(prepare_dataset, processor=processor, speaker_model=speaker_model)
    processed_example = prepare_example(dataset[0])
    list(processed_example.keys())

    processed_example["speaker_embeddings"].shape

    plt.figure()
    plt.imshow(processed_example["labels"].T)
    plt.savefig(OUTPUTS_DIR / "unit6_mel_spectrogram.png", dpi=150, bbox_inches="tight")
    plt.close()

    dataset = dataset.map(prepare_example, remove_columns=dataset.column_names)

    def is_not_too_long(input_ids):
        input_length = len(input_ids)
        return input_length < 200


    dataset = dataset.filter(is_not_too_long, input_columns=["input_ids"])
    len(dataset)
    return dataset.train_test_split(test_size=0.1, seed=42)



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




def infer(processor, dataset):
    model = SpeechT5ForTextToSpeech.from_pretrained(str(MODEL_DIR))
    example = dataset["test"][0]
    speaker_embeddings = torch.tensor(example["speaker_embeddings"]).unsqueeze(0)

    text = "hallo allemaal, ik praat nederlands. groetjes aan iedereen!"
    inputs = processor(text=text, return_tensors="pt")

    vocoder = SpeechT5HifiGan.from_pretrained(
        "microsoft/speecht5_hifigan", cache_dir=str(CACHE_DIRS["HF_HUB_CACHE"]),
    )
    speech = model.generate_speech(inputs["input_ids"], speaker_embeddings, vocoder=vocoder)

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    waveform = speech.detach().cpu().numpy()
    sf.write(OUTPUTS_DIR / "unit6_generated_speech.wav", waveform, 16000)
    return IPythonAudio(waveform, rate=16000)


def main():
    checkpoint = "microsoft/speecht5_tts"
    processor = SpeechT5Processor.from_pretrained(
        checkpoint, cache_dir=str(CACHE_DIRS["HF_HUB_CACHE"]),
    )

    dataset = process_dataset(processor)
    model = SpeechT5ForTextToSpeech.from_pretrained(
        checkpoint, cache_dir=str(CACHE_DIRS["HF_HUB_CACHE"]),
    )
    data_collator = TTSDataCollatorWithPadding(
        processor=processor, reduction_factor=model.config.reduction_factor
    )
    # disable cache during training since it's incompatible with gradient checkpointing
    model.config.use_cache = False

    # set language and task for generation and re-enable cache
    model.generate = partial(model.generate, use_cache=True)

    training_args = Seq2SeqTrainingArguments(
        output_dir=str(MODEL_DIR),
        logging_dir=str(OUTPUTS_DIR / "logs" / "unit6"),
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



os.environ.update({
    "CUDA_VISIBLE_DEVICES": "0",
    "WORLD_SIZE": "1",
    "RANK": "0",
    "LOCAL_RANK": "-1",
    "LOCAL_WORLD_SIZE": "1",
})
if __name__ == '__main__':
    main()


# TTS 系统最常用的评估方法之一是利用平均意见评分（MOS）进行定性评估。MOS 是一种主观评分系统，允许人工评估者以 1 到 5 的评分标准对合成语音的感知质量进行评分。这些分数通常通过听力测试收集，参与者会听取并评分合成的语音样本。
