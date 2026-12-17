from pathlib import Path
import numpy as np
from datasets import load_dataset, Audio
import librosa
import matplotlib.pyplot as plt
import librosa.display
from transformers import WhisperFeatureExtractor

OUTPUTS_DIR = Path(__file__).resolve().parent / "outputs"

def plot_waveform(example):
    ## 查看数据集
    print(example)
    print(example["audio"])

    ## 查看波形
    array = example["audio"]["array"]
    sampling_rate = example["audio"]["sampling_rate"]
    plt.figure().set_figwidth(12)
    librosa.display.waveshow(array, sr=sampling_rate)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    plt.savefig(OUTPUTS_DIR / "unit1_waveform.png", dpi=150, bbox_inches="tight")
    plt.close()

def resample(minds):
    feature_extractor = WhisperFeatureExtractor.from_pretrained("openai/whisper-small")
    ## 重采样 将采样率设置为 16kHz
    minds = minds.cast_column("audio", Audio(sampling_rate=16_000))
    print(minds[0])
    print(minds[0]["audio"])

    def is_audio_length_in_range(input_length):
        MAX_DURATION_IN_SECONDS = 20.0
        return input_length < MAX_DURATION_IN_SECONDS

    # use librosa to get example's duration from the audio file
    new_column = [
        librosa.get_duration(y=x["array"], sr=x["sampling_rate"]) for x in minds["audio"]
    ]
    minds = minds.add_column("duration", new_column)
    # use 🤗 Datasets' `filter` method to apply the filtering function
    minds = minds.filter(is_audio_length_in_range, input_columns=["duration"])
    # remove the temporary helper column
    minds = minds.remove_columns(["duration"])


    def prepare_dataset(example):
        audio = example["audio"]

        if audio["sampling_rate"] != 16000:
            audio_array = librosa.resample(
                audio["array"], orig_sr=audio["sampling_rate"], target_sr=16000
            )
            audio = {"array": audio_array, "sampling_rate": 16000}

        features = feature_extractor(
            audio["array"], sampling_rate=audio["sampling_rate"], padding=True
        )
        return features
    minds = minds.map(prepare_dataset)
    print(minds[0])

    example = minds[0]
    input_features = example["input_features"]

    plt.figure().set_figwidth(12)
    librosa.display.specshow(
        np.asarray(input_features[0]),
        x_axis="time",
        y_axis="mel",
        sr=feature_extractor.sampling_rate,
        hop_length=feature_extractor.hop_length,
    )
    plt.colorbar()
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    plt.savefig(OUTPUTS_DIR / "unit1_mel_spectrogram.png", dpi=150, bbox_inches="tight")
    plt.close()
    return minds

if __name__ == "__main__":
    minds = load_dataset("PolyAI/minds14", name="en-AU", split="train")
    plot_waveform(minds[0])
    minds = resample(minds)
