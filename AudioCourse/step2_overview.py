from datasets import load_dataset, Audio
from transformers import pipeline

def classify(example):
    # 分类
    classifier = pipeline(
        "audio-classification",
        model="anton-l/xtreme_s_xlsr_300m_minds14",
    )
    # 标签
    id2label = minds.features["intent_class"].int2str
    print(id2label(example["intent_class"]))
    print(classifier(example["audio"]["array"]))

def asr(example):
    # 语音识别
    asr = pipeline("automatic-speech-recognition")
    print(asr(example["audio"]["array"]))
    print(example["english_transcription"])

def synthesize(example):
    # 语音合成
    pipe = pipeline("text-to-speech", model="suno/bark-small")
    print(pipe(example["english_transcription"]))
    text = "Ladybugs have had important roles in culture and religion, being associated with luck, love, fertility and prophecy. "
    output = pipe(text)

    fr_text = "Contrairement à une idée répandue, le nombre de points sur les élytres d'une coccinelle ne correspond pas à son âge, ni en nombre d'années, ni en nombre de mois. "
    output = pipe(fr_text)
    print(Audio(output["audio"].squeeze(), rate=output["sampling_rate"]))

    song = "♪ In the jungle, the mighty jungle, the ladybug was seen. ♪ "
    output = pipe(song)
    print(Audio(output["audio"].squeeze(), rate=output["sampling_rate"]))

    music_pipe = pipeline("text-to-audio", model="facebook/musicgen-small")
    text = "90s rock song with electric guitar and heavy drums"
    forward_params = {"max_new_tokens": 512}
    output = music_pipe(text, forward_params=forward_params)
    Audio(output["audio"][0], rate=output["sampling_rate"])

if __name__ == "__main__":
    minds = load_dataset("PolyAI/minds14", name="en-AU", split="train")
    minds = minds.cast_column("audio", Audio(sampling_rate=16_000))
    example = minds[0]
    classify(example)
    asr(example)
    synthesize(example)