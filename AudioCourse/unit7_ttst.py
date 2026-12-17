import torch
import gradio as gr
import numpy as np
from transformers import pipeline
from IPython.display import Audio
from datasets import load_dataset
from transformers import SpeechT5Processor, SpeechT5ForTextToSpeech, SpeechT5HifiGan


def translate(audio):
    outputs = pipe(audio, max_new_tokens=256, generate_kwargs={"task": "translate"})
    return outputs["text"]






def synthesise(text):
    inputs = processor(text=text, return_tensors="pt")
    speech = model.generate_speech(
        inputs["input_ids"].to(device), speaker_embeddings.to(device), vocoder=vocoder
    )
    return speech.cpu()


def speech_to_speech_translation(audio):
    translated_text = translate(audio)
    synthesised_speech = synthesise(translated_text)
    synthesised_speech = (synthesised_speech.numpy() * max_range).astype(np.int16)
    return 16000, synthesised_speech


def launch_gradio():
    demo = gr.Blocks()

    mic_translate = gr.Interface(
        fn=speech_to_speech_translation,
        inputs=gr.Audio(source="microphone", type="filepath"),
        outputs=gr.Audio(label="Generated Speech", type="numpy"),
    )

    file_translate = gr.Interface(
        fn=speech_to_speech_translation,
        inputs=gr.Audio(source="upload", type="filepath"),
        outputs=gr.Audio(label="Generated Speech", type="numpy"),
    )

    with demo:
        gr.TabbedInterface([mic_translate, file_translate], ["Microphone", "Audio File"])

    demo.launch(debug=True)


if __name__ == '__main__':
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    pipe = pipeline(
        "automatic-speech-recognition", model="openai/whisper-base", device=device
    )


    dataset = load_dataset("qmeeus/voxpopuli", "it", split="validation", streaming=True)
    sample = next(iter(dataset))


    Audio(sample["audio"]["array"], rate=sample["audio"]["sampling_rate"])

    translate(sample["audio"].copy())
    sample["text"]

    processor = SpeechT5Processor.from_pretrained("microsoft/speecht5_tts")

    model = SpeechT5ForTextToSpeech.from_pretrained("microsoft/speecht5_tts")
    vocoder = SpeechT5HifiGan.from_pretrained("microsoft/speecht5_hifigan")
    model.to(device)
    vocoder.to(device)
    embeddings_dataset = load_dataset("Matthijs/cmu-arctic-xvectors", split="validation")
    speaker_embeddings = torch.tensor(embeddings_dataset[7306]["xvector"]).unsqueeze(0)


    speech = synthesise("Hey there! This is a test!")
    Audio(speech, rate=16000)


    target_dtype = np.int16
    max_range = np.iinfo(target_dtype).max

    sampling_rate, synthesised_speech = speech_to_speech_translation(sample["audio"])

    Audio(synthesised_speech, rate=sampling_rate)