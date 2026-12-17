import evaluate
import numpy as np
from pathlib import Path
from datasets import load_dataset
from datasets import Audio
from transformers import Trainer
from transformers import AutoFeatureExtractor
from transformers import AutoModelForAudioClassification
from transformers import TrainingArguments
from transformers import Trainer

OUTPUTS_DIR = Path(__file__).resolve().parent / "outputs"


def process_dataset(feature_extractor):
    gtzan = load_dataset("marsyas/gtzan", "all", trust_remote_code=True)
    gtzan = gtzan["train"].train_test_split(seed=42, shuffle=True, test_size=0.1)
    print(gtzan["train"][0])

    sampling_rate = feature_extractor.sampling_rate
    print(sampling_rate)
    gtzan = gtzan.cast_column("audio", Audio(sampling_rate=sampling_rate))

    max_duration = 30.0
    def preprocess_function(examples):
        audio_arrays = [x["array"] for x in examples["audio"]]
        inputs = feature_extractor(
            audio_arrays,
            sampling_rate=feature_extractor.sampling_rate,
            max_length=int(feature_extractor.sampling_rate * max_duration),
            truncation=True,
            return_attention_mask=True,
        )
        return inputs
    gtzan_encoded = gtzan.map(
        preprocess_function,
        remove_columns=["audio", "file"],
        batched=True,
        batch_size=100,
        num_proc=1,
    )
    gtzan_encoded = gtzan_encoded.rename_column("genre", "label")

    id2label_fn = gtzan["train"].features["genre"].int2str
    id2label_fn(gtzan["train"][0]["genre"])
    id2label_fn = gtzan["train"].features["genre"].int2str
    id2label_fn(gtzan["train"][0]["genre"])
    id2label = {
        str(i): id2label_fn(i)
        for i in range(len(gtzan_encoded["train"].features["label"].names))
    }
    label2id = {v: k for k, v in id2label.items()}
    print(id2label["7"])
    num_labels = len(id2label)
    return gtzan_encoded, label2id, id2label, num_labels

def train(gtzan_encoded, feature_extractor, label2id, id2label, num_labels):
    model = AutoModelForAudioClassification.from_pretrained(
        model_id,
        num_labels=num_labels,
        label2id=label2id,
        id2label=id2label,
    )

    model_name = model_id.split("/")[-1]
    batch_size = 16
    gradient_accumulation_steps = 1
    num_train_epochs = 10

    training_args = TrainingArguments(
        output_dir=str(OUTPUTS_DIR / f"step3_{model_name}-finetuned-gtzan"),
        logging_dir=str(OUTPUTS_DIR / "logs" / "step3"),
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=5e-5,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        per_device_eval_batch_size=batch_size,
        num_train_epochs=num_train_epochs,
        warmup_steps=100,
        logging_steps=5,
        load_best_model_at_end=True,
        metric_for_best_model="accuracy",
        fp16=True,
        push_to_hub=False,
        report_to="none"
    )

    def compute_metrics(eval_pred):
        """Computes accuracy on a batch of predictions"""
        metric = evaluate.load("accuracy")
        predictions = np.argmax(eval_pred.predictions, axis=1)
        return metric.compute(predictions=predictions, references=eval_pred.label_ids)

    trainer = Trainer(
        model,
        training_args,
        train_dataset=gtzan_encoded["train"],
        eval_dataset=gtzan_encoded["test"],
        processing_class=feature_extractor,
        compute_metrics=compute_metrics,
    )
    trainer.train()
    trainer.save_model()

import os
os.environ.update({
    "CUDA_VISIBLE_DEVICES": "0",
    "WORLD_SIZE": "1",
    "RANK": "0",
    "LOCAL_RANK": "-1",
    "LOCAL_WORLD_SIZE": "1",
})

if __name__ == "__main__":
    model_id = "ntu-spml/distilhubert"
    feature_extractor = AutoFeatureExtractor.from_pretrained(
        model_id, do_normalize=True, return_attention_mask=True
    )
    gtzan_encoded, label2id, id2label, num_labels = process_dataset(feature_extractor)
    train(gtzan_encoded, feature_extractor, label2id, id2label, num_labels)

# 训练结果
#  {'eval_loss': 0.620745837688446, 'eval_accuracy': 0.85, 'eval_runtime': 28.0481, 'eval_samples_per_second': 3.565, 'eval_steps_per_second': 0.25, 'epoch': 10.0}
# {'train_runtime': 2879.1247, 'train_samples_per_second': 3.122, 'train_steps_per_second': 0.198, 'train_loss': 1.0234064658482869, 'epoch': 10.0}
