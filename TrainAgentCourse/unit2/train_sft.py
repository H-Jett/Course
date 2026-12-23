# /// script
# dependencies = [
#     "trl==1.19.0",
#     "transformers==5.23.0",
#     "torch==2.13.0",
#     "datasets==5.2.0",
#     "trackio==0.46.0",
#     "peft==0.22.0",
# ]
# ///

"""
Unit 2: supervised fine-tuning on agent traces. Trains the student on the teacher's traces
collected by either trace script, with the loss only on the assistant turns (the model's own
text and tool calls). The tool results stay in the sequence as context but don't count.

python unit2/train_sft.py --dataset outputs/unit2/<trace-file>.jsonl
"""

import argparse
import hashlib
import json
from datetime import datetime
from importlib.metadata import version
from pathlib import Path

from datasets import load_dataset
from trl import SFTConfig, SFTTrainer


OUTPUTS_DIR = Path(__file__).resolve().parents[1] / "outputs"
RUN_NAME = datetime.now().strftime("train_sft_%Y%m%d_%H%M%S_%f")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SFT on teacher agent traces.")
    parser.add_argument("--model", type=str, default="Qwen/Qwen3-1.7B")
    parser.add_argument("--dataset", required=True, help="Local JSONL trace file or Hugging Face dataset ID.")
    parser.add_argument("--enable-thinking", action="store_true", help="Include Qwen3 reasoning in the assistant loss.")
    parser.add_argument("--max-length", type=int, default=4096, help="Maximum tokens per training trace.")
    parser.add_argument("--epochs", type=float, default=2)
    parser.add_argument("--learning-rate", type=float, default=None, help="Defaults to 1e-5, or 1e-4 with --lora.")
    parser.add_argument("--lora", action="store_true", help="Train a LoRA adapter (r=16, all linear layers) and push the merged model.")
    parser.add_argument("--run-name", type=str, default="unit2-sft", help="Name of this run in Trackio.")
    parser.add_argument("--push-to", type=str, default=None, help="Private Hub repo for the trained model.")
    parser.add_argument("--trackio-space-id", type=str, default=None, help="Trackio Space for the training curves (created private, like the model repo). Off if not set.")
    return parser.parse_args()


def make_servable_by_vllm(repo_id: str, base_model: str) -> None:
    """Patch a pushed checkpoint so vLLM serves it reliably.

    Copies the base model's tokenizer files (training doesn't change them) and a top-level
    `rope_theta` next to `rope_parameters` in the config.
    """
    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi()
    for name in ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt"):
        try:
            path = hf_hub_download(base_model, name)
        except Exception:
            continue
        api.upload_file(path_or_fileobj=path, path_in_repo=name, repo_id=repo_id)
    config = json.load(open(hf_hub_download(repo_id, "config.json")))
    rope = config.get("rope_parameters") or {}
    if "rope_theta" not in config and "rope_theta" in rope:
        config["rope_theta"] = rope["rope_theta"]
        api.upload_file(
            path_or_fileobj=json.dumps(config, indent=2).encode(), path_in_repo="config.json", repo_id=repo_id
        )


def main() -> None:
    args = parse_args()
    if args.learning_rate is None:
        args.learning_rate = 1e-4 if args.lora else 1e-5
    path = Path(args.dataset).expanduser()
    if path.suffix.lower() == ".jsonl" or path.is_file():
        dataset = load_dataset("json", data_files=str(path), split="train")
    else:
        dataset = load_dataset(args.dataset, split="train")
    dataset = dataset.select_columns(["messages", "tools"])
    if args.enable_thinking and not any(
        (m.get("reasoning_content") or "").strip()
        for messages in dataset["messages"] for m in messages if m["role"] == "assistant"
    ):
        raise ValueError("--enable-thinking requires traces with non-empty assistant reasoning_content")
    chat_template_kwargs = {"enable_thinking": args.enable_thinking}
    dataset = dataset.map(lambda _: {"chat_template_kwargs": chat_template_kwargs})
    print(f"[sft] {len(dataset)} traces from {args.dataset}", flush=True)

    peft_config = None
    if args.lora:
        from peft import LoraConfig

        peft_config = LoraConfig(r=16, lora_alpha=32, target_modules="all-linear", task_type="CAUSAL_LM")

    model_name = Path(args.model).name + ("_thinking" if args.enable_thinking else "")
    trainer = SFTTrainer(
        model=args.model,
        train_dataset=dataset,
        peft_config=peft_config,
        args=SFTConfig(
            output_dir=str(OUTPUTS_DIR / "unit2" / f"{RUN_NAME}_{model_name}"),
            assistant_only_loss=True,
            num_train_epochs=args.epochs,
            learning_rate=args.learning_rate,
            lr_scheduler_type="cosine",
            warmup_steps=0.05,  # a float is a fraction of the total steps (transformers v5)
            gradient_accumulation_steps=2,
            max_length=args.max_length,
            logging_steps=5,
            report_to="trackio" if args.trackio_space_id else "none",
            trackio_space_id=args.trackio_space_id,
            project="training-agents-course",
            run_name=args.run_name,
            save_strategy="no",
            push_to_hub=args.push_to is not None and not args.lora,
            hub_model_id=args.push_to,
            hub_private_repo=True,
        ),
    )
    # Record the resolved settings before training, even if the run is interrupted.
    if trainer.is_world_process_zero():
        data_source = {"source": args.dataset, "split": "train", "rows": len(dataset)}
        if path.is_file():
            data_source["path"] = str(path.resolve())
            with path.open("rb") as source:
                data_source["sha256"] = hashlib.file_digest(source, "sha256").hexdigest()
        sft_config = trainer.args.to_dict()
        # Transformers masks all *_token fields, including these tokenizer settings.
        sft_config.update(eos_token=trainer.processing_class.eos_token, pad_token=trainer.processing_class.pad_token)
        config = {
            "arguments": vars(args),
            "dataset": data_source,
            "chat_template_kwargs": chat_template_kwargs,
            "sft_config": sft_config,
            "lora_config": peft_config.to_dict() if peft_config else None,
            "world_size": trainer.args.world_size,
            "effective_batch_size": trainer.get_total_train_batch_size(trainer.args),
            "versions": {pkg: version(pkg) for pkg in ("torch", "transformers", "trl", "datasets", "accelerate", "peft")},
        }
        config_path = Path(trainer.args.output_dir) / "training_config.json"
        config_path.parent.mkdir(parents=True, exist_ok=True)
        # PEFT stores the resolved target modules as a set.
        config_path.write_text(json.dumps(config, ensure_ascii=False, indent=2, default=sorted), encoding="utf-8")
        print(f"[sft] training config: {config_path}", flush=True)

    trainer.train()
    if args.lora or not args.push_to:  # Full-model push_to_hub already saves locally.
        trainer.save_model()
    if trainer.is_world_process_zero():
        log = OUTPUTS_DIR / "logs" / f"unit2_{RUN_NAME}_{model_name}_metrics.json"
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text(json.dumps(trainer.state.log_history, indent=2), encoding="utf-8")
        print(f"[sft] model: {trainer.args.output_dir}, metrics: {log}", flush=True)
    if args.push_to and args.lora:
        # Merge the adapter into the base weights, so the evaluation can serve the model with vLLM as is.
        merged = trainer.model.merge_and_unload()
        merged.push_to_hub(args.push_to, private=True)
        trainer.processing_class.push_to_hub(args.push_to, private=True)
        make_servable_by_vllm(args.push_to, base_model=args.model)
        print(f"[sft] pushed the merged LoRA model to {args.push_to} (private)", flush=True)
    elif args.push_to:
        trainer.push_to_hub(tags=["training-agents-course"])
        make_servable_by_vllm(args.push_to, base_model=args.model)
        print(f"[sft] pushed to {args.push_to} (private)", flush=True)


if __name__ == "__main__":
    main()
