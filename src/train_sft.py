import logging
from dataclasses import dataclass, field
from typing import Optional

import transformers
from transformers import (
    Trainer,
    TrainingArguments,
    HfArgumentParser,
    AutoProcessor,
    Qwen2AudioForConditionalGeneration,
)

from dataset.hf_dataset import SFTAudioDataset


@dataclass
class SFTTrainingArguments:
    """Arguments for SFT training."""

    config_path: Optional[str] = field(
        default=None,
        metadata={"help": "DeepSpeed config path"},
    )
    model_name_or_path: Optional[str] = field(
        default=None,
        metadata={"help": "Model name or path"},
    )
    out_dir: Optional[str] = field(
        default=None,
        metadata={"help": "Output directory for model"},
    )
    hf_dataset_path: Optional[str] = field(
        default=None,
        metadata={"help": "Path to HuggingFace dataset"},
    )
    sft_json_path: Optional[str] = field(
        default=None,
        metadata={"help": "Path to SFT JSON file with model_think and model_prediction"},
    )
    use_wandb: Optional[str] = field(
        default="false",
        metadata={"help": "Whether to use wandb for logging"},
    )
    learning_rate: Optional[float] = field(
        default=1e-6,
        metadata={"help": "Learning rate"},
    )
    num_train_epochs: Optional[int] = field(
        default=2,
        metadata={"help": "Number of training epochs"},
    )
    max_steps: Optional[int] = field(
        default=-1,
        metadata={"help": "Max training steps (-1 for no limit)"},
    )
    per_device_train_batch_size: Optional[int] = field(
        default=1,
        metadata={"help": "Batch size per device"},
    )
    gradient_accumulation_steps: Optional[int] = field(
        default=2,
        metadata={"help": "Gradient accumulation steps"},
    )


def main():
    # ==================== Parse Arguments ====================
    parser = HfArgumentParser(SFTTrainingArguments)
    args = parser.parse_args_into_dataclasses()[0]

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    transformers.logging.set_verbosity_info()
    logging.info(f"SFT Training arguments: {args}")

    # ==================== Load Processor ====================
    logging.info("Loading processor...")
    processor = AutoProcessor.from_pretrained(args.model_name_or_path)

    # ==================== Load Dataset ====================
    logging.info(f"Loading dataset from: {args.hf_dataset_path}")
    train_dataset = SFTAudioDataset(
        args.hf_dataset_path,
        processor=processor,
        split="train",
        sft_json_path=args.sft_json_path,
    )

    # ==================== Load Model ====================
    logging.info(f"Loading model from: {args.model_name_or_path}")
    model = Qwen2AudioForConditionalGeneration.from_pretrained(
        args.model_name_or_path,
        torch_dtype="auto",
    )

    # Print trainable parameters
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    all_params = sum(p.numel() for p in model.parameters())
    logging.info(f"Trainable parameters: {trainable_params:,} ({100 * trainable_params / all_params:.2f}%)")




    # ==================== Setup Training Arguments ====================
    training_args = TrainingArguments(
        output_dir=args.out_dir,
        deepspeed=args.config_path,
        # Training hyperparameters
        learning_rate=args.learning_rate,
        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        num_train_epochs=args.num_train_epochs,
        max_steps=args.max_steps,
        # Optimization
        warmup_ratio=0.1,
        weight_decay=0.01,
        lr_scheduler_type="cosine",
        # Precision
        bf16=True,
        # Logging & Saving
        logging_steps=1,
        save_steps=200,
        save_only_model=True,
        report_to="wandb" if args.use_wandb == "true" else "tensorboard",
        run_name="AQA-SFT",
        # Misc
        seed=42,
        data_seed=42,
        gradient_checkpointing=False,
        remove_unused_columns=False,  # Important for custom datasets
    )

    # ==================== Create Trainer ====================
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        data_collator=train_dataset.collate_fn,
        processing_class=processor,  # This ensures processor is saved with checkpoints
    )

    # ==================== Train ====================
    logging.info("Starting SFT training...")
    trainer.train()

    # ==================== Save Model ====================
    logging.info(f"Saving model to: {args.out_dir}")
    trainer.save_model(args.out_dir)
    processor.save_pretrained(args.out_dir)


if __name__ == "__main__":
    main()
