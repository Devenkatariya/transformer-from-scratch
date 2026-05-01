"""
LoRA fine-tuning trainer for Phi-3 Mini using PEFT library.
Uses QLoRA: 4-bit base model + LoRA adapters on top.
"""

import os, torch, mlflow
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig, TrainingArguments
from peft import LoraConfig, get_peft_model, TaskType
from datasets import load_dataset
from trl import SFTTrainer
from src.utils import get_logger

logger = get_logger(__name__)

MODEL_NAME = "microsoft/Phi-3-mini-4k-instruct"


def run_lora_finetuning(
    r: int = 16,
    alpha: int = 32,
    epochs: int = 3,
    batch_size: int = 4,
    lr: float = 2e-4,
    max_samples: int = 2000,
    max_seq_length: int = 512,
    output_dir: str = "results/lora_model",
):
    logger.info("=== Part B: LoRA Fine-tuning Phi-3 Mini ===")
    logger.info(f"LoRA config: r={r}, alpha={alpha}, epochs={epochs}")

    os.makedirs(output_dir, exist_ok=True)

    # Load dataset
    logger.info("Loading Alpaca dataset...")
    dataset = load_dataset("tatsu-lab/alpaca", split=f"train[:{max_samples}]")
    split   = dataset.train_test_split(test_size=0.1, seed=42)

    # 4-bit quantization config
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )

    # Load base model + tokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
    )

    # LoRA config
    lora_config = LoraConfig(
        r=r,
        lora_alpha=alpha,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )

    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    total     = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Trainable: {trainable/1e6:.3f}M / {total/1e6:.1f}M ({trainable/total*100:.3f}%)")

    # Training arguments
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=4,
        learning_rate=lr,
        warmup_ratio=0.03,
        lr_scheduler_type="cosine",
        logging_steps=10,
        save_strategy="epoch",
        fp16=True,
        report_to="none",
        seed=42,
    )

    # Format dataset
    def format_prompt(example):
        return {"text": f"### Instruction:\n{example['instruction']}\n\n### Input:\n{example.get('input','')}\n\n### Response:\n{example['output']}"}

    train_data = split["train"].map(format_prompt)
    eval_data  = split["test"].map(format_prompt)

    # SFT Trainer
    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=train_data,
        eval_dataset=eval_data,
        tokenizer=tokenizer,
        dataset_text_field="text",
        max_seq_length=max_seq_length,
    )

    mlflow.set_experiment("lora-finetuning-phi3")
    with mlflow.start_run(run_name=f"phi3-lora-r{r}-alpha{alpha}"):
        mlflow.log_params({"r": r, "alpha": alpha, "epochs": epochs,
                           "lr": lr, "trainable_pct": f"{trainable/total*100:.3f}%"})
        logger.info("Starting LoRA fine-tuning...")
        train_result = trainer.train()
        trainer.save_model(output_dir)
        mlflow.log_metrics({"train_loss": train_result.training_loss})
        logger.info(f"Fine-tuning complete. Loss: {train_result.training_loss:.4f}")

    return {
        "task": "lora_finetuning",
        "train_loss": train_result.training_loss,
        "trainable_params_M": round(trainable / 1e6, 3),
        "trainable_pct": round(trainable / total * 100, 3),
        "output_dir": output_dir,
    }
