"""HuggingFace PEFT + TRL QLoRA Fine-Tuning Script (for Free Google Colab T4 GPU)."""

from pathlib import Path


def main() -> None:
    try:
        import torch
        from datasets import load_dataset
        from peft import LoraConfig
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        from trl import SFTConfig, SFTTrainer
    except ImportError as exc:
        print(f"GPU training libraries missing locally ({exc}).")
        print("Run notebooks/AeroSpaceGuard_QLoRA_Colab.ipynb on Google Colab T4 GPU,")
        print("or install torch + transformers + peft + trl + bitsandbytes on CUDA Linux.")
        return

    model_id = "Qwen/Qwen2.5-1.5B-Instruct"
    root = Path(__file__).resolve().parents[1]
    ds = load_dataset(
        "json",
        data_files={
            "train": str(root / "data" / "sft" / "train.jsonl"),
            "validation": str(root / "data" / "sft" / "valid.jsonl"),
        },
    )

    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, quantization_config=bnb_cfg, device_map="auto")

    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        task_type="CAUSAL_LM",
    )

    def format_chat(example):
        return {"text": tokenizer.apply_chat_template(example["messages"], tokenize=False)}

    train_ds = ds["train"].map(format_chat)
    eval_ds = ds["validation"].map(format_chat)

    sft_cfg = SFTConfig(
        output_dir=str(root / "adapters" / "hf_qwen2.5_1.5b_qlora"),
        per_device_train_batch_size=2,
        gradient_accumulation_steps=4,
        learning_rate=2e-4,
        num_train_epochs=3,
        lr_scheduler_type="cosine",
        logging_steps=10,
        save_strategy="epoch",
        fp16=True,
        max_seq_length=1536,
        dataset_text_field="text",
    )

    trainer = SFTTrainer(
        model=model,
        args=sft_cfg,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        peft_config=lora_cfg,
    )
    trainer.train()
    trainer.save_model(str(root / "adapters" / "hf_qwen2.5_1.5b_qlora_final"))
    print("Saved QLoRA adapter to adapters/hf_qwen2.5_1.5b_qlora_final")


if __name__ == "__main__":
    main()
