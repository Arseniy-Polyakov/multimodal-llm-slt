
import torch
from transformers import (
    Seq2SeqTrainingArguments,
    set_seed
)
from collator import PhoenixCollator
from config import (
    TRAIN_LLM,
    DATA_ROOT,
    TRAIN_SPLIT,
    DEV_SPLIT,
    OUTPUT_DIR,

    NUM_EPOCHS,
    LEARNING_RATE,
    WEIGHT_DECAY,
    WARMUP_RATIO,
    BATCH_SIZE,
    GRADIENT_ACCUMULATION,
    BF16,
    SAVE_STEPS,
    LOGGING_STEPS,
    EVAL_STEPS,
    NUM_WORKERS
)
from custom_trainer import QwenVLTrainer
from dataset import PhoenixDataset
from lora import apply_lora
from model import (
    load_model,
    load_processor,
    configure_vision_encoder, 
    configure_projector,
    enable_gradient_checkpointing,
    freeze_module
)
from metrics import compute_metrics

def build_model():
    model = load_model()
    configure_vision_encoder(model)
    configure_projector(model)
    enable_gradient_checkpointing(model)
    
    if TRAIN_LLM:
        print("LLM: LoRA enabled")
        model = apply_lora(model)
    else:
        print("LLM: frozen")
        freeze_module(model)
    return model

def seed_everything(seed=42):
    set_seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def main():
    seed_everything()
    
    print("Loading processor...")
    processor = load_processor()
    
    print("Loading model...")
    model = build_model()

    model.config.use_cache = False

    print("Loading dataset...")
    train_dataset = PhoenixDataset(root_dir=DATA_ROOT, split=TRAIN_SPLIT)
    eval_dataset = PhoenixDataset(root_dir=DATA_ROOT, split=DEV_SPLIT)

    print("Train samples:", len(train_dataset))
    print("Eval samples:", len(eval_dataset))

    collator = PhoenixCollator(processor)

    training_args = Seq2SeqTrainingArguments(
        output_dir=str(
            OUTPUT_DIR
        ),
        num_train_epochs=NUM_EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=GRADIENT_ACCUMULATION,
        learning_rate=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        warmup_ratio=WARMUP_RATIO,
        bf16=BF16,
        fp16=False,
        logging_steps=LOGGING_STEPS,
        save_steps=SAVE_STEPS,
        eval_steps=EVAL_STEPS,
        evaluation_strategy="steps",
        save_strategy="steps",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        remove_unused_columns=False,
        dataloader_num_workers=NUM_WORKERS,
        gradient_checkpointing=True,
        report_to="none",
        save_total_limit=3,
        predict_with_generate=True,
        generation_max_length=128,
    )

    trainer = QwenVLTrainer(
        processor=processor,
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=collator,
        compute_metrics=compute_metrics
    )
    
    print("Start training model...")
    trainer.train()

    print("Saving model...")
    trainer.save_model(OUTPUT_DIR / "final")
    processor.save_pretrained(OUTPUT_DIR / "processor")

if __name__ == "__main__":
    main()