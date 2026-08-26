
import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModel
from datasets import load_from_disk

class VideoDataCollator:
    def __init__(self, processor):
        self.processor = processor

    def __call__(self, features):
        pad_id = self.processor.tokenizer.pad_token_id
        input_ids = [
            torch.tensor(item["input_ids"], dtype=torch.long)
            for item in features
        ]
        attention_masks = [
            torch.tensor(item["attention_mask"], dtype=torch.long)
            for item in features
        ]
        labels = [
            torch.tensor(item["labels"], dtype=torch.long)
            for item in features
        ]
        pixel_values_videos = [
            torch.tensor(item["pixel_values_videos"], dtype=torch.long)
            for item in features
        ]
        batch = {
            "input_ids": torch.nn.utils.rnn.pad_sequence(
                input_ids,
                batch_first=True,
                padding_value=pad_id
            ),

            "attention_mask": torch.nn.utils.rnn.pad_sequence(
                attention_masks,
                batch_first=True,
                padding_value=0
            ),

            "labels": torch.nn.utils.rnn.pad_sequence(
                labels,
                batch_first=True,
                padding_value=-100
            ),

            "pixel_values_videos": torch.stack(
                pixel_values_videos
            )
        }
        return batch

def apply_lora(model):
    if hasattr(model, "vision_tower"):
        for param in model.vision_tower.parameters():
            param.requires_grad = False

    config = LoraConfig(
        r=32,
        lora_alpha=64,
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj"
        ],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM"
    )

    model = get_peft_model(model, config)
    model.print_trainable_parameters()
    return model

def compute_metrics(eval_preds, processor):
    predictions, labels = eval_preds
    if isinstance(predictions, tuple):
        predictions = predictions[0]
    labels = np.where(
        labels != -100,
        labels,
        processor.tokenizer.pad_token_id
    )
    pred_texts = processor.tokenizer.batch_decode(
        predictions,
        skip_special_tokens=True
    )
    label_texts = processor.tokenizer.batch_decode(
        labels,
        skip_special_tokens=True
    )
    pred_texts = [
        text.strip()
        for text in pred_texts
    ]
    label_texts = [
        [text.strip()]
        for text in label_texts
    ]

    bleu1 = bleu_metric.compute(
        predictions=pred_texts,
        references=label_texts,
        max_order=1
    )["score"]

    bleu2 = bleu_metric.compute(
        predictions=pred_texts,
        references=label_texts,
        max_order=2
    )["score"]

    bleu3 = bleu_metric.compute(
        predictions=pred_texts,
        references=label_texts,
        max_order=3
    )["score"]

    bleu4 = bleu_metric.compute(
        predictions=pred_texts,
        references=label_texts,
        max_order=4
    )["score"]

    return {
        "bleu1": bleu1,
        "bleu2": bleu2,
        "bleu3": bleu3,
        "bleu4": bleu4
    }
    
def main():
    OUTPUT_DIR = "/home/daryumin/ampoliakov/phoenix-translation-llava-hf-7b"
    train_dataset = load_from_disk(OUTPUT_DIR)
    test_dataset = load_from_disk(OUTPUT_DIR)
    
    model = AutoModel.from_pretrained("Kwai-Keye/Keye-VL-1_5-8B", trust_remote_code=True, dtype="auto")
    model.gradient_checkpointing_enable()
    model = apply_lora(model)
    model.generation_config.max_new_tokens = 128
    print(model.generation_config)
    
    # train_input_ids = [len(x["input_ids"]) for x in train_dataset]
    # test_input_ids = [len(x["input_ids"]) for x in test_dataset]
    
    # print("TRAIN INPUT IDS ", train_input_ids)
    # print("TEST INPUT IDS ", test_input_ids)
    # print("MAX TRAIN INPUT IDS ", max(train_input_ids))
    # print("MAX TEST INPUT IDS ", max(test_input_ids))
    
    training_args = Seq2SeqTrainingArguments(
        output_dir=OUTPUT_DIR,
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=16,
        learning_rate=5e-5,
        num_train_epochs=5,
        logging_steps=10,
        save_steps=100,
        eval_steps=100,
        save_strategy="steps",
        eval_strategy="steps",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="bleu1",
        greater_is_better=True,
        fp16=True,
        bf16=False,
        remove_unused_columns=False,
        dataloader_num_workers=4,
        report_to="none",
        gradient_checkpointing=True,
        optim="adamw_torch",
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        predict_with_generate=True,
        # generation_max_length=128,
        eval_accumulation_steps=1,
    )
    
    train_dataset = load_from_disk()
    test_dataset = load_from_disk()

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=test_dataset,
        data_collator=VideoDataCollator(
            processor
        ),
        compute_metrics=lambda eval_preds:
            compute_metrics(eval_preds, processor)
    )

    trainer.train()
    trainer.save_model(OUTPUT_DIR)


if __name__ == "__main__":
    main()