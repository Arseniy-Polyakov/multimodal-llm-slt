import re
import os
from pathlib import Path
from typing import List, Dict, Any

import cv2
import evaluate
import torch
import pandas as pd
import numpy as np

from torch.utils.data import Dataset
from dataclasses import dataclass

from peft import LoraConfig, get_peft_model

from transformers import (
    AutoProcessor,
    LlavaNextVideoForConditionalGeneration,
    Seq2SeqTrainingArguments,
    Trainer,
)


DATA_ROOT = Path("/home/daryumin/Corpora/phoenix2014/phoenix-2014-multisigner")

FEATURES_ROOT = (
    DATA_ROOT /
    "features" /
    "fullFrame-210x260px"
)

ANNOTATIONS_ROOT = (
    DATA_ROOT /
    "annotations" /
    "manual"
)

OUTPUT_DIR = Path(
    "/home/daryumin/ampoliakov/phoenix-translation-llava-hf-7b"
)

MODEL_NAME = "llava-hf/LLaVA-NeXT-Video-7B-hf"

DEVICE_DTYPE = torch.float16

MAX_FRAMES = 16
IMAGE_SIZE = (224,224)
MAX_LENGTH = 4096

PROMPT = (
    "Translate German Sign Language video into German text."
)

os.environ["TOKENIZERS_PARALLELISM"] = "false"


class PhoenixDataset(Dataset):
    def __init__(self, split: str):
        csv_path = (
            ANNOTATIONS_ROOT /
            f"{split}.corpus.csv"
        )
        self.df = pd.read_csv(
            csv_path,
            sep="|"
        )
        self.split = split

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        video_id = row["id"]
        frames_dir = (
            FEATURES_ROOT /
            self.split /
            video_id /
            "1"
        )
        frame_paths = sorted(
            [
                str(frames_dir / x)
                for x in os.listdir(frames_dir)
            ]
        )
        return {
            "frame_paths": frame_paths,
            "translation": row["annotation"]
        }

def apply_lora(model):
    if hasattr(model, "vision_tower"):
        for p in model.vision_tower.parameters():
            p.requires_grad = False

    if hasattr(model, "language_model"):
        model.language_model.enable_input_require_grads()

    lora_config = LoraConfig(
        r=64,
        lora_alpha=128,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        modules_to_save=[
            "multi_modal_projector",
        ],
    )

    model = get_peft_model(
        model,
        lora_config
    )
    model.print_trainable_parameters()
    model.config.use_cache = False
    return model

@dataclass
class LlavaNextVideoCollator:
    processor: Any
    max_frames: int = MAX_FRAMES
    image_size: tuple = IMAGE_SIZE
    max_length: int = MAX_LENGTH

    def load_video_frames(self, frame_paths: List[str]):
        n_frames = len(frame_paths)
        if n_frames == 0:
            raise ValueError(
                "Empty video sequence"
            )
        if n_frames <= self.max_frames:

            indices = np.arange(
                n_frames
            )
        else:
            indices = np.linspace(
                0,
                n_frames - 1,
                self.max_frames,
                dtype=np.int32
            )

        frames = []
        for idx in indices:
            img = cv2.imread(
                frame_paths[idx]
            )
            if img is None:
                raise RuntimeError(
                    frame_paths[idx]
                )
            img = cv2.cvtColor(
                img,
                cv2.COLOR_BGR2RGB
            )
            img = cv2.resize(
                img,
                self.image_size
            )
            frames.append(
                img
            )
        return np.stack(
            frames
        )

    def build_conversation(self, answer):
        return [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": PROMPT
                    },
                    {
                        "type": "video"
                    }
                ]
            },
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "text",
                        "text": answer
                    }
                ]
            }
        ]

    def build_prompt(self):
        return [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": PROMPT
                    },
                    {
                        "type": "video"
                    }
                ]
            }
        ]

    def create_labels(self, input_ids, prompt_lengths):
        labels = input_ids.clone()
        pad_id = (
            self.processor
            .tokenizer
            .pad_token_id
        )
        labels[
            labels == pad_id
        ] = -100

        for i, length in enumerate(prompt_lengths):
            labels[
                i,
                :length
            ] = -100
        return labels
    
    def __call__(self, batch: List[Dict[str,Any]]):
        texts = []
        videos = []
        prompt_lengths = []
        for item in batch:
            frames = self.load_video_frames(
                item["frame_paths"]
            )

            conversation = (
                self.build_conversation(
                    item["translation"]
                )
            )

            prompt = (
                self.build_prompt()
            )

            full_text = (
                self.processor
                .apply_chat_template(
                    conversation,
                    tokenize=False,
                    add_generation_prompt=False
                )
            )

            prompt_text = (
                self.processor
                .apply_chat_template(
                    prompt,
                    tokenize=False,
                    add_generation_prompt=True
                )
            )
            prompt_inputs = self.processor(
                text=prompt_text,
                return_tensors="pt"
            )
            prompt_lengths.append(
                prompt_inputs.input_ids.shape[1]
            )
            texts.append(
                full_text
            )
            videos.append(
                frames
            )

        batch_inputs = self.processor(
            text=texts,
            videos=videos,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt"
        )
        batch_inputs["labels"] = self.create_labels(
            batch_inputs["input_ids"],
            prompt_lengths
        )
        return batch_inputs

bleu_metric = evaluate.load(
    "sacrebleu"
)
chrf_metric = evaluate.load(
    "chrf"
)

def normalize_text(text: str):
    text = text.lower()
    text = text.strip()
    text = re.sub(
        r"\s+",
        " ",
        text
    )
    text = re.sub(
        r"\s+([,.!?;:])",
        r"\1",
        text
    )
    return text

def decode_predictions(predictions, labels, tokenizer):
    if isinstance(predictions, tuple):
        predictions = predictions[0]

    if hasattr(predictions, "cpu"):
        predictions = (
            predictions
            .cpu()
            .numpy()
        )
    labels = np.where(
        labels != -100,
        labels,
        tokenizer.pad_token_id
    )
    pred_texts = tokenizer.batch_decode(
        predictions,
        skip_special_tokens=True
    )
    label_texts = tokenizer.batch_decode(
        labels,
        skip_special_tokens=True
    )
    pred_texts = [
        normalize_text(x)
        for x in pred_texts
    ]
    label_texts = [
        normalize_text(x)
        for x in label_texts
    ]
    return (
        pred_texts,
        label_texts
    )

def compute_metrics(eval_preds, processor):
    predictions, labels = eval_preds
    pred_texts, label_texts = decode_predictions(
        predictions,
        labels,
        processor.tokenizer
    )
    references = [
        [x]
        for x in label_texts
    ]
    bleu = {}
    for n in range(1,5):
        bleu[f"bleu{n}"] = (
            bleu_metric.compute(
                predictions=pred_texts,
                references=references,
                max_order=n
            )["score"]
        )
    chrf = chrf_metric.compute(
        predictions=pred_texts,
        references=label_texts
    )["score"]


    return {
        "bleu1": round(bleu["bleu1"],4),
        "bleu2": round(bleu["bleu2"],4),
        "bleu3": round(bleu["bleu3"],4),
        "bleu4": round(bleu["bleu4"],4),
        "chrf": round(chrf,4)
    }

def main():
    processor = AutoProcessor.from_pretrained(
        MODEL_NAME
    )
    
    model = (
        LlavaNextVideoForConditionalGeneration
        .from_pretrained(
            MODEL_NAME,
            torch_dtype=DEVICE_DTYPE,
            low_cpu_mem_usage=True
        )
    )

    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model.generation_config.max_new_tokens = 128
    model.generation_config.pad_token_id = (
        processor.tokenizer.pad_token_id
    )

    model.generation_config.eos_token_id = (
        processor.tokenizer.eos_token_id
    )
    model = apply_lora(
        model
    )
    train_dataset = PhoenixDataset(
        split="train"
    )
    eval_dataset = PhoenixDataset(
        split="dev"
    )
    data_collator = LlavaNextVideoCollator(
        processor=processor
    )

    training_args = Seq2SeqTrainingArguments(
        output_dir=str(
            OUTPUT_DIR
        ),
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=16,
        learning_rate=2e-5,
        num_train_epochs=5,
        warmup_ratio=0.03,
        lr_scheduler_type="cosine",
        logging_steps=10,
        save_strategy="steps",
        save_steps=200,
        eval_strategy="steps",
        eval_steps=200,
        save_total_limit=3,
        load_best_model_at_end=True,
        metric_for_best_model="bleu4",
        greater_is_better=True,
        fp16=True,
        bf16=False,
        remove_unused_columns=False,
        dataloader_num_workers=4,
        gradient_checkpointing=True,
        optim="adamw_torch",
        report_to="none",
        predict_with_generate=True,
        eval_accumulation_steps=1

    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
        compute_metrics=lambda x: compute_metrics(x, processor)
    )
    trainer.train()
    trainer.save_model(OUTPUT_DIR)
    processor.save_pretrained(OUTPUT_DIR)

if __name__ == "__main__":
    main()