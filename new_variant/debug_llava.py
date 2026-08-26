import os
import cv2
import torch
import pandas as pd 
import numpy as np
from dataclasses import dataclass
from pathlib import Path
from transformers import AutoProcessor
from typing import List, Dict, Any
from torch.utils.data import Dataset

MODEL_NAME = "llava-hf/LLaVA-NeXT-Video-7B-hf"
DATA_ROOT = Path("/home/daryumin/Corpora/phoenix2014/phoenix-2014-multisigner")
FEATURES_ROOT = DATA_ROOT / "features" / "fullFrame-210x260px"
ANNOTATIONS_ROOT = DATA_ROOT / "annotations" / "manual"

PROMPT = (
    "Translate German Sign Language video into German text."
)

MAX_FRAMES = 16
IMAGE_SIZE = (224, 224)
MAX_LENGTH = 4096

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
        
def print_tensor_info(name, value):
    if torch.is_tensor(value):
        print(f"{name}:")
        print("  shape:", tuple(value.shape))
        print("  dtype:", value.dtype)
        print()
    else:
        print(name, type(value))
        
def main():
    print("=" * 80)
    print("Loading processor")
    print("=" * 80)
    processor = AutoProcessor.from_pretrained(MODEL_NAME)
    print(processor)
    
    print("=" * 80)
    print("Loading dataset")
    print("=" * 80)
    dataset = PhoenixDataset(split="train")
    print("Dataset size:", len(dataset))
    sample = dataset[0]
    print("\nExample:")
    print("Frames:", len(sample["frame_paths"]))
    print("Translation:")
    print(sample["translation"])

    print("=" * 80)
    print("Running collator")
    print("=" * 80)
    collator = LlavaNextVideoCollator(processor=processor)
    batch = collator([sample])
    print("Batch keys:")
    print(batch.keys())
    print()
    for key, value in batch.items():
        print_tensor_info(
            key,
            value
        )
        
    print("=" * 80)
    print("Decode input")
    print("=" * 80)
    decoded = processor.tokenizer.decode(batch["input_ids"][0],
                                         skip_special_tokens=False)
    print(decoded)

    print("=" * 80)
    print("Decode labels")
    print("=" * 80)
    labels = batch["labels"][0].clone()
    labels[labels == -100] = processor.tokenizer.pad_token_id
    decoded_labels = processor.tokenizer.decode(labels,
                                                skip_special_tokens=False)
    print(decoded_labels)

    print("=" * 80)
    print("DEBUG FINISHED")
    print("=" * 80)

if __name__ == "__main__":
    main()