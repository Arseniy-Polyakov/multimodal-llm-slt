import os
import cv2
import numpy as np
import pandas as pd
from datasets import Dataset
from transformers import (
    AutoProcessor
)

os.environ["TOKENIZERS_PARALLELISM"] = "false"

DATA_ROOT = "/home/daryumin/Corpora/phoenix2014/phoenix-2014-multisigner"
FEATURES_ROOT = DATA_ROOT + "/features/fullFrame-210x260px"
ANNOTATIONS_ROOT = DATA_ROOT + "/annotations/manual"
OUTPUT_DIR = "/home/daryumin/ampoliakov/phoenix-translation-llava-hf-7b"
TRAIN_DIR = "/train_llava"
TEST_DIR = "/test_llava"

MODEL_NAME = "llava-hf/LLaVA-NeXT-Video-7B-hf"

MAX_FRAMES = 16
IMAGE_SIZE = (224, 224)
MAX_LENGTH = 4096

PROMPT = "Translate German Sign Language video into German text."

def parallel_corpus(corpus_type: str):
    csv_path = ANNOTATIONS_ROOT + "/" + corpus_type + ".corpus.csv"
    df = pd.read_csv(csv_path, sep="|")
    samples = []
    for _, row in df.iterrows():
        video_id = row["id"]
        translation = row["annotation"]
        frames_dir = FEATURES_ROOT + "/" + corpus_type + "/" + video_id + "/1/"
        frame_paths = [
            os.path.join(frames_dir, f)
            for f in sorted(os.listdir(frames_dir))
        ]

        samples.append({
            "video_id": video_id,
            "frame_paths": frame_paths,
            "translation": translation
        })
    return samples

def video_frames_preprocessing(frame_paths,
                            max_frames=16,
                            resize=(224, 224)):
    total_frames = len(frame_paths)
    indices = np.linspace(
        0,
        total_frames - 1,
        min(max_frames, total_frames)
    ).astype(int)
    
    frames = []
    for idx in indices:
        frame_path = frame_paths[idx]
        img = cv2.imread(frame_path)
        if img is None:
            raise ValueError(
                f"Cannot read frame: {frame_path}"
            )
        img = cv2.cvtColor(
            img,
            cv2.COLOR_BGR2RGB
        )
        img = cv2.resize(img, resize)
        frames.append(img)
    frames = np.stack(frames)
    return frames

def whole_preprocessing(example, processor):
    frames = video_frames_preprocessing(
        example["frame_paths"],
        max_frames=MAX_FRAMES,
        resize=IMAGE_SIZE
    )

    conversation = [
        {
            "role": "user",
            "content": [
                {
                    "type": "text", "text": PROMPT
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
                    "type": "text", "text": example["translation"]
                }
            ]
        }
    ]

    full_prompt = processor.apply_chat_template(
        conversation,
        add_generation_prompt=False
    )

    prompt_only_conversation = [
        {
            "role": "user",
            "content": [
                {
                    "type": "text", "text": PROMPT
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
                    "type": "text", "text": ""
                }
            ]
        }
    ]

    prompt_only = processor.apply_chat_template(
        prompt_only_conversation,
        add_generation_prompt=True
    )

    inputs = processor(
        text=full_prompt,
        videos=frames,
        return_tensors="pt",
        padding=False,
        max_length=MAX_LENGTH,
        truncation=True
    )

    input_ids = inputs["input_ids"][0]
    labels = input_ids.clone()
    prompt_only_ids = processor.tokenizer(
        prompt_only,
        add_special_tokens=False
    ).input_ids
    prompt_len = len(prompt_only_ids)
    labels[:prompt_len] = -100
    
    return {
        "input_ids": input_ids,
        "attention_mask": inputs["attention_mask"][0],
        "pixel_values_videos": inputs["pixel_values_videos"][0],
        "labels": labels
    }

def main():
    processor = AutoProcessor.from_pretrained(MODEL_NAME)
    
    train_samples = parallel_corpus(corpus_type="train")
    test_samples = parallel_corpus(corpus_type="test")

    train_dataset = Dataset.from_list(train_samples)
    test_dataset = Dataset.from_list(test_samples)

    train_dataset = train_dataset.map(
        lambda x: whole_preprocessing(
            x,
            processor
        ),
        remove_columns=train_dataset.column_names,
        num_proc=1,
        writer_batch_size=10
    )

    test_dataset = test_dataset.map(
        lambda x: whole_preprocessing(
            x,
            processor
        ),
        remove_columns=test_dataset.column_names,
        num_proc=1,
        writer_batch_size=10
    )
    train_dataset.save_to_disk(OUTPUT_DIR + TRAIN_DIR)
    test_dataset.save_to_disk(OUTPUT_DIR + TEST_DIR)
    return None
    
if __name__ == "__main__":
    main()