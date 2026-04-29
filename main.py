import av
import torch
import numpy as np
from tqdm import tqdm
from transformers import (
    AutoProcessor, 
    LlavaNextVideoForConditionalGeneration,
    TrainingArguments,
    Trainer
)
from datasets import Dataset
from peft import LoraConfig, get_peft_model

def video_preprocessing(video_path, num_frames=16):
    container = av.open(video_path)
    frames = []
    total_frames = container.streams.video[0].frames
    indices = np.linspace(0, total_frames - 1, num_frames).astype(int)

    for i, frame in tqdm(enumerate(container.decode(video=0))):
        if i > indices[-1]:
            break
        if i in indices:
            img = frame.to_ndarray(format="rgb24") 
            frames.append(img)
    return frames

def train_preprocessing(video_path, processor, num_frames=16):
    frames = video_preprocessing(video_path=video_path, num_frames=num_frames)

    # prompt = Translate from German Sign Language into German
    # answer = Текст на немецком языке

    # full_text = prompt + " " + answer

    inputs = processor(
        # text=full_text,
        videos=frames,
        return_tensors="pt",
        padding="max_length",
        truncation=True,
    )

    input_ids = inputs["input_ids"][0]
    attention_mask = inputs["attention_mask"][0]
    pixel_values = inputs["pixel_values"][0]

    labels = input_ids.clone()

    prompt_ids = processor.tokenizer(
        prompt,
        add_special_tokens=False
    ).input_ids

    labels[:len(prompt_ids)] = -100

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "pixel_values": pixel_values,
        "labels": labels,
    }

def test_preprocessing(video_path, processor, num_frames=16):
    frames = video_preprocessing(video_path=video_path, num_frames=num_frames)

    inputs = processor(
        # text=,
        videos=frames,
        return_tensors="pt",
        padding="max_length",
        truncation=True,
    )

    return {
        "input_ids": inputs["input_ids"][0],
        "attention_mask": inputs["attention_mask"][0],
        "pixel_values": inputs["pixel_values"][0],
    }

def lora(model_llava):
    config = LoraConfig(
        r=64,
        lora_alpha=16,
        target_modules=["q_proj", "v_proj", "k_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        init_lora_weights=True
    )
    return get_peft_model(model_llava, config)

def data_collator(features, processor):
    pad_id = processor.tokenizer.pad_token_id

    input_ids = [f["input_ids"] for f in features]
    attention_mask = [f["attention_mask"] for f in features]

    batch = {
        "input_ids": torch.nn.utils.rnn.pad_sequence(
            input_ids,
            batch_first=True,
            padding_value=pad_id
        ),
        "attention_mask": torch.nn.utils.rnn.pad_sequence(
            attention_mask,
            batch_first=True,
            padding_value=0
        ),
    }

    batch["pixel_values"] = torch.stack(
        [f["pixel_values"] for f in features]
    )

    if "labels" in features[0]:
        batch["labels"] = torch.nn.utils.rnn.pad_sequence(
            [f["labels"] for f in features],
            batch_first=True,
            padding_value=-100
        )

    return batch

def model_training(): 
    model_name = "llava-hf/LLaVA-NeXT-Video-7B-hf"
    processor = AutoProcessor.from_pretrained(model_name)
    model = LlavaNextVideoForConditionalGeneration.from_pretrained(
        model_name,
        torch_dtype=torch.float16,
        device_map="auto",
        low_cpu_mem_usage=True
    )
    
    model_llava_lora = lora(model_llava=model)
    
    train_dataset = Dataset.from_list(X) # Обучающие данные
    test_dataset = Dataset.from_list(y) # Тестовые данные

    train_dataset = train_dataset.map(
        lambda x: train_preprocessing(video_path=x, processor=processor),
        remove_columns=train_dataset.column_names
    )

    test_dataset = test_dataset.map(
        lambda x: test_preprocessing(video_path=x, processor=processor),
        remove_columns=test_dataset.column_names
    )
    
    training_args = TrainingArguments(
        output_dir="LLaVA-NeXT-Video-7B-hf",
        per_device_train_batch_size=1,  
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=8,   
        num_train_epochs=10,
        learning_rate=2e-5,
        fp16=True,                    
        logging_steps=10,
        save_steps=500,
        evaluation_strategy="steps",
        eval_steps=500,
        save_total_limit=2,
        remove_unused_columns=False, 
        dataloader_num_workers=4,
        report_to="none"
    )

    trainer = Trainer(
        model=model_llava_lora,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=test_dataset,
        tokenizer=processor,
        data_collator=data_collator,
    )

    trainer.train()

if __name__ == "__main__": 
    model_training()
    