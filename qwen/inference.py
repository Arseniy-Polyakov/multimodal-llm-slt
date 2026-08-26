from pathlib import Path
from typing import List

import torch
from PIL import Image

from transformers import (
    AutoProcessor,
    Qwen2_5_VLForConditionalGeneration,
)

from peft import PeftModel

from config import (
    MODEL_NAME,
    MODEL_PATH,
    MAX_FRAMES,
    IMAGE_MODE,
    SYSTEM_PROMPT,
    USER_PROMPT,
    MAX_NEW_TOKENS,
)

def load_frames(frame_dir: str) -> List[Image.Image]:
    frame_dir = Path(frame_dir)
    paths = sorted(
        frame_dir.glob("*.png")
    )
    if len(paths) == 0:
        raise RuntimeError(
            f"No frames found in {frame_dir}"
        )
    print(f"Total frames found: {len(paths)}")

    if len(paths) > MAX_FRAMES:
        indexes = torch.linspace(
            0,
            len(paths) - 1,
            MAX_FRAMES
        ).long()

        paths = [
            paths[i.item()]
            for i in indexes
        ]

        print(
            f"Frames sampled: {len(paths)} "
            f"(MAX_FRAMES={MAX_FRAMES})"
        )

    else:
        print(
            f"Frames used without sampling: {len(paths)}"
        )

    images = []
    for path in paths:
        img = Image.open(path).convert(IMAGE_MODE)
        images.append(img)
    return images

def load_model():
    print("Loading base model...")
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    print("Base model loaded.")
    print(
        f"Loading LoRA adapter from:\n"
        f"{MODEL_PATH}"
    )
    model = PeftModel.from_pretrained(
        model,
        MODEL_PATH,
    )
    model.eval()
    print("LoRA adapter loaded.")
    return model

def load_processor():
    print("Loading processor...")
    processor = AutoProcessor.from_pretrained(
        MODEL_NAME
    )
    print("Processor loaded.")
    return processor

def build_messages(frames):
    messages = [
        {
            "role": "system",
            "content": [
                {
                    "type": "text",
                    "text": SYSTEM_PROMPT,
                }
            ],
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "video",
                    "video": frames,
                },
                {
                    "type": "text",
                    "text": USER_PROMPT,
                },
            ],
        },
    ]
    return messages

def prepare_inputs(processor, frames):
    messages = build_messages(frames)

    prompt = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    print("\nChat template:")
    print(prompt)

    inputs = processor(
        text=[prompt],
        videos=[frames],
        return_tensors="pt",
    )
    return inputs

def move_inputs_to_model(inputs, model):
    device = model.device
    moved_inputs = {}
    for key, value in inputs.items():
        if isinstance(value, torch.Tensor):
            moved_inputs[key] = value.to(device)
        else:
            moved_inputs[key] = value
    return moved_inputs

def translate_video(model, processor, frame_dir: str,):
    frames = load_frames(frame_dir)
    print(
        f"\nFrames passed to processor: "
        f"{len(frames)}"
    )

    inputs = prepare_inputs(
        processor,
        frames,
    )
    print("\nInput tensors:")

    for key, value in inputs.items():
        if isinstance(value, torch.Tensor):
            print(
                f"{key}: "
                f"shape={tuple(value.shape)}, "
                f"dtype={value.dtype}"
            )

    inputs = move_inputs_to_model(
        inputs,
        model,
    )

    input_length = inputs["input_ids"].shape[1]
    print(f"\nInput token length: {input_length}")

  
    print("\nGenerating translation...")
    with torch.no_grad():
        generated_ids = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
        )
        
    print(
        f"Generated sequence shape: "
        f"{tuple(generated_ids.shape)}"
    )

    generated_tokens = generated_ids[
        :,
        input_length:
    ]
    print(
        f"Generated tokens shape: "
        f"{tuple(generated_tokens.shape)}"
    )

    output = processor.batch_decode(
        generated_tokens,
        skip_special_tokens=True,
    )[0]
    output = output.strip()
    return output

def main():
    FRAME_FOLDER = (
        "/home/daryumin/Corpora/phoenix2014/"
        "phoenix-2014-multisigner/"
        "features/fullFrame-210x260px/"
        "train/"
        "01April_2010_Thursday_heute_default-0/"
    )

    print("=" * 70)
    print("Qwen2.5-VL + LoRA inference")
    print("=" * 70)

    print("\nConfiguration:")
    print(f"MODEL_NAME:      {MODEL_NAME}")
    print(f"MODEL_PATH:      {MODEL_PATH}")
    print(f"MAX_FRAMES:      {MAX_FRAMES}")
    print(f"MAX_NEW_TOKENS:  {MAX_NEW_TOKENS}")
    print(f"FRAME_FOLDER:    {FRAME_FOLDER}")

    processor = load_processor()
    model = load_model()
    translation = translate_video(
        model=model,
        processor=processor,
        frame_dir=FRAME_FOLDER,
    )
    
    print("\n" + "=" * 70)
    print("TRANSLATION")
    print("=" * 70)
    print(translation)
    print("=" * 70)

if __name__ == "__main__":
    main()