from pathlib import Path
import torch
from PIL import Image
from transformers import AutoProcessor
from config import MODEL_NAME

MODEL_ROOT = Path(
    "/home/daryumin/Corpora/phoenix2014/"
    "phoenix-2014-multisigner/"
)

FRAME_DIR = (
    MODEL_ROOT
    / "features"
    / "fullFrame-210x260px"
    / "train"
    / "11August_2011_Thursday_heute_default-10"
    / "1"
)

def main():
    processor = AutoProcessor.from_pretrained(
        MODEL_NAME
    )
    paths = sorted(FRAME_DIR.glob("*.png"))

    print("Total frames:", len(paths))

    if len(paths) > 48:
        indices = torch.linspace(
            0,
            len(paths) - 1,
            48
        ).long()

        paths = [
            paths[i]
            for i in indices
        ]

    frames = [Image.open(path).convert("RGB") for path in paths]
    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "video",
                    "video": frames,
                },
                {
                    "type": "text",
                    "text": "Translate this sign language video into German"
                }
            ]
        }
    ]

    text = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    print("\nChat template:")
    print(text[:2000])

    print("\nProcessing...")

    inputs = processor(
        text=text,
        videos=frames,
        return_tensors="pt",
        padding=False,
    )

    print("\nSUCCESS")

    for key, value in inputs.items():
        if isinstance(
            value,
            torch.Tensor
        ):
            print(
                key,
                value.shape,
                value.dtype
            )
        else:
            print(key, type(value))

if __name__ == "__main__":
    main()