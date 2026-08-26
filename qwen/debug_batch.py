import torch

from dataset import PhoenixDataset
from collator import PhoenixCollator
from model import load_processor

from config import (
    DATA_ROOT,
    TRAIN_SPLIT,
    IGNORE_INDEX,
)

def print_tensor_info(name, tensor):
    if tensor is None:
        print(f"{name}: None")
        return

    print(f"\n{name}")
    print("shape:", tensor.shape)
    print("dtype:", tensor.dtype)

    if tensor.is_floating_point():
        print("min:", tensor.min().item())
        print("max:", tensor.max().item())

def analyze_labels(labels):
    total = labels.numel()
    ignored = (
        labels == IGNORE_INDEX
    ).sum().item()
    train_tokens = total - ignored
    
    print("\nLabels statistics")
    print("Total tokens:", total)
    print("Ignored tokens:", ignored)
    print("Train tokens:", train_tokens)

    if total > 0:
        print(
            "Train ratio:",
            round(train_tokens / total, 3)
        )

def decode_sample(
    processor,
    input_ids,
    labels
):
    print("\nInput text:")
    text = processor.decode(
        input_ids,
        skip_special_tokens=False
    )
    print(text)
    print("\nTarget text:")

    labels = labels.clone()
    labels[
        labels == IGNORE_INDEX
    ] = processor.tokenizer.pad_token_id
    target = processor.decode(
        labels,
        skip_special_tokens=True
    )
    print(target)

def inspect_label_boundary(processor, input_ids, labels):
    print("\n=== LABEL BOUNDARY ===")

    valid_positions = (labels != IGNORE_INDEX).nonzero(as_tuple=True)[0]

    if len(valid_positions) == 0:
        print("No valid labels!")
        return

    start = valid_positions[0].item()
    end = valid_positions[-1].item()

    print("First label position:", start)
    print("Last label position:", end)

    print("\nInput tokens around target:")
    start_context = max(0, start - 10)
    end_context = min(len(input_ids), end + 10)

    for i in range(start_context, end_context):
        token_id = input_ids[i].item()
        token = processor.tokenizer.decode(
            [token_id],
            skip_special_tokens=False
        )

        label_marker = ""
        if labels[i].item() != IGNORE_INDEX:
            label_marker = "  <-- LABEL"

        print(
            f"{i:5d} | "
            f"{token_id:8d} | "
            f"{repr(token):30s}"
            f"{label_marker}"
        )

def main():
    print("Loading processor...")
    processor = load_processor()
    
    print("Loading dataset...")
    dataset = PhoenixDataset(
        root_dir=DATA_ROOT,
        split=TRAIN_SPLIT
    )

    print("Dataset size:", len(dataset))
    sample = dataset[0]

    print("\nDataset sample:")
    print(sample.keys())

    print("\nTranslation:")
    print(sample["translation"])

    print("\nFrames:")
    print(len(sample["frame_paths"]))

    print("\nFirst frames:")
    for path in sample["frame_paths"][:5]:
        print(path)

    collator = PhoenixCollator(
        processor
    )

    print("\nRunning collator...")
    batch = collator(
        [sample]
    )

    print("\nBatch keys:")
    print(batch.keys())
    for key, value in batch.items():
        if isinstance(value, torch.Tensor):
            print_tensor_info(
                key,
                value
            )
        else:
            print(
                f"\n{key}:",
                type(value)
            )

    analyze_labels(
        batch["labels"]
    )
    
    decode_sample(
        processor,
        batch["input_ids"][0],
        batch["labels"][0]
    )
    
    inspect_label_boundary(
        processor,
        batch["input_ids"][0],
        batch["labels"][0]
    )

if __name__ == "__main__":
    main()