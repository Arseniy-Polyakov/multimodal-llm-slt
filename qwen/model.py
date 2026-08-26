import torch
from transformers import (
    AutoProcessor,
    Qwen2_5_VLForConditionalGeneration, 
    BitsAndBytesConfig
)
from config import (
    BF16, 
    MODEL_NAME,
    TRAIN_VISION_ENCODER,
    TRAIN_PROJECTOR,
    GRADIENT_CHECKPOINTING
)

def get_dtype():
    if BF16:
        return torch.bfloat16
    return torch.float16

def load_model():
    quantization_config = None
    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True
    )

    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        MODEL_NAME,
        torch_dtype=get_dtype(),
        device_map="auto",
        quantization_config=quantization_config
    )
    return model

def load_processor():
    processor = AutoProcessor.from_pretrained(MODEL_NAME)
    return processor

def freeze_module(module):
    if module is None:
        return

    for param in module.parameters():
        param.requires_grad = False

def unfreeze_module(module):
    if module is None:
        return

    for param in module.parameters():
        param.requires_grad = True

def configure_vision_encoder(model):
    visual_module = getattr(
        model,
        "visual",
        None
    )

    if visual_module is None:
        print("Warning: visual module not found")
        return

    if TRAIN_VISION_ENCODER:
        print("Vision encoder: TRAINABLE")
        unfreeze_module(visual_module)
    else:
        print("Vision encoder: FROZEN")
        freeze_module(visual_module)

def configure_projector(model):
    projector = None
    if hasattr(model, "visual"):
        if hasattr(model.visual, "merger"):
            projector = model.visual.merger

    if projector is None:
        print("Warning: projector not found")
        return

    if TRAIN_PROJECTOR:
        print("Projector: TRAINABLE")
        unfreeze_module(projector)
    else:
        print("Projector: FROZEN")
        freeze_module(projector)

def enable_gradient_checkpointing(model):
    if GRADIENT_CHECKPOINTING:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()