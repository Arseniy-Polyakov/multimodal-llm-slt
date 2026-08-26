from peft import LoraConfig, get_peft_model

def get_lora_config(LORA_R: int, 
                    LORA_ALPHA: int, 
                    LORA_TARGET_MODULES: float,
                    LORA_DROPOUT: list) -> LoraConfig:
    config = LoraConfig(
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        target_modules=LORA_TARGET_MODULES,
        lora_dropout=LORA_DROPOUT,
        bias="none",
        task_type="CAUSAL_LM"
    )
    return config

def apply_lora(model):
    lora_config = get_lora_config()
    model = get_peft_model(model=model, peft_config=lora_config)
    return model

def print_trainable_parameters(model):
    trainable_params = 0
    all_params = 0

    for _, param in model.named_parameters():
        all_params += param.numel()
        if param.requires_grad:
            trainable_params += param.numel()

    trainable_percent = (
        100 *
        trainable_params /
        all_params
    )

    print("-"*100)
    print("Total params: ", all_params)
    print("-"*100)
    print("Trainable params: ", trainable_params)
    print("-"*100)
    print("Trainable %: ", trainable_percent)
    print("-"*100)