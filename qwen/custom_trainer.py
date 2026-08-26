from typing import Tuple
import torch
from transformers import Trainer
from config import (
    MAX_NEW_TOKENS,
    NUM_BEAMS,
    DO_SAMPLE,
    TEMPERATURE,
)

class QwenVLTrainer(Trainer):
    def __init__(self,
                 processor,
                 *args,
                 **kwargs):
        super().__init__(*args, **kwargs)
        self.processor = processor

    def decode_tokens(self, tokens):
        texts = self.processor.batch_decode(
            tokens,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=True
        )
        return [
            text.strip()
            for text in texts
        ]

    def clean_prediction(self, text):
        special_tokens = [
            "<|vision_start|>",
            "<|vision_end|>",
            "<|video_pad|>",
            "<|image_pad|>"
        ]
        for token in special_tokens:
            text = text.replace(token, "")
        return text.strip()

    def decode_labels(self, labels):
        labels = labels.clone()
        labels[
            labels == -100
        ] = self.processor.tokenizer.pad_token_id
        texts = self.decode_tokens(
            labels
        )
        return texts

    def prediction_step(self,
                        model,
                        inputs,
                        prediction_loss_only,
                        ignore_keys=None) -> Tuple:
        if prediction_loss_only:
            return super().prediction_step(
                model,
                inputs,
                prediction_loss_only,
                ignore_keys
            )
        labels = inputs.get(
            "labels"
        )
        inputs = self._prepare_inputs(
            inputs
        )
        generation_inputs = {
            key: value
            for key, value in inputs.items()
            if key != "labels"
        }
        
        with torch.no_grad():
            generated_tokens = model.generate(
                **generation_inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                num_beams=NUM_BEAMS,
                do_sample=DO_SAMPLE,
                temperature=(
                    TEMPERATURE if DO_SAMPLE else None
                )
            )
        if hasattr(self.args, "generation_max_length"):
            max_length = self.args.generation_max_length
            if generated_tokens.shape[-1] < max_length:
                generated_tokens = (
                    self._pad_tensors_to_max_len(
                        generated_tokens,
                        max_length
                    )
                )
                
        predictions = self.decode_tokens(generated_tokens)
        predictions = [self.clean_prediction(pred) for pred in predictions]
        references = self.decode_labels(labels)
        
        with torch.no_grad():
            outputs = model(**inputs)
            loss = outputs.loss

        return (
            loss,
            predictions,
            references
        )