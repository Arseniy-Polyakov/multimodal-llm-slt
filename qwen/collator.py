from typing import Dict, List
import torch
from PIL import Image
from config import (
    IGNORE_INDEX,
    SYSTEM_PROMPT, 
    USER_PROMPT
)

class PhoenixCollator:
    def __init__(self, processor, max_frames: int = 48, ignore_index: int = IGNORE_INDEX):
        self.processor = processor
        self.tokenizer = processor.tokenizer

        self.max_frames = max_frames
        self.ignore_index = ignore_index

    def _load_frames(self, frame_paths: List) -> List[Image.Image]:
        if not frame_paths:
            raise ValueError(
                "No frame paths provided."
            )
            
        if len(frame_paths) > self.max_frames:
            indices = torch.linspace(
                0,
                len(frame_paths) - 1,
                self.max_frames
            ).long().tolist()

            frame_paths = [
                frame_paths[i]
                for i in indices
            ]

        frames = []
        for path in frame_paths:
            image = Image.open(path).convert("RGB")
            frames.append(image)
        return frames

    def _build_messages(self, frames, translation: str = None):
        if translation is not None:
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
                {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "text",
                            "text": translation,
                        }
                    ],
                },
            ]
        else:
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

    def _create_labels(self, input_ids: torch.Tensor, assistant_text: str) -> torch.Tensor:
        labels = torch.full_like(
            input_ids,
            self.ignore_index,
        )

        answer_ids = self.tokenizer(
            assistant_text,
            add_special_tokens=False,
            return_tensors="pt",
        )["input_ids"][0]

        sequence = input_ids[0]
        sequence_list = sequence.tolist()
        answer_list = answer_ids.tolist()
        answer_length = len(answer_list)
        if answer_length == 0:
            raise RuntimeError(
                "Assistant translation produced "
                "zero tokens."
            )

        answer_start = None
        max_start = (
            len(sequence_list)
            - answer_length
            + 1
        )
        for start in range(max_start):
            end = start + answer_length
            if sequence_list[start:end] == answer_list:
                answer_start = start
                break

        if answer_start is None:
            decoded_input = self.tokenizer.decode(
                sequence,
                skip_special_tokens=False,
            )
            raise RuntimeError(
                "\nCould not find assistant "
                "translation tokens inside input_ids.\n\n"
                f"Translation:\n{assistant_text}\n\n"
                f"Decoded sequence:\n{decoded_input}"
            )
            
        answer_end = (
            answer_start
            + answer_length
        )
        labels[
            0,
            answer_start:answer_end
        ] = answer_ids

        return labels

    def __call__(self, batch: List[Dict]) -> Dict[str, torch.Tensor]:
        if len(batch) == 0:
            raise ValueError(
                "Empty batch."
            )

        if len(batch) != 1:
            raise NotImplementedError(
                "PhoenixCollator currently supports "
                "batch_size=1 only."
            )

        sample = batch[0]

        frames = self._load_frames(
            sample["frame_paths"]
        )

        translation = str(
            sample["translation"]
        ).strip()

        if not translation:
            raise ValueError(
                f"Empty translation for sample "
                f"{sample.get('sample_id')}"
            )

        messages = self._build_messages(
            frames=frames,
            translation=translation,
        )

        text = self.processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False,
        )

        inputs = self.processor(
            text=text,
            videos=frames,
            return_tensors="pt",
            padding=False,
        )
        labels = self._create_labels(
            input_ids=inputs["input_ids"],
            assistant_text=translation,
        )
        inputs["labels"] = labels
        return inputs