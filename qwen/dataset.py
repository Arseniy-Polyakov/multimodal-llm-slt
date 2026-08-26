from pathlib import Path
from typing import Dict
from typing import List

import pandas as pd

from torch.utils.data import Dataset

class PhoenixDataset(Dataset):
    def __init__(self, root_dir: str, split: str = "train"):
        self.root_dir = Path(root_dir)
        self.split = split
        annotation_file = (
            self.root_dir
            / "annotations/manual"
            / f"{split}.corpus.csv"
        )

        if not annotation_file.exists():
            raise FileNotFoundError(annotation_file)

        self.df = pd.read_csv(
            annotation_file,
            sep="|"
        )

        self.feature_root = (
            self.root_dir
            / "features"
            / "fullFrame-210x260px"
            / split
        )

        if not self.feature_root.exists():
            raise FileNotFoundError(self.feature_root)

    def __len__(self):
        return len(self.df)

    def _frame_paths(self, frame_dir: Path) -> List[Path]:
        frames = sorted(frame_dir.glob("*.png"))
        if len(frames) == 0:
            raise RuntimeError(
                f"No frames found in {frame_dir}"
            )
        return frames

    def __getitem__(self, index: int) -> Dict:
        row = self.df.iloc[index]
        sample_id = row["id"]
        frame_dir = self.feature_root / sample_id / "1"
        frame_paths = self._frame_paths(frame_dir)
        sample = {
            "sample_id": sample_id,
            "split": self.split,
            "frame_dir": frame_dir,
            "frame_paths": frame_paths,
            "translation": row["annotation"],
            "num_frames": len(frame_paths)
        }
        return sample

    def statistics(self):
        lengths = []
        for idx in range(len(self)):
            sample = self[idx]
            lengths.append(sample["num_frames"])
        return {
            "samples": len(self),
            "min_frames": min(lengths),
            "max_frames": max(lengths),
            "mean_frames": sum(lengths) / len(lengths)
        }

def main():
    dataset = PhoenixDataset(
        root_dir="/home/daryumin/Corpora/phoenix2014/phoenix-2014-multisigner",
        split="train"
    )
    print(dataset.statistics())
    print("-"*100)
    print(dataset[0])
        