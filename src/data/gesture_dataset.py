import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from src.data.gesture_vocabulary import GestureVocabulary


class GestureDataset(Dataset):

    def __init__(
        self,
        split_file="data/splits/splits.json",
        split="train",
        vocabulary=None
    ):

        self.split_file = Path(
            split_file
        )

        self.split = split

        self.vocabulary = (
            vocabulary
            if vocabulary is not None
            else GestureVocabulary()
        )

        with open(
            self.split_file,
            "r",
            encoding="utf-8"
        ) as f:

            splits = json.load(f)

        self.files = splits.get(
            split,
            []
        )

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):

        path = self.files[index]

        sequence = np.load(path)

        if sequence.shape != (
            30,
            126
        ):

            raise ValueError(
                f"Invalid sequence shape: "
                f"{sequence.shape}"
            )

        label = Path(path).parent.name

        x = torch.tensor(
            sequence,
            dtype=torch.float32
        )

        y = torch.tensor(
            self.vocabulary.encode(label),
            dtype=torch.long
        )

        return x, y