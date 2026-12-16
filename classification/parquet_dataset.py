"""Map-style image dataset backed by local Parquet shards."""

from pathlib import Path

from torch.utils.data import Dataset


class ParquetImageDataset(Dataset):
    def __init__(self, root, split):
        from datasets import Image, load_dataset

        if not split or Path(split).name != split:
            raise ValueError(f"Invalid Parquet split name: {split!r}")
        shards = sorted(Path(root).glob(f"{split}-*.parquet"))
        if not shards:
            raise FileNotFoundError(f"No {split}-*.parquet shards found in {root}")

        self.dataset = load_dataset(
            "parquet", data_files={split: [str(path) for path in shards]}, split=split
        )
        missing = {"image", "label"} - set(self.dataset.column_names)
        if missing:
            raise ValueError(f"Parquet split {split!r} is missing columns: {', '.join(sorted(missing))}")
        self.dataset = self.dataset.cast_column("image", Image())
        self.split = split
        self.transform = None

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        sample = self.dataset[index]
        label = sample["label"]
        if label is None or label < 0:
            raise ValueError(
                f"Parquet split {self.split!r} contains an unlabeled sample at index {index}. "
                "Training and accuracy evaluation require labeled images."
            )
        image = sample["image"].convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, int(label)
