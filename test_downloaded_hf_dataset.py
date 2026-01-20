"""Test loading a downloaded HuggingFace dataset and inspect its structure."""

from datasets import load_from_disk, load_dataset


def test_dataset():
    dataset_path = "/workspace_yuekai/HF/avqa-processed"

    print(f"Loading dataset from: {dataset_path}")
    # dataset = load_from_disk(dataset_path)
    dataset = load_dataset(dataset_path, split="validation")

    print("=" * 60)
    print("Dataset info:")
    print(dataset)

    print("=" * 60)
    print("Columns:")
    if hasattr(dataset, "column_names"):
        # Single dataset
        print(dataset.column_names)
    else:
        # DatasetDict with splits
        for split in dataset:
            print(f"  {split}: {dataset[split].column_names}")

    print("=" * 60)
    print("First item:")
    if hasattr(dataset, "column_names"):
        # Single dataset
        first_item = dataset[0]
    else:
        # DatasetDict - get first split's first item
        first_split = list(dataset.keys())[0]
        first_item = dataset[first_split][0]
        print(f"(from split: {first_split})")

    for key, value in first_item.items():
        print(f"  {key}: {value}")


if __name__ == "__main__":
    test_dataset()
