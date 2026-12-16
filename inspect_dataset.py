
from pathlib import Path

# Dataset locations to investigate
DATASET_ROOTS = [
    Path("data/chest_xray"),
    Path("data/chest_xray/chest_xray"),
]

CLASSES = ["NORMAL", "PNEUMONIA"]
SPLITS = ["train", "test", "val"]

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


def count_images(folder):
    if not folder.exists():
        return 0

    return sum(
        1 for file in folder.rglob("*")
        if file.is_file()
        and file.suffix.lower() in IMAGE_EXTENSIONS
    )


def inspect_dataset(root):

    print("\n" + "=" * 65)
    print(f"DATASET ROOT: {root}")
    print("=" * 65)

    if not root.exists():
        print("Folder does not exist.")
        return

    total = 0

    for split in SPLITS:

        split_path = root / split

        print(f"\n[{split.upper()}]")

        if not split_path.exists():
            print("  Split folder not found.")
            continue

        split_total = 0

        for class_name in CLASSES:

            class_path = split_path / class_name
            image_count = count_images(class_path)

            split_total += image_count

            print(f"  {class_name:<12}: {image_count:>5} images")

        print(f"  {'TOTAL':<12}: {split_total:>5} images")

        total += split_total

    print(f"\nTOTAL DATASET IMAGES: {total}")


if __name__ == "__main__":

    for root in DATASET_ROOTS:
        inspect_dataset(root)

    print("\nInspection completed.")
