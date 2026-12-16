
from pathlib import Path
from collections import Counter
from hashlib import sha256
from PIL import Image

ROOT_A = Path("data/chest_xray")
ROOT_B = ROOT_A / "chest_xray"

SPLITS = ["train", "test", "val"]
CLASSES = ["NORMAL", "PNEUMONIA"]

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


def get_images(root):
    return {
        file.relative_to(root).as_posix(): file
        for file in root.rglob("*")
        if file.is_file()
        and file.suffix.lower() in IMAGE_EXTENSIONS
    }


def calculate_hash(file_path):
    digest = sha256()

    with open(file_path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def inspect_root(root):

    print(f"\nInspecting: {root}")

    if not root.exists():
        print("ERROR: Dataset folder not found.")
        return

    files = [
        f for f in root.rglob("*")
        if f.is_file()
    ]

    extensions = Counter(
        f.suffix.lower() or "[no extension]"
        for f in files
    )

    print("Total files:", len(files))
    print("File extensions:", dict(extensions))

    images = get_images(root)
    corrupted = []

    for name, path in images.items():

        try:
            with Image.open(path) as img:
                img.verify()

        except Exception:
            corrupted.append(name)

    print("Recognised images:", len(images))
    print("Corrupted images:", len(corrupted))

    if corrupted:
        print("Corrupted file examples:", corrupted[:10])

    for split in SPLITS:

        print(f"\n{split.upper()}")

        for class_name in CLASSES:

            folder = root / split / class_name

            count = sum(
                1 for f in folder.rglob("*")
                if f.is_file()
                and f.suffix.lower() in IMAGE_EXTENSIONS
            ) if folder.exists() else 0

            print(f"{class_name}: {count}")

    return images


if __name__ == "__main__":

    images_a = inspect_root(ROOT_A)
    images_b = inspect_root(ROOT_B)

    print("\n" + "=" * 60)
    print("DUPLICATE DATASET VERIFICATION")
    print("=" * 60)

    if images_a is None or images_b is None:
        print("Unable to compare both directories.")

    elif set(images_a) != set(images_b):
        print("The image filenames or directory structures differ.")

        print("Only in A:", len(set(images_a) - set(images_b)))
        print("Only in B:", len(set(images_b) - set(images_a)))

    else:
        print("File structures match.")

        identical = True

        for name in images_a:

            if calculate_hash(images_a[name]) != calculate_hash(images_b[name]):
                print("Different image:", name)
                identical = False

        if identical:
            print("CONFIRMED: Both datasets contain identical image files.")
        else:
            print("The datasets contain different image contents.")

    print("\nAudit completed.")
