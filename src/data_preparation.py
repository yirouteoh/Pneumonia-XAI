
"""
PNEUMONIA DETECTION AND EXPLAINABLE AI
TASK 1: DATA PREPARATION AND PREPROCESSING

Framework: PyTorch
Dataset: Chest X-Ray Images (Pneumonia)
"""

# ============================================================
# 1. IMPORT LIBRARIES
# ============================================================

import random
import re
import csv

from pathlib import Path
from collections import Counter

import numpy as np
import matplotlib.pyplot as plt

import torch
from torch.utils.data import DataLoader, Subset, ConcatDataset

from torchvision import datasets, transforms

from sklearn.model_selection import StratifiedGroupKFold


# ============================================================
# 2. CONFIGURATION
# ============================================================

DATASET_ROOT = Path("data/chest_xray/chest_xray")
OUTPUT_DIR = Path("outputs")

IMAGE_SIZE = 224
BATCH_SIZE = 32
RANDOM_SEED = 42
NUM_WORKERS = 0

CLASS_NAMES = ["NORMAL", "PNEUMONIA"]

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# ImageNet normalization for pretrained models
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


# ============================================================
# 3. REPRODUCIBILITY
# ============================================================

def set_seed(seed=RANDOM_SEED):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ============================================================
# 4. PATIENT IDENTIFIER EXTRACTION
# ============================================================

def extract_patient_id(filename):

    match = re.match(
        r"^(person\d+)",
        Path(filename).stem.lower()
    )

    return match.group(1) if match else None


# ============================================================
# 5. DATASET DIRECTORY VALIDATION
# ============================================================

def verify_dataset():

    for split in ["train", "val", "test"]:

        for class_name in CLASS_NAMES:

            folder = DATASET_ROOT / split / class_name

            if not folder.exists():
                raise FileNotFoundError(
                    f"Missing directory: {folder}"
                )

    print("Dataset directory validation: PASSED")


# ============================================================
# 6. IMAGE TRANSFORMATIONS
# ============================================================

# Augmentation is applied ONLY to training images.
train_transform = transforms.Compose([

    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),

    transforms.RandomRotation(degrees=5),

    transforms.RandomAffine(
        degrees=0,
        translate=(0.02, 0.02)
    ),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=IMAGENET_MEAN,
        std=IMAGENET_STD
    )

])


# Validation and testing: no augmentation.
evaluation_transform = transforms.Compose([

    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=IMAGENET_MEAN,
        std=IMAGENET_STD
    )

])


# ============================================================
# 7. LOAD DATASETS AND IDENTIFY PATIENT OVERLAP
# ============================================================

def load_and_filter_data():

    train_aug = datasets.ImageFolder(
        DATASET_ROOT / "train",
        transform=train_transform
    )

    val_aug = datasets.ImageFolder(
        DATASET_ROOT / "val",
        transform=train_transform
    )

    train_eval = datasets.ImageFolder(
        DATASET_ROOT / "train",
        transform=evaluation_transform
    )

    val_eval = datasets.ImageFolder(
        DATASET_ROOT / "val",
        transform=evaluation_transform
    )

    test_dataset = datasets.ImageFolder(
        DATASET_ROOT / "test",
        transform=evaluation_transform
    )

    # Confirm consistent class mappings.
    assert train_aug.class_to_idx == val_aug.class_to_idx
    assert train_aug.class_to_idx == test_dataset.class_to_idx

    class_to_idx = train_aug.class_to_idx

    normal_idx = class_to_idx["NORMAL"]
    pneumonia_idx = class_to_idx["PNEUMONIA"]

    # Identify pneumonia patients in the original test set.
    test_patient_ids = {

        extract_patient_id(Path(path).name)

        for path, label in test_dataset.samples

        if label == pneumonia_idx
        and extract_patient_id(Path(path).name) is not None

    }

    # Combine original training and validation samples.
    all_samples = train_aug.samples + val_aug.samples

    kept_indices = []
    labels = []
    groups = []

    excluded_records = []
    unparsed_pneumonia = 0

    for original_index, (path, label) in enumerate(all_samples):

        filename = Path(path).name

        if label == pneumonia_idx:

            patient_id = extract_patient_id(filename)

            if patient_id is None:
                unparsed_pneumonia += 1

                group_id = f"PNEUMONIA_IMAGE::{path}"

            else:
                group_id = patient_id

                # Exclude development images belonging
                # to patients already represented in test.
                if patient_id in test_patient_ids:

                    excluded_records.append(
                        (path, label, patient_id)
                    )

                    continue

        else:

            # NORMAL filenames do not expose reliable
            # patient identifiers. Use image-level groups.
            group_id = f"NORMAL_IMAGE::{path}"

        kept_indices.append(original_index)

        labels.append(label)

        groups.append(group_id)

    print("\nPATIENT OVERLAP FILTERING")
    print("-" * 45)

    print("Original development images:", len(all_samples))

    print("Excluded overlapping images:", len(excluded_records))

    print("Remaining development images:", len(kept_indices))

    print("Test pneumonia patient groups:", len(test_patient_ids))

    print("Unparsed pneumonia filenames:", unparsed_pneumonia)

    assert len(kept_indices) > 0

    # No identified pneumonia patient should remain
    # in both development and test datasets.
    remaining_patient_ids = {

        group_id for group_id in groups

        if re.fullmatch(r"person\d+", group_id)

    }

    overlap = remaining_patient_ids.intersection(test_patient_ids)

    assert not overlap, (
        f"Patient overlap remains: {overlap}"
    )

    # Create combined datasets with different transformations.
    augmented_combined = ConcatDataset([
        train_aug,
        val_aug
    ])

    evaluation_combined = ConcatDataset([
        train_eval,
        val_eval
    ])

    return (
        augmented_combined,
        evaluation_combined,
        test_dataset,
        np.array(labels),
        np.array(groups),
        kept_indices,
        excluded_records,
        class_to_idx
    )


# ============================================================
# 8. STRATIFIED GROUP TRAIN-VALIDATION SPLIT
# ============================================================

def create_data_splits(
    augmented_combined,
    evaluation_combined,
    test_dataset,
    labels,
    groups,
    kept_indices
):

    splitter = StratifiedGroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_SEED
    )

    # One fold is used for validation (approximately 20%).
    train_indices, val_indices = next(

        splitter.split(
            X=np.zeros(len(labels)),
            y=labels,
            groups=groups
        )

    )

    # Confirm no group crosses training and validation.
    train_groups = set(groups[train_indices])
    val_groups = set(groups[val_indices])

    assert train_groups.isdisjoint(val_groups)

    # Map filtered indices back to original dataset indices.
    train_original_indices = [
        kept_indices[i] for i in train_indices
    ]

    val_original_indices = [
        kept_indices[i] for i in val_indices
    ]

    train_dataset = Subset(
        augmented_combined,
        train_original_indices
    )

    validation_dataset = Subset(
        evaluation_combined,
        val_original_indices
    )

    # Test set remains unchanged.
    return (
        train_dataset,
        validation_dataset,
        test_dataset,
        train_indices,
        val_indices
    )


# ============================================================
# 9. DATASET DISTRIBUTION
# ============================================================

def display_distribution(
    labels,
    train_indices,
    val_indices,
    test_dataset
):

    train_counts = Counter(labels[train_indices])

    val_counts = Counter(labels[val_indices])

    test_counts = Counter(test_dataset.targets)

    splits = ["Training", "Validation", "Testing"]

    normal = [
        train_counts[0],
        val_counts[0],
        test_counts[0]
    ]

    pneumonia = [
        train_counts[1],
        val_counts[1],
        test_counts[1]
    ]

    x = np.arange(len(splits))
    width = 0.35

    plt.figure(figsize=(9, 5))

    plt.bar(
        x - width / 2,
        normal,
        width,
        label="NORMAL"
    )

    plt.bar(
        x + width / 2,
        pneumonia,
        width,
        label="PNEUMONIA"
    )

    plt.xticks(x, splits)

    plt.ylabel("Number of Images")

    plt.title("Chest X-Ray Dataset Distribution")

    plt.legend()

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "class_distribution.png",
        dpi=300
    )

    plt.show()


# ============================================================
# 10. SAVE DATA SPLIT MANIFEST
# ============================================================

def save_manifest(
    all_samples,
    groups,
    kept_indices,
    train_indices,
    val_indices,
    excluded_records
):

    train_set = set(train_indices)
    val_set = set(val_indices)

    with open(
        OUTPUT_DIR / "data_split_manifest.csv",
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "image_path",
            "class",
            "patient_group",
            "dataset_split"
        ])

        for filtered_index, original_index in enumerate(kept_indices):

            path, label = all_samples[original_index]

            if filtered_index in train_set:
                split = "train"

            elif filtered_index in val_set:
                split = "validation"

            else:
                raise RuntimeError("Unassigned image detected.")

            writer.writerow([
                path,
                CLASS_NAMES[label],
                groups[filtered_index],
                split
            ])

        for path, label, patient_id in excluded_records:

            writer.writerow([
                path,
                CLASS_NAMES[label],
                patient_id,
                "excluded_patient_overlap"
            ])


# ============================================================
# 11. CREATE DATALOADERS
# ============================================================

def create_dataloaders(
    train_dataset,
    validation_dataset,
    test_dataset
):

    generator = torch.Generator()

    generator.manual_seed(RANDOM_SEED)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=(DEVICE.type == "cuda"),
        generator=generator
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=(DEVICE.type == "cuda")
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=(DEVICE.type == "cuda")
    )

    return train_loader, validation_loader, test_loader



# ============================================================
# 12. VISUALISE SAMPLE X-RAY IMAGES
# ============================================================

def display_sample_images(dataset):

    """
    Display eight representative chest X-ray images
    with their class labels and original image IDs.

    Preserves the original 2 x 4 layout and random
    sampling procedure.
    """

    # --------------------------------------------------------
    # RECOVER ORIGINAL IMAGE FILENAMES
    # --------------------------------------------------------

    if isinstance(dataset, Subset):

        base_dataset = dataset.dataset

        subset_indices = dataset.indices

    else:

        base_dataset = dataset

        subset_indices = list(range(len(dataset)))

    # Recover original samples from ConcatDataset.
    if isinstance(base_dataset, ConcatDataset):

        all_samples = []

        for child_dataset in base_dataset.datasets:

            all_samples.extend(
                child_dataset.samples
            )

    elif hasattr(base_dataset, "samples"):

        all_samples = base_dataset.samples

    else:

        raise TypeError(
            "Unable to retrieve original image filenames."
        )

    # --------------------------------------------------------
    # SELECT EIGHT IMAGES
    # --------------------------------------------------------

    indices = random.sample(
        range(len(dataset)),
        8
    )

    # --------------------------------------------------------
    # IMAGE NORMALISATION PARAMETERS
    # --------------------------------------------------------

    mean = torch.tensor(
        IMAGENET_MEAN
    ).view(3, 1, 1)

    std = torch.tensor(
        IMAGENET_STD
    ).view(3, 1, 1)

    # --------------------------------------------------------
    # CREATE FIGURE
    # --------------------------------------------------------

    fig, axes = plt.subplots(
        2,
        4,
        figsize=(16, 9)
    )

    # --------------------------------------------------------
    # DISPLAY IMAGES WITH CLASS AND IMAGE ID
    # --------------------------------------------------------

    for ax, index in zip(
        axes.flatten(),
        indices
    ):

        # Load transformed image.
        image, label = dataset[index]

        # Recover original dataset index.
        original_index = int(
            subset_indices[index]
        )

        # Retrieve original image path and label.
        image_path, original_label = (
            all_samples[original_index]
        )

        # Verify that the image label matches.
        assert int(label) == int(original_label), (
            f"Label mismatch for {image_path}"
        )

        # Extract original filename as image ID.
        image_id = Path(image_path).name

        # Reverse ImageNet normalisation.
        image = (
            image * std + mean
        ).clamp(0, 1)

        # Convert tensor to NumPy image.
        image = image.permute(
            1, 2, 0
        ).numpy()

        # Display original X-ray.
        ax.imshow(image)

        # Display class and image ID.
        ax.set_title(
            f"{CLASS_NAMES[int(label)]}\n"
            f"ID: {image_id}",
            fontsize=8,
            pad=6
        )

        ax.axis("off")

    # --------------------------------------------------------
    # FIGURE TITLE
    # --------------------------------------------------------

    plt.suptitle(
        "Representative Chest X-Ray Images",
        fontsize=17,
        fontweight="bold"
    )

    plt.tight_layout(
        rect=[0, 0, 1, 0.94]
    )

    # --------------------------------------------------------
    # SAVE HIGH-RESOLUTION FIGURE
    # --------------------------------------------------------

    output_path = (
        OUTPUT_DIR / "sample_xray_images.png"
    )

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    print(
        "\nSample X-ray figure saved:",
        output_path
    )

    plt.show()

    plt.close(fig)



# ============================================================
# 13. MAIN EXECUTION
# ============================================================

def main():

    set_seed()

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 60)

    print("PNEUMONIA DETECTION - TASK 1")

    print("=" * 60)

    print("Device:", DEVICE)

    verify_dataset()

    (
        augmented_combined,
        evaluation_combined,
        test_dataset,
        labels,
        groups,
        kept_indices,
        excluded_records,
        class_to_idx
    ) = load_and_filter_data()

    all_samples = (
        augmented_combined.datasets[0].samples
        + augmented_combined.datasets[1].samples
    )

    (
        train_dataset,
        validation_dataset,
        test_dataset,
        train_indices,
        val_indices
    ) = create_data_splits(
        augmented_combined,
        evaluation_combined,
        test_dataset,
        labels,
        groups,
        kept_indices
    )

    print("\nCLASS MAPPING")
    print(class_to_idx)

    print("\nFINAL DATASET SUMMARY")

    print("Training:", len(train_dataset))

    print("Validation:", len(validation_dataset))

    print("Testing:", len(test_dataset))

    print(
        "Total retained:",
        len(train_dataset)
        + len(validation_dataset)
        + len(test_dataset)
    )

    print("\nCLASS DISTRIBUTION")

    display_distribution(
        labels,
        train_indices,
        val_indices,
        test_dataset
    )

    save_manifest(
        all_samples,
        groups,
        kept_indices,
        train_indices,
        val_indices,
        excluded_records
    )

    train_loader, validation_loader, test_loader = (
        create_dataloaders(
            train_dataset,
            validation_dataset,
            test_dataset
        )
    )

    # Verify a training batch.
    images, targets = next(iter(train_loader))

    print("\nBATCH VERIFICATION")

    print("Image shape:", images.shape)

    print("Target shape:", targets.shape)

    print("Pixel minimum:", images.min().item())

    print("Pixel maximum:", images.max().item())

    print("\nDATALOADER SUMMARY")

    print("Training batches:", len(train_loader))

    print("Validation batches:", len(validation_loader))

    print("Testing batches:", len(test_loader))

    display_sample_images(validation_dataset)

    print("\nTASK 1 COMPLETED SUCCESSFULLY")


if __name__ == "__main__":
    main()
