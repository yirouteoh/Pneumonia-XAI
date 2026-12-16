
"""
PNEUMONIA DETECTION AND EXPLAINABLE AI
TASK 3: GRAD-CAM EXPLAINABILITY

Selected Model: VGG16
XAI Method: Gradient-weighted Class Activation Mapping (Grad-CAM)

Purpose:
Visualise important image regions influencing model predictions.
"""

# ============================================================
# 1. IMPORT LIBRARIES
# ============================================================

from pathlib import Path
import csv

import numpy as np
import matplotlib.pyplot as plt

import torch
import torch.nn as nn

from torch.utils.data import DataLoader
from torchvision import datasets

from tqdm import tqdm

from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

import data_preparation as dp

from models import (
    build_model,
    get_target_layer
)


# ============================================================
# 2. CONFIGURATION
# ============================================================

MODEL_NAME = "VGG16"

DEVICE = torch.device("cpu")

BATCH_SIZE = 8

NUM_WORKERS = 0

CLASS_NAMES = ["NORMAL", "PNEUMONIA"]

CHECKPOINT_PATH = Path(
    "outputs/checkpoints/VGG16_best.pth"
)

OUTPUT_DIR = Path(
    "outputs/gradcam"
)

RANDOM_SEED = 42


# ============================================================
# 3. CPU CONFIGURATION
# ============================================================

def configure_cpu():

    torch.set_num_threads(6)

    print("Processing device:", DEVICE)

    print("CPU threads:", torch.get_num_threads())


# ============================================================
# 4. LOAD TRAINED MODEL
# ============================================================

def load_trained_model():

    print("\n" + "=" * 60)

    print("LOADING TRAINED VGG16 MODEL")

    print("=" * 60)

    if not CHECKPOINT_PATH.exists():

        raise FileNotFoundError(
            f"Model checkpoint not found: {CHECKPOINT_PATH}"
        )

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE
    )

    model = build_model(MODEL_NAME)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model = model.to(DEVICE)

    model.eval()

    print("Model:", MODEL_NAME)

    print("Checkpoint:", CHECKPOINT_PATH)

    print("Best validation F1:",
          checkpoint["best_validation_f1"])

    print("Model loaded successfully.")

    return model


# ============================================================
# 5. LOAD ORIGINAL TEST DATASET
# ============================================================

def load_test_dataset():

    print("\nLOADING ORIGINAL TEST DATASET")

    test_dataset = datasets.ImageFolder(

        dp.DATASET_ROOT / "test",

        transform=dp.evaluation_transform

    )

    if test_dataset.class_to_idx != {
        "NORMAL": 0,
        "PNEUMONIA": 1
    }:

        raise ValueError(
            "Unexpected test dataset class mapping."
        )

    test_loader = DataLoader(

        test_dataset,

        batch_size=BATCH_SIZE,

        shuffle=False,

        num_workers=NUM_WORKERS

    )

    print("Total test images:", len(test_dataset))

    print("Class mapping:", test_dataset.class_to_idx)

    return test_dataset, test_loader


# ============================================================
# 6. IDENTIFY CORRECT AND INCORRECT PREDICTIONS
# ============================================================

def identify_examples(model, test_loader):

    print("\n" + "=" * 60)

    print("IDENTIFYING REPRESENTATIVE TEST IMAGES")

    print("=" * 60)

    # We want four types of predictions:
    #
    # TP = Actual PNEUMONIA, Predicted PNEUMONIA
    # TN = Actual NORMAL, Predicted NORMAL
    # FP = Actual NORMAL, Predicted PNEUMONIA
    # FN = Actual PNEUMONIA, Predicted NORMAL

    selected_examples = {}

    current_index = 0

    model.eval()

    with torch.no_grad():

        for images, labels in tqdm(
            test_loader,
            desc="Scanning test dataset"
        ):

            images = images.to(DEVICE)

            outputs = model(images)

            probabilities = torch.softmax(
                outputs,
                dim=1
            )

            predictions = torch.argmax(
                probabilities,
                dim=1
            )

            for i in range(len(labels)):

                actual = int(labels[i].item())

                predicted = int(predictions[i].item())

                confidence = float(
                    probabilities[i, predicted].item()
                )

                # True Positive
                if actual == 1 and predicted == 1:

                    category = "TP"

                # True Negative
                elif actual == 0 and predicted == 0:

                    category = "TN"

                # False Positive
                elif actual == 0 and predicted == 1:

                    category = "FP"

                # False Negative
                else:

                    category = "FN"

                # Keep the first example of each category
                if category not in selected_examples:

                    selected_examples[category] = {

                        "index": current_index + i,

                        "actual": actual,

                        "predicted": predicted,

                        "confidence": confidence

                    }

            current_index += len(labels)

            if len(selected_examples) == 4:

                break

    print("\nSELECTED EXAMPLES")

    for category in ["TP", "TN", "FP", "FN"]:

        if category in selected_examples:

            example = selected_examples[category]

            print(
                f"{category}: "
                f"Index={example['index']}, "
                f"Actual={CLASS_NAMES[example['actual']]}, "
                f"Predicted={CLASS_NAMES[example['predicted']]}, "
                f"Confidence={example['confidence']:.4f}"
            )

        else:

            print(
                f"{category}: No example found."
            )

    return selected_examples


# ============================================================
# 7. REVERSE IMAGE NORMALIZATION
# ============================================================

def denormalize_image(image_tensor):

    mean = torch.tensor(
        dp.IMAGENET_MEAN
    ).view(3, 1, 1)

    std = torch.tensor(
        dp.IMAGENET_STD
    ).view(3, 1, 1)

    image = (
        image_tensor.cpu() * std + mean
    ).clamp(0, 1)

    image = image.permute(
        1, 2, 0
    ).numpy()

    return image.astype(np.float32)


# ============================================================
# 8. GENERATE GRAD-CAM
# ============================================================

def generate_gradcam(
    model,
    target_layer,
    image_tensor,
    target_class
):

    input_tensor = image_tensor.unsqueeze(0).to(DEVICE)

    # Important:
    # The pretrained VGG16 feature extractor is frozen.
    # Enabling input gradients allows Grad-CAM to calculate
    # gradients through the frozen convolutional layers.

    input_tensor.requires_grad_(True)

    cam = GradCAM(

        model=model,

        target_layers=[target_layer]

    )

    try:

        grayscale_cam = cam(

            input_tensor=input_tensor,

            targets=[
                ClassifierOutputTarget(target_class)
            ]

        )[0]

    finally:

        cam.activations_and_grads.release()

    return grayscale_cam


# ============================================================
# 9. VISUALISE AND SAVE GRAD-CAM OUTPUTS
# ============================================================

def visualise_gradcam(
    model,
    target_layer,
    test_dataset,
    category,
    example
):

    image_index = example["index"]

    actual_label = example["actual"]

    predicted_label = example["predicted"]

    image_tensor, dataset_label = test_dataset[image_index]

    assert dataset_label == actual_label

    # Generate original image
    original_image = denormalize_image(
        image_tensor
    )

    # Generate heatmap for the model's predicted class
    grayscale_cam = generate_gradcam(

        model,

        target_layer,

        image_tensor,

        predicted_label

    )

    # Overlay heatmap onto original image
    overlay = show_cam_on_image(

        original_image,

        grayscale_cam,

        use_rgb=True

    )

    # Retrieve image confidence
    input_tensor = image_tensor.unsqueeze(0).to(DEVICE)

    with torch.no_grad():

        outputs = model(input_tensor)

        probabilities = torch.softmax(
            outputs,
            dim=1
        )

        confidence = probabilities[
            0, predicted_label
        ].item()

    # Create figure
    fig, axes = plt.subplots(
        1, 3,
        figsize=(16, 5)
    )

    # Original X-ray
    axes[0].imshow(original_image)

    axes[0].set_title(
        f"Original X-ray\nActual: {CLASS_NAMES[actual_label]}"
    )

    axes[0].axis("off")

    # Grad-CAM heatmap
    heatmap = axes[1].imshow(
        grayscale_cam,
        cmap="jet",
        vmin=0,
        vmax=1
    )

    axes[1].set_title(
        f"Grad-CAM Heatmap\nExplaining: {CLASS_NAMES[predicted_label]}"
    )

    axes[1].axis("off")

    fig.colorbar(
        heatmap,
        ax=axes[1],
        fraction=0.046,
        pad=0.04
    )

    # Overlay
    axes[2].imshow(overlay)

    axes[2].set_title(
        f"Grad-CAM Overlay\nPrediction: {CLASS_NAMES[predicted_label]}"
    )

    axes[2].axis("off")

    result = (
        "CORRECT PREDICTION"
        if actual_label == predicted_label
        else "INCORRECT PREDICTION"
    )

    fig.suptitle(

        f"VGG16 Grad-CAM | {category} | "
        f"{result} | Confidence: {confidence:.2%}",

        fontsize=14

    )

    plt.tight_layout()

    output_path = (
        OUTPUT_DIR / f"VGG16_GradCAM_{category}.png"
    )

    plt.savefig(

        output_path,

        dpi=300,

        bbox_inches="tight"

    )

    plt.close()

    print(f"\nSaved: {output_path}")

    return {

        "category": category,

        "image_index": image_index,

        "actual": CLASS_NAMES[actual_label],

        "predicted": CLASS_NAMES[predicted_label],

        "confidence": confidence,

        "result": result,

        "output": str(output_path)

    }


# ============================================================
# 10. SAVE GRAD-CAM SUMMARY
# ============================================================

def save_gradcam_summary(results):

    summary_path = (
        OUTPUT_DIR / "gradcam_summary.csv"
    )

    with open(

        summary_path,

        "w",

        newline="",

        encoding="utf-8"

    ) as file:

        writer = csv.DictWriter(

            file,

            fieldnames=[
                "category",
                "image_index",
                "actual",
                "predicted",
                "confidence",
                "result",
                "output"
            ]

        )

        writer.writeheader()

        writer.writerows(results)

    print("\nGrad-CAM summary saved:", summary_path)


# ============================================================
# 11. MAIN EXECUTION
# ============================================================

def main():

    print("\n" + "=" * 65)

    print("PNEUMONIA DETECTION - GRAD-CAM EXPLAINABILITY")

    print("=" * 65)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    configure_cpu()

    # Load trained VGG16
    model = load_trained_model()

    # Select final convolutional layer
    target_layer = get_target_layer(
        model,
        MODEL_NAME
    )

    if not isinstance(target_layer, nn.Conv2d):

        raise TypeError(
            "Grad-CAM target must be a convolutional layer."
        )

    print("\nGrad-CAM target layer:")

    print(target_layer)

    # Load original test dataset
    test_dataset, test_loader = load_test_dataset()

    # Find representative examples
    selected_examples = identify_examples(
        model,
        test_loader
    )

    # Generate Grad-CAM visualisations
    results = []

    for category in ["TP", "TN", "FP", "FN"]:

        if category not in selected_examples:

            continue

        print("\n" + "-" * 60)

        print(f"GENERATING GRAD-CAM: {category}")

        result = visualise_gradcam(

            model,

            target_layer,

            test_dataset,

            category,

            selected_examples[category]

        )

        results.append(result)

    # Save summary
    save_gradcam_summary(results)

    print("\n" + "=" * 65)

    print("GRAD-CAM IMPLEMENTATION COMPLETED")

    print("=" * 65)

    print("Visual outputs:", OUTPUT_DIR)

    print("Examples generated:", len(results))

    print("\nNext: Inspect heatmaps and model attention regions.")


# ============================================================
# 12. RUN PROGRAM
# ============================================================

if __name__ == "__main__":

    main()
