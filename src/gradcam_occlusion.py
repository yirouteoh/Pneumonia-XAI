
"""
PNEUMONIA DETECTION AND EXPLAINABLE AI
ADDITIONAL EXPERIMENT: GRAD-CAM OCCLUSION SENSITIVITY ANALYSIS

Selected model: VGG16
XAI method: Grad-CAM
Evaluation: High-activation vs low-activation region occlusion

Purpose:
Investigate whether regions highlighted by Grad-CAM
have a measurable influence on VGG16 predictions.

No model retraining is performed.
"""

# ============================================================
# 1. IMPORT LIBRARIES
# ============================================================

import csv

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from matplotlib.patches import Rectangle

import torch
import torch.nn as nn

from torchvision import datasets

from pytorch_grad_cam import GradCAM

from pytorch_grad_cam.utils.image import (
    show_cam_on_image
)

from pytorch_grad_cam.utils.model_targets import (
    ClassifierOutputTarget
)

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

CPU_THREADS = 6

CLASS_NAMES = [
    "NORMAL",
    "PNEUMONIA"
]

CHECKPOINT_PATH = Path(
    "outputs/checkpoints/VGG16_best.pth"
)

GRADCAM_SUMMARY_PATH = Path(
    "outputs/gradcam/gradcam_summary.csv"
)

OUTPUT_DIR = Path(
    "outputs/gradcam_occlusion"
)

# Occlusion configuration
PATCH_SIZE = 56

PATCH_STRIDE = 8

# Zero in normalized input space corresponds to
# the ImageNet mean RGB value.
OCCLUSION_BASELINE = 0.0

# Tolerance for verifying saved predictions.
CONFIDENCE_TOLERANCE = 1e-4


# ============================================================
# 3. CONFIGURE CPU
# ============================================================

def configure_cpu():

    torch.set_num_threads(CPU_THREADS)

    print("Processing device:", DEVICE)

    print("CPU threads:", torch.get_num_threads())


# ============================================================
# 4. LOAD TRAINED VGG16
# ============================================================

def load_trained_model():

    print("\n" + "=" * 60)

    print("LOADING TRAINED VGG16 MODEL")

    print("=" * 60)

    if not CHECKPOINT_PATH.exists():

        raise FileNotFoundError(
            f"Checkpoint not found: {CHECKPOINT_PATH}"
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

    print(
        "Best validation F1:",
        f"{checkpoint['best_validation_f1']:.4f}"
    )

    print("Model loaded successfully.")

    return model


# ============================================================
# 5. LOAD TEST DATASET
# ============================================================

def load_test_dataset():

    print("\nLOADING ORIGINAL TEST DATASET")

    test_dataset = datasets.ImageFolder(

        dp.DATASET_ROOT / "test",

        transform=dp.evaluation_transform

    )

    expected_mapping = {
        "NORMAL": 0,
        "PNEUMONIA": 1
    }

    if test_dataset.class_to_idx != expected_mapping:

        raise ValueError(
            "Unexpected test dataset class mapping."
        )

    print("Test images:", len(test_dataset))

    print("Class mapping:", test_dataset.class_to_idx)

    return test_dataset


# ============================================================
# 6. LOAD EXISTING GRAD-CAM CASES
# ============================================================

def load_gradcam_cases():

    print("\nLOADING EXISTING GRAD-CAM CASES")

    if not GRADCAM_SUMMARY_PATH.exists():

        raise FileNotFoundError(
            f"Grad-CAM summary not found: "
            f"{GRADCAM_SUMMARY_PATH}"
        )

    cases = {}

    with open(

        GRADCAM_SUMMARY_PATH,

        "r",

        newline="",

        encoding="utf-8"

    ) as file:

        reader = csv.DictReader(file)

        for row in reader:

            category = row["category"]

            cases[category] = row

    required_categories = [
        "TP",
        "TN",
        "FP",
        "FN"
    ]

    for category in required_categories:

        if category not in cases:

            raise ValueError(
                f"Missing Grad-CAM case: {category}"
            )

    print("TP, TN, FP and FN cases loaded.")

    return cases


# ============================================================
# 7. PREDICT CLASS PROBABILITIES
# ============================================================

def predict_probabilities(model, input_tensor):

    model.eval()

    with torch.no_grad():

        outputs = model(input_tensor)

        probabilities = torch.softmax(
            outputs,
            dim=1
        )

    return probabilities[0].cpu().numpy()


# ============================================================
# 8. GENERATE GRAD-CAM HEATMAP
# ============================================================

def generate_gradcam(
    model,
    target_layer,
    image_tensor,
    target_class
):

    input_tensor = (
        image_tensor.unsqueeze(0)
        .to(DEVICE)
    )

    # Required because the VGG16 feature extractor
    # has frozen parameters.
    input_tensor.requires_grad_(True)

    cam = GradCAM(

        model=model,

        target_layers=[target_layer]

    )

    try:

        with torch.enable_grad():

            grayscale_cam = cam(

                input_tensor=input_tensor,

                targets=[
                    ClassifierOutputTarget(target_class)
                ]

            )[0]

    finally:

        cam.activations_and_grads.release()

    grayscale_cam = np.asarray(
        grayscale_cam,
        dtype=np.float32
    )

    grayscale_cam = np.nan_to_num(
        grayscale_cam
    )

    grayscale_cam = np.clip(
        grayscale_cam,
        0.0,
        1.0
    )

    return grayscale_cam


# ============================================================
# 9. IDENTIFY HIGH AND LOW ACTIVATION REGIONS
# ============================================================

def regions_overlap(
    x1,
    y1,
    x2,
    y2,
    patch_size
):

    return (

        x1 < x2 + patch_size

        and x1 + patch_size > x2

        and y1 < y2 + patch_size

        and y1 + patch_size > y2

    )


def find_occlusion_regions(cam_map):

    """

    Find two equal-sized square regions:

    1. High activation:
       Region with the highest average Grad-CAM value.

    2. Low activation:
       Region with the lowest average Grad-CAM value,
       excluding overlap with the high-activation region.

    """

    height, width = cam_map.shape

    if (
        PATCH_SIZE > height
        or PATCH_SIZE > width
    ):

        raise ValueError(
            "Occlusion patch is larger than the heatmap."
        )

    windows = []

    # Scan image using fixed-size windows.
    for y in range(

        0,

        height - PATCH_SIZE + 1,

        PATCH_STRIDE

    ):

        for x in range(

            0,

            width - PATCH_SIZE + 1,

            PATCH_STRIDE

        ):

            region = cam_map[

                y:y + PATCH_SIZE,

                x:x + PATCH_SIZE

            ]

            mean_activation = float(
                np.mean(region)
            )

            windows.append({

                "x": x,

                "y": y,

                "mean_activation": mean_activation

            })

    if not windows:

        raise RuntimeError(
            "No valid occlusion windows found."
        )

    # Region with the highest average activation.
    high_region = max(

        windows,

        key=lambda item: item["mean_activation"]

    )

    # Exclude windows overlapping the high region.
    non_overlapping_windows = [

        item

        for item in windows

        if not regions_overlap(

            high_region["x"],

            high_region["y"],

            item["x"],

            item["y"],

            PATCH_SIZE

        )

    ]

    if not non_overlapping_windows:

        raise RuntimeError(
            "Unable to find a separate low-activation region."
        )

    # Region with the lowest average activation.
    low_region = min(

        non_overlapping_windows,

        key=lambda item: item["mean_activation"]

    )

    return high_region, low_region


# ============================================================
# 10. APPLY OCCLUSION
# ============================================================

def apply_occlusion(
    image_tensor,
    region
):

    """

    Replace the selected region with zero in
    ImageNet-normalized tensor space.

    Zero corresponds to the ImageNet mean RGB value,
    producing a neutral mean-colour occlusion baseline.

    """

    occluded = image_tensor.clone()

    x = region["x"]

    y = region["y"]

    occluded[

        :,

        y:y + PATCH_SIZE,

        x:x + PATCH_SIZE

    ] = OCCLUSION_BASELINE

    return occluded


# ============================================================
# 11. REVERSE IMAGE NORMALIZATION
# ============================================================

def denormalize_image(image_tensor):

    mean = torch.tensor(

        dp.IMAGENET_MEAN,

        dtype=torch.float32

    ).view(3, 1, 1)

    std = torch.tensor(

        dp.IMAGENET_STD,

        dtype=torch.float32

    ).view(3, 1, 1)

    image = (

        image_tensor.cpu() * std + mean

    ).clamp(0, 1)

    image = image.permute(
        1, 2, 0
    ).numpy()

    return image.astype(np.float32)


# ============================================================
# 12. CREATE VISUALISATION
# ============================================================

def create_occlusion_visualisation(

    category,

    original_image,

    cam_overlay,

    high_occluded_image,

    low_occluded_image,

    high_region,

    low_region,

    actual_label,

    predicted_label,

    baseline_probability,

    high_probability,

    low_probability

):

    fig, axes = plt.subplots(

        2,

        2,

        figsize=(13, 11)

    )

    # --------------------------------------------------------
    # ORIGINAL IMAGE WITH GRAD-CAM
    # --------------------------------------------------------

    axes[0, 0].imshow(
        cam_overlay
    )

    axes[0, 0].set_title(
        "Original Grad-CAM Overlay"
    )

    axes[0, 0].axis("off")

    # --------------------------------------------------------
    # SHOW SELECTED OCCLUSION REGIONS
    # --------------------------------------------------------

    original_display = original_image.copy()

    axes[0, 1].imshow(
        original_display
    )

    # Red rectangle = high activation.
    high_rectangle = Rectangle(

        (

            high_region["x"],

            high_region["y"]

        ),

        PATCH_SIZE,

        PATCH_SIZE,

        linewidth=2.5,

        edgecolor="red",

        facecolor="none",

        label="High activation"

    )

    # Cyan rectangle = low activation.
    low_rectangle = Rectangle(

        (

            low_region["x"],

            low_region["y"]

        ),

        PATCH_SIZE,

        PATCH_SIZE,

        linewidth=2.5,

        edgecolor="cyan",

        facecolor="none",

        label="Low activation"

    )

    axes[0, 1].add_patch(
        high_rectangle
    )

    axes[0, 1].add_patch(
        low_rectangle
    )

    axes[0, 1].legend(
        loc="lower right",
        fontsize=8
    )

    axes[0, 1].set_title(
        "Selected Occlusion Regions"
    )

    axes[0, 1].axis("off")

    # --------------------------------------------------------
    # HIGH-ACTIVATION OCCLUSION
    # --------------------------------------------------------

    axes[1, 0].imshow(
        high_occluded_image
    )

    axes[1, 0].set_title(

        "High-Activation Region Occluded\n"

        f"Predicted-Class Probability: "
        f"{high_probability:.2%}"

    )

    axes[1, 0].axis("off")

    # --------------------------------------------------------
    # LOW-ACTIVATION OCCLUSION
    # --------------------------------------------------------

    axes[1, 1].imshow(
        low_occluded_image
    )

    axes[1, 1].set_title(

        "Low-Activation Region Occluded\n"

        f"Predicted-Class Probability: "
        f"{low_probability:.2%}"

    )

    axes[1, 1].axis("off")

    # --------------------------------------------------------
    # FIGURE TITLE
    # --------------------------------------------------------

    probability_change = (

        baseline_probability - high_probability

    )

    low_probability_change = (

        baseline_probability - low_probability

    )

    fig.suptitle(

        f"VGG16 Grad-CAM Occlusion Analysis | {category}\n"

        f"Actual: {CLASS_NAMES[actual_label]} | "

        f"Predicted: {CLASS_NAMES[predicted_label]}\n"

        f"Original Probability: {baseline_probability:.2%} | "

        f"High-region Drop: {probability_change:+.2%} | "

        f"Low-region Drop: {low_probability_change:+.2%}",

        fontsize=12,

        fontweight="bold"

    )

    plt.tight_layout(
        rect=[0, 0, 1, 0.91]
    )

    output_path = (

        OUTPUT_DIR /

        f"VGG16_GradCAM_Occlusion_{category}.png"

    )

    plt.savefig(

        output_path,

        dpi=300,

        bbox_inches="tight"

    )

    plt.close(fig)

    print(
        "Visualisation saved:",
        output_path
    )


# ============================================================
# 13. ANALYSE ONE CASE
# ============================================================

def analyse_case(

    model,

    target_layer,

    test_dataset,

    category,

    case_record

):

    print("\n" + "=" * 65)

    print(f"OCCLUSION ANALYSIS: {category}")

    print("=" * 65)

    image_index = int(
        case_record["image_index"]
    )

    if not 0 <= image_index < len(test_dataset):

        raise IndexError(
            f"Invalid test image index: {image_index}"
        )

    # Load original image.
    image_tensor, actual_label = (
        test_dataset[image_index]
    )

    image_path, original_label = (
        test_dataset.samples[image_index]
    )

    actual_label = int(actual_label)

    predicted_label = CLASS_NAMES.index(
        case_record["predicted"]
    )

    expected_actual = CLASS_NAMES.index(
        case_record["actual"]
    )

    # Verify original labels.
    if actual_label != expected_actual:

        raise ValueError(
            f"Actual label mismatch for {category}."
        )

    image_id = Path(image_path).name

    # --------------------------------------------------------
    # ORIGINAL PREDICTION
    # --------------------------------------------------------

    input_tensor = (
        image_tensor.unsqueeze(0)
        .to(DEVICE)
    )

    baseline_probabilities = predict_probabilities(

        model,

        input_tensor

    )

    original_prediction = int(
        np.argmax(baseline_probabilities)
    )

    if original_prediction != predicted_label:

        raise ValueError(
            f"Predicted class mismatch for {category}."
        )

    baseline_target_probability = float(

        baseline_probabilities[predicted_label]

    )

    pneumonia_probability = float(

        baseline_probabilities[1]

    )

    expected_confidence = float(
        case_record["confidence"]
    )

    if not np.isclose(

        baseline_target_probability,

        expected_confidence,

        atol=CONFIDENCE_TOLERANCE

    ):

        raise ValueError(
            f"Prediction confidence mismatch for {category}."
        )

    print("Image ID:", image_id)

    print("Image index:", image_index)

    print("Actual:", CLASS_NAMES[actual_label])

    print("Predicted:", CLASS_NAMES[predicted_label])

    print(
        "Original predicted-class probability:",
        f"{baseline_target_probability:.4f}"
    )

    print(
        "Original P(PNEUMONIA):",
        f"{pneumonia_probability:.4f}"
    )

    # --------------------------------------------------------
    # GENERATE GRAD-CAM
    # --------------------------------------------------------

    cam_map = generate_gradcam(

        model,

        target_layer,

        image_tensor,

        predicted_label

    )

    original_image = denormalize_image(
        image_tensor
    )

    cam_overlay = show_cam_on_image(

        original_image,

        cam_map,

        use_rgb=True

    )

    # --------------------------------------------------------
    # IDENTIFY HIGH AND LOW REGIONS
    # --------------------------------------------------------

    high_region, low_region = find_occlusion_regions(
        cam_map
    )

    print("\nSELECTED REGIONS")

    print(
        "High activation coordinates:",
        (high_region["x"], high_region["y"])
    )

    print(
        "High region mean activation:",
        f"{high_region['mean_activation']:.4f}"
    )

    print(
        "Low activation coordinates:",
        (low_region["x"], low_region["y"])
    )

    print(
        "Low region mean activation:",
        f"{low_region['mean_activation']:.4f}"
    )

    # --------------------------------------------------------
    # MASK HIGH-ACTIVATION REGION
    # --------------------------------------------------------

    high_occluded_tensor = apply_occlusion(

        image_tensor,

        high_region

    )

    high_input = (
        high_occluded_tensor.unsqueeze(0)
        .to(DEVICE)
    )

    high_probabilities = predict_probabilities(

        model,

        high_input

    )

    high_target_probability = float(

        high_probabilities[predicted_label]

    )

    high_pneumonia_probability = float(
        high_probabilities[1]
    )

    high_prediction = int(
        np.argmax(high_probabilities)
    )

    high_probability_drop = (

        baseline_target_probability

        - high_target_probability

    )

    # --------------------------------------------------------
    # MASK LOW-ACTIVATION REGION
    # --------------------------------------------------------

    low_occluded_tensor = apply_occlusion(

        image_tensor,

        low_region

    )

    low_input = (
        low_occluded_tensor.unsqueeze(0)
        .to(DEVICE)
    )

    low_probabilities = predict_probabilities(

        model,

        low_input

    )

    low_target_probability = float(

        low_probabilities[predicted_label]

    )

    low_pneumonia_probability = float(
        low_probabilities[1]
    )

    low_prediction = int(
        np.argmax(low_probabilities)
    )

    low_probability_drop = (

        baseline_target_probability

        - low_target_probability

    )

    # --------------------------------------------------------
    # COMPARE REGION SENSITIVITY
    # --------------------------------------------------------

    high_vs_low_difference = (

        high_probability_drop

        - low_probability_drop

    )

    print("\nOCCLUSION RESULTS")

    print(
        "Original predicted-class probability:",
        f"{baseline_target_probability:.4f}"
    )

    print(
        "After high-region occlusion:",
        f"{high_target_probability:.4f}"
    )

    print(
        "After low-region occlusion:",
        f"{low_target_probability:.4f}"
    )

    print(
        "High-region probability drop:",
        f"{high_probability_drop:+.4f}"
    )

    print(
        "Low-region probability drop:",
        f"{low_probability_drop:+.4f}"
    )

    print(
        "High vs low difference:",
        f"{high_vs_low_difference:+.4f}"
    )

    print(
        "Prediction after high occlusion:",
        CLASS_NAMES[high_prediction]
    )

    print(
        "Prediction after low occlusion:",
        CLASS_NAMES[low_prediction]
    )

    # --------------------------------------------------------
    # CREATE VISUALISATION
    # --------------------------------------------------------

    high_occluded_image = denormalize_image(
        high_occluded_tensor
    )

    low_occluded_image = denormalize_image(
        low_occluded_tensor
    )

    create_occlusion_visualisation(

        category,

        original_image,

        cam_overlay,

        high_occluded_image,

        low_occluded_image,

        high_region,

        low_region,

        actual_label,

        predicted_label,

        baseline_target_probability,

        high_target_probability,

        low_target_probability

    )

    # --------------------------------------------------------
    # RETURN EXPERIMENT RESULTS
    # --------------------------------------------------------

    result = {

        "category": category,

        "image_index": image_index,

        "image_id": image_id,

        "actual_class": CLASS_NAMES[actual_label],

        "original_predicted_class": CLASS_NAMES[predicted_label],

        "explained_class": CLASS_NAMES[predicted_label],

        "original_predicted_class_probability": baseline_target_probability,

        "original_pneumonia_probability": pneumonia_probability,

        "high_region_x": high_region["x"],

        "high_region_y": high_region["y"],

        "high_region_mean_activation": high_region["mean_activation"],

        "high_occluded_predicted_class_probability": high_target_probability,

        "high_occluded_pneumonia_probability": high_pneumonia_probability,

        "high_occluded_prediction": CLASS_NAMES[high_prediction],

        "high_probability_drop": high_probability_drop,

        "low_region_x": low_region["x"],

        "low_region_y": low_region["y"],

        "low_region_mean_activation": low_region["mean_activation"],

        "low_occluded_predicted_class_probability": low_target_probability,

        "low_occluded_pneumonia_probability": low_pneumonia_probability,

        "low_occluded_prediction": CLASS_NAMES[low_prediction],

        "low_probability_drop": low_probability_drop,

        "high_vs_low_probability_drop_difference": high_vs_low_difference,

        "patch_size": PATCH_SIZE,

        "occlusion_baseline": OCCLUSION_BASELINE

    }

    return result


# ============================================================
# 14. SAVE RESULTS TO CSV
# ============================================================

def save_results(results):

    output_path = (
        OUTPUT_DIR / "gradcam_occlusion_summary.csv"
    )

    if not results:

        raise ValueError(
            "No occlusion results were generated."
        )

    fieldnames = list(
        results[0].keys()
    )

    with open(

        output_path,

        "w",

        newline="",

        encoding="utf-8"

    ) as file:

        writer = csv.DictWriter(

            file,

            fieldnames=fieldnames

        )

        writer.writeheader()

        writer.writerows(results)

    print("\nCSV summary saved:", output_path)


# ============================================================
# 15. GENERATE AGGREGATE COMPARISON CHART
# ============================================================

def create_comparison_chart(results):

    categories = [

        result["category"]

        for result in results

    ]

    high_drops = [

        result["high_probability_drop"]

        for result in results

    ]

    low_drops = [

        result["low_probability_drop"]

        for result in results

    ]

    x = np.arange(
        len(categories)
    )

    width = 0.35

    fig, ax = plt.subplots(
        figsize=(10, 6)
    )

    bars_high = ax.bar(

        x - width / 2,

        high_drops,

        width,

        label="High-activation region"

    )

    bars_low = ax.bar(

        x + width / 2,

        low_drops,

        width,

        label="Low-activation region"

    )

    ax.axhline(
        0,
        color="black",
        linewidth=0.8
    )

    ax.set_xlabel(
        "Prediction Category"
    )

    ax.set_ylabel(
        "Predicted-class probability reduction"
    )

    ax.set_title(
        "Grad-CAM Occlusion Sensitivity Comparison"
    )

    ax.set_xticks(x)

    ax.set_xticklabels(categories)

    ax.legend()

    ax.grid(
        axis="y",
        alpha=0.2
    )

    ax.bar_label(

        bars_high,

        fmt="%.3f",

        padding=3,

        fontsize=8

    )

    ax.bar_label(

        bars_low,

        fmt="%.3f",

        padding=3,

        fontsize=8

    )

    plt.tight_layout()

    output_path = (

        OUTPUT_DIR /

        "occlusion_probability_comparison.png"

    )

    plt.savefig(

        output_path,

        dpi=300,

        bbox_inches="tight"

    )

    plt.close(fig)

    print(
        "Comparison chart saved:",
        output_path
    )


# ============================================================
# 16. MAIN EXECUTION
# ============================================================

def main():

    print("\n" + "=" * 70)

    print("VGG16 GRAD-CAM OCCLUSION SENSITIVITY ANALYSIS")

    print("=" * 70)

    configure_cpu()

    OUTPUT_DIR.mkdir(

        parents=True,

        exist_ok=True

    )

    # Load trained VGG16.
    model = load_trained_model()

    # Obtain the same Grad-CAM target layer.
    target_layer = get_target_layer(

        model,

        MODEL_NAME

    )

    if not isinstance(target_layer, nn.Conv2d):

        raise TypeError(
            "Grad-CAM target layer must be a Conv2d layer."
        )

    print("\nGrad-CAM target layer:")

    print(target_layer)

    # Load original test data.
    test_dataset = load_test_dataset()

    # Load the four existing cases.
    cases = load_gradcam_cases()

    results = []

    # --------------------------------------------------------
    # RUN ALL FOUR CASES
    # --------------------------------------------------------

    for category in [
        "TP",
        "TN",
        "FP",
        "FN"
    ]:

        result = analyse_case(

            model,

            target_layer,

            test_dataset,

            category,

            cases[category]

        )

        results.append(result)

    # --------------------------------------------------------
    # SAVE EXPERIMENTAL OUTPUTS
    # --------------------------------------------------------

    save_results(results)

    create_comparison_chart(results)

    # --------------------------------------------------------
    # FINAL SUMMARY
    # --------------------------------------------------------

    print("\n" + "=" * 70)

    print("OCCLUSION EXPERIMENT COMPLETED")

    print("=" * 70)

    print("Model:", MODEL_NAME)

    print("Method: Grad-CAM Occlusion Sensitivity Analysis")

    print("Cases analysed:", len(results))

    print("Patch size:", PATCH_SIZE, "x", PATCH_SIZE)

    print("Patch stride:", PATCH_STRIDE)

    print("Output directory:", OUTPUT_DIR)

    print("\nFINAL PROBABILITY DROP COMPARISON")

    for result in results:

        print(

            f"{result['category']}: "

            f"High-region drop = "

            f"{result['high_probability_drop']:+.4f} | "

            f"Low-region drop = "

            f"{result['low_probability_drop']:+.4f}"

        )

    print("\nALL OCCLUSION ANALYSES COMPLETED")


# ============================================================
# 17. RUN PROGRAM
# ============================================================

if __name__ == "__main__":

    main()
