
"""
PNEUMONIA DETECTION AND EXPLAINABLE AI
TASK 5: LIME EXPLAINABILITY

Selected Model: VGG16
XAI Method: Local Interpretable Model-Agnostic Explanations

Improvements:
1. 1,500 perturbation samples
2. 100 superpixel segments
3. 15 influential features
4. Explicit explanation of predicted class
5. Positive and negative feature visualisation
6. Reproducible explanations
7. CSV result and feature-weight exports
"""

# ============================================================
# 1. IMPORT LIBRARIES
# ============================================================

import csv
import json
import random

from pathlib import Path
from functools import partial

import numpy as np
import matplotlib.pyplot as plt

import torch

from PIL import Image

from torchvision import datasets

from lime.lime_image import LimeImageExplainer

from skimage.segmentation import (
    slic,
    mark_boundaries
)

import data_preparation as dp

from models import build_model


# ============================================================
# 2. CONFIGURATION
# ============================================================

MODEL_NAME = "VGG16"

DEVICE = torch.device("cpu")

RANDOM_SEED = 42

BATCH_SIZE = 16

NUM_SAMPLES = 1500

NUM_FEATURES = 15

NUM_SEGMENTS = 100

CLASS_NAMES = ["NORMAL", "PNEUMONIA"]

CHECKPOINT_PATH = Path(
    "outputs/checkpoints/VGG16_best.pth"
)

GRADCAM_SUMMARY_PATH = Path(
    "outputs/gradcam/gradcam_summary.csv"
)

OUTPUT_DIR = Path(
    "outputs/lime"
)

IMAGE_SIZE = 224

# ImageNet normalization
IMAGENET_MEAN = torch.tensor(
    [0.485, 0.456, 0.406],
    dtype=torch.float32
).view(1, 3, 1, 1)

IMAGENET_STD = torch.tensor(
    [0.229, 0.224, 0.225],
    dtype=torch.float32
).view(1, 3, 1, 1)


# ============================================================
# 3. REPRODUCIBILITY AND CPU CONFIGURATION
# ============================================================

def set_seed(seed=RANDOM_SEED):

    random.seed(seed)

    np.random.seed(seed)

    torch.manual_seed(seed)


def configure_cpu():

    torch.set_num_threads(6)

    print("Processing device:", DEVICE)

    print("CPU threads:", torch.get_num_threads())


# ============================================================
# 4. LOAD TRAINED VGG16 MODEL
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
# 5. LOAD ORIGINAL TEST DATASET
# ============================================================

def load_test_dataset():

    print("\nLOADING ORIGINAL TEST DATASET")

    test_dataset = datasets.ImageFolder(
        dp.DATASET_ROOT / "test"
    )

    expected_mapping = {
        "NORMAL": 0,
        "PNEUMONIA": 1
    }

    if test_dataset.class_to_idx != expected_mapping:

        raise ValueError(
            "Unexpected test dataset class mapping."
        )

    print("Total test images:", len(test_dataset))

    print("Class mapping:", test_dataset.class_to_idx)

    return test_dataset


# ============================================================
# 6. LOAD THE SAME FOUR GRAD-CAM EXAMPLES
# ============================================================

def load_gradcam_examples():

    print("\nLOADING GRAD-CAM EXAMPLES")

    if not GRADCAM_SUMMARY_PATH.exists():

        raise FileNotFoundError(
            "Grad-CAM summary not found. "
            "Run src/gradcam.py first."
        )

    examples = {}

    with open(
        GRADCAM_SUMMARY_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        reader = csv.DictReader(file)

        for row in reader:

            examples[row["category"]] = row

    required_categories = [
        "TP",
        "TN",
        "FP",
        "FN"
    ]

    for category in required_categories:

        if category not in examples:

            raise ValueError(
                f"Missing Grad-CAM example: {category}"
            )

    print("Four matching Grad-CAM examples loaded.")

    return examples


# ============================================================
# 7. LOAD AND PREPROCESS X-RAY IMAGE
# ============================================================

def load_xray_image(image_path):

    image = Image.open(
        image_path
    ).convert("RGB")

    image = image.resize(
        (IMAGE_SIZE, IMAGE_SIZE),
        Image.Resampling.BILINEAR
    )

    image_array = np.asarray(
        image,
        dtype=np.float32
    ) / 255.0

    return np.clip(
        image_array,
        0.0,
        1.0
    )


# ============================================================
# 8. MODEL PREDICTION FUNCTION FOR LIME
# ============================================================

def predict_probabilities(images, model):

    """
    Receives perturbed RGB images from LIME.

    Returns:
        Probability of NORMAL
        Probability of PNEUMONIA
    """

    images = np.asarray(images)

    if images.ndim == 3:

        images = np.expand_dims(
            images,
            axis=0
        )

    images = images.astype(
        np.float32
    )

    if images.max() > 1.0:

        images = images / 255.0

    images = np.clip(
        images,
        0.0,
        1.0
    )

    all_probabilities = []

    model.eval()

    # Batch processing reduces memory consumption.
    for start in range(
        0,
        len(images),
        BATCH_SIZE
    ):

        batch_images = images[
            start:start + BATCH_SIZE
        ]

        batch_tensor = torch.from_numpy(
            np.ascontiguousarray(batch_images)
        )

        # NHWC to NCHW
        batch_tensor = batch_tensor.permute(
            0, 3, 1, 2
        )

        batch_tensor = batch_tensor.float()

        # Apply ImageNet normalization.
        batch_tensor = (
            batch_tensor - IMAGENET_MEAN
        ) / IMAGENET_STD

        batch_tensor = batch_tensor.to(DEVICE)

        with torch.inference_mode():

            outputs = model(batch_tensor)

            probabilities = torch.softmax(
                outputs,
                dim=1
            )

        all_probabilities.extend(
            probabilities.cpu().numpy()
        )

    return np.asarray(
        all_probabilities,
        dtype=np.float32
    )


# ============================================================
# 9. GENERATE LIME EXPLANATION
# ============================================================

def generate_lime_explanation(
    image,
    model,
    predicted_class
):

    print("\nGenerating LIME explanation...")

    explainer = LimeImageExplainer(
        random_state=RANDOM_SEED
    )

    # SLIC superpixel segmentation
    segmentation_function = partial(

        slic,

        n_segments=NUM_SEGMENTS,

        compactness=10,

        sigma=1,

        start_label=0,

        channel_axis=-1,

        enforce_connectivity=True

    )

    # Explicitly explain the predicted class.
    explanation = explainer.explain_instance(

        image=image,

        classifier_fn=lambda batch: predict_probabilities(
            batch,
            model
        ),

        labels=(predicted_class,),

        hide_color=None,

        num_features=NUM_FEATURES,

        num_samples=NUM_SAMPLES,

        batch_size=BATCH_SIZE,

        segmentation_fn=segmentation_function,

        random_seed=RANDOM_SEED

    )

    # Extract local feature contributions.
    local_features = explanation.local_exp[
        predicted_class
    ]

    print("LIME explanation generated.")

    print(
        "Number of superpixels:",
        len(np.unique(explanation.segments))
    )

    print(
        "Local fidelity:",
        f"{explanation.score:.4f}"
    )

    return explanation, local_features


# ============================================================
# 10. CREATE POSITIVE AND NEGATIVE EXPLANATION MASKS
# ============================================================

def create_explanation_masks(
    explanation,
    local_features
):

    segments = explanation.segments

    # 0 = unselected
    # 1 = supports predicted class
    # -1 = opposes predicted class

    mask = np.zeros(
        segments.shape,
        dtype=np.int8
    )

    # Select the most influential superpixels.
    selected_features = sorted(

        local_features,

        key=lambda item: abs(item[1]),

        reverse=True

    )[:NUM_FEATURES]

    for segment_id, weight in selected_features:

        if weight > 0:

            mask[
                segments == segment_id
            ] = 1

        elif weight < 0:

            mask[
                segments == segment_id
            ] = -1

    positive_mask = mask == 1

    negative_mask = mask == -1

    return (
        mask,
        positive_mask,
        negative_mask,
        selected_features
    )


# ============================================================
# 11. CREATE FEATURE CONTRIBUTION CHART
# ============================================================

def plot_feature_contributions(
    axis,
    selected_features
):

    sorted_features = sorted(

        selected_features,

        key=lambda item: item[1]

    )

    segment_labels = [

        f"Segment {segment_id}"

        for segment_id, weight in sorted_features

    ]

    weights = [

        weight

        for segment_id, weight in sorted_features

    ]

    colors = [

        "#16834A" if weight > 0 else "#D64242"

        for weight in weights

    ]

    bars = axis.barh(

        segment_labels,

        weights,

        color=colors

    )

    axis.axvline(

        x=0,

        color="black",

        linewidth=0.8

    )

    axis.set_title(
        "Top Feature Contributions"
    )

    axis.set_xlabel(
        "LIME Weight"
    )

    axis.set_ylabel(
        "Superpixel Region"
    )

    axis.grid(
        axis="x",
        alpha=0.2
    )

    axis.bar_label(
        bars,
        fmt="%.3f",
        padding=3,
        fontsize=7
    )


# ============================================================
# 12. CREATE LIME VISUALISATION
# ============================================================

def visualise_lime(
    image,
    explanation,
    local_features,
    category,
    actual_label,
    predicted_label,
    confidence
):

    (
        mask,
        positive_mask,
        negative_mask,
        selected_features
    ) = create_explanation_masks(

        explanation,

        local_features

    )

    # Superpixel boundaries
    segmentation_image = mark_boundaries(

        image,

        explanation.segments,

        color=(1, 1, 0),

        mode="thick"

    )

    # Combined positive and negative overlay
    overlay = image.copy()

    # Green regions support predicted class.
    overlay[positive_mask] = (

        0.55 * overlay[positive_mask]

        + 0.45 * np.array([0, 1, 0])

    )

    # Red regions oppose predicted class.
    overlay[negative_mask] = (

        0.55 * overlay[negative_mask]

        + 0.45 * np.array([1, 0, 0])

    )

    # Keep pixel values within valid range.
    overlay = np.clip(
        overlay,
        0.0,
        1.0
    )

    # Separate positive contribution visualisation.
    positive_overlay = image.copy()

    positive_overlay[positive_mask] = (

        0.50 * positive_overlay[positive_mask]

        + 0.50 * np.array([0, 1, 0])

    )

    # Separate negative contribution visualisation.
    negative_overlay = image.copy()

    negative_overlay[negative_mask] = (

        0.50 * negative_overlay[negative_mask]

        + 0.50 * np.array([1, 0, 0])

    )

    # --------------------------------------------------------
    # CREATE FOUR-PANEL FIGURE
    # --------------------------------------------------------

    fig, axes = plt.subplots(

        2,

        3,

        figsize=(18, 11)

    )

    # Original image
    axes[0, 0].imshow(image)

    axes[0, 0].set_title(

        f"Original X-ray\nActual: {actual_label}"

    )

    axes[0, 0].axis("off")

    # Superpixel segmentation
    axes[0, 1].imshow(segmentation_image)

    axes[0, 1].set_title(

        f"Superpixel Segmentation\n"
        f"{len(np.unique(explanation.segments))} regions"

    )

    axes[0, 1].axis("off")

    # Combined explanation
    axes[0, 2].imshow(overlay)

    axes[0, 2].set_title(

        "Combined LIME Explanation\n"
        "Green: Supporting | Red: Opposing"

    )

    axes[0, 2].axis("off")

    # Positive explanation
    axes[1, 0].imshow(positive_overlay)

    axes[1, 0].set_title(

        "Positive Contributions\n"
        "Regions supporting prediction"

    )

    axes[1, 0].axis("off")

    # Negative explanation
    axes[1, 1].imshow(negative_overlay)

    axes[1, 1].set_title(

        "Negative Contributions\n"
        "Regions opposing prediction"

    )

    axes[1, 1].axis("off")

    # Feature contribution chart
    plot_feature_contributions(

        axes[1, 2],

        selected_features

    )

    # Prediction correctness
    result = (

        "CORRECT PREDICTION"

        if actual_label == predicted_label

        else "INCORRECT PREDICTION"

    )

    fig.suptitle(

        f"VGG16 LIME | {category} | {result}\n"

        f"Prediction: {predicted_label} | "

        f"Confidence: {confidence:.2%} | "

        f"Local Fidelity: {explanation.score:.4f}",

        fontsize=15

    )

    plt.tight_layout(
        rect=[0, 0, 1, 0.93]
    )

    output_path = (

        OUTPUT_DIR /

        f"VGG16_LIME_{category}.png"

    )

    plt.savefig(

        output_path,

        dpi=300,

        bbox_inches="tight"

    )

    plt.close()

    print("\nVisualisation saved:", output_path)

    return selected_features


# ============================================================
# 13. SAVE LIME RESULTS
# ============================================================

def save_lime_results(
    summary_results,
    feature_results
):

    # Save explanation summary.
    summary_path = (
        OUTPUT_DIR / "lime_summary.csv"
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

                "local_fidelity",

                "output"

            ]

        )

        writer.writeheader()

        writer.writerows(
            summary_results
        )

    # Save feature contributions.
    feature_path = (
        OUTPUT_DIR / "lime_feature_weights.csv"
    )

    with open(

        feature_path,

        "w",

        newline="",

        encoding="utf-8"

    ) as file:

        writer = csv.DictWriter(

            file,

            fieldnames=[

                "category",

                "segment_id",

                "lime_weight",

                "contribution"

            ]

        )

        writer.writeheader()

        for category, features in feature_results.items():

            for segment_id, weight in features:

                writer.writerow({

                    "category": category,

                    "segment_id": segment_id,

                    "lime_weight": weight,

                    "contribution": (

                        "Positive"

                        if weight > 0

                        else "Negative"

                    )

                })

    # Save experiment settings.
    settings_path = (
        OUTPUT_DIR / "lime_settings.json"
    )

    settings = {

        "model": MODEL_NAME,

        "method": "LIME",

        "random_seed": RANDOM_SEED,

        "num_samples": NUM_SAMPLES,

        "num_segments": NUM_SEGMENTS,

        "num_features": NUM_FEATURES,

        "batch_size": BATCH_SIZE,

        "image_size": IMAGE_SIZE,

        "explained_class": "Predicted class",

        "normalization": "ImageNet"

    }

    with open(

        settings_path,

        "w",

        encoding="utf-8"

    ) as file:

        json.dump(
            settings,
            file,
            indent=4
        )

    print("\nLIME summary saved:", summary_path)

    print("Feature weights saved:", feature_path)

    print("Experiment settings saved:", settings_path)


# ============================================================
# 14. MAIN EXECUTION
# ============================================================

def main():

    print("\n" + "=" * 65)

    print("PNEUMONIA DETECTION - IMPROVED LIME EXPLAINABILITY")

    print("=" * 65)

    set_seed()

    configure_cpu()

    OUTPUT_DIR.mkdir(

        parents=True,

        exist_ok=True

    )

    # Load trained VGG16.
    model = load_trained_model()

    # Load original test dataset.
    test_dataset = load_test_dataset()

    # Load matching Grad-CAM examples.
    examples = load_gradcam_examples()

    summary_results = []

    feature_results = {}

    categories = [
        "TP",
        "TN",
        "FP",
        "FN"
    ]

    # --------------------------------------------------------
    # GENERATE FOUR LIME EXPLANATIONS
    # --------------------------------------------------------

    for category in categories:

        print("\n" + "=" * 65)

        print(f"LIME EXPLANATION: {category}")

        print("=" * 65)

        example = examples[category]

        image_index = int(
            example["image_index"]
        )

        if not 0 <= image_index < len(test_dataset):

            raise IndexError(
                f"Invalid test image index: {image_index}"
            )

        image_path, actual_index = (
            test_dataset.samples[image_index]
        )

        actual_label = int(actual_index)

        expected_actual = example["actual"]

        expected_predicted = example["predicted"]

        # Verify actual class.
        if CLASS_NAMES[actual_label] != expected_actual:

            raise ValueError(
                "Actual class does not match Grad-CAM record."
            )

        # Load original X-ray.
        image = load_xray_image(
            image_path
        )

        # Verify VGG16 prediction.
        probabilities = predict_probabilities(

            image,

            model

        )

        predicted_class = int(
            np.argmax(probabilities[0])
        )

        if CLASS_NAMES[predicted_class] != expected_predicted:

            raise ValueError(
                "VGG16 prediction does not match Grad-CAM record."
            )

        confidence = float(
            probabilities[0, predicted_class]
        )

        print("Image index:", image_index)

        print("Image path:", image_path)

        print("Actual:", CLASS_NAMES[actual_label])

        print("Predicted:", CLASS_NAMES[predicted_class])

        print("Confidence:", f"{confidence:.2%}")

        # Generate LIME explanation.
        explanation, local_features = (
            generate_lime_explanation(

                image,

                model,

                predicted_class

            )
        )

        # Create visualisation.
        selected_features = visualise_lime(

            image,

            explanation,

            local_features,

            category,

            CLASS_NAMES[actual_label],

            CLASS_NAMES[predicted_class],

            confidence

        )

        feature_results[category] = selected_features

        summary_results.append({

            "category": category,

            "image_index": image_index,

            "actual": CLASS_NAMES[actual_label],

            "predicted": CLASS_NAMES[predicted_class],

            "confidence": confidence,

            "local_fidelity": explanation.score,

            "output": f"VGG16_LIME_{category}.png"

        })

    # --------------------------------------------------------
    # SAVE RESULTS
    # --------------------------------------------------------

    save_lime_results(

        summary_results,

        feature_results

    )

    # --------------------------------------------------------
    # FINAL SUMMARY
    # --------------------------------------------------------

    print("\n" + "=" * 65)

    print("IMPROVED LIME IMPLEMENTATION COMPLETED")

    print("=" * 65)

    print("Model:", MODEL_NAME)

    print("XAI method: LIME")

    print("Images explained:", len(summary_results))

    print("Perturbation samples:", NUM_SAMPLES)

    print("Superpixel segments:", NUM_SEGMENTS)

    print("Selected features:", NUM_FEATURES)

    print("Output directory:", OUTPUT_DIR)

    print("\nLIME FIDELITY RESULTS")

    for result in summary_results:

        print(

            f"{result['category']}: "

            f"{result['local_fidelity']:.4f}"

        )

    print("\nALL LIME EXPLANATIONS GENERATED SUCCESSFULLY")


# ============================================================
# 15. RUN PROGRAM
# ============================================================

if __name__ == "__main__":

    main()
