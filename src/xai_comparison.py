
"""
PNEUMONIA DETECTION AND EXPLAINABLE AI
TASK 6: GRAD-CAM AND LIME COMPARISON

Selected Model: VGG16

Purpose:
Compare Grad-CAM and LIME explanations using
the same four test images and predictions.
"""

# ============================================================
# 1. IMPORT LIBRARIES
# ============================================================

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from PIL import Image, ImageOps


# ============================================================
# 2. CONFIGURATION
# ============================================================

MODEL_NAME = "VGG16"

CATEGORIES = ["TP", "TN", "FP", "FN"]

PROJECT_ROOT = Path.cwd()

GRADCAM_DIR = PROJECT_ROOT / "outputs" / "gradcam"

LIME_DIR = PROJECT_ROOT / "outputs" / "lime"

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "xai_comparison"

GRADCAM_SUMMARY = GRADCAM_DIR / "gradcam_summary.csv"

LIME_SUMMARY = LIME_DIR / "lime_summary.csv"


# ============================================================
# 3. CREATE OUTPUT DIRECTORY
# ============================================================

def create_output_directory():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("Project directory:", PROJECT_ROOT)

    print("Grad-CAM directory:", GRADCAM_DIR)

    print("LIME directory:", LIME_DIR)

    print("Comparison directory:", OUTPUT_DIR)


# ============================================================
# 4. RESOLVE IMAGE PATHS
# ============================================================

def resolve_image_path(base_directory, stored_path):

    """
    Supports:
    1. Absolute paths
    2. Full relative paths such as outputs/gradcam/image.png
    3. Filenames such as image.png
    """

    stored_path = Path(str(stored_path))

    candidates = []

    # Absolute path
    if stored_path.is_absolute():

        candidates.append(stored_path)

    else:

        # Full relative path from project root
        candidates.append(
            PROJECT_ROOT / stored_path
        )

        # Filename relative to its output directory
        candidates.append(
            base_directory / stored_path.name
        )

    for candidate in candidates:

        if candidate.is_file():

            return candidate

    raise FileNotFoundError(

        f"Image not found: {stored_path}\n"

        f"Checked locations:\n" +

        "\n".join(str(path) for path in candidates)

    )


# ============================================================
# 5. LOAD SUMMARY FILES
# ============================================================

def load_summary_files():

    print("\n" + "=" * 60)

    print("LOADING XAI RESULTS")

    print("=" * 60)

    if not GRADCAM_SUMMARY.exists():

        raise FileNotFoundError(
            f"Grad-CAM summary missing: {GRADCAM_SUMMARY}"
        )

    if not LIME_SUMMARY.exists():

        raise FileNotFoundError(
            f"LIME summary missing: {LIME_SUMMARY}"
        )

    gradcam_df = pd.read_csv(
        GRADCAM_SUMMARY
    )

    lime_df = pd.read_csv(
        LIME_SUMMARY
    )

    required_gradcam = [
        "category",
        "image_index",
        "actual",
        "predicted",
        "confidence",
        "output"
    ]

    required_lime = [
        "category",
        "image_index",
        "actual",
        "predicted",
        "confidence",
        "local_fidelity",
        "output"
    ]

    for column in required_gradcam:

        if column not in gradcam_df.columns:

            raise ValueError(
                f"Missing Grad-CAM column: {column}"
            )

    for column in required_lime:

        if column not in lime_df.columns:

            raise ValueError(
                f"Missing LIME column: {column}"
            )

    print("Grad-CAM results:", len(gradcam_df))

    print("LIME results:", len(lime_df))

    return gradcam_df, lime_df


# ============================================================
# 6. VERIFY MATCHING RESULTS
# ============================================================

def verify_matching_results(gradcam_df, lime_df):

    print("\nVERIFYING MATCHING XAI RESULTS")

    if gradcam_df["category"].duplicated().any():

        raise ValueError(
            "Duplicate Grad-CAM categories detected."
        )

    if lime_df["category"].duplicated().any():

        raise ValueError(
            "Duplicate LIME categories detected."
        )

    gradcam_df = gradcam_df.set_index("category")

    lime_df = lime_df.set_index("category")

    for category in CATEGORIES:

        if category not in gradcam_df.index:

            raise ValueError(
                f"Missing Grad-CAM category: {category}"
            )

        if category not in lime_df.index:

            raise ValueError(
                f"Missing LIME category: {category}"
            )

        gradcam = gradcam_df.loc[category]

        lime = lime_df.loc[category]

        assert (
            int(gradcam["image_index"])
            == int(lime["image_index"])
        ), f"Image mismatch: {category}"

        assert (
            gradcam["actual"]
            == lime["actual"]
        ), f"Actual label mismatch: {category}"

        assert (
            gradcam["predicted"]
            == lime["predicted"]
        ), f"Prediction mismatch: {category}"

        assert np.isclose(

            float(gradcam["confidence"]),

            float(lime["confidence"]),

            atol=1e-4

        ), f"Confidence mismatch: {category}"

    print("Same images: PASSED")

    print("Same actual labels: PASSED")

    print("Same predictions: PASSED")

    print("Same confidence: PASSED")

    return gradcam_df, lime_df


# ============================================================
# 7. LOAD EXPLANATION IMAGES
# ============================================================

def load_explanation_images(
    category,
    gradcam_df,
    lime_df
):

    gradcam_filename = gradcam_df.loc[
        category, "output"
    ]

    lime_filename = lime_df.loc[
        category, "output"
    ]

    # Correctly resolve stored CSV paths
    gradcam_path = resolve_image_path(
        GRADCAM_DIR,
        gradcam_filename
    )

    lime_path = resolve_image_path(
        LIME_DIR,
        lime_filename
    )

    gradcam_image = Image.open(
        gradcam_path
    ).convert("RGB")

    lime_image = Image.open(
        lime_path
    ).convert("RGB")

    print("Grad-CAM image:", gradcam_path)

    print("LIME image:", lime_path)

    return gradcam_image, lime_image


# ============================================================
# 8. CREATE SIDE-BY-SIDE COMPARISON
# ============================================================

def create_comparison_image(
    category,
    gradcam_df,
    lime_df
):

    print(f"\nCreating comparison: {category}")

    gradcam_image, lime_image = (
        load_explanation_images(
            category,
            gradcam_df,
            lime_df
        )
    )

    gradcam_record = gradcam_df.loc[category]

    lime_record = lime_df.loc[category]

    actual = gradcam_record["actual"]

    predicted = gradcam_record["predicted"]

    confidence = float(
        gradcam_record["confidence"]
    )

    fidelity = float(
        lime_record["local_fidelity"]
    )

    result = (
        "CORRECT PREDICTION"
        if actual == predicted
        else "INCORRECT PREDICTION"
    )

    # Resize while maintaining aspect ratio.
    panel_size = (1400, 850)

    gradcam_panel = ImageOps.pad(

        gradcam_image,

        panel_size,

        method=Image.Resampling.LANCZOS,

        color="white"

    )

    lime_panel = ImageOps.pad(

        lime_image,

        panel_size,

        method=Image.Resampling.LANCZOS,

        color="white"

    )

    fig, axes = plt.subplots(

        1,

        2,

        figsize=(22, 9)

    )

    axes[0].imshow(gradcam_panel)

    axes[0].set_title(
        "GRAD-CAM EXPLANATION",
        fontsize=15,
        fontweight="bold"
    )

    axes[0].axis("off")

    axes[1].imshow(lime_panel)

    axes[1].set_title(
        "LIME EXPLANATION",
        fontsize=15,
        fontweight="bold"
    )

    axes[1].axis("off")

    fig.suptitle(

        f"VGG16 XAI COMPARISON | {category}\n"

        f"Actual: {actual} | "

        f"Predicted: {predicted} | "

        f"{result}\n"

        f"Confidence: {confidence:.2%} | "

        f"LIME Local Fidelity: {fidelity:.4f}",

        fontsize=14,

        fontweight="bold"

    )

    plt.tight_layout(
        rect=[0, 0, 1, 0.88]
    )

    output_path = (
        OUTPUT_DIR / f"{category}_comparison.png"
    )

    plt.savefig(

        output_path,

        dpi=300,

        bbox_inches="tight"

    )

    plt.close()

    print("Comparison saved:", output_path)

    return output_path


# ============================================================
# 9. CREATE COMPARISON TABLE
# ============================================================

def create_comparison_dataframe(
    gradcam_df,
    lime_df
):

    results = []

    for category in CATEGORIES:

        gradcam = gradcam_df.loc[category]

        lime = lime_df.loc[category]

        actual = gradcam["actual"]

        predicted = gradcam["predicted"]

        results.append({

            "category": category,

            "image_index": int(
                gradcam["image_index"]
            ),

            "actual_class": actual,

            "predicted_class": predicted,

            "prediction_result": (

                "Correct"

                if actual == predicted

                else "Incorrect"

            ),

            "prediction_confidence": float(
                gradcam["confidence"]
            ),

            "gradcam_method": "Grad-CAM",

            "lime_method": "LIME",

            "lime_local_fidelity": float(
                lime["local_fidelity"]
            ),

            "gradcam_output": gradcam["output"],

            "lime_output": lime["output"]

        })

    return pd.DataFrame(results)


# ============================================================
# 10. CREATE LIME FIDELITY CHART
# ============================================================

def create_fidelity_chart(comparison_df):

    plt.figure(figsize=(9, 5))

    bars = plt.bar(

        comparison_df["category"],

        comparison_df["lime_local_fidelity"]

    )

    plt.bar_label(

        bars,

        fmt="%.4f",

        padding=4

    )

    plt.xlabel("Prediction Category")

    plt.ylabel("LIME Local Fidelity")

    plt.title("LIME Local Explanation Fidelity")

    plt.ylim(0, 1)

    plt.grid(
        axis="y",
        alpha=0.2
    )

    plt.tight_layout()

    output_path = (
        OUTPUT_DIR / "lime_fidelity_comparison.png"
    )

    plt.savefig(

        output_path,

        dpi=300,

        bbox_inches="tight"

    )

    plt.close()

    print("Fidelity chart saved:", output_path)


# ============================================================
# 11. SAVE COMPARISON RESULTS
# ============================================================

def save_comparison_results(comparison_df):

    csv_path = (
        OUTPUT_DIR / "xai_comparison.csv"
    )

    comparison_df.to_csv(

        csv_path,

        index=False

    )

    print("\nComparison CSV saved:", csv_path)

    print("\nXAI COMPARISON TABLE")

    print(
        comparison_df.to_string(index=False)
    )


# ============================================================
# 12. MAIN EXECUTION
# ============================================================

def main():

    print("\n" + "=" * 65)

    print("PNEUMONIA DETECTION - XAI METHOD COMPARISON")

    print("=" * 65)

    create_output_directory()

    # Load results
    gradcam_df, lime_df = load_summary_files()

    # Verify matching examples
    gradcam_df, lime_df = verify_matching_results(

        gradcam_df,

        lime_df

    )

    # Generate comparison figures
    for category in CATEGORIES:

        create_comparison_image(

            category,

            gradcam_df,

            lime_df

        )

    # Create comparison table
    comparison_df = create_comparison_dataframe(

        gradcam_df,

        lime_df

    )

    # Generate fidelity chart
    create_fidelity_chart(
        comparison_df
    )

    # Save comparison results
    save_comparison_results(
        comparison_df
    )

    print("\n" + "=" * 65)

    print("TASK 6 XAI COMPARISON COMPLETED")

    print("=" * 65)

    print("Comparison directory:", OUTPUT_DIR)

    print("Images generated:", len(CATEGORIES))

    print("CSV comparison generated.")

    print("LIME fidelity chart generated.")


# ============================================================
# 13. RUN PROGRAM
# ============================================================

if __name__ == "__main__":

    main()
