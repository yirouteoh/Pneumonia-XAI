
"""
PNEUMONIA DETECTION AND EXPLAINABLE AI
TASK 2: MODEL TRAINING AND VALIDATION

Models:
1. Custom CNN
2. VGG16
3. MobileNetV2

Framework: PyTorch
Hardware: CPU
"""

# ============================================================
# 1. IMPORT LIBRARIES
# ============================================================

import time
import copy
import random

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.optim as optim

from tqdm import tqdm

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay
)

import data_preparation as dp

from models import (
    MODEL_NAMES,
    build_model,
    count_parameters
)


# ============================================================
# 2. CONFIGURATION
# ============================================================

DEVICE = torch.device("cpu")

RANDOM_SEED = 42

BATCH_SIZE = 8

NUM_EPOCHS = 10

EARLY_STOPPING_PATIENCE = 3

LEARNING_RATE = 0.001

WEIGHT_DECAY = 0.0001

NUM_WORKERS = 0

NUM_CLASSES = 2

CLASS_NAMES = ["NORMAL", "PNEUMONIA"]

OUTPUT_DIR = Path("outputs")

CHECKPOINT_DIR = OUTPUT_DIR / "checkpoints"

PLOT_DIR = OUTPUT_DIR / "plots"

HISTORY_DIR = OUTPUT_DIR / "training_history"


# ============================================================
# 3. REPRODUCIBILITY AND CPU CONFIGURATION
# ============================================================

def set_seed(seed=RANDOM_SEED):

    random.seed(seed)

    np.random.seed(seed)

    torch.manual_seed(seed)


def configure_cpu():

    torch.set_num_threads(6)

    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    print("Processing device:", DEVICE)

    print("CPU threads:", torch.get_num_threads())


# ============================================================
# 4. CREATE OUTPUT DIRECTORIES
# ============================================================

def create_output_directories():

    for directory in [
        CHECKPOINT_DIR,
        PLOT_DIR,
        HISTORY_DIR
    ]:

        directory.mkdir(
            parents=True,
            exist_ok=True
        )


# ============================================================
# 5. LOAD DATA
# ============================================================

def load_data():

    print("\n" + "=" * 65)

    print("LOADING DATASET")

    print("=" * 65)

    # Configure the existing preprocessing module
    dp.BATCH_SIZE = BATCH_SIZE

    dp.NUM_WORKERS = NUM_WORKERS

    dp.DEVICE = DEVICE

    dp.set_seed(RANDOM_SEED)

    (
        augmented_combined,
        evaluation_combined,
        test_dataset,
        labels,
        groups,
        kept_indices,
        excluded_records,
        class_to_idx
    ) = dp.load_and_filter_data()

    (
        train_dataset,
        validation_dataset,
        test_dataset,
        train_indices,
        val_indices
    ) = dp.create_data_splits(
        augmented_combined,
        evaluation_combined,
        test_dataset,
        labels,
        groups,
        kept_indices
    )

    train_loader, validation_loader, test_loader = (
        dp.create_dataloaders(
            train_dataset,
            validation_dataset,
            test_dataset
        )
    )

    print("\nDATASET SUMMARY")

    print("Training images:", len(train_dataset))

    print("Validation images:", len(validation_dataset))

    print("Testing images:", len(test_dataset))

    print("Class mapping:", class_to_idx)

    return (
        train_loader,
        validation_loader,
        test_loader,
        labels,
        train_indices,
        class_to_idx
    )


# ============================================================
# 6. CLASS WEIGHT CALCULATION
# ============================================================

def calculate_class_weights(labels, train_indices):

    training_labels = labels[train_indices]

    class_counts = np.bincount(
        training_labels,
        minlength=NUM_CLASSES
    )

    if np.any(class_counts == 0):

        raise ValueError(
            "One or more classes are missing from training data."
        )

    total_samples = len(training_labels)

    weights = total_samples / (
        NUM_CLASSES * class_counts
    )

    class_weights = torch.tensor(
        weights,
        dtype=torch.float32,
        device=DEVICE
    )

    print("\nCLASS WEIGHTING")

    for index, class_name in enumerate(CLASS_NAMES):

        print(
            f"{class_name}: "
            f"{class_counts[index]} images, "
            f"weight = {weights[index]:.4f}"
        )

    return class_weights


# ============================================================
# 7. CALCULATE EVALUATION METRICS
# ============================================================

def calculate_metrics(actual, predicted):

    return {

        "accuracy": accuracy_score(
            actual,
            predicted
        ),

        "precision": precision_score(
            actual,
            predicted,
            pos_label=1,
            zero_division=0
        ),

        "recall": recall_score(
            actual,
            predicted,
            pos_label=1,
            zero_division=0
        ),

        "f1_score": f1_score(
            actual,
            predicted,
            pos_label=1,
            zero_division=0
        ),

        "macro_f1": f1_score(
            actual,
            predicted,
            average="macro",
            zero_division=0
        )

    }


# ============================================================
# 8. TRAINING AND VALIDATION EPOCH
# ============================================================

def run_epoch(
    model,
    dataloader,
    criterion,
    model_name,
    optimizer=None
):

    is_training = optimizer is not None

    if is_training:

        model.train()

        # Keep frozen pretrained feature extractors
        # in evaluation mode.
        if model_name in ["VGG16", "MobileNetV2"]:

            model.features.eval()

    else:

        model.eval()

    total_loss = 0.0

    actual_labels = []

    predicted_labels = []

    progress = tqdm(
        dataloader,
        desc="Training" if is_training else "Validation",
        leave=False
    )

    for images, labels in progress:

        images = images.to(DEVICE)

        labels = labels.to(DEVICE)

        if is_training:

            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(is_training):

            outputs = model(images)

            loss = criterion(
                outputs,
                labels
            )

            if is_training:

                loss.backward()

                optimizer.step()

        batch_size = images.size(0)

        total_loss += loss.item() * batch_size

        predictions = torch.argmax(
            outputs,
            dim=1
        )

        actual_labels.extend(
            labels.detach().cpu().numpy()
        )

        predicted_labels.extend(
            predictions.detach().cpu().numpy()
        )

    average_loss = total_loss / len(dataloader.dataset)

    metrics = calculate_metrics(
        actual_labels,
        predicted_labels
    )

    metrics["loss"] = average_loss

    return metrics


# ============================================================
# 9. PLOT TRAINING HISTORY
# ============================================================

def plot_training_history(history, model_name):

    epochs = range(
        1,
        len(history["train_loss"]) + 1
    )

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(16, 5)
    )

    # Loss
    axes[0].plot(
        epochs,
        history["train_loss"],
        label="Training Loss"
    )

    axes[0].plot(
        epochs,
        history["val_loss"],
        label="Validation Loss"
    )

    axes[0].set_title("Training and Validation Loss")

    axes[0].set_xlabel("Epoch")

    axes[0].set_ylabel("Loss")

    axes[0].legend()

    # Accuracy
    axes[1].plot(
        epochs,
        history["train_accuracy"],
        label="Training Accuracy"
    )

    axes[1].plot(
        epochs,
        history["val_accuracy"],
        label="Validation Accuracy"
    )

    axes[1].set_title("Training and Validation Accuracy")

    axes[1].set_xlabel("Epoch")

    axes[1].set_ylabel("Accuracy")

    axes[1].legend()

    # F1-score
    axes[2].plot(
        epochs,
        history["train_f1"],
        label="Training F1"
    )

    axes[2].plot(
        epochs,
        history["val_f1"],
        label="Validation F1"
    )

    axes[2].set_title("Training and Validation F1-score")

    axes[2].set_xlabel("Epoch")

    axes[2].set_ylabel("F1-score")

    axes[2].legend()

    fig.suptitle(
        f"{model_name} Training Performance",
        fontsize=14
    )

    plt.tight_layout()

    plt.savefig(
        PLOT_DIR / f"{model_name}_training_curves.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


# ============================================================
# 10. TRAIN ONE MODEL
# ============================================================

def train_one_model(
    model_name,
    train_loader,
    validation_loader,
    class_weights
):

    print("\n" + "=" * 65)

    print(f"TRAINING MODEL: {model_name}")

    print("=" * 65)

    start_time = time.time()

    model = build_model(model_name).to(DEVICE)

    total_parameters, trainable_parameters = (
        count_parameters(model)
    )

    print("Total parameters:", f"{total_parameters:,}")

    print("Trainable parameters:", f"{trainable_parameters:,}")

    # Loss function
    criterion = nn.CrossEntropyLoss(
        weight=class_weights
    )

    # Only train parameters that require gradients
    trainable_parameters_list = [

        parameter

        for parameter in model.parameters()

        if parameter.requires_grad

    ]

    optimizer = optim.AdamW(

        trainable_parameters_list,

        lr=LEARNING_RATE,

        weight_decay=WEIGHT_DECAY

    )

    scheduler = optim.lr_scheduler.ReduceLROnPlateau(

        optimizer,

        mode="max",

        factor=0.5,

        patience=1

    )

    history = {

        "train_loss": [],
        "val_loss": [],

        "train_accuracy": [],
        "val_accuracy": [],

        "train_f1": [],
        "val_f1": [],

        "val_precision": [],
        "val_recall": [],

        "learning_rate": []

    }

    best_f1 = -1.0

    best_val_loss = float("inf")

    best_epoch = 0

    epochs_without_improvement = 0

    checkpoint_path = (
        CHECKPOINT_DIR / f"{model_name}_best.pth"
    )

    # --------------------------------------------------------
    # EPOCH LOOP
    # --------------------------------------------------------

    for epoch in range(1, NUM_EPOCHS + 1):

        print(
            f"\nEpoch {epoch}/{NUM_EPOCHS}"
        )

        # Training
        train_metrics = run_epoch(

            model,

            train_loader,

            criterion,

            model_name,

            optimizer

        )

        # Validation
        val_metrics = run_epoch(

            model,

            validation_loader,

            criterion,

            model_name

        )

        current_lr = optimizer.param_groups[0]["lr"]

        scheduler.step(val_metrics["f1_score"])

        # Save history
        history["train_loss"].append(
            train_metrics["loss"]
        )

        history["val_loss"].append(
            val_metrics["loss"]
        )

        history["train_accuracy"].append(
            train_metrics["accuracy"]
        )

        history["val_accuracy"].append(
            val_metrics["accuracy"]
        )

        history["train_f1"].append(
            train_metrics["f1_score"]
        )

        history["val_f1"].append(
            val_metrics["f1_score"]
        )

        history["val_precision"].append(
            val_metrics["precision"]
        )

        history["val_recall"].append(
            val_metrics["recall"]
        )

        history["learning_rate"].append(
            current_lr
        )

        # Print epoch results
        print(
            f"Training Loss: {train_metrics['loss']:.4f} | "
            f"Validation Loss: {val_metrics['loss']:.4f}"
        )

        print(
            f"Training Accuracy: {train_metrics['accuracy']:.4f} | "
            f"Validation Accuracy: {val_metrics['accuracy']:.4f}"
        )

        print(
            f"Validation Precision: {val_metrics['precision']:.4f} | "
            f"Validation Recall: {val_metrics['recall']:.4f}"
        )

        print(
            f"Validation Pneumonia F1: "
            f"{val_metrics['f1_score']:.4f}"
        )

        print(
            f"Validation Macro F1: "
            f"{val_metrics['macro_f1']:.4f}"
        )

        print(
            f"Learning Rate: {current_lr:.6f}"
        )

        # ----------------------------------------------------
        # CHECKPOINT AND EARLY STOPPING
        # ----------------------------------------------------

        improved = (

            val_metrics["f1_score"] > best_f1 + 1e-4

            or (

                abs(val_metrics["f1_score"] - best_f1) <= 1e-4

                and val_metrics["loss"] < best_val_loss

            )

        )

        if improved:

            best_f1 = val_metrics["f1_score"]

            best_val_loss = val_metrics["loss"]

            best_epoch = epoch

            epochs_without_improvement = 0

            checkpoint = {

                "model_name": model_name,

                "epoch": epoch,

                "model_state_dict": {
                    key: value.detach().cpu().clone()
                    for key, value in model.state_dict().items()
                },

                "best_validation_f1": best_f1,

                "best_validation_loss": best_val_loss,

                "class_to_idx": {
                    "NORMAL": 0,
                    "PNEUMONIA": 1
                }

            }

            torch.save(
                checkpoint,
                checkpoint_path
            )

            print("Best model checkpoint saved.")

        else:

            epochs_without_improvement += 1

            print(
                "No validation improvement:",
                epochs_without_improvement
            )

        # Early stopping
        if epochs_without_improvement >= EARLY_STOPPING_PATIENCE:

            print("\nEarly stopping triggered.")

            break

    # --------------------------------------------------------
    # RESTORE BEST MODEL
    # --------------------------------------------------------

    checkpoint = torch.load(
        checkpoint_path,
        map_location=DEVICE
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    # Save history
    history_df = pd.DataFrame(history)

    history_df.index += 1

    history_df.index.name = "epoch"

    history_df.to_csv(
        HISTORY_DIR / f"{model_name}_history.csv"
    )

    # Save training plots
    plot_training_history(
        history,
        model_name
    )

    elapsed_time = time.time() - start_time

    print("\nMODEL TRAINING COMPLETED")

    print("Best epoch:", best_epoch)

    print("Best validation F1:", f"{best_f1:.4f}")

    print("Training time:", f"{elapsed_time / 60:.2f} minutes")

    del model

    return {

        "model": model_name,

        "best_epoch": best_epoch,

        "validation_f1": best_f1,

        "validation_loss": best_val_loss,

        "training_time_minutes": elapsed_time / 60

    }


# ============================================================
# 11. TEST SET EVALUATION
# ============================================================

def evaluate_test_set(
    model_name,
    test_loader,
    class_weights
):

    print("\n" + "=" * 65)

    print(f"FINAL TEST EVALUATION: {model_name}")

    print("=" * 65)

    checkpoint_path = (
        CHECKPOINT_DIR / f"{model_name}_best.pth"
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=DEVICE
    )

    model = build_model(model_name).to(DEVICE)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    criterion = nn.CrossEntropyLoss(
        weight=class_weights
    )

    test_metrics = run_epoch(

        model,

        test_loader,

        criterion,

        model_name

    )

    print("\nTEST RESULTS")

    for metric, value in test_metrics.items():

        print(f"{metric}: {value:.4f}")

    # Generate detailed predictions for confusion matrix
    actual_labels = []

    predicted_labels = []

    with torch.no_grad():

        for images, labels in test_loader:

            images = images.to(DEVICE)

            outputs = model(images)

            predictions = torch.argmax(
                outputs,
                dim=1
            )

            actual_labels.extend(
                labels.numpy()
            )

            predicted_labels.extend(
                predictions.cpu().numpy()
            )

    # Classification report
    report = classification_report(

        actual_labels,

        predicted_labels,

        labels=[0, 1],

        target_names=CLASS_NAMES,

        zero_division=0

    )

    print("\nCLASSIFICATION REPORT")

    print(report)

    report_path = (
        OUTPUT_DIR / f"{model_name}_classification_report.txt"
    )

    with open(report_path, "w", encoding="utf-8") as file:

        file.write(report)

    # Confusion matrix
    cm = confusion_matrix(

        actual_labels,

        predicted_labels,

        labels=[0, 1]

    )

    display = ConfusionMatrixDisplay(

        confusion_matrix=cm,

        display_labels=CLASS_NAMES

    )

    fig, ax = plt.subplots(figsize=(6, 5))

    display.plot(
        ax=ax,
        cmap="Blues",
        values_format="d",
        colorbar=False
    )

    ax.set_title(
        f"{model_name} - Test Confusion Matrix"
    )

    plt.tight_layout()

    plt.savefig(

        PLOT_DIR / f"{model_name}_test_confusion_matrix.png",

        dpi=300,

        bbox_inches="tight"

    )

    plt.close()

    print("Confusion matrix saved.")

    del model

    return {

        "model": model_name,

        "accuracy": test_metrics["accuracy"],

        "precision": test_metrics["precision"],

        "recall": test_metrics["recall"],

        "f1_score": test_metrics["f1_score"],

        "macro_f1": test_metrics["macro_f1"]

    }


# ============================================================
# 12. MODEL COMPARISON
# ============================================================

def compare_models(validation_results, test_results):

    print("\n" + "=" * 65)

    print("MODEL COMPARISON")

    print("=" * 65)

    validation_df = pd.DataFrame(validation_results)

    test_df = pd.DataFrame(test_results)

    validation_df.to_csv(

        OUTPUT_DIR / "validation_model_comparison.csv",

        index=False

    )

    test_df.to_csv(

        OUTPUT_DIR / "test_model_comparison.csv",

        index=False

    )

    print("\nVALIDATION COMPARISON")

    print(validation_df.to_string(index=False))

    print("\nTEST COMPARISON")

    print(test_df.to_string(index=False))

    # Plot final test F1-scores
    plt.figure(figsize=(9, 5))

    plt.bar(

        test_df["model"],

        test_df["f1_score"]

    )

    plt.ylabel("F1-score")

    plt.xlabel("Model")

    plt.ylim(0, 1)

    plt.title("Test F1-score Comparison")

    plt.tight_layout()

    plt.savefig(

        PLOT_DIR / "model_f1_comparison.png",

        dpi=300,

        bbox_inches="tight"

    )

    plt.close()

    # Select model using validation F1, not test F1
    best_model = max(

        validation_results,

        key=lambda result: result["validation_f1"]

    )

    print("\nBEST MODEL SELECTED USING VALIDATION F1")

    print("Model:", best_model["model"])

    print(
        "Validation F1:",
        f"{best_model['validation_f1']:.4f}"
    )

    return best_model


# ============================================================
# 13. MAIN EXECUTION
# ============================================================

def main():

    set_seed()

    configure_cpu()

    create_output_directories()

    print("\nPNEUMONIA DETECTION MODEL TRAINING")

    print("=" * 65)

    # Load datasets
    (
        train_loader,
        validation_loader,
        test_loader,
        labels,
        train_indices,
        class_to_idx
    ) = load_data()

    # Calculate class weights using training data only
    class_weights = calculate_class_weights(
        labels,
        train_indices
    )

    # Train all three models
    validation_results = []

    for model_name in MODEL_NAMES:

        result = train_one_model(

            model_name,

            train_loader,

            validation_loader,

            class_weights

        )

        validation_results.append(result)

    # Evaluate all saved models on the untouched test set.
    # This happens only after training and model selection.
    test_results = []

    for model_name in MODEL_NAMES:

        result = evaluate_test_set(

            model_name,

            test_loader,

            class_weights

        )

        test_results.append(result)

    # Compare models
    best_model = compare_models(

        validation_results,

        test_results

    )

    print("\n" + "=" * 65)

    print("ALL MODEL TRAINING AND EVALUATION COMPLETED")

    print("=" * 65)

    print("Best model:", best_model["model"])

    print("\nCheckpoints saved in:", CHECKPOINT_DIR)

    print("Plots saved in:", PLOT_DIR)

    print("Training histories saved in:", HISTORY_DIR)

    print("\nTASK 2 COMPLETED")


# ============================================================
# 14. RUN PROGRAM
# ============================================================

if __name__ == "__main__":

    main()
