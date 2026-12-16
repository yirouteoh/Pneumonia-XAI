# Pneumonia Detection and Explainable AI

A PyTorch-based academic project that compares three convolutional neural network (CNN) architectures for binary chest X-ray classification and investigates the predictions of the selected VGG16 model using Grad-CAM and LIME.

> **Academic project only.** This repository is for educational and research purposes. It is not a medical device and must not be used to diagnose, treat, or make decisions about patients.

## Project overview

The task is to classify chest X-ray images into two categories:

- **NORMAL** — no pneumonia label in the dataset.
- **PNEUMONIA** — pneumonia label in the dataset.

Three models were trained and compared:

1. **CustomCNN** — a CNN developed and trained from random initialisation.
2. **VGG16** — an ImageNet-pretrained model using a frozen convolutional feature extractor and a replacement classification head.
3. **MobileNetV2** — an ImageNet-pretrained model using a frozen feature extractor and a replacement classification head.

VGG16 was subsequently examined using two explainable AI (XAI) methods:

- **Grad-CAM** — gradient-based class activation visualisation.
- **LIME** — local explanations based on perturbing image superpixels.

The same VGG16 checkpoint and the same four test examples (true positive, true negative, false positive and false negative) were used for both XAI methods.

## Main test results

All three models were evaluated on the same held-out test set of **624 images**: 234 NORMAL and 390 PNEUMONIA.

| Model | Precision | Recall | Binary F1-score | Accuracy |
|------|----------:|-------:|----------------:|---------:|
| CustomCNN | 0.7505 | 0.9949 | 0.8556 | 0.7901 |
| VGG16 | 0.8448 | 0.9769 | **0.9061** | **0.8734** |
| MobileNetV2 | 0.8147 | 0.9692 | 0.8852 | 0.8429 |

PNEUMONIA (label 1) was treated as the positive class. Predictions were obtained from the class with the highest output logit (argmax); no test-set threshold tuning was performed.

### Test F1-score comparison

![Test F1-score comparison](outputs/plots/model_f1_comparison.png)

### Training and validation curves

**CustomCNN**

![CustomCNN training curves](outputs/plots/CustomCNN_training_curves.png)

**VGG16**

![VGG16 training curves](outputs/plots/VGG16_training_curves.png)

**MobileNetV2**

![MobileNetV2 training curves](outputs/plots/MobileNetV2_training_curves.png)

## Dataset and preprocessing

Dataset: [Chest X-Ray Images (Pneumonia) — Kaggle](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia)

The dataset is not included in this repository. Download it from Kaggle separately and place it in the directory structure expected by the data preparation script:

```text
data/
└── chest_xray/
    └── chest_xray/
        ├── train/
        │   ├── NORMAL/
        │   └── PNEUMONIA/
        ├── val/
        │   ├── NORMAL/
        │   └── PNEUMONIA/
        └── test/
            ├── NORMAL/
            └── PNEUMONIA/
```

The implemented pipeline:

- loads images using `torchvision.datasets.ImageFolder`;
- resizes images to **224 × 224**;
- converts images to RGB tensors;
- applies ImageNet mean and standard-deviation normalisation;
- applies training-only augmentation (random rotation up to 5 degrees and affine translation up to 2%);
- does not augment validation or test images;
- uses class-weighted cross-entropy loss to address the training class imbalance.

### Dataset split used in the experiment

| Split | NORMAL | PNEUMONIA | Total |
|------|-------:|----------:|------:|
| Training | 1,080 | 2,740 | 3,820 |
| Validation | 269 | 686 | 955 |
| Testing | 234 | 390 | 624 |
| **Total retained** | **1,583** | **3,816** | **5,399** |

The original development set contained 5,232 images. A filename-prefix overlap screening procedure identified 170 shared `person<number>` prefixes between the original training and test folders. A total of 457 development images with matching prefixes were excluded, while the original 624 test images were retained. These filename-derived prefixes were provisional grouping labels and were **not independently verified patient identifiers**. The NORMAL filenames did not provide comparable patient identifiers, so complete patient-level separation cannot be claimed.

Representative dataset images:

![Representative chest X-ray examples with image IDs](outputs/sample_xray_images.png)

## Model architectures

| Model | Architecture | Initialisation and trainable components |
|------|--------------|------------------------------------------|
| CustomCNN | Four convolutional blocks, global average pooling and a fully connected classifier | Random initialisation; all parameters trainable |
| VGG16 | VGG16 convolutional feature extractor with a replacement classifier | ImageNet pretrained; feature extractor frozen; replacement classifier trainable |
| MobileNetV2 | MobileNetV2 feature extractor with a replacement classifier | ImageNet pretrained; feature extractor frozen; replacement classifier trainable |

The two pretrained models were adapted for two output classes. The final layers produce two logits: NORMAL (0) and PNEUMONIA (1).

## Training configuration

| Setting | Value |
|--------|-------|
| Framework | PyTorch |
| Execution device | CPU |
| CPU threads | 6 |
| Random seed | 42 |
| Input size | 224 × 224 RGB |
| Batch size | 8 |
| Maximum epochs | 10 |
| Optimiser | AdamW |
| Initial learning rate | 0.001 |
| Weight decay | 0.0001 |
| Loss | Weighted CrossEntropyLoss |
| Early stopping patience | 3 epochs |
| Learning-rate scheduler | ReduceLROnPlateau (factor 0.5, patience 1) |
| Class weights | NORMAL: 1.7685; PNEUMONIA: 0.6971 |

The best checkpoint was selected using validation F1-score. When the F1-score difference was within 0.0001, the lower validation loss was used as the tie-breaker. The test set was reserved for final evaluation.

## Test confusion matrices

### CustomCNN.

![CustomCNN test confusion matrix](outputs/plots/CustomCNN_test_confusion_matrix.png)

### VGG16

![VGG16 test confusion matrix](outputs/plots/VGG16_test_confusion_matrix.png)

### MobileNetV2

![MobileNetV2 test confusion matrix](outputs/plots/MobileNetV2_test_confusion_matrix.png)

## Explainable AI: Grad-CAM

Grad-CAM was applied to the selected VGG16 checkpoint. The target layer was `model.features[-3]`, the final VGG16 convolutional layer used by the implementation. Four test examples were examined:

- **TP:** actual PNEUMONIA, predicted PNEUMONIA.
- **TN:** actual NORMAL, predicted NORMAL.
- **FP:** actual NORMAL, predicted PNEUMONIA.
- **FN:** actual PNEUMONIA, predicted NORMAL.

The heatmaps show regions that contributed to the selected class score. They are visual explanations of model behaviour, not confirmed lesion maps or clinical annotations.

| True positive (TP) | True negative (TN) |
|---|---|
| ![Grad-CAM true positive](outputs/gradcam/VGG16_GradCAM_TP.png) | ![Grad-CAM true negative](outputs/gradcam/VGG16_GradCAM_TN.png) |

| False positive (FP) | False negative (FN) |
|---|---|
| ![Grad-CAM false positive](outputs/gradcam/VGG16_GradCAM_FP.png) | ![Grad-CAM false negative](outputs/gradcam/VGG16_GradCAM_FN.png) |

## Explainable AI: LIME

LIME was applied to the same VGG16 checkpoint and the same four test examples. The implementation used SLIC superpixel segmentation, up to 100 requested segments, 1,500 perturbation samples and up to 15 displayed feature contributions. The actual number of superpixels can vary by image.

Green regions support the explained prediction and red regions oppose it, as represented in the generated visualisations. LIME is a local surrogate explanation and should not be interpreted as proof of clinical correctness.

| True positive (TP) | True negative (TN) |
|---|---|
| ![LIME true positive](outputs/lime/VGG16_LIME_TP.png) | ![LIME true negative](outputs/lime/VGG16_LIME_TN.png) |

| False positive (FP) | False negative (FN) |
|---|---|
| ![LIME false positive](outputs/lime/VGG16_LIME_FP.png) | ![LIME false negative](outputs/lime/VGG16_LIME_FN.png) |

### LIME local fidelity

| Case | Local fidelity |
|------|---------------:|
| TP | 0.2966 |
| TN | 0.4443 |
| FP | 0.2981 |
| FN | 0.3952 |

![LIME local fidelity comparison](outputs/xai_comparison/lime_fidelity_comparison.png)

The fidelity values indicate that the local surrogate did not closely approximate the original model in every case. This is an important limitation when interpreting the LIME outputs.

## Grad-CAM and LIME comparison

Both explainers were applied to identical VGG16 predictions so that their visual outputs could be compared case by case.

| Case | Grad-CAM and LIME comparison |
|------|-------------------------------|
| TP | ![TP XAI comparison](outputs/xai_comparison/TP_comparison.png) |
| TN | ![TN XAI comparison](outputs/xai_comparison/TN_comparison.png) |
| FP | ![FP XAI comparison](outputs/xai_comparison/FP_comparison.png) |
| FN | ![FN XAI comparison](outputs/xai_comparison/FN_comparison.png) |

The methods provide complementary information: Grad-CAM produces a coarse class-specific activation map, while LIME highlights superpixel contributions in a local surrogate model. Agreement between the methods does not independently prove that the prediction is clinically correct.

## Additional experiment: Grad-CAM occlusion sensitivity

An additional occlusion experiment compared the VGG16 predicted-class probability after masking selected high-activation and low-activation regions. The experiment was conducted on the same TP, TN, FP and FN examples.

![Grad-CAM occlusion probability comparison](outputs/gradcam_occlusion/occlusion_probability_comparison.png)

The probability changes varied across cases. This provides additional evidence about sensitivity to selected image regions, but the experiment is limited to four examples and depends on the selected patch and masking procedure. It is not a complete faithfulness or clinical validation test.

## Repository structure

```text
Pneumonia_XAI/
├── src/
│   ├── data_preparation.py
│   ├── models.py
│   ├── train.py
│   ├── gradcam.py
│   ├── lime_explanation.py
│   ├── xai_comparison.py
│   └── gradcam_occlusion.py
├── outputs/
│   ├── checkpoints/
│   ├── gradcam/
│   ├── gradcam_occlusion/
│   ├── lime/
│   ├── plots/
│   ├── training_history/
│   └── xai_comparison/
├── requirements.txt
├── .gitignore
└── README.md
```

## Setup and reproduction

### 1. Clone the repository

```bash
git clone https://github.com/yirouteoh/Pneumonia-XAI.git
cd Pneumonia-XAI
```

### 2. Create and activate a virtual environment

Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Download and place the dataset

Download the Kaggle dataset and place it in the directory structure described above. The dataset is not distributed with this repository.

### 5. Run the scripts

```bash
python src/data_preparation.py
python src/train.py
python src/gradcam.py
python src/lime_explanation.py
python src/xai_comparison.py
python src/gradcam_occlusion.py
```

## Limitations

- Filename-prefix screening is not equivalent to verified patient-level separation.
- The NORMAL filenames do not provide comparable patient identifiers.
- Only four representative test cases were used for the detailed XAI comparison.
- LIME local fidelity was modest and varied between cases.
- Grad-CAM heatmaps are coarse localisation explanations, not lesion segmentations.
- The occlusion experiment is a limited sensitivity check, not a comprehensive faithfulness evaluation.
- The models were evaluated on the supplied held-out dataset; independent external hospital validation and radiologist review were not performed.

## References and resources

- Dataset: [Chest X-Ray Images (Pneumonia), Kaggle](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia)
- Grad-CAM: [Selvaraju et al. (2017), ICCV](https://doi.org/10.1109/ICCV.2017.74)
- LIME: [Ribeiro, Singh and Guestrin (2016), KDD](https://doi.org/10.1145/2939672.2939778)
- VGG: [Simonyan and Zisserman (2015)](https://arxiv.org/abs/1409.1556)
- MobileNetV2: [Sandler et al. (2018), CVPR](https://doi.org/10.1109/CVPR.2018.00474)

---

**Project:** Pneumonia Detection and Explainable AI  
**Framework:** PyTorch  
**Task:** Binary chest X-ray classification with Grad-CAM and LIME
