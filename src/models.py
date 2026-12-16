
"""
PNEUMONIA DETECTION AND EXPLAINABLE AI
TASK 2: MODEL ARCHITECTURES

Models:
1. Custom CNN
2. VGG16 (Pretrained Transfer Learning)
3. MobileNetV2 (Pretrained Transfer Learning)

Input: RGB images, 224 x 224
Output: Two class logits

Framework: PyTorch
"""

# ============================================================
# 1. IMPORT LIBRARIES
# ============================================================

import torch
import torch.nn as nn

from torchvision.models import (
    vgg16,
    VGG16_Weights,
    mobilenet_v2,
    MobileNet_V2_Weights
)


# ============================================================
# 2. MODEL CONFIGURATION
# ============================================================

NUM_CLASSES = 2

MODEL_NAMES = [
    "CustomCNN",
    "VGG16",
    "MobileNetV2"
]


# ============================================================
# 3. CUSTOM CNN ARCHITECTURE
# ============================================================

class CustomCNN(nn.Module):

    def __init__(self, num_classes=NUM_CLASSES):

        super(CustomCNN, self).__init__()

        self.features = nn.Sequential(

            # Convolutional Block 1
            nn.Conv2d(
                3, 32,
                kernel_size=3,
                padding=1
            ),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            # Convolutional Block 2
            nn.Conv2d(
                32, 64,
                kernel_size=3,
                padding=1
            ),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            # Convolutional Block 3
            nn.Conv2d(
                64, 128,
                kernel_size=3,
                padding=1
            ),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            # Convolutional Block 4
            nn.Conv2d(
                128, 128,
                kernel_size=3,
                padding=1
            ),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True)

        )

        # Global Average Pooling
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))

        # Classification Head
        self.classifier = nn.Sequential(

            nn.Flatten(),

            nn.Linear(128, 64),

            nn.ReLU(inplace=True),

            nn.Dropout(0.4),

            nn.Linear(64, num_classes)

        )

    def forward(self, x):

        x = self.features(x)

        x = self.global_pool(x)

        x = self.classifier(x)

        return x


# ============================================================
# 4. VGG16 TRANSFER LEARNING
# ============================================================

def build_vgg16(num_classes=NUM_CLASSES):

    # Load ImageNet pretrained VGG16
    model = vgg16(
        weights=VGG16_Weights.DEFAULT
    )

    # Freeze pretrained convolutional layers
    for parameter in model.features.parameters():

        parameter.requires_grad = False

    # Replace original average pooling layer
    model.avgpool = nn.AdaptiveAvgPool2d((1, 1))

    # Replace original classification head
    model.classifier = nn.Sequential(

        nn.Linear(512, 256),

        nn.ReLU(inplace=True),

        nn.Dropout(0.4),

        nn.Linear(256, num_classes)

    )

    return model


# ============================================================
# 5. MOBILENETV2 TRANSFER LEARNING
# ============================================================

def build_mobilenetv2(num_classes=NUM_CLASSES):

    # Load ImageNet pretrained MobileNetV2
    model = mobilenet_v2(
        weights=MobileNet_V2_Weights.DEFAULT
    )

    # Freeze pretrained feature extractor
    for parameter in model.features.parameters():

        parameter.requires_grad = False

    # Replace original classification head
    model.classifier = nn.Sequential(

        nn.Dropout(0.3),

        nn.Linear(
            model.last_channel,
            128
        ),

        nn.ReLU(inplace=True),

        nn.Dropout(0.3),

        nn.Linear(128, num_classes)

    )

    return model


# ============================================================
# 6. MODEL FACTORY
# ============================================================

def build_model(model_name):

    if model_name == "CustomCNN":

        model = CustomCNN()

    elif model_name == "VGG16":

        model = build_vgg16()

    elif model_name == "MobileNetV2":

        model = build_mobilenetv2()

    else:

        raise ValueError(
            f"Unknown model: {model_name}. "
            f"Available models: {MODEL_NAMES}"
        )

    return model


# ============================================================
# 7. COUNT MODEL PARAMETERS
# ============================================================

def count_parameters(model):

    total_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    trainable_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    return total_parameters, trainable_parameters


# ============================================================
# 8. GRAD-CAM TARGET LAYER
# ============================================================

def get_target_layer(model, model_name):

    if model_name == "CustomCNN":

        # Final convolutional layer
        return model.features[-3]

    elif model_name == "VGG16":

        # Final convolutional layer
        return model.features[-3]

    elif model_name == "MobileNetV2":

        # Final convolutional layer
        return model.features[-1][0]

    else:

        raise ValueError(
            f"Unsupported model: {model_name}"
        )


# ============================================================
# 9. COUNT TRAINABLE PARAMETERS
# ============================================================

def display_model_summary(model, model_name):

    total, trainable = count_parameters(model)

    frozen = total - trainable

    print("\n" + "=" * 60)

    print(f"MODEL: {model_name}")

    print("=" * 60)

    print(f"Total parameters:       {total:,}")

    print(f"Trainable parameters:   {trainable:,}")

    print(f"Frozen parameters:      {frozen:,}")

    print(
        f"Trainable percentage:   "
        f"{trainable / total * 100:.2f}%"
    )

    print("=" * 60)


# ============================================================
# 10. TEST MODEL ARCHITECTURES
# ============================================================

def test_model_architectures():

    print("\n" + "=" * 60)

    print("PNEUMONIA DETECTION - MODEL ARCHITECTURE TESTING")

    print("=" * 60)

    print("PyTorch version:", torch.__version__)

    print("Processing device: CPU")

    # Configure CPU threads
    torch.set_num_threads(6)

    # Create dummy input
    sample_input = torch.randn(
        2, 3, 224, 224
    )

    for model_name in MODEL_NAMES:

        print(f"\nTesting {model_name}...")

        # Build model
        model = build_model(model_name)

        # Set evaluation mode
        model.eval()

        # Test forward pass
        with torch.no_grad():

            output = model(sample_input)

        # Verify input and output
        print("Input shape:", sample_input.shape)

        print("Output shape:", output.shape)

        assert output.shape == (2, NUM_CLASSES), (
            f"Incorrect output shape for {model_name}"
        )

        # Verify Grad-CAM target layer
        target_layer = get_target_layer(
            model,
            model_name
        )

        assert isinstance(target_layer, nn.Conv2d), (
            f"Invalid Grad-CAM target layer for {model_name}"
        )

        print("Grad-CAM target layer:", target_layer)

        print("Grad-CAM target verification: PASSED")

        # Display model parameters
        display_model_summary(
            model,
            model_name
        )

        print(f"{model_name} test: PASSED")

        # Release model memory
        del model

    print("\n" + "=" * 60)

    print("ALL THREE MODEL ARCHITECTURES TESTED SUCCESSFULLY")

    print("=" * 60)


# ============================================================
# 11. MAIN EXECUTION
# ============================================================

if __name__ == "__main__":

    test_model_architectures()
