
import sys
import torch
import torchvision
import sklearn
import lime

print("=" * 50)
print("PNEUMONIA XAI PROJECT - ENVIRONMENT CHECK")
print("=" * 50)

print("Python version:", sys.version)
print("PyTorch version:", torch.__version__)
print("Torchvision version:", torchvision.__version__)
print("Scikit-learn version:", sklearn.__version__)

print("\nGPU Availability:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
    print("CUDA version:", torch.version.cuda)
    device = torch.device("cuda")
else:
    print("Running on CPU")
    device = torch.device("cpu")

print("\nSelected device:", device)
print("\nEnvironment check completed!")
