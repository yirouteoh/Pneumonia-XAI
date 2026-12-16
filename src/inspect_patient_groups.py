
from pathlib import Path
from collections import defaultdict
import re

ROOT = Path("data/chest_xray/chest_xray")

SPLITS = ["train", "val", "test"]
CLASSES = ["NORMAL", "PNEUMONIA"]


def get_patient_id(filename):

    stem = Path(filename).stem.lower()

    # Identify pneumonia patient IDs
    match = re.match(r"(person\d+)", stem)

    if match:
        return match.group(1)

    # Treat other filenames as individual IDs
    return stem


patient_groups = defaultdict(set)

for split in SPLITS:

    for class_name in CLASSES:

        folder = ROOT / split / class_name

        for image_path in folder.glob("*.jpeg"):

            patient_id = get_patient_id(image_path.name)

            patient_groups[(split, class_name)].add(patient_id)


print("=" * 55)
print("PATIENT GROUP ANALYSIS")
print("=" * 55)

for split in SPLITS:

    print(f"\n{split.upper()}")

    for class_name in CLASSES:

        groups = patient_groups[(split, class_name)]

        print(
            f"{class_name}: "
            f"{len(groups)} unique groups"
        )

# Check original training and test overlap
training_groups = (
    patient_groups[("train", "NORMAL")]
    | patient_groups[("train", "PNEUMONIA")]
    | patient_groups[("val", "NORMAL")]
    | patient_groups[("val", "PNEUMONIA")]
)

test_groups = (
    patient_groups[("test", "NORMAL")]
    | patient_groups[("test", "PNEUMONIA")]
)

overlap = training_groups.intersection(test_groups)

print("\nORIGINAL TRAINING/TEST OVERLAP")
print("Overlapping patient identifiers:", len(overlap))

if overlap:
    print("Examples:", list(overlap)[:10])
else:
    print("No overlapping identifiers detected.")
