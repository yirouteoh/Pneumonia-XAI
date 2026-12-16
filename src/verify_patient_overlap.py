
from pathlib import Path
from collections import defaultdict
import re

ROOT = Path("data/chest_xray/chest_xray")

SPLITS = ["train", "val", "test"]

# Store images by patient identifier
patient_records = {
    split: defaultdict(list)
    for split in SPLITS
}


def extract_patient_id(filename):

    match = re.match(
        r"(person\d+)",
        Path(filename).stem.lower()
    )

    return match.group(1) if match else None


# Collect pneumonia images
for split in SPLITS:

    folder = ROOT / split / "PNEUMONIA"

    for image_path in folder.glob("*.jpeg"):

        patient_id = extract_patient_id(image_path.name)

        if patient_id:
            patient_records[split][patient_id].append(
                image_path.name
            )


# Compare patient identifiers
train_ids = set(patient_records["train"])
val_ids = set(patient_records["val"])
test_ids = set(patient_records["test"])

train_val_ids = train_ids | val_ids

train_test_overlap = train_ids & test_ids
val_test_overlap = val_ids & test_ids
all_test_overlap = train_val_ids & test_ids
train_val_overlap = train_ids & val_ids


print("=" * 65)
print("PATIENT-LEVEL DATA LEAKAGE VERIFICATION")
print("=" * 65)

print("\nUNIQUE PATIENT IDENTIFIERS")

print("Training:", len(train_ids))
print("Validation:", len(val_ids))
print("Testing:", len(test_ids))

print("\nOVERLAPPING IDENTIFIERS")

print("Train vs Test:", len(train_test_overlap))
print("Validation vs Test:", len(val_test_overlap))
print("Train vs Validation:", len(train_val_overlap))
print("Combined Train/Validation vs Test:", len(all_test_overlap))


# Count affected images
affected_train_images = sum(
    len(patient_records["train"][pid])
    for pid in train_test_overlap
)

affected_val_images = sum(
    len(patient_records["val"][pid])
    for pid in val_test_overlap
)

affected_test_images = sum(
    len(patient_records["test"][pid])
    for pid in all_test_overlap
)

print("\nAFFECTED IMAGE COUNTS")

print("Training images:", affected_train_images)
print("Validation images:", affected_val_images)
print("Testing images:", affected_test_images)


# Display actual filename examples
print("\nEXAMPLE OVERLAPPING PATIENTS")

for patient_id in sorted(all_test_overlap)[:10]:

    print(f"\nPatient ID: {patient_id}")

    for split in SPLITS:

        files = patient_records[split].get(
            patient_id, []
        )

        if files:

            print(f"  {split.upper()}:")

            for filename in files[:5]:
                print(f"    {filename}")


print("\nVERIFICATION COMPLETED")
