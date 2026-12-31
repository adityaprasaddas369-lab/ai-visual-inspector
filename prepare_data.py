from pathlib import Path
import hashlib

import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split

ROOT = Path("data/casting_512x512/casting_512x512")
SEED = 42

CLASSES = {
    "ok_front": 0,
    "def_front": 1
}

records = []
seen = {}
duplicates = 0

for folder, label in CLASSES.items():

    for path in sorted((ROOT / folder).iterdir()):

        if path.suffix.lower() not in (
            ".jpg", ".jpeg", ".png", ".bmp"
        ):
            continue

        with Image.open(path) as img:
            pixels = img.convert("RGB")
            digest = hashlib.sha256(
                str(pixels.size).encode() + pixels.tobytes()
            ).hexdigest()

        if digest in seen:
            if seen[digest] != label:
                raise ValueError("Conflicting duplicate labels")

            duplicates += 1
            continue

        seen[digest] = label

        records.append({
            "path": path.as_posix(),
            "label": label,
            "sha256": digest
        })

df = pd.DataFrame(records)

train, remaining = train_test_split(
    df,
    test_size=0.30,
    random_state=SEED,
    stratify=df["label"]
)

val, test = train_test_split(
    remaining,
    test_size=0.50,
    random_state=SEED,
    stratify=remaining["label"]
)

train = train.assign(split="train")
val = val.assign(split="val")
test = test.assign(split="test")

dataset = pd.concat(
    [train, val, test],
    ignore_index=True
)

assert dataset["sha256"].is_unique

dataset.to_csv("dataset_manifest.csv", index=False)

print("\n--- DATASET SUMMARY ---")
print("Unique images:", len(dataset))
print("Exact duplicates removed:", duplicates)

print("\nClass distribution:")
print(dataset["label"].value_counts())

print("\nSplit distribution:")
print(pd.crosstab(dataset["split"], dataset["label"]))

print("\n0 = Acceptable")
print("1 = Defective")

print("\nDataset preparation completed.")
print("Saved: dataset_manifest.csv")