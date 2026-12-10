
import json
from pathlib import Path
from download import download_metadata, download_roi_worker

# Step 1: Download metadata only
split_path = Path(
    "metadata/datasets/train_tx3_s2-s1_1pct.json"
)

if not split_path.exists():
    download_metadata()

if not split_path.exists():
    raise FileNotFoundError(f"Missing: {split_path}")

# Step 2: Load the official 1% training split
with open(split_path) as f:
    samples = json.load(f)

# Step 3: Extract the unique ROI identifiers
roi_ids = sorted({
    str(sample["roi"][0])
    for sample in samples.values()
})

print(f"Official training samples: {len(samples)}")
print(f"Unique ROIs needed: {len(roi_ids)}")

# Step 4: Download only those ROIs
download_roi_worker(roi_ids)

# Step 5: Check the extracted folders
downloaded = sum(
    (Path("data") / roi).is_dir()
    for roi in roi_ids
)

print(f"ROIs extracted: {downloaded}/{len(roi_ids)}")
