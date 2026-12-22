
from pathlib import Path
from PIL import Image


# ==================================
# 1. PROJECT PATHS
# ==================================

ROOT_DIR = Path(__file__).resolve().parents[1]

DATASET_DIR = ROOT_DIR / "dataset" / "archive"


# ==================================
# 2. DATASET SETTINGS
# ==================================

SPLITS = ["train", "test"]

CLASS_NAMES = [
    "angry",
    "disgust",
    "fear",
    "happy",
    "sad",
    "surprise",
    "neutral"
]

SUPPORTED_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp"
}


# ==================================
# 3. CHECK DATASET FOLDER
# ==================================

if not DATASET_DIR.exists():
    raise FileNotFoundError(
        f"Dataset folder not found: {DATASET_DIR}"
    )


# ==================================
# 4. DATASET SUMMARY
# ==================================

total_images = 0
invalid_images = 0

for split in SPLITS:

    split_path = DATASET_DIR / split

    if not split_path.exists():
        print(f"\nMissing folder: {split}")
        continue

    print(f"\n========== {split.upper()} DATASET ==========")

    split_total = 0

    for emotion in CLASS_NAMES:

        emotion_path = split_path / emotion

        if not emotion_path.exists():
            print(f"{emotion}: FOLDER MISSING")
            continue

        image_files = [
            file
            for file in emotion_path.iterdir()
            if file.is_file()
            and file.suffix.lower() in SUPPORTED_EXTENSIONS
        ]

        valid_count = 0
        sizes = set()

        for image_path in image_files:

            try:
                with Image.open(image_path) as image:

                    image.verify()

                with Image.open(image_path) as image:

                    sizes.add(image.size)

                valid_count += 1

            except Exception:
                invalid_images += 1
                print(f"Invalid image: {image_path.name}")

        print(f"{emotion}: {valid_count} images")

        if sizes:
            print(f"  Image sizes: {sorted(sizes)}")

        split_total += valid_count

    print(f"\n{split.upper()} TOTAL: {split_total}")

    total_images += split_total


# ==================================
# 5. FINAL SUMMARY
# ==================================

print("\n========== FINAL SUMMARY ==========")

print("Total valid images:", total_images)
print("Invalid images:", invalid_images)

print("\nDataset inspection complete!")
