import os
import shutil
import random
from collections import defaultdict

# --- Config ---
base_dir = "/drp-ai_tvm/data/yolov8_train/rock-paper-scissors-14/train"  # update to your path
labels_dir = os.path.join(base_dir, "labels")
images_dir = os.path.join(base_dir, "images")
output_dir = os.path.join(base_dir, "calibration_data")
image_exts = [".jpg", ".jpeg", ".png"]  # supported image extensions
classes = [0, 1, 2]
per_class_limit = 50
random_seed = 42  # set to None for non-deterministic

# --- Setup ---
if random_seed is not None:
    random.seed(random_seed)

os.makedirs(output_dir, exist_ok=True)

# Clear the output directory
for f in os.listdir(output_dir):
    try:
        os.remove(os.path.join(output_dir, f))
    except IsADirectoryError:
        shutil.rmtree(os.path.join(output_dir, f), ignore_errors=True)

# Map class_id -> set of absolute image paths
class_to_images = defaultdict(set)

def find_image_for_label(label_filename: str) -> str | None:
    """Given 'xxx.txt', return existing image path (xxx.jpg/png/jpeg) or None."""
    stem = os.path.splitext(label_filename)[0]
    for ext in image_exts:
        candidate = os.path.join(images_dir, stem + ext)
        if os.path.exists(candidate):
            return candidate
    return None

# Collect images that contain each class, but only if there is exactly 1 object in the label
for label_file in os.listdir(labels_dir):
    if not label_file.endswith(".txt"):
        continue
    label_path = os.path.join(labels_dir, label_file)
    img_path = find_image_for_label(label_file)
    if not img_path:
        continue  # no matching image file found

    with open(label_path, "r") as f:
        lines = [line.strip() for line in f if line.strip()]

    # Skip if the label file has 0 or more than 1 object
    if len(lines) != 1:
        continue

    # Parse the single line
    parts = lines[0].split()
    try:
        cls_id = int(parts[0])
    except (ValueError, IndexError):
        continue

    if cls_id in classes:
        class_to_images[cls_id].add(img_path)

# Randomly select and copy to a flat folder
copied = 0
for cls_id in classes:
    images = list(class_to_images[cls_id])
    if not images:
        print(f"[WARN] No images found for class {cls_id}")
        continue
    k = min(per_class_limit, len(images))
    selected = random.sample(images, k)
    for src_img in selected:
        base = os.path.basename(src_img)
        dst_img = os.path.join(output_dir, base)
        shutil.copy(src_img, dst_img)
        copied += 1

print(f"Done. Copied {copied} images into: {output_dir}")
