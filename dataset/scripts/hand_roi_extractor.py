import cv2
import mediapipe as mp
import os
import random

def select_random_image(input_dir):
    """Select a random image from the input directory."""
    image_extensions = ['.jpg', '.jpeg', '.png']
    images = [f for f in os.listdir(input_dir)
             if os.path.splitext(f)[1].lower() in image_extensions]
    return os.path.join(input_dir, random.choice(images))

def extract_hand_roi(image_path, target_size=(256, 256)):
    """Detect hands and extract ROI with padding."""
    # Initialize MediaPipe
    hands = mp.solutions.hands.Hands(static_image_mode=True, max_num_hands=2)

    # Read and process image
    image = cv2.imread(image_path)
    if image is None:
        return None

    results = hands.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    if not results.multi_hand_landmarks:
        return None

    # Extract ROIs
    rois = []
    for landmarks in results.multi_hand_landmarks:
        h, w = image.shape[:2]
        x_coords = [landmark.x * w for landmark in landmarks.landmark]
        y_coords = [landmark.y * h for landmark in landmarks.landmark]

        # Get bbox with margin
        margin = 20
        x_min = max(0, int(min(x_coords)) - margin)
        y_min = max(0, int(min(y_coords)) - margin)
        x_max = min(w, int(max(x_coords)) + margin)
        y_max = min(h, int(max(y_coords)) + margin)

        # Crop and pad to square
        roi = image[y_min:y_max, x_min:x_max]
        if roi.size == 0:
            continue

        # Pad to square
        long_side = max(roi.shape[0], roi.shape[1])
        pad_x = (long_side - roi.shape[1]) // 2
        pad_y = (long_side - roi.shape[0]) // 2
        roi = cv2.copyMakeBorder(roi, pad_y, pad_y, pad_x, pad_x, cv2.BORDER_CONSTANT)
        roi = cv2.resize(roi, target_size)
        rois.append(roi)

    hands.close()
    return rois

def main():
    #input_dir = "../FreiHAND_pub_v2/training/rgb"
    #output_dir = "freihand_rois"
    input_dir = "../Hands"
    output_dir = "hands_rois"
    target_rois = 500  # Desired number of ROIs
    max_attempts = 800  # Prevent infinite loop

    os.makedirs(output_dir, exist_ok=True)
    print(f"Attempting to extract {target_rois} hand ROIs...")

    roi_count = 0
    attempts = 0

    while roi_count < target_rois and attempts < max_attempts:
        image_path = select_random_image(input_dir)
        print(f"Processing image {attempts + 1}: {os.path.basename(image_path)}")

        if rois := extract_hand_roi(image_path):
            for roi in rois:
                output_path = f"{output_dir}/hand_roi_{roi_count:03d}.jpg"
                cv2.imwrite(output_path, roi)
                roi_count += 1
                print(f"Saved ROI {roi_count}/{target_rois}")

                if roi_count >= target_rois:
                    break

        attempts += 1

    print(f"\nExtraction complete:")
    print(f"- ROIs extracted: {roi_count}/{target_rois}")
    print(f"- Images processed: {attempts}")

    if roi_count < target_rois:
        print(f"Warning: Could not find enough hands ({roi_count} found, {target_rois} requested)")

if __name__ == "__main__":
    main()
