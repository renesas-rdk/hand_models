import cv2
import os
import random
import shutil

def select_random_image(input_dir):
    """Select a random image from the input directory."""
    image_extensions = ['.jpg', '.jpeg', '.png']
    images = [f for f in os.listdir(input_dir)
             if os.path.splitext(f)[1].lower() in image_extensions]
    return os.path.join(input_dir, random.choice(images))

def main():
    input_dir = "../FreiHAND_pub_v2/training/rgb"
    output_dir = "selected_freihand"
    #input_dir = "../Hands"
    #output_dir = "selected_hands"
    target_images = 500  # Desired number of images

    os.makedirs(output_dir, exist_ok=True)
    print(f"Attempting to select {target_images} random images...")

    image_count = 0
    processed_images = set()  # Keep track of already selected images

    while image_count < target_images:
        image_path = select_random_image(input_dir)

        # Skip if we've already processed this image
        if image_path in processed_images:
            continue

        processed_images.add(image_path)

        output_path = f"{output_dir}/image_{image_count:03d}{os.path.splitext(image_path)[1]}"
        print(f"Processing image {image_count + 1}: {os.path.basename(image_path)}")

        # Copy the image to output directory
        shutil.copy2(image_path, output_path)
        image_count += 1
        print(f"Saved image {image_count}/{target_images}")

    print(f"\nSelection complete:")
    print(f"- Images selected: {image_count}/{target_images}")

if __name__ == "__main__":
    main()