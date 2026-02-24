import os
import json
from PIL import Image

import matplotlib.pyplot as plt
import matplotlib.patches as patches

# Define paths
# JSON_FILE = "../data/real/replication_data/eccv_18_annotation_files/train_annotations.json"  # Change to your JSON file path
# ah, need to do this for the test and val sets too
# JSON_FILE = "../data/real/replication_data/eccv_18_annotation_files/cis_val_annotations.json"
# JSON_FILE = "../data/real/replication_data/eccv_18_annotation_files/cis_test_annotations.json"
# JSON_FILE = "../data/real/replication_data/eccv_18_annotation_files/trans_val_annotations.json"
JSON_FILE = "../data/real/replication_data/eccv_18_annotation_files/trans_test_annotations.json"

IMAGE_DIR = "../data/real/eccv_18_all_images_sm/eccv_18_all_images_sm/"  # Directory containing the images
# OUTPUT_DIR = "../data/real/replication_data/sorted_images"
# OUTPUT_DIR = "../data/real/replication_data/sorted_images_cis_val"  # Output directory for sorted images
# OUTPUT_DIR = "../data/real/replication_data/sorted_images_cis_test"
# OUTPUT_DIR = "../data/real/replication_data/sorted_images_trans_val"
OUTPUT_DIR = "../data/real/replication_data/sorted_images_trans_test"

LABEL_MAP_FILE = "label_map.txt"

# Create output directory
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Load JSON data
with open(JSON_FILE, "r") as f:
    data = json.load(f)

# Create a category mapping
category_map = {cat["id"]: cat["name"] for cat in data["categories"]}

# Create directories for each category
for category in category_map.values():
    os.makedirs(os.path.join(OUTPUT_DIR, category), exist_ok=True)

# Process images
label_map = []
for annotation in data.get("annotations", []):
    image_id = annotation["image_id"]
    category_id = annotation["category_id"]
    bbox = annotation.get("bbox", [])
    
    category_name = category_map.get(category_id, "unknown")
    image_path = os.path.join(IMAGE_DIR, image_id + ".jpg")  # Assuming .jpg extension
    output_path = os.path.join(OUTPUT_DIR, category_name, image_id + ".jpg")
    
    # Copy and crop image if it exists
    if os.path.exists(image_path):
        with Image.open(image_path) as img:
            if bbox:
                #print(bbox)
                x, y, w, h = map(int, bbox)
                # print(x, y, w, h)
                # print(image_path)

                # scale as images have been downsized
                scaled_x = 1024 / 2048
                scaled_y = 747 / 1498
                x = int(x * scaled_x)
                y = int(y * scaled_y)
                w = int(w * scaled_x)
                h = int(h * scaled_y)


                # fig, ax = plt.subplots(1)
                # ax.imshow(img)
                # rect = patches.Rectangle((x, y), w, h, linewidth=2, edgecolor='r', facecolor='none')
                # ax.add_patch(rect)
                # plt.show()

                img = img.crop((x, y, x + w, y + h))
            img.save(output_path)
    
    label_map.append(f"{category_name}/{image_id}.jpg {category_name}")

# Write label map file
with open(os.path.join(OUTPUT_DIR, LABEL_MAP_FILE), "w") as f:
    f.write("\n".join(label_map))

print("Processing complete. Images sorted and cropped.")