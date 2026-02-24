import os
import json
from PIL import Image

import matplotlib.pyplot as plt
import matplotlib.patches as patches

from tqdm import tqdm
import time

start_time = time.time()
# Define paths
splits_file = "../data/cct_all/CaltechCameraTrapsSplits_v0.json"  # Change to your JSON file path
# splits_file = "../data/trans_plus_test_proxy.json"
# bbox_file = "../data/cct_all/caltech_bboxes_20200316.json"
bbox_file = "../data/cct_all/coco_style_bboxes.json"
# bbox_file = "../data/cct_all/caltech-camera-traps_mdv5a.0.0_results.filtered_rde_0.150_0.850_10_0.300.json" # why they changed the formatting I don't know, very annoying
images_file = "../data/cct_all/caltech_images_20210113.json"


IMAGE_DIR = "../data/cct_all/cct_images/"  # Directory containing the images
# OUTPUT_DIR = "../data/real/replication_data/sorted_images"
# OUTPUT_DIR = "../data/real/replication_data/sorted_images_cis_val"  # Output directory for sorted images
# OUTPUT_DIR = "../data/real/replication_data/sorted_images_cis_test"
# OUTPUT_DIR = "../data/real/replication_data/sorted_images_trans_val"
# OUTPUT_DIR = "../data/cct_all/processed/trans_plus_test/"
OUTPUT_DIR = "../data/cct_all/processed/all_cct_processed/"

# Create output directory
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Load JSON data
with open(images_file, "r") as f:
    images_data = json.load(f)
with open(splits_file, "r") as f:
    splits_data = json.load(f)
with open(bbox_file, "r") as f:
    bbox_data = json.load(f)

# Create a category mapping
category_map = {cat["id"]: cat["name"] for cat in images_data["categories"]}
# print(category_map)
# Create a train / val map for locations
# this wont work as its splits: {train: [locations], val: [locations], eccv_train : [locations], eccv_val : [locations]}?
# split_map = {split["location"]: split["split"] for split in splits_data["splits"]}
split_map = {split: splits_data["splits"][split] for split in splits_data["splits"]}
inv_map = {v: k for k, values in split_map.items() for v in values}
# print(inv_map)
# print(split_map)

# Create directories for each of train, val and eccv_train, eccv_val
# within each of these directories, create directories for each category
for split in split_map.keys():
    for category in category_map.values():
        os.makedirs(os.path.join(OUTPUT_DIR, split, category), exist_ok=True)

# Map image_id to bbox for speed? 
# ok actually going to do this twice, once for those we have bboxes for and once for those we dont
# Precompute a dictionary mapping ID to the image dictionary
image_lookup = {img["id"]: img for img in images_data["images"]}
img_category_lookup = {img["image_id"]: img for img in images_data["annotations"]}
annotations = bbox_data.get("annotations", [])
# annotations = bbox_data.get("images", [])
# AAAAAAHHHHH category_id needs to come from the images_file json, not the bbox one (as those are all 1 for animal....)
for annotation in tqdm(annotations, desc="Processing Images", unit=" image"):
    image_id = annotation["image_id"]
    # image_id = annotation["file"]
    image_categoty_info = img_category_lookup.get(image_id, {})
    category_id = image_categoty_info.get("category_id", "unknown")
    # category_id = annotation["category_id"]
    # print(image_categoty_info)
    # category_id = annotation["detections"]["category"]
    bbox = annotation.get("bbox", [])
    # have to get location from the images key
    image = image_lookup.get(image_id, {})
    # print(image)
    location_for_split = image.get("location", "unknown")
    # location_for_split = annotation.get("location", "unknown")
    
    category_name = category_map.get(category_id, "unknown")
    # print(category_name)
    image_path = os.path.join(IMAGE_DIR, image_id + ".jpg")  # Assuming .jpg extension
    # get the split for this image
    split = inv_map.get(location_for_split, "unknown")
    # print(split)
    if split == "unknown":
        continue
    output_path = os.path.join(OUTPUT_DIR, split, category_name, image_id + ".jpg")

    # Copy and crop image if it exists
    if os.path.exists(image_path):
        with Image.open(image_path) as img:
            if bbox:
                #print(bbox)
                x, y, w, h = map(int, bbox)
                # print(x, y, w, h)
                # print(image_path)

                # scale as images have been downsized
                # scaled_x = 1024 / 2048
                # scaled_y = 747 / 1498
                # x = int(x * scaled_x)
                # y = int(y * scaled_y)
                # w = int(w * scaled_x)
                # h = int(h * scaled_y)


                # fig, ax = plt.subplots(1)
                # ax.imshow(img)
                # rect = patches.Rectangle((x, y), w, h, linewidth=2, edgecolor='r', facecolor='none')
                # ax.add_patch(rect)
                # plt.show()

                img = img.crop((x, y, x + w, y + h))
            img.save(output_path)

print("Processing complete. Images sorted and cropped.") 
end_time = time.time()
print("Fast method time:", end_time - start_time)