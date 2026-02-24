import json
from PIL import Image
import argparse
import os
from collections import defaultdict

from tqdm import tqdm

def crop_images_from_json(json_file_path):
    """
    Reads a JSON file with bbox information and crops images accordingly.

    Args:
    json_file_path (str): Path to the JSON file containing bbox data.

    The JSON file should have a format like:
    {
        "annotations": [
            {
                "img_id": "image_path",
                "bbox": [[x, y, width, height], ...],
                "category": [...],
                "confidence": [...]
            },
            ...
        ],
        "categories": {...},
        "annotations_1": [
            {
                "img_id": "image_path",
                "bbox": [[x, y, width, height], ...],
                "category": [...],
                "confidence": [...]
            },
            ...
        ],
        ...
    }
    """
    # print(args.in_place)
    # Read JSON file
    with open(json_file_path, 'r') as file:
        data = json.load(file)

    if args.is_lila_md_results:
        # need to prompt for where to look for files?
        # use args.top_level_dir
        # make a hash map of all files in dir/subdir/file structure
        # then lookup against that
        # not sure what to do about same file names as of yet, but might not need to deal with that we shall see
        filename_lookup_dict = defaultdict(list)
        for root, dirs, files in os.walk(args.top_level_dir):
            for file in files:
                filename_lookup_dict[file].append(os.path.join(root, file))
        for key in data:
            if key.startswith('images'):
                annotations = data[key]
                for annotation in tqdm(annotations):
                    image_name = annotation["file"]
                    if args.dataset == 'nacti':
                        image_name = os.path.basename(image_name).split('\\')[-1]
                    elif args.dataset == 'idaho':
                        image_name = os.path.basename(image_name).split('/')[-1]
                    detections = annotation.get("detections", [])
                    bboxes = []
                    if len(detections) > 1:
                        #print("Multiple bboxes found...")
                        bbox_list = []
                        confidence_list = []
                        for detections in annotation["detections"]:
                            bbox_list.append(detections["bbox"])
                            confidence_list.append(detections["conf"])
                        max_confidence_idx = confidence_list.index(max(confidence_list))
                        bbox = bbox_list[max_confidence_idx]
                        bboxes.append(bbox)
                    else:
                        #print("branch single detection")
                        for detection in detections:
                            bbox = detection.get("bbox", [])
                            bboxes.append(bbox)
                        # confidence_scores = detections.get("confidence")
                    # lookup the path in dict
                    image_path = filename_lookup_dict.get(image_name)
                    # ah yes now have to handle the images we don't have paths for because they aren't downloaded...
                    if not image_path:
                        continue
                    if len(image_path) > 1:
                        print(f"More than one file matches this name: {image_name} \
                              \n {image_path} \n Skippng...")
                        continue
                    else:
                        if type(image_path) == list:
                            image_path = image_path[0]
                        try:
                            with Image.open(image_path) as img:
                                # Crop for each bbox
                                img_w, img_h = img.size
                                # print(bboxes)
                                if len(bboxes) == 0:
                                    print(f"No bbox for {image_path}")
                                    continue
                                else:
                                    x, y, w, h = bboxes[0]
                                    left   = x * img_w
                                    top    = y * img_h
                                    right  = (x + w) * img_w
                                    bottom = (y + h) * img_h
                                    bboxes = [left, top, right, bottom]
                                    if args.in_place:
                                        # print('doing in place')
                                        if not os.path.exists(f"{image_path.rsplit('/', 1)[0]}/crops/{os.path.splitext(os.path.basename(image_path))[0]}"):
                                            os.makedirs(f"{image_path.rsplit('/', 1)[0]}/crops/{os.path.splitext(os.path.basename(image_path))[0]}/")
                                        cropped_img = img.crop((bboxes[0], bboxes[1], bboxes[2], bboxes[3]))
                                        cropped_img.save(f"{image_path.rsplit('/', 1)[0]}/crops/{os.path.splitext(os.path.basename(image_path))[0]}/cropped_{os.path.splitext(os.path.basename(image_path))[0]}.jpg")
                                        # cropped_img.save(f"{image_path.rsplit('/', 1)[0]}/crops/{os.path.splitext(os.path.basename(image_path))[0]}/{os.path.splitext(os.path.basename(image_path))[0]}.jpg")
                                    else:
                                        # set up a new dir at the same level as the top dir called 'crops'
                                        # print(f"{image_path.rsplit('/', 2)[0]}")
                                        # print(f"{image_path.rsplit('/', 5)[4]}")
                                        if not os.path.exists(f"{image_path.rsplit('/', 2)[0]}/crops/{image_path.rsplit('/', 5)[4]}"):
                                            os.makedirs(f"{image_path.rsplit('/', 2)[0]}/crops/{image_path.rsplit('/', 5)[4]}")
                                        try:
                                            cropped_img = img.crop((bboxes[0], bboxes[1], bboxes[2], bboxes[3]))
                                        except OSError:
                                            print(f"{OSError.strerror}, file {OSError.filename}")
                                        # cropped_img.save(f"{image_path.rsplit('/', 2)[0]}/crops/{image_path.rsplit('/', 5)[4]}/cropped_{os.path.splitext(os.path.basename(image_path))[0]}_{i}.jpg")
                                        cropped_img.save(f"{image_path.rsplit('/', 2)[0]}/crops/{image_path.rsplit('/', 5)[4]}/{os.path.splitext(os.path.basename(image_path))[0]}.jpg")
                        except OSError:
                            print(OSError)
                        

    else:
        # Process each annotations list
        for key in data:
            if key.startswith('annotations'):
                annotations = data[key]
                for annotation in tqdm(annotations):
                    image_path = annotation["img_id"]
                    bboxes = annotation["bbox"]
                    confidence_scores = annotation["confidence"]

                    # take only the bbox with the highest confidence score for each image
                    if len(confidence_scores) > 1:
                        # print(confidence_scores)
                        max_confidence_idx = confidence_scores.index(max(confidence_scores))
                        bboxes = [bboxes[max_confidence_idx]]

                    with Image.open(image_path) as img:
                        # Crop for each bbox
                        for i, bbox in enumerate(bboxes):
                            # ensure the crops dir exists in each subdir 
                            # should really add an option to save within dirs or to make a new dir structure 
                            if args.in_place:
                                # print('doing in place')
                                if not os.path.exists(f"{image_path.rsplit('/', 1)[0]}/crops/{os.path.splitext(os.path.basename(image_path))[0]}"):
                                    os.makedirs(f"{image_path.rsplit('/', 1)[0]}/crops/{os.path.splitext(os.path.basename(image_path))[0]}/")
                                cropped_img = img.crop((bbox[0], bbox[1], bbox[2], bbox[3]))
                                cropped_img.save(f"{image_path.rsplit('/', 1)[0]}/crops/{os.path.splitext(os.path.basename(image_path))[0]}/cropped_{os.path.splitext(os.path.basename(image_path))[0]}_{i}.jpg")
                                # cropped_img.save(f"{image_path.rsplit('/', 1)[0]}/crops/{os.path.splitext(os.path.basename(image_path))[0]}/{os.path.splitext(os.path.basename(image_path))[0]}.jpg")
                            else:
                                # set up a new dir at the same level as the top dir called 'crops'
                                # print(f"{image_path.rsplit('/', 2)[0]}")
                                # print(f"{image_path.rsplit('/', 5)[4]}")
                                if not os.path.exists(f"{image_path.rsplit('/', 2)[0]}/crops/{image_path.rsplit('/', 5)[4]}"):
                                    os.makedirs(f"{image_path.rsplit('/', 2)[0]}/crops/{image_path.rsplit('/', 5)[4]}")
                                cropped_img = img.crop((bbox[0], bbox[1], bbox[2], bbox[3]))
                                # cropped_img.save(f"{image_path.rsplit('/', 2)[0]}/crops/{image_path.rsplit('/', 5)[4]}/cropped_{os.path.splitext(os.path.basename(image_path))[0]}_{i}.jpg")
                                cropped_img.save(f"{image_path.rsplit('/', 2)[0]}/crops/{image_path.rsplit('/', 5)[4]}/{os.path.splitext(os.path.basename(image_path))[0]}.jpg")
                            

# set up args
parser = argparse.ArgumentParser()
parser.add_argument('-ij', '--input_json', type=str, required=True, help='Path to the input dir.')
# parser.add_argument('-ii', '--input_image_dir', type=str, required=False, help='Path to the output file.')
parser.add_argument('-ip', '--in_place', type=bool, required=False, help='Save crops in the same directory as the image, or create a new dir structure.', default=False)
parser.add_argument('-l', '--is_lila_md_results', action='store_true', help='Indicates if the input json is lila megadetector results. Json structure differes and images will not be pathed if so, just the file name')
parser.add_argument('-t', '--top_level_dir', type=str, help="Dir where to look for images if the detections are from lila MD results")
parser.add_argument('-ds', '--dataset', type=str)
args = parser.parse_args()
# Example usage
# crop_images_from_json('path_to_json_file.json', 'path_to_image_folder')
crop_images_from_json(args.input_json)
