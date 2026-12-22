"""Training sets in the COCO layout RF-DETR reads.

A training set is a folder with ``{train,valid}/_annotations.coco.json`` and ``class_names.json``. Images are referenced
by absolute path, not copied.
"""

import os

from .jsonio import write_json


def annotation_file(folder, split):
    return os.path.join(folder, split, "_annotations.coco.json")


def write_split(folder, split, frames, class_names):
    """frames: [{"image": path, "size": (width, height), "boxes": [(xyxy pixel box, class name), ...]}, ...]"""
    index = {name: i for i, name in enumerate(class_names)}
    images, annotations = [], []
    for i, frame in enumerate(frames):
        width, height = frame["size"]
        images.append({"id": i, "file_name": frame["image"], "width": width, "height": height})
        for (x1, y1, x2, y2), name in frame["boxes"]:
            annotations.append(
                {
                    "id": len(annotations),
                    "image_id": i,
                    "category_id": index[name],
                    "bbox": [x1, y1, x2 - x1, y2 - y1],
                    "area": (x2 - x1) * (y2 - y1),
                    "iscrowd": 0,
                }
            )
    categories = [{"id": i, "name": name, "supercategory": "light"} for i, name in enumerate(class_names)]
    write_json(
        annotation_file(folder, split),
        {"images": images, "annotations": annotations, "categories": categories},
        indent=None,
    )


def write_class_names(folder, class_names):
    write_json(os.path.join(folder, "class_names.json"), class_names, indent=0)
