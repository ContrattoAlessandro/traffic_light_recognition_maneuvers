"""The COCO layout of the training sets."""

from dtsu.coco import annotation_file, write_class_names, write_split
from dtsu.jsonio import read_json


def test_split_layout(tmp_path):
    folder = str(tmp_path)
    frames = [
        {"image": "a.jpg", "size": (200, 100), "boxes": [([10, 20, 30, 60], "red"), ([0, 0, 5, 5], "green")]},
        {"image": "b.jpg", "size": (200, 100), "boxes": []},
    ]
    write_split(folder, "train", frames, ["green", "red"])
    write_class_names(folder, ["green", "red"])
    coco = read_json(annotation_file(folder, "train"))
    assert [im["file_name"] for im in coco["images"]] == [
        "a.jpg",
        "b.jpg",
    ]  # a frame without lights is a training image
    first, second = coco["annotations"]
    assert (first["image_id"], first["category_id"], first["bbox"], first["area"]) == (0, 1, [10, 20, 20, 40], 800)
    assert (second["id"], second["category_id"]) == (1, 0)
    assert [c["name"] for c in coco["categories"]] == read_json(str(tmp_path / "class_names.json")) == ["green", "red"]
