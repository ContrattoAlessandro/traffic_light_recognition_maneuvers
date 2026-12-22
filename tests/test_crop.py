"""Window choice and merging of the crop pass (dtsu.crop)."""

import torch

from dtsu.crop import choose_window, inside_window, merge


def test_choose_window_holds_the_small_lights_and_ignores_big_ones():
    small = [
        [600 + 10 * k, 300, 606 + 10 * k, 315] for k in range(20)
    ]  # 15 px tall, around x 0.3, y 0.3 of 2048 x 1024
    big = [[1900, 900, 1950, 990]] * 50  # 90 px tall: not counted
    w, share, n = choose_window(small + big, (2048, 1024))
    assert n == 20 and share == 1.0
    x0, y0, x1, y1 = w
    assert abs((x1 - x0) - 0.5) < 1e-6 and abs((y1 - y0) - 0.5) < 1e-6
    assert x0 <= 600 / 2048 and x1 >= 796 / 2048 and y0 <= 300 / 1024 and y1 >= 315 / 1024


def dets(boxes, scores):
    n = len(boxes)
    return {
        "score": torch.tensor(scores),
        "picto": torch.zeros(n, dtype=torch.long),
        "color": torch.zeros(n, dtype=torch.long),
        "junction": torch.ones(n),
        "box": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
    }


def test_inside_window_drops_boxes_cut_by_an_inner_edge_only():
    window = (0.25, 0.0, 0.75, 0.5)  # touches the top image border
    d = dets(
        [
            [0.5, 0.2, 0.02, 0.04],  # well inside
            [0.251, 0.2, 0.02, 0.04],  # cut by the left edge
            [0.5, 0.49, 0.02, 0.04],  # cut by the bottom edge
            [0.5, 0.01, 0.02, 0.02],
        ],  # at the top: the image border, kept
        [0.9, 0.9, 0.9, 0.9],
    )
    assert inside_window(d, window).tolist() == [True, False, False, True]


def test_merge_appends_the_crop_detections_kept():
    full = dets([[0.1, 0.1, 0.05, 0.1]], [0.8])
    crop = dets([[0.5, 0.2, 0.02, 0.04], [0.251, 0.2, 0.02, 0.04]], [0.9, 0.7])
    m = merge(full, crop, (0.25, 0.0, 0.75, 0.5))
    assert m["score"].tolist() == [0.800000011920929, 0.8999999761581421]
    assert set(m) == set(full)


def test_merge_add_keeps_the_full_pass_lights_and_adds_only_new_ones():
    full = dets([[0.5, 0.2, 0.02, 0.04], [0.1, 0.1, 0.05, 0.1]], [0.6, 0.2])  # the second is below the threshold
    crop = dets(
        [
            [0.501, 0.201, 0.02, 0.04],  # the same light as the full pass: dropped
            [0.6, 0.3, 0.01, 0.02],  # new: added
            [0.65, 0.3, 0.01, 0.02],
        ],  # new but below the threshold: dropped
        [0.9, 0.8, 0.3],
    )
    m = merge(full, crop, (0.25, 0.0, 0.75, 0.5), mode="add", thr=0.35)
    assert m["score"].tolist() == [0.6000000238418579, 0.20000000298023224, 0.800000011920929]
