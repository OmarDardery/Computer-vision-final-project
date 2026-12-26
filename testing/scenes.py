"""The dataset, and test pictures made from its photos, so the right answer is known exactly."""
import os

import cv2
import numpy as np

DATASET = os.environ.get("DATASET")
if DATASET is None:
    import kagglehub
    DATASET = kagglehub.dataset_download("dwctien/openphoto-restore-filtered-inpainting-subset") + "/test"


def read(folder, i):
    return cv2.cvtColor(cv2.imread(f"{DATASET}/{folder}/{i:06d}.png"), cv2.COLOR_BGR2RGB)


def fake_desk(photo, rng):
    """The photo lying on a desk, seen at an angle, and its four true corners."""
    size = 1280
    low, high = rng.integers(130, 380, (2, 4))
    corners = np.float32([[low[0], low[1]], [size - low[2], low[3]], [size - high[0], size - high[1]], [high[2], size - high[3]]])
    desk = np.clip(rng.integers(40, 200, 3) + rng.integers(-15, 15, (size, size, 3)), 0, 255).astype(np.uint8)
    h, w = photo.shape[:2]
    H = cv2.getPerspectiveTransform(np.float32([[0, 0], [w, 0], [w, h], [0, h]]), corners)
    inside = cv2.warpPerspective(np.full((h, w), 255, np.uint8), H, (size, size))
    desk[inside > 0] = cv2.warpPerspective(photo, H, (size, size))[inside > 0]
    return desk, corners


def tear(photo, rng, thickness):
    """The photo with a paper-coloured tear painted on it, and the tear's true mask."""
    h, w = photo.shape[:2]
    angle, steps = rng.uniform(0, np.pi), np.linspace(-1, 1, 40)[:, None]
    along, across = np.array([[np.cos(angle), np.sin(angle)]]), np.array([[-np.sin(angle), np.cos(angle)]])
    wobble = np.cumsum(rng.normal(0, 4, 40))[:, None]
    points = np.array([w, h]) * rng.uniform(0.3, 0.7, 2) + steps * rng.uniform(0.35, 0.6) * w * along + (wobble - wobble.mean()) * across
    line = np.zeros((h, w), np.uint8)
    cv2.polylines(line, [np.int32(points)], False, 255, thickness, cv2.LINE_AA)
    alpha = line[..., None] / 255
    paper = np.array([240, 236, 226]) + rng.normal(0, 5, (h, w, 1))
    return np.clip(photo * (1 - alpha) + paper * alpha, 0, 255).astype(np.uint8), line > 20
