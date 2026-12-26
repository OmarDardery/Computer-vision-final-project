"""Makes results/examples_good.png and results/examples_failures.png. Run it like evaluate.py."""
import os
import sys

import cv2
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, "app")
import pipeline
from scenes import fake_desk

DATASET = os.environ.get("DATASET")
if DATASET is None:
    import kagglehub
    DATASET = kagglehub.dataset_download("dwctien/openphoto-restore-filtered-inpainting-subset") + "/test"
GOOD = {161: "Tear across the cup and arm removed", 88: "Scratch over the dog removed", 140: "Tear across the wave removed",
        72: "Two long scratches removed"}
BAD = {196: "Tear only partly found, so pieces of it stay", 63: "Faint scratches in the sky are missed",
       0: "Blue ice comes out brown"}


def read(folder, i):
    return cv2.cvtColor(cv2.imread(f"{DATASET}/{folder}/{i:06d}.png"), cv2.COLOR_BGR2RGB)


def draw(photos, name):
    fig, axes = plt.subplots(len(photos), 5, figsize=(12.5, 2.75 * len(photos)))
    for row, (i, note) in zip(axes, photos.items()):
        damaged = read("damaged", i)
        mask = pipeline.find_scratches(damaged)
        restored = pipeline.restore(damaged, mask)
        for ax, title, img in zip(row, ("Damaged", "Mask", "Restored", "Colorized", "Clean original"),
                                  (damaged, mask, restored, pipeline.colorize(restored), read("pristine", i))):
            ax.imshow(img, cmap="gray"); ax.set_title(title, fontsize=9); ax.set(xticks=[], yticks=[])
        row[0].set_xlabel(f"Test photo {i}: {note}", fontsize=10, loc="left")
    plt.tight_layout(); plt.savefig(f"results/{name}.png", dpi=130); plt.close()


draw(GOOD, "examples_good")
draw(BAD, "examples_failures")

# corners: the same scenes evaluate.py scores, two where the print is found and two where it isn't
rng, scenes = np.random.default_rng(0), []
for i in range(100):
    desk, corners = fake_desk(read("damaged", i), rng)
    found = pipeline.find_corners(desk)
    error = 9999 if found is None else np.linalg.norm(found - corners, axis=1).max()
    if found is not None:
        scenes.append((error, i, desk, corners, found))
scenes.sort(key=lambda scene: scene[0])
fig, axes = plt.subplots(1, 4, figsize=(12.5, 3.5))
for ax, (error, i, desk, corners, found) in zip(axes, [scenes[0], scenes[len(scenes) // 5], scenes[len(scenes) * 3 // 4], scenes[-1]]):
    cv2.polylines(desk, [np.int32(corners)], True, (0, 255, 0), 8)
    cv2.polylines(desk, [np.int32(found)], True, (255, 0, 0), 8)
    ax.imshow(desk); ax.set(xticks=[], yticks=[]); ax.set_title(f"photo {i}: worst corner off by {error:.0f} px", fontsize=9)
plt.tight_layout(); plt.savefig("results/examples_corners.png", dpi=130)
