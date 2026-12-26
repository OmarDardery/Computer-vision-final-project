"""Makes the example and comparison pictures in results/. Run it like evaluate.py."""
import os
import sys

import cv2
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, "app")
import pipeline
from colorizers.eccv16 import eccv16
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

# the same photos through each method: filling on top (zoomed in on the tear), colour below
fig, axes = plt.subplots(3, 5, figsize=(12.5, 8))
for row, (i, part) in zip(axes, ((161, np.s_[60:300, 180:420]), (140, np.s_[200:440, 130:370]))):
    damaged = read("damaged", i)
    mask = pipeline.find_scratches(damaged)
    results = {"Damaged": damaged, "Telea": cv2.inpaint(damaged, mask, 5, cv2.INPAINT_TELEA), "Navier-Stokes": cv2.inpaint(damaged, mask, 9, cv2.INPAINT_NS),
               "Big LaMa (used)": pipeline.restore(damaged, mask), "Clean original": read("pristine", i)}
    for ax, (title, img) in zip(row, results.items()):
        ax.imshow(img[part]); ax.set_title(title, fontsize=10)
clean, fine_tuned = read("pristine", 88), pipeline.color_model
results = {"Grey input": cv2.cvtColor(cv2.cvtColor(clean, cv2.COLOR_RGB2GRAY), cv2.COLOR_GRAY2RGB), "Fine-tuned ECCV16 (used)": pipeline.colorize(clean)}
pipeline.color_model = eccv16(pretrained=True).eval()
results["Original ECCV16"] = pipeline.colorize(clean)
pipeline.color_model = fine_tuned
results["Real colours"] = clean
for ax, (title, img) in zip(axes[2], results.items()):
    ax.imshow(img); ax.set_title(title, fontsize=10)
axes[2, 4].axis("off")
for ax in axes[:, :].flat:
    ax.set(xticks=[], yticks=[])
plt.tight_layout(); plt.savefig("results/comparison.png", dpi=130)
