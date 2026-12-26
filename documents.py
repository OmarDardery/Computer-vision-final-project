"""Does the pipeline work on documents? Compares clean text pages with clean photos. Run it like evaluate.py."""
import json
import os
import sys

import cv2
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, "app")
import pipeline
from scenes import tear

DATASET = os.environ.get("DATASET")
if DATASET is None:
    import kagglehub
    DATASET = kagglehub.dataset_download("dwctien/openphoto-restore-filtered-inpainting-subset") + "/test"
FONTS = matplotlib.get_data_path() + "/fonts/ttf/"
WORDS = ("the photo was found in an old box and shows a family standing near the sea on a warm day in summer while "
         "children play and a small boat waits by the shore until evening").split()


def page(seed):
    """A clean page of random words on yellowed paper, so a white tear is easy to see."""
    rng = np.random.default_rng(seed)
    size = int(rng.integers(14, 27))
    font = ImageFont.truetype(FONTS + ["DejaVuSans.ttf", "DejaVuSerif.ttf", "DejaVuSansMono.ttf"][seed % 3], size)
    img = Image.new("RGB", (512, 512), (196, 178, 140))
    draw = ImageDraw.Draw(img)
    for y in range(30, 480 - size, int(size * 1.5)):
        line = ""
        while draw.textlength(line + " mmmmmm", font=font) < 450:
            line += str(rng.choice(WORDS)) + " "
        draw.text((30, y), line, font=font, fill=(35, 35, 40))
    return np.array(img)


def photo(i):
    return cv2.cvtColor(cv2.imread(f"{DATASET}/pristine/{i:06d}.png"), cv2.COLOR_BGR2RGB)


numbers = {}
for name, make in (("photos", photo), ("text pages", page)):
    wrong, found, error, letters = [], [], [], []
    for i in range(30):
        clean = make(i)
        wrong.append((pipeline.find_scratches(clean) > 0).mean())  # nothing is damaged, so all of this is wrong
        torn, true = tear(clean, np.random.default_rng(i), 9)
        mask = pipeline.find_scratches(torn)
        found.append(((mask > 0) & true).sum() / true.sum())
        filled = pipeline.restore(torn, true.astype(np.uint8) * 255)  # with a perfect mask
        error.append(np.abs(filled.astype(float) - clean)[true].mean())
        ink = true & (clean.max(2) < 110)
        letters.append((filled.max(2)[ink] < 110).mean() if ink.any() else np.nan)
    numbers[name] = {"clean area marked as damage": np.mean(wrong), "tear found": np.mean(found), "error inside the tear, perfect mask": np.mean(error)}
    if name == "text pages":
        numbers[name]["ink under the tear brought back, perfect mask"] = np.nanmean(letters)
    print(name, numbers[name], np.round(found, 2), flush=True)
json.dump(numbers, open("results/documents.json", "w"), indent=2, default=float)

fig, axes = plt.subplots(2, 4, figsize=(12, 6.3))
for row, make, i in zip(axes, (photo, page), (5, 4)):
    torn, true = tear(make(i), np.random.default_rng(i), 9)
    mask = pipeline.find_scratches(torn)
    perfect = pipeline.restore(torn, true.astype(np.uint8) * 255)
    for ax, title, img in zip(row, ("Torn", "Our mask", "Filled with our mask", "Filled with a perfect mask"), (torn, mask, pipeline.restore(torn, mask), perfect)):
        ax.imshow(img, cmap="gray"); ax.set_title(title, fontsize=10); ax.set(xticks=[], yticks=[])
plt.tight_layout(); plt.savefig("results/documents.png", dpi=130)
