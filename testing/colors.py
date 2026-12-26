"""Which colours does our colorizer get wrong? Splits the errors by the true colour. Run it like evaluate.py."""
import json
import os
import sys
import urllib.request

import cv2
import matplotlib.pyplot as plt
import numpy as np
from skimage import color

sys.path.insert(0, "app")
import pipeline
from colorizers.eccv16 import eccv16
from scenes import read

ROWS = "https://datasets-server.huggingface.co/rows?dataset=joshuachin/openphoto-restore-dataset&config=default&split=train&length=5&offset="
GROUPS = ("grey", "red", "yellow", "green", "blue")


def group(lab):
    """0 near-grey, 1 red and pink, 2 orange to yellow, 3 green, 4 blue and purple, for every pixel."""
    strength = np.hypot(lab[..., 1], lab[..., 2])
    hue = (np.degrees(np.arctan2(lab[..., 2], lab[..., 1])) + 30) % 360  # +30 so that red starts at 0
    return np.where(strength < 10, 0, 1 + np.digitize(hue, (85, 145, 230)))


def training_photos():
    """300 photos spread over the 4500 the colorizer was trained and validated on, downloaded once to output/."""
    for start in range(0, 4500, 75):
        names = [f"output/train_{start + k}.png" for k in range(5)]
        if not all(map(os.path.exists, names)):
            for name, cell in zip(names, json.load(urllib.request.urlopen(ROWS + str(start)))["rows"]):
                urllib.request.urlretrieve(cell["row"]["pristine_image"]["src"], name)
        for name in names:
            yield cv2.resize(cv2.cvtColor(cv2.imread(name), cv2.COLOR_BGR2RGB), (256, 256), interpolation=cv2.INTER_AREA)


os.makedirs("output", exist_ok=True)
models = {"fine-tuned (used)": pipeline.color_model, "original ECCV16": eccv16(pretrained=True).eval()}
photos = [read("pristine", i) for i in range(200)]
true = np.stack([color.rgb2lab(photo) for photo in photos]).astype(np.float32)
groups = group(true)
numbers = {"share of true colours": {"test photos": [(groups == g).mean() for g in range(5)]}}
seen = np.stack([group(color.rgb2lab(photo)) for photo in training_photos()])
numbers["share of true colours"]["training photos (300)"] = [(seen == g).mean() for g in range(5)]
for name, model in models.items():
    pipeline.color_model = model
    lab = np.stack([color.rgb2lab(pipeline.colorize(photo)) for photo in photos]).astype(np.float32)
    error = np.abs(lab[..., 1:] - true[..., 1:]).mean(-1)
    strength, right, guess = np.hypot(lab[..., 1], lab[..., 2]), np.hypot(true[..., 1], true[..., 2]), group(lab)
    numbers[name] = {g: {"error in a and b": error[groups == k].mean(), "true strength": right[groups == k].mean(), "our strength": strength[groups == k].mean(),
                         "comes out as": dict(zip(GROUPS, [(guess[groups == k] == other).mean() for other in range(5)]))}
                     for k, g in enumerate(GROUPS)}
print(json.dumps(numbers, indent=1, default=float))
json.dump(numbers, open("results/colors.json", "w"), indent=2, default=float)

# left: how strong the colours are. Right: which colours the photos have
fig, axes = plt.subplots(1, 2, figsize=(12.5, 3.8))
bars = {"real colours": [numbers["original ECCV16"][g]["true strength"] for g in GROUPS]}
bars.update({name: [numbers[name][g]["our strength"] for g in GROUPS] for name in models})
for ax, values, title in ((axes[0], bars, "Colour strength, by true colour (0 = grey)"), (axes[1], numbers["share of true colours"], "Share of pixels with each true colour")):
    for k, (name, heights) in enumerate(values.items()):
        ax.bar(np.arange(5) + 0.27 * k, heights, 0.25, label=name)
    ax.set_xticks(np.arange(5) + 0.27 * (len(values) - 1) / 2, GROUPS); ax.set_title(title, fontsize=11); ax.legend(); ax.grid(axis="y", alpha=0.3)
axes[0].set_ylim(0, 38)
plt.tight_layout(); plt.savefig("results/colors_chart.png", dpi=130)

# a red and a yellow example
fig, axes = plt.subplots(2, 4, figsize=(12, 6.3))
for row, i in zip(axes, (88, 185)):
    grey = cv2.cvtColor(cv2.cvtColor(photos[i], cv2.COLOR_RGB2GRAY), cv2.COLOR_GRAY2RGB)
    results = {"Grey input": grey}
    for name, model in models.items():
        pipeline.color_model = model
        results[name[0].upper() + name[1:]] = pipeline.colorize(photos[i])
    for ax, (title, img) in zip(row, {**results, "Real colours": photos[i]}.items()):
        ax.imshow(img); ax.set_title(title, fontsize=10); ax.set(xticks=[], yticks=[])
plt.tight_layout(); plt.savefig("results/colors_example.png", dpi=130)
