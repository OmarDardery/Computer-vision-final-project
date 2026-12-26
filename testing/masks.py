"""Draws the dataset's mask next to our two mask models on three test photos. Run it like evaluate.py."""
import sys

import matplotlib.pyplot as plt
import torch

sys.path.insert(0, "app")
import pipeline
from models import AttentionUNet
from scenes import read

first = AttentionUNet()
first.load_state_dict(torch.load("weights/best_attention_unet.pt", map_location="cpu", weights_only=True))
models = {"First model": first.eval(), "Fine-tuned model (used)": pipeline.mask_model}

fig, axes = plt.subplots(3, 4, figsize=(11, 8.7))
for row, i in zip(axes, (161, 140, 196)):  # two good cases and a failure from examples.py
    pictures = {"Damaged photo": read("damaged", i), "Dataset mask": read("masks", i)}
    for name, model in models.items():
        pipeline.mask_model = model  # both go through the same step as on the site
        pictures[name] = pipeline.find_scratches(pictures["Damaged photo"])
    for ax, (title, img) in zip(row, pictures.items()):
        ax.imshow(img, cmap="gray"); ax.set_title(title, fontsize=10); ax.set(xticks=[], yticks=[])
plt.tight_layout(); plt.savefig("results/masks_compare.png", dpi=130)
