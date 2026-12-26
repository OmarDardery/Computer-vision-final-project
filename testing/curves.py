"""Draws results/training_curves.png from the outputs recorded in the training notebooks."""
import json
import re

import matplotlib.pyplot as plt


def printed(path):
    cells = json.load(open(f"notebooks/{path}", encoding="utf-8"))["cells"]
    return "\n".join("".join(out.get("text", "")) for cell in cells for out in cell.get("outputs", []))


def numbers(pattern, text):
    return [[float(x) for x in found] if isinstance(found, tuple) else float(found) for found in re.findall(pattern, text)]


mask = numbers(r"Loss: ([\d.]+)/([\d.]+) .*?Dice: ([\d.]+)/([\d.]+)", printed("masking.ipynb"))
text = printed("colorization.ipynb")
train, val = numbers(r"Training loss: +([\d.]+)", text), numbers(r"\nValidation loss: ([\d.]+)", text)
before = numbers(r"Pretrained validation loss: ([\d.]+)", text)[0]
psnr = numbers(r"Train PSNR: ([\d.]+)", printed("Possibly_good(edited).ipynb"))
print(len(mask), len(train), len(val), len(psnr), "epochs found")

fig, axes = plt.subplots(1, 4, figsize=(17, 3.8))
for ax, k, title in ((axes[0], 0, "Mask, first model: BCE + Dice loss"), (axes[1], 2, "Mask, first model: Dice score")):
    ax.plot(range(1, len(mask) + 1), [m[k] for m in mask], label="train")
    ax.plot(range(1, len(mask) + 1), [m[k + 1] for m in mask], label="validation")
    ax.axvline(9, color="grey", linestyle=":", label="kept (epoch 9)")
    ax.set_title(title)
axes[2].plot(range(1, 6), train, label="train")
axes[2].plot(range(1, 6), val, label="validation")
axes[2].axhline(before, color="grey", linestyle="--", label="before fine-tuning")
axes[2].set_title("Colorization: L1 loss on a and b"); axes[2].set_xticks(range(1, 6))
axes[3].plot(range(1, len(psnr) + 1), psnr, label="train")
axes[3].set_title("Sharpening: PSNR (dB)")
for ax in axes:
    ax.set_xlabel("epoch"); ax.grid(alpha=0.3); ax.legend()
plt.tight_layout(); plt.savefig("results/training_curves.png", dpi=150)
