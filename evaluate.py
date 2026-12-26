"""Scores every stage on the first 200 test photos and saves the numbers and figures in results/.

    pip install -r requirements.txt
    LAMA_MODEL=~/big-lama-half.pt python evaluate.py

The photos come from the Kaggle dataset the masking and restoration notebooks use.
Set DATASET to a folder with damaged/, masks/ and pristine/ to use your own copy.
"""
import json
import os
import sys
import time

import cv2
import lpips
import matplotlib.pyplot as plt
import numpy as np
import torch
from skimage import color
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

sys.path.insert(0, "app")
import pipeline
from colorizers.eccv16 import eccv16
from models import AttentionUNet
from scenes import fake_desk, tear

COUNT, FILL_COUNT = 200, 40  # filling is slow without a graphics card, so it uses fewer photos
torch.set_grad_enabled(False)
os.makedirs("results", exist_ok=True)
DATASET = os.environ.get("DATASET")
if DATASET is None:
    import kagglehub
    DATASET = kagglehub.dataset_download("dwctien/openphoto-restore-filtered-inpainting-subset") + "/test"

numbers = {}


def read(folder, i):
    return cv2.cvtColor(cv2.imread(f"{DATASET}/{folder}/{i:06d}.png"), cv2.COLOR_BGR2RGB)


def true_mask(i):
    return cv2.imread(f"{DATASET}/masks/{i:06d}.png", cv2.IMREAD_GRAYSCALE) > 0


def say(name, value):
    numbers[name] = value
    print(name, value, flush=True)


# ---- 1. corners: photos pasted on a desk, so the true corners are known ----
def corner_iou(found, corners, size=1280):
    if found is None:
        return 0.0
    a, b = [cv2.fillPoly(np.zeros((size, size), np.uint8), [np.int32(c)], 1) > 0 for c in (found, corners)]
    return (a & b).sum() / (a | b).sum()


rng = np.random.default_rng(0)
ious = []
for i in range(100):
    desk, corners = fake_desk(read("damaged", i), rng)
    ious.append(corner_iou(pipeline.find_corners(desk), corners))
ious = np.array(ious)
say("corners", {"scenes": 100, "mean_iou": ious.mean(), "over_0.9": (ious > 0.9).mean(), "not_found": (ious == 0).mean()})

# ---- 2. damage mask: first model against the fine-tuned one ----
first = AttentionUNet()
first.load_state_dict(torch.load("best_attention_unet.pt", map_location="cpu", weights_only=True))
unets = {"first": first.eval(), "fine-tuned": pipeline.mask_model}
cuts = np.round(np.arange(0.05, 1, 0.05), 2)
fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
for k, (name, unet) in enumerate(unets.items()):
    counts, per_photo = np.zeros((len(cuts), 4)), []
    for i in range(COUNT):
        prob, true = torch.sigmoid(unet(pipeline.to_tensor(read("damaged", i))))[0, 0].numpy(), true_mask(i)
        for c, cut in enumerate(cuts):
            pred = prob > cut
            tp = (pred & true).sum()
            fp, fn = pred.sum() - tp, true.sum() - tp
            counts[c] += tp, fp, fn, true.size - tp - fp - fn
            if cut == 0.5:
                per_photo.append((2 * tp / max(1, 2 * tp + fp + fn), tp / max(1, tp + fp + fn)))
    precision, recall = counts[:, 0] / (counts[:, 0] + counts[:, 1]), counts[:, 0] / (counts[:, 0] + counts[:, 2])
    tp, fp, fn, tn = counts[list(cuts).index(0.5)]
    say(f"mask {name}", {"photos": COUNT, "tp": tp, "fp": fp, "fn": fn, "tn": tn, "accuracy": (tp + tn) / (tp + fp + fn + tn),
                         "precision": tp / (tp + fp), "recall": tp / (tp + fn), "f1": 2 * tp / (2 * tp + fp + fn),
                         "mean_dice": np.mean(per_photo, 0)[0], "mean_iou": np.mean(per_photo, 0)[1]})
    table = np.array([[tn, fp], [fn, tp]]) / np.array([[tn + fp], [fn + tp]])
    axes[k].imshow(table, cmap="Blues", vmin=0, vmax=1)
    for y in range(2):
        for x in range(2):
            axes[k].text(x, y, f"{table[y, x]:.1%}\n{[[tn, fp], [fn, tp]][y][x] / 1e6:.2f}M px", ha="center", va="center", color="white" if table[y, x] > 0.5 else "black")
    axes[k].set(title=f"{name} model", xticks=[0, 1], yticks=[0, 1], xticklabels=["clean", "damaged"], yticklabels=["clean", "damaged"], xlabel="predicted", ylabel="true")
    axes[2].plot(recall, precision, marker="o", markersize=3, label=name)
    axes[2].plot(recall[list(cuts).index(0.5)], precision[list(cuts).index(0.5)], "k*", markersize=11)
axes[2].set(title="Precision and recall per cut-off (star = 0.5)", xlabel="recall", ylabel="precision", xlim=(0, 1), ylim=(0, 1))
axes[2].legend(); axes[2].grid(alpha=0.3)
plt.tight_layout(); plt.savefig("results/mask_confusion_and_curve.png", dpi=150); plt.close()


# ---- 3. painted tears: here the true mask is exact ----
tuned, rows = pipeline.mask_model, {}
for size, thickness in {"thin": 3, "medium": 9, "wide": 25}.items():
    found = {"first, notebook": [], "first, site": [], "fine-tuned, notebook": [], "fine-tuned, site": []}
    for i in range(60):
        torn, true = tear(read("pristine", i), np.random.default_rng(i), thickness)
        for name, unet in (("first", first), ("fine-tuned", tuned)):
            pipeline.mask_model = unet
            found[f"{name}, notebook"].append((pipeline.predict_mask(torn, 512) & true).sum() / true.sum())
            found[f"{name}, site"].append(((pipeline.find_scratches(torn) > 0) & true).sum() / true.sum())
    rows[size] = {name: np.mean(v) for name, v in found.items()}
pipeline.mask_model = tuned
say("tears found (60 photos each)", rows)

# ---- 4. fill: matched to the clean photo's brightness first, like restoration.ipynb ----
perceptual = lpips.LPIPS(net="alex", spatial=True, pretrained=False, verbose=False)
# lpips saved its weights in an old format that new versions of torch only open with weights_only=False
perceptual.load_state_dict(torch.load(f"{os.path.dirname(lpips.__file__)}/weights/v0.1/alex.pth", map_location="cpu", weights_only=False), strict=False)


def fill_scores(result, damaged, mask, clean):
    outside = (~mask).astype(np.uint8)
    d_mean, d_std = cv2.meanStdDev(damaged, mask=outside)
    c_mean, c_std = cv2.meanStdDev(clean, mask=outside)
    result = np.clip((result - d_mean.T) / d_std.T * c_std.T + c_mean.T, 0, 255).astype(np.uint8)
    a, b = [torch.from_numpy(x).permute(2, 0, 1)[None].float() / 127.5 - 1 for x in (result, clean)]
    return (perceptual(a, b)[0, 0].numpy()[mask].mean(), np.abs(result.astype(float) - clean)[mask].mean(),
            structural_similarity(result, clean, channel_axis=2))


scores = {name: [] for name in ("nothing done", "Telea, true mask", "Navier-Stokes, true mask", "Big LaMa, true mask", "Big LaMa, our mask")}
for i in range(FILL_COUNT):
    damaged, clean, mask = read("damaged", i), read("pristine", i), true_mask(i)
    m = mask.astype(np.uint8) * 255
    for name, result in zip(scores, (damaged, cv2.inpaint(damaged, m, 5, cv2.INPAINT_TELEA), cv2.inpaint(damaged, m, 9, cv2.INPAINT_NS),
                                     pipeline.restore(damaged, m), pipeline.restore(damaged, pipeline.find_scratches(damaged)))):
        scores[name].append(fill_scores(result, damaged, mask, clean))
say(f"fill ({FILL_COUNT} photos)", {n: dict(zip(("lpips_in_mask", "error_in_mask", "ssim"), np.mean(v, 0))) for n, v in scores.items()})

# ---- 5. colours and 6. sharpening, both from clean photos ----
original, tuned_colors = eccv16(pretrained=True).eval(), pipeline.color_model
colors, sharp = {"left grey": [], "original ECCV16": [], "fine-tuned ECCV16": [], "clean photo": []}, {"nearest": [], "bicubic": [], "bicubic + unsharp": [], "SimpleSRCNN": [], "already sharp photo, SimpleSRCNN": []}
for i in range(COUNT):
    clean = read("pristine", i)
    true = color.rgb2lab(clean)[:, :, 1:]
    results = {"left grey": np.zeros_like(true), "clean photo": true}
    for name, net in (("original ECCV16", original), ("fine-tuned ECCV16", tuned_colors)):
        pipeline.color_model = net
        results[name] = color.rgb2lab(pipeline.colorize(clean))[:, :, 1:]
    for name, ab in results.items():  # error, and how strong the colours are (0 = grey)
        colors[name].append((np.abs(ab - true).mean(), np.linalg.norm(ab, axis=2).mean()))
    small = cv2.resize(cv2.GaussianBlur(clean, (5, 5), sigmaX=1.0), (128, 128), interpolation=cv2.INTER_AREA)
    bicubic = cv2.resize(small, (512, 512), interpolation=cv2.INTER_CUBIC)
    unsharp = cv2.addWeighted(bicubic, 2.0, cv2.GaussianBlur(bicubic, (5, 5), sigmaX=1.5), -1.0, 0)
    for name, img in zip(sharp, (cv2.resize(small, (512, 512), interpolation=cv2.INTER_NEAREST), bicubic, unsharp, pipeline.sharpen(bicubic), pipeline.sharpen(clean))):
        sharp[name].append(peak_signal_noise_ratio(clean, img))
say("colour (200 photos)", {n: dict(zip(("error_in_a_and_b", "colour_strength"), np.mean(v, 0))) for n, v in colors.items()})
say("sharpen PSNR", {name: np.mean(v) for name, v in sharp.items()})

# ---- speed ----
photo, times = read("damaged", 0), {}
for name, stage in (("mask", pipeline.find_scratches), ("fill", lambda p: pipeline.restore(p, pipeline.find_scratches(p))), ("colorize", pipeline.colorize), ("sharpen", pipeline.sharpen)):
    stage(photo)
    start = time.time(); stage(photo); times[name] = time.time() - start
times["fill"] -= times["mask"]
say("seconds per 512x512 photo", {"threads": torch.get_num_threads(), **times})

json.dump(numbers, open("results/numbers.json", "w"), indent=2, default=float)
