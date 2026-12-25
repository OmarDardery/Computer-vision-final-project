"""The whole project, one function per stage. Every image is RGB uint8.

find_corners -> flatten_photo -> find_scratches -> restore -> colorize -> (sharpen)
"""
import os
import sys

import cv2
import numpy as np
import torch
from skimage import color
from torch.jit._serialization import load as jit_load  # torch 2.16 hid torch.jit.load

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)  # flatten.py is in the main folder

from colorizers.eccv16 import eccv16
from flatten import detect, flatten
from models import AttentionUNet, SimpleSRCNN

MAX_SIDE = 1024  # longest side of the flattened photo, bigger is slower


def load_weights(model, name):
    model.load_state_dict(torch.load(f"{ROOT}/{name}", map_location="cpu", weights_only=True))
    return model.float().eval()


mask_model = load_weights(AttentionUNet(), "best_attention_unet.pt")
color_model = load_weights(eccv16(pretrained=False), "best_colorization_model.pth")
sharp_model = load_weights(SimpleSRCNN(), "my_simple_srcnn.pth")

lama = jit_load(os.environ.get("LAMA_MODEL", os.path.expanduser("~/big-lama-half.pt")), map_location="cpu").eval()
for numbers in lama.parameters():
    numbers.data = numbers.data.float()  # stored in 16 bits, runs in 32


def to_tensor(img):
    return torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0).float() / 255.0


def to_image(tensor):
    img = tensor.squeeze(0).clamp(0, 1).permute(1, 2, 0).numpy()
    return (img * 255).round().astype(np.uint8)


def find_corners(img):
    """The photo's 4 corners (TL, TR, BR, BL), or None if they can't be right."""
    scale = 640 / img.shape[1]  # detect() did best at 640 px wide on 36 real phone photos
    small = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    _, corners = detect(cv2.cvtColor(small, cv2.COLOR_RGB2BGR))
    if corners is not None:
        corners = corners / np.float32(scale)
    if corners is None or not good_corners(corners):
        return None
    if cv2.contourArea(corners) < 0.05 * img.shape[0] * img.shape[1]:  # too small to be the photo
        return None
    return corners


def good_corners(corners):
    """True if the 4 points make a proper four-sided shape."""
    sides = np.linalg.norm(corners - np.roll(corners, -1, axis=0), axis=1)
    return bool(cv2.isContourConvex(corners) and sides.min() >= 20)


def flatten_photo(img, corners):
    """flatten() gives a square, so stretch it back to the photo's own shape."""
    tl, tr, br, bl = corners
    w = max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl))
    h = max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr))
    scale = min(1, MAX_SIDE / max(w, h))
    w, h = [max(64, int(side * scale) // 8 * 8) for side in (w, h)]  # LaMa needs multiples of 8
    square = flatten(img, corners, side=max(w, h))
    return cv2.resize(square, (w, h), interpolation=cv2.INTER_AREA)


@torch.no_grad()  # using the model, not training it
def find_scratches(img):
    """White where the photo is damaged. The model was trained on thin scratches,
    so it also looks at a half-size copy, where a wide tear looks thin."""
    h, w = img.shape[:2]
    damaged = np.zeros((h, w), np.float32)
    for side in (512, 256):
        small = cv2.resize(img, (side, side), interpolation=cv2.INTER_AREA)
        found = torch.sigmoid(mask_model(to_tensor(small)))[0, 0].numpy()
        damaged = np.maximum(damaged, cv2.resize(found, (w, h), interpolation=cv2.INTER_LINEAR))
    return (damaged > 0.5).astype(np.uint8) * 255


@torch.no_grad()  # using the model, not training it
def restore(img, mask):
    """Fill the white parts of the mask with Big LaMa."""
    if not mask.any():
        return img
    holes = torch.from_numpy((mask > 0).astype(np.float32))[None, None]
    return to_image(lama(to_tensor(img), holes))


@torch.no_grad()  # using the model, not training it
def colorize(img):
    """Keep the photo's lightness (L) and predict its colours (a, b)."""
    small = cv2.resize(img, (256, 256), interpolation=cv2.INTER_AREA)
    lightness = color.rgb2lab(img)[:, :, 0]
    small_lightness = torch.Tensor(color.rgb2lab(small)[:, :, 0])[None, None]
    ab = color_model(small_lightness)[0].permute(1, 2, 0).numpy()
    ab = cv2.resize(ab, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_LINEAR)
    rgb = color.lab2rgb(np.dstack([lightness, ab]))
    return (np.clip(rgb, 0, 1) * 255).round().astype(np.uint8)


@torch.no_grad()  # using the model, not training it
def sharpen(img):
    """For blurry photos only: it over-sharpens ones that are already sharp."""
    return to_image(sharp_model(to_tensor(img)))
