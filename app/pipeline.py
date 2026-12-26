"""The whole project, one function per stage. Every image is RGB uint8.

find_corners -> flatten_photo -> find_scratches -> restore -> colorize -> (sharpen)
"""
import os
import sys

import cv2
import numpy as np
import torch
from PIL import Image
from skimage import color
from torch.jit._serialization import load as jit_load  # torch 2.16 hid torch.jit.load

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)  # flatten.py is in the main folder

from colorizers.eccv16 import eccv16
from flatten import detect, flatten
from models import AttentionUNet, SimpleSRCNN

MAX_SIDE = 1024  # longest side of the flattened photo, bigger is slower


def load_weights(model, name):
    model.load_state_dict(torch.load(f"{ROOT}/weights/{name}", map_location="cpu", weights_only=True))
    return model.float().eval()


mask_model = load_weights(AttentionUNet(), "finetuned_attention_unet.pt")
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
    scale = min(1, 2 * MAX_SIDE / max(img.shape[:2]))
    if scale < 1:  # shrink big photos smoothly first
        old = np.array(img.shape[1::-1])
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        corners = np.float32(corners * (np.array(img.shape[1::-1]) - 1) / (old - 1))  # last pixel stays last
    tl, tr, br, bl = corners
    w = max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl)) + 1  # pixels 0 to 511 are 512 pixels
    h = max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr)) + 1
    square = flatten(img, corners, side=int(min(2 * MAX_SIDE, round(max(w, h)))))
    scale = min(1, MAX_SIDE / max(w, h))
    w, h = [max(64, round(side * scale)) for side in (w, h)]
    return cv2.resize(square, (w, h), interpolation=cv2.INTER_AREA)


@torch.no_grad()  # using the model, not training it
def predict_mask(img, side):
    """Same steps as masking.ipynb."""
    small = cv2.resize(img, (side, side), interpolation=cv2.INTER_AREA)
    pred = (torch.sigmoid(mask_model(to_tensor(small))) > 0.5).float().squeeze().numpy()
    return cv2.resize(pred, (512, 512), interpolation=cv2.INTER_LINEAR) > 0.5


def find_scratches(img):
    """White where the photo is damaged. The model was trained on thin scratches, so wide
    tears come from a half-size copy, where they look thin. Opening keeps only the wide parts."""
    mask = predict_mask(img, 512).astype(np.uint8) * 255
    tears = predict_mask(img, 256).astype(np.uint8) * 255
    tears = cv2.morphologyEx(tears, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (23, 23)))
    mask = cv2.bitwise_or(mask, tears)
    mask = cv2.resize(mask, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_LINEAR)
    return (mask > 127).astype(np.uint8) * 255


def move_mask(mask, dx, dy):
    """Slide the mask right by dx and down by dy pixels, for when it isn't quite on the damage."""
    M = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(mask, M, (mask.shape[1], mask.shape[0]), flags=cv2.INTER_NEAREST)


def restore(img, mask):
    """Grow the mask a little, then fill it. The mask misses the soft edge and shadow of a rip,
    and LaMa would copy that leftover edge back into the gap."""
    size = max(mask.shape) // 50 | 1
    mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size)))
    return fill(img, mask)


@torch.no_grad()  # using the model, not training it
def fill(img, mask):
    """Fill the white parts of the mask with Big LaMa."""
    if not mask.any():
        return img
    h, w = img.shape[:2]
    extra = ((0, -h % 8), (0, -w % 8))  # LaMa needs multiples of 8, so mirror the edges and cut them off after
    img = np.pad(img, (*extra, (0, 0)), mode="symmetric")
    holes = torch.from_numpy((np.pad(mask, extra, mode="symmetric") > 0).astype(np.float32))[None, None]
    return to_image(lama(to_tensor(img), holes))[:h, :w]


@torch.no_grad()  # using the model, not training it
def colorize(img):
    """Keep the photo's lightness (L) and predict its colours (a, b)."""
    small = np.array(Image.fromarray(img).resize((256, 256), resample=Image.BICUBIC))  # as in colorization.ipynb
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
