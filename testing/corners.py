"""Compares two ways to find the photo's corners: ours (biggest contour, then Harris) and Omar's idea (Harris first).

Run it like evaluate.py. It uses pictures we made, where the true corners are known, and real phone
video frames (MIDV-500): one sample ID card in 10 clips, 6 frames each. Our 640 px width was chosen on 36 of these 60
frames, which helps the method we use.
"""
import json
import os
import sys
import urllib.request
from itertools import combinations

import cv2
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, "app")
import pipeline
from scenes import fake_desk, read

ROWS = "https://datasets-server.huggingface.co/rows?dataset=Noaman/midv500&config=default&split=validation&length=1&offset="


def harris_first(img):
    """Harris on the edges of the whole picture, then the four corners that cover the biggest area."""
    scale = 640 / img.shape[1]
    small = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    gray = cv2.medianBlur(cv2.cvtColor(small, cv2.COLOR_RGB2GRAY), 21)
    edges = cv2.dilate(cv2.Canny(gray, 0, 80), None, iterations=2)
    d = cv2.cornerHarris(np.float32(edges), 5, 3, 0.04)
    ys, xs = np.nonzero((d == cv2.dilate(d, np.ones((9, 9)))) & (d > 0.05 * d.max()))  # the strongest point of each corner
    if len(xs) < 4:
        return None
    # the biggest shape always uses the outermost corners, so the others can go
    hull = cv2.convexHull(np.float32(np.stack([xs, ys], 1)))[:, 0]
    if len(hull) < 4:
        return None
    hull = hull[np.unique(np.linspace(0, len(hull) - 1, 18).round().astype(int))]
    pts = max((hull[list(four)] for four in combinations(range(len(hull)), 4)), key=cv2.contourArea)
    return in_order(pts, scale, img)


def in_order(pts, scale, img):
    """Order the corners as detect() does, at full size, or None if they can't be right."""
    s, d = pts.sum(1), pts[:, 1] - pts[:, 0]
    corners = np.float32([pts[s.argmin()], pts[d.argmin()], pts[s.argmax()], pts[d.argmax()]]) / np.float32(scale)
    # the same checks as pipeline.find_corners
    if not pipeline.good_corners(corners) or cv2.contourArea(corners) < 0.05 * img.shape[0] * img.shape[1]:
        return None
    return corners


def biggest_shape(img, black_white):
    """For the two earlier tries: Harris on the biggest white shape that black_white() finds."""
    scale = 640 / img.shape[1]
    small = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    shapes, _ = cv2.findContours(black_white(cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not shapes:
        return None
    filled = cv2.drawContours(np.zeros(small.shape[:2], np.uint8), [max(shapes, key=cv2.contourArea)], -1, 255, cv2.FILLED)
    d = cv2.cornerHarris(np.float32(filled), 5, 3, 0.04)
    ys, xs = np.nonzero(d > 0.05 * d.max())
    return in_order(np.float32(np.stack([xs, ys], 1)), scale, img) if len(xs) else None


def white_page(img):
    """Try 1, written again for this test: the page is the biggest bright area (Otsu picks the threshold)."""
    return biggest_shape(img, lambda gray: cv2.threshold(cv2.GaussianBlur(gray, (5, 5), 0), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1])


def sobel(img):
    """Try 2, written again for this test: the biggest outline in the Sobel edges."""
    def edges(gray):
        gray = cv2.GaussianBlur(gray, (5, 5), 0)
        strength = cv2.magnitude(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
        return (strength > 80).astype(np.uint8) * 255
    return biggest_shape(img, edges)


def plain(i, rng):
    desk, corners = fake_desk(read("damaged", i), rng)
    return desk, area(corners, desk)


def faded(i, rng):
    """The left side of the photo fades into the desk's colour, so its edge can't be seen."""
    desk, corners = fake_desk(read("damaged", i), rng)
    ramp = np.tile(np.clip(np.linspace(0, 4, 512), 0, 1), (512, 1))
    H = cv2.getPerspectiveTransform(np.float32([[0, 0], [511, 0], [511, 511], [0, 511]]), corners)
    keep = cv2.warpPerspective(ramp, H, desk.shape[1::-1], borderValue=1)[..., None]
    wood = desk[:60, :60].mean((0, 1)) + rng.integers(-15, 15, desk.shape)
    return np.clip(desk * keep + wood * (1 - keep), 0, 255).astype(np.uint8), area(corners, desk)


def boxes(i, rng):
    """40 coloured boxes lie on the desk around the photo."""
    desk, corners = fake_desk(read("damaged", i), rng)
    inside, photo = area(corners, desk), desk.copy()
    for _ in range(40):
        x, y, w, h = *rng.integers(0, 1200, 2), *rng.integers(30, 160, 2)
        cv2.rectangle(desk, (int(x), int(y)), (int(x + w), int(y + h)), [int(c) for c in rng.integers(0, 255, 3)], -1)
    desk[inside] = photo[inside]
    return desk, inside


def phone(row, _):
    """A real phone frame and the area its page covers, downloaded once to output/."""
    names = [f"output/midv_{row}_{kind}.png" for kind in ("pixel_values", "label")]
    if not all(map(os.path.exists, names)):
        cells = json.load(urllib.request.urlopen(ROWS + str(row)))["rows"][0]["row"]
        for name, kind in zip(names, ("pixel_values", "label")):
            urllib.request.urlretrieve(cells[kind]["src"], name)
    return cv2.cvtColor(cv2.imread(names[0]), cv2.COLOR_BGR2RGB), cv2.imread(names[1], 0) > 0


def area(corners, img):
    if corners is None:
        return np.zeros(img.shape[:2], bool)
    return cv2.fillPoly(np.zeros(img.shape[:2], np.uint8), [np.int32(corners)], 1) > 0


os.makedirs("output", exist_ok=True)
methods = {"contour first (used)": pipeline.find_corners, "Harris first": harris_first}
tests = {"plain desk": (plain, range(100)), "one side faded": (faded, range(100)), "40 boxes on the desk": (boxes, range(100)),
         "real phone frames": (phone, range(60))}
numbers, pictures = {}, {}
for test, (make, items) in tests.items():
    rng, overlaps = np.random.default_rng(0), {name: [] for name in methods}
    for i in items:
        img, true = make(i, rng)
        for name, method in methods.items():
            found = area(method(img), img)
            overlaps[name].append((found & true).sum() / (found | true).sum())
    numbers[test] = {"pictures": len(items)}
    for name, values in overlaps.items():
        values = np.array(values)
        numbers[test][name] = {"mean_iou": values.mean(), "median_iou": np.median(values), "over_0.9": (values > 0.9).mean(), "not_found": (values == 0).mean()}
    ours, his = map(np.array, overlaps.values())
    numbers[test]["Harris first better by 0.05 or more"] = int((his - ours > 0.05).sum())
    numbers[test]["contour first better by 0.05 or more"] = int((ours - his > 0.05).sum())
    if make is phone:  # frames of one clip look alike, so also compare clip by clip
        ours, his = ours.reshape(10, 6).mean(1), his.reshape(10, 6).mean(1)
        numbers[test]["mean_iou of each clip"] = {"contour first (used)": ours.round(2).tolist(), "Harris first": his.round(2).tolist()}
    pictures[test] = np.array(list(overlaps.values()))
    print(test, json.dumps(numbers[test], default=float), flush=True)

# the earlier tries on the same pictures, drawn on three phone frames: clear desk, keyboard, clutter
tries = {"White page + Harris": white_page, "Sobel + biggest outline": sobel, "Canny + biggest contour + Harris (used)": pipeline.find_corners, "Harris first": harris_first}
numbers["all tries"] = {}
for test in ("plain desk", "40 boxes on the desk", "real phone frames"):
    (make, items), rng, scores = tests[test], np.random.default_rng(0), []
    for i in items:
        img, true = make(i, rng)
        found = [area(method(img), img) for method in tries.values()]
        scores.append([(f & true).sum() / (f | true).sum() for f in found])
    scores = np.array(scores)
    numbers["all tries"][test] = {name: {"mean_iou": scores[:, k].mean(), "over_0.9": (scores[:, k] > 0.9).mean(), "not_found": (scores[:, k] == 0).mean()} for k, name in enumerate(tries)}
    print(test, json.dumps(numbers["all tries"][test], default=float))
fig, axes = plt.subplots(3, 4, figsize=(11, 14.5))
for row, i in zip(axes, (50, 38, 2)):
    img, true = phone(i, None)
    shown = img.copy()
    shown[true] = cv2.blur(img, (151, 151))[true]  # hide what is written on the card
    for ax, (name, method), score in zip(row, tries.items(), scores[i]):
        ax.imshow(shown); ax.contour(true, [0.5], colors="lime", linewidths=3)
        found = method(img)
        if found is not None:
            ax.plot(*np.vstack([found, found[:1]]).T, color="red", linewidth=2)
        ax.set(xticks=[], yticks=[]); ax.set_title(f"{name}\n" + ("nothing found" if found is None else f"overlap {score:.2f}"), fontsize=9)
fig.suptitle("Green: true outline. Red: what each method found.", fontsize=10, y=0.995)
plt.tight_layout(); plt.savefig("results/corners_tries.png", dpi=110); plt.close()
json.dump(numbers, open("results/corners.json", "w"), indent=2, default=float)

# the middle case of each test we made, then the phone frames where each method wins by the most
gain = {test: his - ours for test, (ours, his) in pictures.items()}
chosen = [(test, np.argsort(gain[test])[50], f"{test}, middle case") for test in list(tests)[:3]]
chosen += [("real phone frames", gain["real phone frames"].argmin(), "real phone, best for contour first"),
           ("real phone frames", gain["real phone frames"].argmax(), "real phone, best for Harris first")]
fig, axes = plt.subplots(1, 5, figsize=(16, 4.4))
for ax, (test, place, title) in zip(axes, chosen):
    make, rng = tests[test][0], np.random.default_rng(0)
    for i in range(place + 1) if make is not phone else [place]:  # the same random numbers as above
        img, true = make(i, rng)
    shown = img.copy()
    if make is phone:  # hide what is written on the card
        shown[true] = cv2.blur(img, (151, 151))[true]
    ax.imshow(shown); ax.contour(true, [0.5], colors="lime", linewidths=3)
    for method, line in zip(methods.values(), ("red", "deepskyblue")):
        found = method(img)
        if found is not None:
            ax.plot(*np.vstack([found, found[:1]]).T, color=line, linewidth=2)
    ours, his = pictures[test][:, place]
    ax.set(xticks=[], yticks=[]); ax.set_title(f"{title}\noverlap {ours:.2f} used, {his:.2f} Harris first", fontsize=9)
fig.suptitle("Green: true outline. Red: contour first (used). Blue: Harris first.", fontsize=10)
plt.tight_layout(); plt.savefig("results/corners_compare.png", dpi=130)
