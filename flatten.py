"""Find a page and flatten it, following Labs 4, 5 and 6.
Images are BGR, as cv2.imread gives them. Lines marked "not from a lab" are the rest."""
import cv2
import numpy as np


def detect(img, median=21, passes=2):
    """Return (copy of img with the page edges highlighted, four corners or None).
    Photos (about 2000 px wide): median=21, passes=2. Camera frames (about 640 px): median=3, passes=0."""
    out = img.copy()
    img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    img_blur = cv2.medianBlur(img_gray, median)                      # not from a lab
    img_canny = cv2.Canny(img_blur, threshold1=0, threshold2=80)
    strong = cv2.dilate(img_canny, None, iterations=passes) if passes else img_canny

    contours, _ = cv2.findContours(strong, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)   # not from a lab
    if not contours:                                                 # not from a lab
        return out, None
    biggest = max(contours, key=cv2.contourArea)                     # not from a lab
    outline = np.zeros_like(img_gray)                                # not from a lab
    cv2.drawContours(outline, [biggest], -1, 255, cv2.FILLED)        # not from a lab

    dst = cv2.cornerHarris(np.float32(outline), blockSize=5, ksize=3, k=0.04)
    ys, xs = np.nonzero(dst > 0.05 * dst.max())                      # not from a lab
    if len(xs) == 0:                                                 # not from a lab
        return out, None
    pts = np.float32(np.stack([xs, ys], 1))                          # not from a lab
    s, d = pts.sum(1), pts[:, 1] - pts[:, 0]                         # not from a lab
    corners = np.float32([pts[s.argmin()], pts[d.argmin()], pts[s.argmax()], pts[d.argmax()]])   # not from a lab

    thick = max(2, img.shape[1] // 200)                              # not from a lab
    cv2.polylines(out, [corners.astype(np.int32)], True, (0, 255, 0), thick)             # not from a lab
    for x, y in corners.astype(int):                                 # not from a lab
        cv2.circle(out, (int(x), int(y)), 2 * thick, (0, 0, 255), -1)
    return out, corners


def flatten(img, corners, side=512):
    """Warp the four corners onto a side x side square (Lab 6)."""
    destination_corners = np.float32([[0, 0], [side-1, 0], [side-1, side-1], [0, side-1]])
    H = cv2.getPerspectiveTransform(corners, destination_corners)
    return cv2.warpPerspective(img, H, (side, side))
