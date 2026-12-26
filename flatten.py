"""Find a page and flatten it, following Labs 4, 5 and 6.
Images are BGR, as cv2.imread gives them."""
import cv2
import numpy as np


def detect(img, median=21, passes=2):
    """Return (copy of img with the page edges highlighted, four corners or None).
    Photos (about 2000 px wide): median=21, passes=2. Camera frames (about 640 px): median=3, passes=0."""
    out = img.copy()
    img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # Median filter from the labs: removes small detail and noise but keeps the edges sharp
    img_blur = cv2.medianBlur(img_gray, median)
    # Canny marks the pixels where the brightness changes quickly (Lab 4)
    img_canny = cv2.Canny(img_blur, threshold1=0, threshold2=80)
    # Dilation thickens the edges so small gaps close (Lab 5)
    strong = cv2.dilate(img_canny, None, iterations=passes) if passes else img_canny

    # Contours are the outlines of the edge shapes. contourArea measures each one, and the page is the largest
    contours, _ = cv2.findContours(strong, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return out, None
    biggest = max(contours, key=cv2.contourArea)
    # Draw the page as a filled white shape, so only its outline has corners
    outline = np.zeros_like(img_gray)
    cv2.drawContours(outline, [biggest], -1, 255, cv2.FILLED)

    # Harris gives a high score where the outline turns, so the high scores are the corners (Lab 5)
    dst = cv2.cornerHarris(np.float32(outline), blockSize=5, ksize=3, k=0.04)
    ys, xs = np.nonzero(dst > 0.05 * dst.max())
    if len(xs) == 0:
        return out, None
    pts = np.float32(np.stack([xs, ys], 1))
    # x+y is smallest at the top left and largest at the bottom right,
    # y-x is smallest at the top right and largest at the bottom left
    s, d = pts.sum(1), pts[:, 1] - pts[:, 0]
    corners = np.float32([pts[s.argmin()], pts[d.argmin()], pts[s.argmax()], pts[d.argmax()]])

    # Draw the page and its corners on the copy
    thick = max(2, img.shape[1] // 200)
    cv2.polylines(out, [corners.astype(np.int32)], True, (0, 255, 0), thick)
    for x, y in corners.astype(int):
        cv2.circle(out, (int(x), int(y)), 2 * thick, (0, 0, 255), -1)
    return out, corners


def flatten(img, corners, side=512):
    """Warp the four corners onto a side x side square (Lab 6)."""
    destination_corners = np.float32([[0, 0], [side-1, 0], [side-1, side-1], [0, side-1]])
    # H is the homography: the 3x3 matrix that moves the four corners to the corners of the square
    H = cv2.getPerspectiveTransform(corners, destination_corners)
    # Warping applies H to every pixel
    return cv2.warpPerspective(img, H, (side, side))
