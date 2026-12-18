"""Split a line of separately written letters: binarise, connected components, attach the dots."""
import cv2
import numpy as np


def binarise(grey):
    """Ink = 255, for dark-on-light or light-on-dark input."""
    g = cv2.GaussianBlur(grey, (3, 3), 0)
    if np.median(g) > 127:
        g = 255 - g
    return cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]


def letters(grey):
    """Boxes in reading order (right to left). Dots and hamzas join the body they overlap or sit nearest to."""
    ink = binarise(grey)
    n, _, st, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    parts = [list(map(int, s[:5])) for s in st[1:] if s[4] >= 4]
    if not parts:
        return [], ink
    h = max(p[3] for p in parts)
    body = [p for p in parts if max(p[2], p[3]) > 0.33 * h] or parts
    boxes = [[p[0], p[1], p[0] + p[2], p[1] + p[3]] for p in body]
    anchor = [b[:] for b in boxes]
    for p in parts:
        if p in body:
            continue
        x0, x1, c = p[0], p[0] + p[2], p[0] + p[2] / 2
        cost = [max(0, a[0] - c, c - a[2]) * 10 + abs((a[0] + a[2]) / 2 - c) for a in anchor]
        b = boxes[int(np.argmin(cost))]
        b[0], b[1], b[2], b[3] = min(b[0], x0), min(b[1], p[1]), max(b[2], x1), max(b[3], p[1] + p[3])
    boxes.sort(key=lambda b: -(b[0] + b[2]))
    merged = [boxes[0]]
    for b in boxes[1:]:  # broken strokes: boxes that overlap strongly in x belong together
        a = merged[-1]
        ov = min(a[2], b[2]) - max(a[0], b[0])
        if ov > 0.5 * min(a[2] - a[0], b[2] - b[0]):
            merged[-1] = [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]
        else:
            merged.append(b)
    return merged, ink
