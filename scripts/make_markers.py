"""Printable ArUco sheet for clear_table.py: ids 0-3 = table corners, id 10 = drop box. 40 mm black squares.

    python scripts\\make_markers.py        ->  results\\clear_table\\markers_A4.pdf

Print at 100 % ("actual size"), check one black square with a ruler (40 mm), cut along the grey lines.
"""
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

DPI, MM = 300, 300 / 25.4
SIDE, CUT = 40, 56           # mm
OUT = Path(__file__).resolve().parent.parent / "results" / "clear_table"


def main():
    page = Image.new("L", (round(210 * MM), round(297 * MM)), 255)
    dr = ImageDraw.Draw(page)
    try:
        font = ImageFont.load_default(size=26)
    except TypeError:
        font = ImageFont.load_default()
    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    px = round(SIDE * MM)
    items = [(0, "corner"), (1, "corner"), (2, "corner"), (3, "corner"), (10, "drop box")]
    for k, (i, what) in enumerate(items):
        x, y = (30 + (k % 2) * 80) * MM, (25 + (k // 2) * 75) * MM
        dr.rectangle([x, y, x + CUT * MM, y + CUT * MM], outline=170, width=2)
        off = (CUT - SIDE) / 2 * MM
        page.paste(Image.fromarray(np.asarray(cv2.aruco.generateImageMarker(d, i, px))), (round(x + off), round(y + off)))
        dr.text((x, y + (CUT + 2) * MM), f"id {i}: {what}", fill=0, font=font)
    dr.text((30 * MM, 260 * MM), "Print at 100 %. Black squares must measure 40 mm. Keep the white edge.", fill=0, font=font)
    OUT.mkdir(parents=True, exist_ok=True)
    page.save(OUT / "markers_A4.pdf", resolution=DPI)
    print(OUT / "markers_A4.pdf")


if __name__ == "__main__":
    main()
