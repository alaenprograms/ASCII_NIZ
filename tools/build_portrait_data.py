"""Build animated ASCII portrait data and a preview from a local image."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps


W, H = 1024, 576
RAMP = " .,:;-~=+*!?#%@08&$"
R_HAIR, R_FACE, R_EYE_L, R_EYE_R, R_BINDI, R_HAND, R_BODY = range(1, 8)

# Region outlines for the supplied cutout as positioned on the 16:9 canvas.
HAIR_LEFT = [(0, 450), (35, 370), (94, 318), (148, 266), (203, 209),
             (258, 157), (317, 112), (374, 69), (432, 34), (496, 8),
             (558, 2), (613, 17), (666, 51), (699, 92), (701, 143),
             (678, 205), (650, 268), (619, 331), (588, 397), (555, 460),
             (523, 520), (491, 576), (0, 576)]
HAIR_TOP = [(320, 135), (345, 89), (391, 48), (443, 14), (500, 0),
            (565, 0), (629, 21), (683, 57), (728, 105), (744, 148),
            (715, 178), (688, 145), (654, 111), (620, 80), (582, 53),
            (540, 39), (498, 45), (453, 70), (407, 105), (365, 148)]
HAIR_RIGHT = [(755, 98), (798, 117), (824, 158), (839, 207), (828, 266),
              (806, 317), (779, 331), (790, 278), (796, 228), (784, 180), (758, 143)]
FACE = [(528, 188), (549, 158), (580, 136), (617, 122), (657, 122),
        (696, 135), (733, 158), (764, 190), (783, 229), (788, 272),
        (780, 311), (760, 346), (730, 372), (692, 389), (654, 387),
        (620, 372), (589, 348), (565, 319), (546, 284), (531, 244)]
EYES = [
    {"cx": 590.0, "cy": 237.0, "rx": 29.0, "ry": 13.5, "tilt": -0.08},
    {"cx": 710.0, "cy": 212.0, "rx": 29.0, "ry": 13.5, "tilt": -0.08},
]


def point_in_poly(x, y, poly):
    inside = False
    j = len(poly) - 1
    for i, (xi, yi) in enumerate(poly):
        xj, yj = poly[j]
        if (yi > y) != (yj > y) and x < (xj - xi) * (y - yi) / (yj - yi + 1e-9) + xi:
            inside = not inside
        j = i
    return inside


def eye_coords(x, y, eye):
    dx, dy = x - eye["cx"], y - eye["cy"]
    ct, st = math.cos(eye["tilt"]), math.sin(eye["tilt"])
    u = (dx * ct + dy * st) / eye["rx"]
    v = (-dx * st + dy * ct) / eye["ry"]
    if abs(u) >= 1:
        return None
    max_v = (1 - u * u) ** 0.70
    return (u, v / (max_v + 1e-6), max_v) if abs(v) <= max_v else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, help="Source photo or transparent cutout")
    parser.add_argument("--output", type=Path, default=Path("portrait-data.js"))
    parser.add_argument("--preview", type=Path, default=Path("ascii-preview.png"))
    parser.add_argument("--cols", type=int, default=220)
    parser.add_argument("--rows", type=int, default=92)
    args = parser.parse_args()
    if args.cols < 20 or args.rows < 20:
        parser.error("--cols and --rows must both be at least 20")

    source = ImageOps.exif_transpose(Image.open(args.image)).convert("RGBA")
    fitted = ImageOps.contain(source, (W, H), Image.Resampling.LANCZOS)
    rgba = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    rgba.alpha_composite(fitted, ((W - fitted.width) // 2, (H - fitted.height) // 2))
    rgb = Image.new("RGB", (W, H), "black")
    rgb.paste(rgba, mask=rgba.getchannel("A"))
    raw = np.asarray(ImageOps.grayscale(rgb), dtype=np.float32)
    smooth = np.asarray(ImageOps.grayscale(rgb).filter(ImageFilter.GaussianBlur(1.3)), dtype=np.float32)
    alpha = np.asarray(rgba.getchannel("A"), dtype=np.float32) / 255.0

    cols, rows = args.cols, args.rows
    cw, ch = W / cols, H / rows
    cells, counts = [], {i: 0 for i in range(1, 8)}
    preview = Image.new("RGB", (W, H), "black")
    draw = ImageDraw.Draw(preview)
    try:
        font = ImageFont.truetype("DejaVuSansMono.ttf", max(6, int(ch * 1.08)))
    except OSError:
        font = ImageFont.load_default()

    for row in range(rows):
        y0, y1 = int(row * ch), max(int(row * ch) + 1, int((row + 1) * ch))
        cy = (row + 0.5) * ch
        for col in range(cols):
            x0, x1 = int(col * cw), max(int(col * cw) + 1, int((col + 1) * cw))
            cx = (col + 0.5) * cw
            a = alpha[y0:y1, x0:x1].mean()
            if a < 0.08:
                continue
            val = 0.55 * smooth[y0:y1, x0:x1].mean() + 0.45 * raw[y0:y1, x0:x1].mean()
            val = min(255, max(0, (val - 4) * 1.28))
            if val < 7:
                continue

            ec = eye_coords(cx, cy, EYES[0])
            er = eye_coords(cx, cy, EYES[1])
            if ec:
                region, eye = R_EYE_L, ec
            elif er:
                region, eye = R_EYE_R, er
            elif point_in_poly(cx, cy, FACE):
                region, eye = R_FACE, None
            elif point_in_poly(cx, cy, HAIR_LEFT) or point_in_poly(cx, cy, HAIR_TOP) or point_in_poly(cx, cy, HAIR_RIGHT):
                region, eye = R_HAIR, None
            else:
                region, eye = R_BODY, None

            if region == R_HAIR:
                hair_weight = min(1.0, max(0.18, 0.32 + cy / H * 0.72))
                strand = int((cx + math.sin(cy * 0.014) * 22 - 50) / 28) % 16
                zone = 0 if cy < 100 else (1 if cx < 620 else 2)
                extra_u, extra_v = 0, 0
            elif eye:
                hair_weight, strand, zone = 0, 0, 0
                extra_u, extra_v = int(round(eye[0] * 100)), int(round(eye[1] * 100))
            else:
                hair_weight, strand, zone, extra_u, extra_v = 0, 0, 0, 0, 0

            idx = 0 if val < 10 else min(len(RAMP) - 1, max(1, int((val / 255) ** 0.90 * (len(RAMP) - 1))))
            lum = int(min(255, 50 + val * 0.82))
            cells.append([col, row, idx, lum, region, int(round(hair_weight * 100)), strand, zone, extra_u, extra_v])
            counts[region] += 1
            draw.text((col * cw, row * ch), RAMP[idx], fill=(lum, lum, lum), font=font)

    payload = {
        "cols": cols, "rows": rows, "srcW": W, "srcH": H, "ramp": RAMP,
        "faceCenter": [0.65, 0.45],
        "eyes": {"left": {k: EYES[0][k] / (W if k in ("cx", "rx") else H) for k in ("cx", "cy", "rx", "ry")},
                 "right": {k: EYES[1][k] / (W if k in ("cx", "rx") else H) for k in ("cx", "cy", "rx", "ry")}},
        "cells": cells,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.preview.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("// Generated from the supplied portrait cutout\nwindow.PORTRAIT_DATA = " + json.dumps(payload, separators=(",", ":")) + ";\n", encoding="utf-8")
    preview.save(args.preview)
    print(f"Exported {len(cells):,} cells; region counts: {counts}")
    print(f"Wrote {args.output} ({args.output.stat().st_size / 1024:.1f} KB) and {args.preview}")


if __name__ == "__main__":
    main()
