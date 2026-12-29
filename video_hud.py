"""Burn compact, Turkish traffic counters into exported video frames."""

from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFont


INK = (245, 248, 252)
RISK_COLORS = {
    "Yakınlaşma": (255, 147, 149),
    "Ani durma": (255, 201, 131),
    "Ters yön": (217, 177, 255),
}


@lru_cache(maxsize=32)
def _font(size, bold):
    try:
        return ImageFont.truetype("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default(size=size)


@lru_cache(maxsize=96)
def _panel(size, title, rows, total_label, total, shared):
    normal, bold = _font(size, False), _font(size, True)
    pad = max(5, round(size * .7))
    row_height = size + max(3, size // 4)
    number_width = max(round(size * 2.4),
                       round(max(normal.getlength(str(value)) for _, left, right, _ in rows
                                 for value in (left, right))) + pad)
    width = max(
        round(bold.getlength(title)) + 2 * pad,
        round(max(normal.getlength(row[0]) for row in rows)) + 3 * pad + 2 * number_width,
        round(bold.getlength(f"{total_label}   {total}")) + 2 * pad,
    )
    footer = f"İki tarafı etkileyen: {shared}" if shared else ""
    if footer:
        width = max(width, round(normal.getlength(footer)) + 2 * pad)
    height = 2 * pad + row_height * (len(rows) + 3 + bool(footer)) + 3
    canvas = Image.new("RGBA", (width, height))
    draw = ImageDraw.Draw(canvas)
    draw.rounded_rectangle((0, 0, width - 1, height - 1), radius=pad,
                           fill=(13, 21, 32, 200), outline=(216, 231, 248, 62))
    draw.text((pad, pad), title, font=bold, fill=INK, anchor="lt")
    y = pad + row_height
    right_x = width - pad
    left_x = right_x - number_width
    draw.text((left_x, y), "Sol", font=bold, fill=(162, 239, 247), anchor="rt")
    draw.text((right_x, y), "Sağ", font=bold, fill=(218, 203, 255), anchor="rt")
    for label, left, right, color in rows:
        y += row_height
        draw.text((pad, y), label, font=normal, fill=color, anchor="lt")
        draw.text((left_x, y), str(left), font=normal, fill=INK, anchor="rt")
        draw.text((right_x, y), str(right), font=normal, fill=INK, anchor="rt")
    y += row_height
    draw.line((pad, y - 2, right_x, y - 2), fill=(216, 231, 248, 85))
    draw.text((pad, y + 2), total_label, font=bold, fill=INK, anchor="lt")
    draw.text((right_x, y + 2), str(total), font=bold, fill=INK, anchor="rt")
    if footer:
        draw.text((pad, y + row_height + 2), footer, font=normal,
                  fill=(211, 220, 232), anchor="lt")
    rgba = np.asarray(canvas)
    alpha = rgba[:, :, 3:4].astype(np.float32) / 255
    return rgba[:, :, :3][:, :, ::-1] * alpha, 1 - alpha


def draw_video_counters(frame, labels, seen, passages, risks):
    """Use cumulative crossings and candidate starts up to this frame."""
    height, width = frame.shape[:2]
    size = max(7, min(26, round(width * 0.0135)))
    inset = max(3, round(size * .7))
    columns = tuple((labels[name].split(" (")[0], passages["Sol"][name],
                     passages["Sağ"][name], INK) for name in labels if name in seen)
    risk_rows = tuple((kind, risks["Sol"][kind], risks["Sağ"][kind], color)
                      for kind, color in RISK_COLORS.items() if any(counts[kind] for counts in risks.values()))
    total = sum(sum(counts.values()) for counts in risks.values())
    shared = sum(risks["İki taraf"].values())
    cards = (
        (False, "Geçiş sayaçları", columns, "Toplam nesne",
         sum(l + r for _, l, r, _ in columns), 0),
        (True, "Risk olayları", risk_rows, "Toplam olay", total, shared),
    )
    for right, title, rows, total_label, count, shared in cards:
        if not rows:
            continue
        foreground, background_alpha = _panel(size, title, rows, total_label, count, shared)
        panel_height, panel_width = foreground.shape[:2]
        if panel_width > width // 2 - inset or panel_height > height - inset:
            continue
        x = width - inset - panel_width if right else inset
        region = frame[inset:inset + panel_height, x:x + panel_width]
        region[:] = np.rint(region * background_alpha + foreground).astype(np.uint8)
