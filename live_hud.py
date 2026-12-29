"""Responsive browser overlays for the live traffic image."""

from base64 import b64encode
from html import escape

import cv2

from live_traffic import RISK_STYLES, SIDES


HUD_CSS = """
<style>
.traffic-hud {
    position: relative; isolation: isolate; container-type: inline-size;
    overflow: hidden; border-radius: 10px; background: #101822;
}
.traffic-hud__image { display: block; width: 100%; height: auto; }
.traffic-hud__tracks { position: absolute; inset: 0; width: 100%; height: 100%; pointer-events: none; }
.traffic-hud__card {
    position: absolute; min-width: 0; max-width: 46%;
    box-sizing: border-box; color: #f3f6fa;
    background: rgba(13, 21, 32, .79);
    border: 1px solid rgba(216, 231, 248, .19); border-radius: 8px;
    padding: 7px 9px; line-height: 1.26;
    font: 500 clamp(10px, 1.35cqi, 13px)/1.3 system-ui, sans-serif;
    font-variant-numeric: tabular-nums;
}
.traffic-hud__tl { top: 8px; left: 8px; }
.traffic-hud__tr { top: 8px; right: 8px; }
.traffic-hud__bl { bottom: 8px; left: 8px; }
.traffic-hud__br { bottom: 8px; right: 8px; }
.traffic-hud__title { display: block; font-weight: 700; margin-bottom: 4px; }
.traffic-hud__card table {
    width: 100%; margin: 0; border: 0; border-collapse: collapse;
    font: inherit; color: inherit; background: transparent;
}
.traffic-hud__card :is(th, td) {
    border: 0; background: transparent; padding: 1px 0; text-align: right;
    font: inherit; color: inherit; white-space: nowrap;
}
.traffic-hud__card :is(th, td):first-child { text-align: left; padding-right: 9px; }
.traffic-hud__card :is(th, td):not(:first-child) { min-width: 27px; padding-left: 4px; }
.traffic-hud__card thead th { font-weight: 650; }
.traffic-hud__card .traffic-hud__left { color: #a2eff7; }
.traffic-hud__card .traffic-hud__right { color: #dacbff; }
.traffic-hud__card tfoot td {
    border-top: 1px solid rgba(216, 231, 248, .23); font-weight: 700; padding-top: 4px;
}
.traffic-hud__risk-approach { color: #ff999d !important; }
.traffic-hud__risk-stop { color: #ffcd90 !important; }
.traffic-hud__risk-wrong { color: #ddaaff !important; }
.traffic-hud__detail { color: #d3dce8; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.traffic-hud__note { color: #d3dce8; margin-top: 3px; }
@container (max-width: 480px) {
    .traffic-hud__card { padding: 4px 6px; }
    .traffic-hud__tl, .traffic-hud__tr { top: 5px; }
    .traffic-hud__bl, .traffic-hud__br { bottom: 5px; }
    .traffic-hud__tl, .traffic-hud__bl { left: 5px; }
    .traffic-hud__tr, .traffic-hud__br { right: 5px; }
    .traffic-hud__card :is(th, td):not(:first-child) { min-width: 17px; }
}
</style>
"""


def passage_rows(report, labels):
    """Keep visible detections and classes with accumulated crossings."""
    visible = report.get("visible", {})
    passes = report.get("passes_by_side", {})
    left, right = (passes.get(side, {}) for side in SIDES[:2])
    return [(label.split(" (")[0], left.get(name, 0), right.get(name, 0))
            for name, label in labels.items()
            if visible.get(name, 0) or left.get(name, 0) or right.get(name, 0)]


def counter_card(title, position, rows, total_label, total, note=""):
    if not rows:
        return ""
    items = "".join(
        f'<tr><th scope="row" class="{color}">{escape(label)}</th>'
        f'<td>{escape(str(left))}</td><td>{escape(str(right))}</td></tr>'
        for label, left, right, color in rows
    )
    footer = f'<div class="traffic-hud__note">{escape(note)}</div>' if note else ""
    return (
        f'<section class="traffic-hud__card traffic-hud__{position}">'
        f'<strong class="traffic-hud__title">{escape(title)}</strong>'
        '<table><thead><tr><th scope="col" aria-label="Tür"></th>'
        '<th scope="col" class="traffic-hud__left">Sol</th>'
        '<th scope="col" class="traffic-hud__right">Sağ</th></tr></thead>'
        f'<tbody>{items}</tbody><tfoot><tr><td colspan="2">{escape(total_label)}</td>'
        f'<td>{total}</td></tr></tfoot></table>{footer}</section>'
    )


def detail_card(title, position, lines):
    body = "".join(f'<div class="traffic-hud__detail">{escape(line)}</div>' for line in lines)
    return (f'<section class="traffic-hud__card traffic-hud__{position}">'
            f'<strong class="traffic-hud__title traffic-hud__detail">{escape(title)}</strong>'
            f'{body}</section>')


def detection_svg(width, height, items, overlays, labels, box_colors):
    """Draw tracks in the coordinate space of their corresponding video frame."""
    if not items:
        return ""

    def color_hex(bgr):
        return "#" + "".join(f"{component:02x}" for component in reversed(bgr))

    def label_tag(text, x, y, color):
        tag_width = 10 + 7 * len(text)
        x = min(max(1, x), max(1, width - tag_width - 1))
        y = min(max(1, y), height - 17)
        return (f'<rect x="{x}" y="{y}" width="{tag_width}" height="16" rx="3" fill="#101a27" fill-opacity=".92"/>'
                f'<rect x="{x}" y="{y + 2}" width="2" height="12" rx="1" fill="{color}"/>'
                f'<text class="traffic-hud__track-text" x="{x + 5}" y="{y + 12}">{escape(text)}</text>')

    outlines, tags = [], []
    for item in items:
        identity, name = item["track_id"], item["class_name"]
        x1, y1, x2, y2 = (round(value) for value in item["bbox"])
        x1, x2 = max(0, x1), min(width - 1, x2)
        y1, y2 = max(0, y1), min(height - 1, y2)
        if x2 <= x1 or y2 <= y1:
            continue
        color = color_hex(box_colors[name])
        outlines.append(f'<rect x="{x1}" y="{y1}" width="{x2-x1}" height="{y2-y1}" rx="2" '
                        f'fill="none" stroke="{color}" stroke-width="1.25" vector-effect="non-scaling-stroke"/>')
        label = f"{labels[name].split(' (')[0]} #{identity}"
        label_y = y1 - 18 if y1 >= 19 else y1 + 2
        tags.append(label_tag(label, x1, label_y, color))
        risks = [kind for kind in RISK_STYLES if kind in overlays.get(identity, ())]
        risk_y = y2 + 3 if y2 + 3 + 17 * len(risks) <= height else max(label_y + 17, y2 - 17 * len(risks))
        for index, kind in enumerate(risks):
            risk_color = color_hex(RISK_STYLES[kind][0])
            pad = 2 + index * 3
            left, top = max(0, x1 - pad), max(0, y1 - pad)
            right, bottom = min(width - 1, x2 + pad), min(height - 1, y2 + pad)
            outlines.append(f'<rect x="{left}" y="{top}" width="{right-left}" height="{bottom-top}" rx="3" '
                            f'fill="none" stroke="{risk_color}" stroke-width="2" vector-effect="non-scaling-stroke"/>')
            tags.append(label_tag(kind, x1, risk_y + 17 * index, risk_color))
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}">'
            '<style>.traffic-hud__track-text{font:600 11px system-ui,sans-serif;fill:#f7f9fc}</style>'
            f'{"".join(outlines)}{"".join(tags)}</svg>')


def live_hud_markup(frame, report, labels, profile, source, device, *,
                    items, overlays, box_colors, show_counters=True):
    ok, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 88])
    if not ok:
        raise ValueError("Canlı görüntü kodlanamadı.")
    jpeg_data = b64encode(jpeg).decode("ascii")
    height, width = frame.shape[:2]
    svg = detection_svg(width, height, items, overlays, labels, box_colors)
    tracks = ""
    if svg:
        svg_data = b64encode(svg.encode("utf-8")).decode("ascii")
        tracks = f'<img class="traffic-hud__tracks" alt="" src="data:image/svg+xml;base64,{svg_data}">'
    image = (f'<img class="traffic-hud__image" alt="Canlı trafik görüntüsü" width="{width}" height="{height}" '
             f'src="data:image/jpeg;base64,{jpeg_data}">')
    opening = f'{HUD_CSS}<div class="traffic-hud">{image}{tracks}'
    if not show_counters:
        return opening + "</div>"
    crossings = passage_rows(report, labels)
    passage_card = counter_card("Geçiş sayaçları", "tl", [(*row, "") for row in crossings],
                                "Toplam nesne", sum(left + right for _, left, right in crossings))

    counts = report.get("risk_by_side", {})
    risks = []
    shared = total_risks = 0
    for kind, style in (("Yakınlaşma", "approach"), ("Ani durma", "stop"), ("Ters yön", "wrong")):
        left, right, both = (counts.get(side, {}).get(kind, 0) for side in SIDES[:3])
        if not left + right + both:
            continue
        shared += both
        total_risks += left + right + both
        shown = [str(value) if value or kind != "Ters yön" or profile.direction(side) else "—"
                 for side, value in zip(SIDES[:2], (left, right))]
        risks.append((kind, *shown, f"traffic-hud__risk-{style}"))
    risk_card = counter_card("Risk olayları", "tr", risks, "Toplam olay", total_risks,
                             f"İki tarafı etkileyen: {shared}" if shared else "")

    lines = []
    for event in reversed(report.get("recent_risk_events", [])[-3:]):
        seconds = int(event["oturum_saniyesi"])
        ids = " / ".join(f"#{identity}" for identity in event["takip_id"])
        lines.append(f"{seconds // 60:02}:{seconds % 60:02}  {event['tür']} · {event['bölge']} · {ids}")
    events = detail_card("Son risk olayları", "bl", lines) if lines else ""
    fps = report.get("processing_fps")
    status = detail_card(source, "br", [
        f"YOLO26s · {device}", f"İşlenen FPS  {fps:g}" if fps is not None else "FPS ölçülüyor",
    ])
    return f"{opening}{passage_card}{risk_card}{events}{status}</div>"
