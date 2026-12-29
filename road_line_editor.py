"""Drag counting lines or road boundaries over a live camera preview."""

from base64 import b64encode

import cv2
import streamlit as st


line_editor = st.components.v2.component(
    "traffic_count_line_editor",
    html='<div class="stage"><img alt="Kamera önizlemesi"><svg viewBox="0 0 960 540" preserveAspectRatio="none"></svg></div>',
    css="""
    .stage { position: relative; overflow: hidden; border-radius: 8px; }
    img { display: block; width: 100%; height: auto; }
    svg { position: absolute; left: 0; top: 0; width: 100%; height: 100%; }
    line { stroke-width: 3; vector-effect: non-scaling-stroke; pointer-events: none; }
    circle { cursor: grab; stroke: #101820; stroke-width: 2; vector-effect: non-scaling-stroke; touch-action: none; }
    circle:active { cursor: grabbing; }
    text { font: bold 13px system-ui, sans-serif; fill: #fff; paint-order: stroke;
           stroke: #101820; stroke-width: 3; pointer-events: none; text-anchor: middle; }
    """,
    js="""
    export default function({parentElement, data, setTriggerValue}) {
        const image = parentElement.querySelector('img');
        const svg = parentElement.querySelector('svg');
        image.src = data.image;
        const points = data.points.map(point => [...point]);
        svg.replaceChildren();
        const namespace = 'http://www.w3.org/2000/svg';
        const colors = data.boundaries ? ['#f5f6f7', '#f5f6f7', '#f5f6f7'] : ['#45eafb', '#72aefe'];
        const append = tag => {
            const el = document.createElementNS(namespace, tag);
            svg.append(el);
            return el;
        };
        const lines = colors.map(color => {
            const el = append('line');
            el.setAttribute('stroke', color);
            return el;
        });
        const handles = points.map((_, index) => {
            const dot = append('circle');
            dot.setAttribute('r', '9');
            dot.setAttribute('fill', colors[Math.floor(index / 2)]);
            return dot;
        });
        const names = data.boundaries
            ? ['Sol üst', 'Sol alt', 'Ayırıcı üst', 'Ayırıcı alt', 'Sağ üst', 'Sağ alt']
            : ['Sol A', 'Sol B', 'Sağ A', 'Sağ B'];
        const labels = names.map(label => {
            const el = append('text');
            el.textContent = label;
            return el;
        });
        function draw() {
            points.forEach(([px, py], index) => {
                const x = px * 9.6;
                const y = py * 5.4;
                const line = lines[Math.floor(index / 2)];
                line.setAttribute(index % 2 ? 'x2' : 'x1', x);
                line.setAttribute(index % 2 ? 'y2' : 'y1', y);
                handles[index].setAttribute('cx', x);
                handles[index].setAttribute('cy', y);
                labels[index].setAttribute('x', Math.max(28, Math.min(932, x)));
                labels[index].setAttribute('y', y > 24 ? y - 13 : y + 23);
            });
        }
        handles.forEach((handle, index) => {
            let pointer = null;
            handle.onpointerdown = event => {
                if (event.button !== 0) return;
                pointer = event.pointerId;
                handle.setPointerCapture(pointer);
                event.preventDefault();
            };
            handle.onpointermove = event => {
                if (pointer !== event.pointerId) return;
                const rect = svg.getBoundingClientRect();
                const limit = (value, min, max) => Math.round(Math.max(min, Math.min(max, value)) * 10) / 10;
                const x = (event.clientX - rect.left) / rect.width * 100;
                const y = (event.clientY - rect.top) / rect.height * 100;
                if (data.boundaries) {
                    const row = index % 2;
                    const otherRowY = points[1 - row][1];
                    points[index][0] = limit(x, index >= 2 ? points[index - 2][0] + 1 : 0,
                                              index < 4 ? points[index + 2][0] - 1 : 100);
                    const rowY = row === 0 ? limit(y, 0, Math.max(0, otherRowY - 2))
                                               : limit(y, Math.min(100, otherRowY + 2), 100);
                    for (let i = row; i < points.length; i += 2) points[i][1] = rowY;
                } else {
                    points[index] = [limit(x, 0, 100), limit(y, 0, 100)];
                }
                draw();
            };
            handle.onpointerup = event => {
                if (pointer !== event.pointerId) return;
                pointer = null;
                setTriggerValue('points', points);
            };
            handle.onpointercancel = () => { pointer = null; };
        });
        draw();
    }
    """,
)


def edit_line_points(frame, points, key, *, boundaries=False):
    ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 86])
    if not ok:
        return None
    image = "data:image/jpeg;base64," + b64encode(encoded).decode("ascii")
    return line_editor(key=key, data={"image": image, "points": points, "boundaries": boundaries},
                       on_points_change=lambda: None).get("points")
