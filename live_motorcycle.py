"""Bridge a short live motorcycle detection gap using observed rider evidence."""

from collections import deque
from math import hypot


MOTORCYCLE_GAP = 0.55
SAME_TRACK_GAP = 2.0


def _center(box):
    return ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)


def _fits_rider(person_box, moto_box):
    px, _ = _center(person_box)
    mx, _ = _center(moto_box)
    width = max(1, moto_box[2] - moto_box[0])
    height = max(1, moto_box[3] - moto_box[1])
    overlap = min(person_box[2], moto_box[2]) - max(person_box[0], moto_box[0])
    return (abs(px - mx) <= width * 0.5 and overlap > 0
            and moto_box[1] - height * 0.15 <= person_box[3] <= moto_box[3] + height * 0.20
            and person_box[1] <= moto_box[3] - height * 0.20
            and person_box[3] - person_box[1] <= height * 2.1)


def _follows_same_rider(previous, current, vx, vy, elapsed):
    if not 0 < elapsed <= 0.4:
        return False
    old_x, old_y = _center(previous)
    x, y = _center(current)
    old_width, old_height = previous[2] - previous[0], previous[3] - previous[1]
    width, height = current[2] - current[0], current[3] - current[1]
    if min(old_width, old_height) <= 0:
        return False
    dx, dy = x - old_x, y - old_y
    return (0.5 <= width / old_width <= 1.65 and 0.5 <= height / old_height <= 1.65
            and hypot(dx, dy) <= max(old_width, old_height) * 0.8
            and (hypot(dx, dy) <= 3 or vx * dx + vy * dy > 0))


class LiveMotorcycleContinuity:
    """Keep trusted motorcycle IDs through brief person-only observations."""

    def __init__(self):
        self.bikes = {}
        self.people = {}
        self.continued = set()

    def update(self, items, timestamp):
        self.bikes = {identity: samples for identity, samples in self.bikes.items()
                      if timestamp - samples[-1][0] <= SAME_TRACK_GAP}
        self.continued.intersection_update(self.bikes)
        self.people = {identity: sample for identity, sample in self.people.items()
                       if timestamp - sample[0] <= 0.4}
        occupied = {item["track_id"] for item in items}
        for item in items:
            if item["class_name"] == "motorcycle":
                history = self.bikes.setdefault(item["track_id"], deque(maxlen=5))
                history.append((timestamp, tuple(item["bbox"]), item["confidence"]))
        proposals = {}
        for item in items:
            if item["class_name"] != "person":
                continue
            identity = item["track_id"]
            previous = self.people.get(identity)
            self.people[identity] = timestamp, tuple(item["bbox"])
            matches = []
            for bike_id, samples in self.bikes.items():
                if bike_id != identity and bike_id in occupied:
                    continue
                last_time, box, confidence = samples[-1]
                gap = timestamp - last_time
                if bike_id != identity and gap > MOTORCYCLE_GAP:
                    continue
                # A single weak motorcycle detection cannot convert a pedestrian.
                if len(samples) < 2 or max(sample[2] for sample in samples) < 0.24:
                    continue
                start_time, start_box, _ = samples[0]
                if last_time - start_time < 0.06:
                    continue
                x, y = _center(box)
                sx, sy = _center(start_box)
                vx, vy = ((x - sx) / (last_time - start_time), (y - sy) / (last_time - start_time))
                if (bike_id == identity and identity in self.continued and previous is not None
                        and _follows_same_rider(previous[1], item["bbox"], vx, vy, timestamp - previous[0])):
                    matches.append((bike_id, tuple(item["bbox"]), confidence))
                    continue
                if gap > MOTORCYCLE_GAP:
                    continue
                predicted = (box[0] + vx * gap, box[1] + vy * gap,
                             box[2] + vx * gap, box[3] + vy * gap)
                if not _fits_rider(item["bbox"], predicted):
                    continue
                if bike_id != identity:
                    if previous is None or hypot(vx, vy) < 12:
                        continue
                    dt = timestamp - previous[0]
                    px, py = _center(item["bbox"])
                    ox, oy = _center(previous[1])
                    mx, my = px - ox, py - oy
                    if dt <= 0 or vx * mx + vy * my <= 0:
                        continue
                    if hypot(mx - vx * dt, my - vy * dt) > max(4, (box[2] - box[0]) * 0.24):
                        continue
                matches.append((bike_id, predicted, confidence))
            if len(matches) == 1:
                bike_id, prediction, confidence = matches[0]
                proposals.setdefault(bike_id, []).append((identity, item, prediction, confidence))

        replacements = {}
        for bike_id, candidates in proposals.items():
            if len(candidates) != 1:
                continue
            identity, person, box, confidence = candidates[0]
            if identity == bike_id:
                self.continued.add(identity)
            rider = person["bbox"]
            replacements[identity] = {
                **person, "class_name": "motorcycle", "track_id": bike_id,
                "confidence": confidence, "rider_merged": True, "interpolated": True,
                "bbox": [min(box[0], rider[0]), min(box[1], rider[1]),
                         max(box[2], rider[2]), max(box[3], rider[3])],
            }
        self.continued.intersection_update(replacements)
        return [replacements.get(item["track_id"], item) for item in items]
