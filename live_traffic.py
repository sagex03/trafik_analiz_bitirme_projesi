"""Camera-specific road geometry and time-based candidates for live tracks."""

from collections import Counter, defaultdict, deque
from dataclasses import asdict, dataclass
from hashlib import sha256
from itertools import combinations
import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile

SIDES = ("Sol", "Sağ", "İki taraf", "Bölge dışı")
DIRECTIONS = {"Ayarlanmadı": None, "Ekranda yukarı": (0, -1), "Ekranda aşağı": (0, 1),
              "Ekranda sola": (-1, 0), "Ekranda sağa": (1, 0)}
RISK_STYLES = {
    "Yakınlaşma": ((30, 30, 240), "YAKINLASMA"),
    "Ani durma": ((0, 155, 255), "ANI DURMA"),
    "Ters yön": ((210, 65, 180), "TERS YON"),
}
MOTOR_VEHICLES = {"car", "truck", "bus", "motorcycle"}
ROAD_USERS = MOTOR_VEHICLES | {"person", "bicycle"}


@dataclass(frozen=True)
class RoadProfile:
    count_y: int = 72
    top_y: int = 32
    bottom_y: int = 98
    top_x: tuple = (29, 44, 65)
    bottom_x: tuple = (1, 49, 99)
    left_direction: str = "Ayarlanmadı"
    right_direction: str = "Ayarlanmadı"
    left_count_length: int = 100
    right_count_length: int = 100
    count_lines: tuple | None = None

    def __post_init__(self):
        if not 0 <= self.top_y < self.count_y < self.bottom_y <= 100:
            raise ValueError("Sayım çizgisi yol bölgesinin üst ve alt sınırı arasında olmalı.")
        for xs in (self.top_x, self.bottom_x):
            if len(xs) != 3 or not 0 <= xs[0] < xs[1] < xs[2] <= 100:
                raise ValueError("Her sırada sol kenar, ayırıcı ve sağ kenar bu sırada olmalı.")
        if self.left_direction not in DIRECTIONS or self.right_direction not in DIRECTIONS:
            raise ValueError("Geçersiz yol yönü.")
        if not all(5 <= length <= 100 for length in (self.left_count_length, self.right_count_length)):
            raise ValueError("Sayım çizgisi uzunlukları %5 ile %100 arasında olmalı.")
        if self.count_lines is not None:
            if (len(self.count_lines) != 2 or any(len(line) != 2 for line in self.count_lines)
                    or any(len(point) != 2 or not all(0 <= axis <= 100 for axis in point)
                           for line in self.count_lines for point in line)):
                raise ValueError("Her çizgi için görüntü içinde iki uç noktası seç.")
            for start, end in self.count_lines:
                if math.dist(start, end) < 1:
                    raise ValueError("Sayım çizgisinin iki ucu birbirinden uzak olmalı.")

    def edges(self, y):
        ratio = (y - self.top_y) / (self.bottom_y - self.top_y)
        return tuple(a + ratio * (b - a) for a, b in zip(self.top_x, self.bottom_x))

    def counting_edges(self):
        left, divider, right = self.edges(self.count_y)
        return (divider - (divider - left) * self.left_count_length / 100, divider,
                divider + (right - divider) * self.right_count_length / 100)

    def counting_side(self, x):
        left, divider, right = self.counting_edges()
        if left <= x <= right:
            return "Sol" if x < divider else "Sağ"
        return "Bölge dışı"

    def counting_segments(self):
        if self.count_lines is not None:
            return self.count_lines
        left, divider, right = self.counting_edges()
        return (((left, self.count_y), (divider, self.count_y)),
                ((divider, self.count_y), (right, self.count_y)))

    def side(self, point):
        x, y = point
        if self.top_y <= y <= self.bottom_y:
            left, divider, right = self.edges(y)
            if left <= x <= right:
                return "Sol" if x < divider else "Sağ"
        return "Bölge dışı"

    def direction(self, side):
        if side == "Sol":
            return DIRECTIONS[self.left_direction]
        if side == "Sağ":
            return DIRECTIONS[self.right_direction]
        return None


def profile_path(directory, address):
    return directory / ("live_road_" + sha256(address.encode()).hexdigest() + ".json")


def load_road_profile(directory, address):
    try:
        values = json.loads(profile_path(directory, address).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return RoadProfile()
    values["top_x"] = tuple(values["top_x"])
    values["bottom_x"] = tuple(values["bottom_x"])
    if values.get("count_lines") is not None:
        values["count_lines"] = tuple(tuple(tuple(p) for p in line) for line in values["count_lines"])
    return RoadProfile(**values)


def save_road_profile(directory, address, profile):
    save_camera_json(profile_path(directory, address), asdict(profile))


def save_camera_json(path, values):
    directory = path.parent
    directory.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=directory, delete=False) as file:
        temporary = Path(file.name)
        try:
            json.dump(values, file, ensure_ascii=False, indent=2)
            file.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


@dataclass(frozen=True)
class Observation:
    time: float
    x: float
    y: float
    height: float
    side: str
    label: str


def velocity(start, end):
    dt = end.time - start.time
    return ((end.x - start.x) / dt, (end.y - start.y) / dt)


class LiveTraffic:
    """Count line crossings and keep one counter entry per continuous event."""

    def __init__(self, profile, width, height):
        self.profile = profile
        self.width = width
        self.height = height
        self.segments = {}
        for side, (start, end) in zip(SIDES[:2], profile.counting_segments()):
            x1, y1 = start[0] * width / 100, start[1] * height / 100
            x2, y2 = end[0] * width / 100, end[1] * height / 100
            horizontal = abs(x2 - x1) >= abs(y2 - y1)
            if (horizontal and x1 > x2) or (not horizontal and y1 > y2):
                x1, y1, x2, y2 = x2, y2, x1, y1
            dx, dy = x2 - x1, y2 - y1
            self.segments[side] = (x1, y1, dx, dy, math.hypot(dx, dy), horizontal)
        self.history = {}
        self.last_line = {}
        self.crossing_candidates = {}
        self.directions = {side: defaultdict(Counter) for side in SIDES}
        self.passes = {side: Counter() for side in SIDES}
        self.risk_counts = {side: Counter() for side in SIDES}
        self.pending = {}
        self.active = {}
        self.recent_events = deque(maxlen=1000)
        self.vehicle_samples = Counter()
        self.frame_samples = 0

    def _side(self, x, y):
        return self.profile.side((100 * x / self.width, 100 * y / self.height))

    def _crossing(self, identity, observation):
        crossings = []
        for side, (x1, y1, dx, dy, length, horizontal) in self.segments.items():
            key = (identity, side)
            distance = (dx * (observation.y - y1) - dy * (observation.x - x1)) / length
            if abs(distance) < max(5, self.height * 0.012):
                continue
            previous = self.last_line.get(key)
            if previous is None or (previous[1] < 0) == (distance < 0):
                self.last_line[key] = observation, distance
                self.crossing_candidates.pop(key, None)
                continue
            candidate = self.crossing_candidates.setdefault(key, (observation, distance))
            if observation.time - candidate[0].time < 0.16:
                continue
            self.last_line[key] = observation, distance
            self.crossing_candidates.pop(key, None)
            first, old_distance = previous
            second, new_distance = candidate
            ratio = old_distance / (old_distance - new_distance)
            x = first.x + ratio * (second.x - first.x)
            y = first.y + ratio * (second.y - first.y)
            along = ((x - x1) * dx + (y - y1) * dy) / (length * length)
            if -1e-9 <= along <= 1 + 1e-9:
                directions = ("Yukarı", "Aşağı") if horizontal else ("Sağa", "Sola")
                crossings.append((side, directions[int(new_distance > 0)], x, y, second.label))
        # A shared endpoint is a single crossing, assigned to the right side.
        if len(crossings) == 2 and math.dist(crossings[0][2:4], crossings[1][2:4]) < 1e-6:
            crossings.pop(0)
        for side, direction, _, _, label in crossings:
            self.passes[side][label] += 1
            self.directions[side][direction][label] += 1

    def reset_tracking(self):
        for event in self.active.values():
            self._close_event(event, "Bağlantı kesildi")
        for state in (self.history, self.last_line, self.crossing_candidates, self.pending, self.active):
            state.clear()

    def _approaching(self, a, b, va, vb):
        if not ({a.label, b.label} & MOTOR_VEHICLES):
            return False
        dx, dy = b.x - a.x, b.y - a.y
        vx, vy = vb[0] - va[0], vb[1] - va[1]
        scale = max(12, min(a.height, b.height))
        speed = math.hypot(vx, vy)
        if speed < 0.3 * scale:
            return False
        ttc = -(dx * vx + dy * vy) / (speed * speed)
        separation = math.hypot(dx, dy)
        closest = math.hypot(dx + vx * ttc, dy + vy * ttc)
        return (0.12 <= ttc <= 1.5 and 0.35 * scale < separation <= 2.4 * scale
                and closest <= 0.55 * scale
                and abs(dy) <= 1.6 * scale)

    @staticmethod
    def _close_event(event, status):
        event["record"]["bitiş_saniyesi"] = round(event["last_seen"], 2)
        event["record"]["durum"] = status

    def _update_events(self, signals, timestamp):
        for key, event in list(self.active.items()):
            if timestamp - event["last_seen"] > 0.8:
                self._close_event(event, "Bitti")
                del self.active[key]
        self.pending = {key: value for key, value in self.pending.items()
                        if key in signals and timestamp - value[1] <= 0.45}
        for key, side in signals.items():
            if key in self.active:
                self.active[key]["last_seen"] = timestamp
                self.active[key]["record"]["son_sinyal_saniyesi"] = round(timestamp, 2)
                continue
            first, _ = self.pending.get(key, (timestamp, timestamp))
            self.pending[key] = first, timestamp
            # The stop signal already requires sustained slow motion after braking.
            minimum_duration = {"Yakınlaşma": 0.25, "Ani durma": 0.0, "Ters yön": 0.4}
            kind, identities = key
            if timestamp - first < minimum_duration[kind]:
                continue
            self.pending.pop(key, None)
            record = {"tür": kind, "bölge": side, "takip_id": list(identities),
                      "oturum_saniyesi": round(timestamp, 2),
                      "başlangıç_saniyesi": round(first, 2),
                      "son_sinyal_saniyesi": round(timestamp, 2),
                      "bitiş_saniyesi": None, "durum": "Sürüyor"}
            self.active[key] = {"last_seen": timestamp, "record": record}
            self.risk_counts[side][kind] += 1
            self.recent_events.append(record)
        overlays = defaultdict(list)
        for kind, identities in self.active:
            for identity in identities:
                overlays[identity].append(kind)
        return overlays

    def update(self, items, timestamp):
        current = {}
        visible = {side: Counter() for side in SIDES}
        self.history = {key: track for key, track in self.history.items()
                        if timestamp - track[-1].time <= 0.75}
        self.last_line = {key: obs for key, obs in self.last_line.items()
                          if timestamp - self.crossing_candidates.get(key, obs)[0].time <= 0.75}
        self.crossing_candidates = {key: obs for key, obs in self.crossing_candidates.items()
                                    if key in self.last_line}
        for item in items:
            identity = item["track_id"]
            x1, y1, x2, y2 = item["bbox"]
            x = (x1 + x2) / 2
            side = self._side(x, y2)
            observation = Observation(timestamp, x, y2, y2 - y1, side, item["class_name"])
            visible[side][observation.label] += 1
            if item.get("interpolated"):
                continue
            self._crossing(identity, observation)
            track = self.history.setdefault(identity, deque())
            if track and timestamp - track[-1].time > 0.45:
                track.clear()
            while track and timestamp - track[0].time > 1.7:
                track.popleft()
            track.append(observation)
            if side != "Bölge dışı" and observation.label in ROAD_USERS:
                current[identity] = track

        self.frame_samples += 1
        for side in SIDES[:2]:
            self.vehicle_samples[side] += sum(visible[side][name] for name in MOTOR_VEHICLES)

        signals = {}
        moving = []
        for identity, track in current.items():
            now = track[-1]
            recent = next((obs for obs in reversed(track) if now.time - obs.time >= 0.42), None)
            if recent is None:
                continue
            vx, vy = velocity(recent, now)
            moving.append((identity, now, (vx, vy)))
            if now.label not in MOTOR_VEHICLES:
                continue
            speed = math.hypot(vx, vy)
            direction = self.profile.direction(now.side)
            if (direction and now.side == recent.side and speed >= max(10, 0.28 * now.height)
                    and vx * direction[0] + vy * direction[1] <= -0.75 * speed):
                signals["Ters yön", (identity,)] = now.side
            earlier = next((obs for obs in reversed(track) if recent.time - obs.time >= 0.52), None)
            if earlier is not None:
                before = math.hypot(*velocity(earlier, recent))
                if before >= max(18, 0.60 * now.height) and speed <= min(0.22 * before, 0.18 * now.height):
                    signals["Ani durma", (identity,)] = now.side

        for (id_a, a, va), (id_b, b, vb) in combinations(moving, 2):
            if self._approaching(a, b, va, vb):
                side = a.side if a.side == b.side else "İki taraf"
                signals["Yakınlaşma", tuple(sorted((id_a, id_b)))] = side

        overlays = self._update_events(signals, timestamp)
        return visible, overlays

    def report(self, visible):
        return {
            "visible": dict(sum(visible.values(), Counter())),
            "passes": dict(sum(self.passes.values(), Counter())),
            "visible_by_side": {side: dict(values) for side, values in visible.items()},
            "passes_by_side": {side: dict(values) for side, values in self.passes.items()},
            "passes_by_direction": {side: {direction: dict(counts) for direction, counts in values.items()}
                                    for side, values in self.directions.items()},
            "risk_by_side": {side: dict(values) for side, values in self.risk_counts.items()},
            "recent_risk_events": [dict(event) for event in list(self.recent_events)[-3:]],
            "risk_history": [dict(event) for event in self.recent_events],
            "average_density_by_side": {side: self.vehicle_samples[side] / self.frame_samples
                                        for side in SIDES[:2]} if self.frame_samples else {},
        }
