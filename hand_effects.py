
import cv2
import numpy as np
import mediapipe as mp
import math
import random
import time
import sys

WIN = "Hand Effects"
VIEW_W = 960


# ================= GESTURE =================

def dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def finger_states(pts):
    thumb = dist(pts[4], pts[17]) > dist(pts[3], pts[17]) * 1.05

    fingers = [thumb]

    for tip, pip in [
        (8, 6), (12, 10), (16, 14), (20, 18)
    ]:
        fingers.append(
            dist(pts[tip], pts[0]) >
            dist(pts[pip], pts[0]) * 1.08
        )

    return fingers


def detect_gestures(hands):
    if not hands:
        return None

    # Dua tangan membentuk hati
    if len(hands) == 2:
        a = hands[0]["pts"]
        b = hands[1]["pts"]

        size = (
            dist(a[0], a[12]) +
            dist(b[0], b[12])
        ) / 2

        if (
            dist(a[4], b[4]) < size * 0.65
            and dist(a[8], b[8]) < size * 0.75
        ):
            return "love"

    for hand in hands:
        pts = hand["pts"]
        f = finger_states(pts)

        # 🤟 Disco
        if f[0] and f[1] and not f[2] and not f[3] and f[4]:
            return "disco"

        # 👎👎 Rain
        thumb_down = pts[4][1] > pts[2][1] + 15
        other_closed = not any(f[1:])

        if thumb_down and other_closed:
            if len(hands) == 2:
                other = hands[1] if hand is hands[0] else hands[0]
                op = other["pts"]
                of = finger_states(op)

                if (
                    op[4][1] > op[2][1] + 15
                    and not any(of[1:])
                ):
                    return "rain"

    # Kepalkan tangan untuk mode normal
    for hand in hands:
        if not any(finger_states(hand["pts"])):
            return "stop"

    return None


# ================= LOVE EFFECT =================

# (terang, dasar, gelap) dalam BGR -> hati ala emoji
HEART_PALETTE = [
    ((215, 205, 255), (170, 130, 255), (110, 70, 220)),   # pink
    ((228, 220, 255), (195, 165, 255), (135, 105, 232)),  # pink muda
    ((195, 218, 255), (140, 170, 255), (90, 110, 225)),   # coral
    ((190, 228, 255), (150, 196, 255), (100, 140, 230)),  # peach
    ((195, 175, 255), (125, 95, 255), (70, 40, 200)),     # pink tua
]


def make_heart_sprite(palette, n=160):
    """Hati glossy: gradasi, rim lebih gelap, dan kilau putih."""
    light, base, dark = [np.array(c, np.float32) for c in palette]

    t = np.linspace(0, 2 * np.pi, 240)
    px = 16 * np.sin(t) ** 3
    py = (
        13 * np.cos(t) - 5 * np.cos(2 * t)
        - 2 * np.cos(3 * t) - np.cos(4 * t)
    )
    k = n * 0.92 / 34
    pts = np.stack([
        n / 2 + px * k,
        n / 2 - (py + 2.5) * k
    ], axis=1).astype(np.int32)

    mask = np.zeros((n, n), np.uint8)
    cv2.fillPoly(mask, [pts], 255, cv2.LINE_AA)

    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32) / n
    d = np.sqrt((xx - 0.38) ** 2 + (yy - 0.34) ** 2)
    g = np.clip(d / 0.62, 0, 1)[..., None]
    col = light * (1 - g) + base * g

    dt = cv2.distanceTransform((mask > 127).astype(np.uint8), cv2.DIST_L2, 5)
    rim = np.clip(1 - dt / (n * 0.07), 0, 1)[..., None] * 0.75
    col = col * (1 - rim) + dark * rim

    hl = np.zeros((n, n), np.float32)
    cv2.ellipse(
        hl, (int(n * 0.31), int(n * 0.29)),
        (int(n * 0.11), int(n * 0.055)), -35, 0, 360, 1.0, -1, cv2.LINE_AA
    )
    hl = cv2.GaussianBlur(hl, (0, 0), n * 0.018)[..., None] * 0.9
    col = col * (1 - hl) + 255 * hl

    return np.clip(col, 0, 255).astype(np.uint8), mask


def make_star_sprite(color, n=96):
    """Sparkle bintang 4 sudut dengan glow lembut."""
    c = n / 2
    pts = []
    for i in range(8):
        r = n * 0.46 if i % 2 == 0 else n * 0.09
        a = i * math.pi / 4 - math.pi / 2
        pts.append((c + math.cos(a) * r, c + math.sin(a) * r))

    star = np.zeros((n, n), np.uint8)
    cv2.fillPoly(star, [np.array(pts, np.int32)], 255, cv2.LINE_AA)

    glow = cv2.GaussianBlur(star, (0, 0), n * 0.07).astype(np.float32)
    alpha = np.clip(star.astype(np.float32) + glow * 0.8, 0, 255)

    rgb = np.empty((n, n, 3), np.uint8)
    rgb[:] = color
    return rgb, alpha.astype(np.uint8)


def blit(frame, rgb, a, cx, cy, opacity=1.0):
    """Tempel sprite (warna + alpha) ke frame dengan clipping."""
    h, w = frame.shape[:2]
    sh, sw = a.shape

    x0 = int(cx - sw / 2)
    y0 = int(cy - sh / 2)

    fx0, fy0 = max(x0, 0), max(y0, 0)
    fx1, fy1 = min(x0 + sw, w), min(y0 + sh, h)

    if fx0 >= fx1 or fy0 >= fy1:
        return

    sx0, sy0 = fx0 - x0, fy0 - y0
    sx1, sy1 = sx0 + (fx1 - fx0), sy0 + (fy1 - fy0)

    alpha = a[sy0:sy1, sx0:sx1].astype(np.float32)[..., None] * (opacity / 255)
    roi = frame[fy0:fy1, fx0:fx1]

    roi[:] = (
        roi * (1 - alpha) + rgb[sy0:sy1, sx0:sx1] * alpha
    ).astype(np.uint8)


class HeartEffect:
    MAX_HEARTS = 90
    MAX_STARS = 45

    def __init__(self):
        self.hearts = []
        self.stars = []
        self.t = 0

        self.heart_base = [make_heart_sprite(p) for p in HEART_PALETTE]
        self.star_base = [
            make_star_sprite((255, 255, 255)),
            make_star_sprite((90, 215, 255)),
        ]
        self.cache = {}

    def _sprite(self, kind, idx, size):
        size = max(4, int(size))
        key = (kind, idx, size)

        if key not in self.cache:
            rgb, a = (
                self.heart_base[idx] if kind == "h" else self.star_base[idx]
            )
            self.cache[key] = (
                cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA),
                cv2.resize(a, (size, size), interpolation=cv2.INTER_AREA),
            )

        return self.cache[key]

    def emit(self, x, y, span):
        """Semburkan hati + sparkle dari titik tengah dua tangan."""
        s = float(np.clip(span / 180, 0.6, 1.6))

        for _ in range(3):
            if len(self.hearts) >= self.MAX_HEARTS:
                break

            big = random.random() < 0.15

            self.hearts.append({
                "x": x + random.gauss(0, 38 * s),
                "y": y + random.gauss(-10 * s, 26 * s),
                "vx": random.uniform(-0.45, 0.45),
                "vy": random.uniform(-1.5, -0.4),
                "size": (
                    random.uniform(34, 48) if big
                    else random.uniform(9, 30)
                ) * s,
                "life": random.uniform(1.2, 2.4),
                "age": 0.0,
                "phase": random.uniform(0, 6.28),
                "idx": random.randrange(len(self.heart_base)),
            })

        for _ in range(2):
            if len(self.stars) >= self.MAX_STARS:
                break

            life = random.uniform(0.5, 1.1)

            self.stars.append({
                "x": x + random.gauss(0, 60 * s),
                "y": y + random.gauss(-10 * s, 45 * s),
                "vy": random.uniform(-0.5, 0.0),
                "size": random.uniform(10, 24) * s,
                "life": life,
                "max": life,
                "idx": random.randrange(2),
            })

    def draw(self, frame, dt, anchor=None):
        """anchor = (x, y, span) -> hati besar berdenyut di tengah."""
        self.t += dt
        step = dt * 60

        for p in self.hearts:
            p["age"] += dt
            p["life"] -= dt
            p["x"] += (p["vx"] + math.sin(p["age"] * 4 + p["phase"]) * 0.35) * step
            p["y"] += p["vy"] * step

            fade_in = min(1.0, p["age"] / 0.15)
            fade_out = min(1.0, max(p["life"], 0) / 0.5)
            pulse = 1 + 0.06 * math.sin(p["age"] * 8 + p["phase"])

            rgb, a = self._sprite("h", p["idx"], p["size"] * pulse)
            blit(frame, rgb, a, p["x"], p["y"], fade_in * fade_out)

        for s in self.stars:
            s["life"] -= dt
            s["y"] += s["vy"] * step

            k = max(s["life"], 0) / s["max"]
            twinkle = math.sin(math.pi * (1 - k))

            rgb, a = self._sprite("s", s["idx"], s["size"] * (0.3 + 0.7 * twinkle))
            blit(frame, rgb, a, s["x"], s["y"], min(1.0, twinkle * 1.5))

        if anchor is not None:
            ax, ay, span = anchor
            s = float(np.clip(span / 180, 0.6, 1.6))
            size = 58 * s * (1 + 0.08 * math.sin(self.t * 6))

            rgb, a = self._sprite("h", 0, size)
            blit(frame, rgb, a, ax, ay - 12 * s)

        self.hearts = [p for p in self.hearts if p["life"] > 0]
        self.stars = [p for p in self.stars if p["life"] > 0]
        # cache dibersihkan kalau kebanyakan variasi ukuran
        if len(self.cache) > 600:
            self.cache.clear()

# ================= RAIN EFFECT =================

class RainEffect:
    def __init__(self):
        self.drops = []
        self.bolt = None
        self.bolt_time = 0
        self.flash = 0

    def draw(self, frame, dt):
        h, w = frame.shape[:2]

        for _ in range(18):
            self.drops.append([
                random.randint(0, w),
                random.randint(-100, 0),
                random.randint(900, 1500)
            ])

        layer = np.zeros_like(frame)

        for d in self.drops:
            d[1] += d[2] * dt

            cv2.line(
                layer,
                (int(d[0]), int(d[1])),
                (int(d[0] - 5), int(d[1] - 25)),
                (255, 220, 190), 1
            )

        self.drops = [
            d for d in self.drops if d[1] < h
        ]

        out = cv2.addWeighted(frame, 1, layer, 0.8, 0)

        if self.bolt_time <= 0 and random.random() < 0.04:
            self.bolt = self.make_bolt(w, h)
            self.bolt_time = 0.3
            self.flash = 0.4

        if self.bolt is not None and self.bolt_time > 0:
            self.bolt_time -= dt

            glow = np.zeros_like(frame)

            cv2.polylines(
                glow, [self.bolt], False,
                (255, 220, 180), 10
            )

            glow = cv2.GaussianBlur(glow, (0, 0), 8)
            out = cv2.add(out, glow)

            cv2.polylines(
                out, [self.bolt], False,
                (255, 255, 255), 2
            )

        if self.flash > 0:
            out = cv2.addWeighted(
                out, 1,
                np.full_like(out, 255),
                self.flash, 0
            )

            self.flash -= dt * 2

        return out

    @staticmethod
    def make_bolt(w, h):
        x = random.randint(int(w * 0.2), int(w * 0.8))
        y = 0

        pts = [(x, y)]

        while y < h:
            y += random.randint(25, 55)
            x += random.randint(-40, 40)
            pts.append((x, y))

        return np.array(pts, np.int32)


# ================= DISCO EFFECT =================

class DiscoEffect:
    def __init__(self):
        self.t = 0
        self.frame_count = 0
        self.cached_mask = None

        # BGR neon
        self.colors = [
            (255, 0, 255),    # magenta
            (0, 255, 255),    # kuning
            (255, 255, 0),    # cyan
            (0, 255, 90),     # hijau
            (0, 120, 255),    # oranye
            (130, 0, 255),    # pink merah
            (255, 70, 0),     # biru
            (255, 0, 170),    # ungu
        ]

        # warna lingkaran besar
        circle_colors = [
            (200, 225, 40),   # teal
            (60, 235, 190),   # lime
            (255, 0, 255),    # magenta
            (0, 230, 255),    # kuning
            (255, 160, 0),    # biru muda
            (120, 60, 255),   # pink
            (60, 255, 120),   # hijau
            (255, 220, 60),   # cyan
        ]

        rng = random.Random(7)
        self.circles = [
            {
                "color": circle_colors[i],
                "r": rng.uniform(0.07, 0.17),
                "ax": rng.uniform(0.15, 0.42),
                "ay": rng.uniform(0.15, 0.40),
                "fx": rng.uniform(0.15, 0.45),
                "fy": rng.uniform(0.15, 0.45),
                "px": rng.uniform(0, 6.28),
                "py": rng.uniform(0, 6.28),
            }
            for i in range(8)
        ]

        # sumber laser (posisi relatif) di tepi layar
        self.emitters = [
            (0.0, 0.0), (0.5, 0.0), (1.0, 0.0),
            (0.0, 0.5), (1.0, 0.5),
            (0.0, 1.0), (0.5, 1.0), (1.0, 1.0),
        ]

    def draw(self, frame, dt, segmenter):
        self.t += dt
        self.frame_count += 1
        t = self.t

        h, w = frame.shape[:2]

        # Render background di resolusi kecil biar ringan
        sw = 480
        sh = int(sw * h / w)
        small = cv2.resize(frame, (sw, sh))

        # Segmentasi orang, di-update tiap 3 frame
        if self.cached_mask is None or self.frame_count % 3 == 0:
            rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
            result = segmenter.process(rgb)

            mask = cv2.GaussianBlur(
                result.segmentation_mask.astype(np.float32), (0, 0), 2
            )
            self.cached_mask = np.clip((mask - 0.15) / 0.65, 0, 1)

        # --- lingkaran besar semi-transparan ---
        circles = np.zeros_like(small)

        for c in self.circles:
            cx = int(sw * (0.5 + c["ax"] * math.sin(t * c["fx"] + c["px"])))
            cy = int(sh * (0.5 + c["ay"] * math.sin(t * c["fy"] + c["py"])))
            cv2.circle(
                circles, (cx, cy), int(sw * c["r"]),
                c["color"], -1, cv2.LINE_AA
            )

        # --- beam lebar dari atas ---
        beams = np.zeros_like(small)
        n_beams = 6

        for i in range(n_beams):
            sx = sw * (0.08 + 0.84 * i / (n_beams - 1))
            ang = math.pi / 2 + math.sin(t * 0.7 + i * 1.3) * 0.75
            spread = 0.17 + 0.05 * math.sin(t * 1.1 + i)
            L = sw

            tri = np.array([
                (sx, -5),
                (sx + math.cos(ang - spread) * L, -5 + math.sin(ang - spread) * L),
                (sx + math.cos(ang + spread) * L, -5 + math.sin(ang + spread) * L),
            ], np.int32)

            cv2.fillPoly(
                beams, [tri],
                self.colors[(i + int(t * 1.2)) % len(self.colors)],
                cv2.LINE_AA
            )

        # wash warna berputar biar background penuh warna
        for i in range(10):
            a0 = t * 0.4 + i * math.pi / 5
            tri = np.array([
                (sw // 2, sh // 2),
                (sw // 2 + math.cos(a0) * sw, sh // 2 + math.sin(a0) * sw),
                (sw // 2 + math.cos(a0 + 0.5) * sw, sh // 2 + math.sin(a0 + 0.5) * sw),
            ], np.int32)
            cv2.fillPoly(
                beams, [tri], self.colors[(i + 2) % len(self.colors)],
                cv2.LINE_AA
            )

        beams = cv2.GaussianBlur(beams, (0, 0), 4)

        # --- laser neon ---
        lasers = np.zeros_like(small)

        for ei, (ex, ey) in enumerate(self.emitters):
            ox, oy = ex * sw, ey * sh
            base = math.atan2(0.5 - ey, 0.5 - ex)

            for k in range(4):
                ang = (
                    base
                    + math.sin(t * (0.5 + 0.13 * ei) + ei * 1.7 + k * 0.9) * 1.1
                    + (k - 1.5) * 0.38
                )

                end = (
                    int(ox + math.cos(ang) * sw * 1.6),
                    int(oy + math.sin(ang) * sw * 1.6),
                )

                color = self.colors[(ei * 4 + k + int(t * 1.5)) % len(self.colors)]

                cv2.line(
                    lasers, (int(ox), int(oy)), end, color,
                    2 if k % 2 == 0 else 1, cv2.LINE_AA
                )

        glow = cv2.GaussianBlur(lasers, (0, 0), 3)
        lasers = cv2.addWeighted(lasers, 1.0, glow, 1.2, 0)

        # --- gabung background ---
        background = (small * 0.12).astype(np.uint8)
        background = cv2.addWeighted(background, 1, circles, 0.75, 0)
        background = cv2.add(background, (beams * 0.8).astype(np.uint8))
        background = cv2.add(background, lasers)

        bg_full = cv2.resize(
            background, (w, h), interpolation=cv2.INTER_LINEAR
        ).astype(np.float32)

        mask_full = cv2.resize(
            self.cached_mask, (w, h), interpolation=cv2.INTER_LINEAR
        )[..., None]

        # --- tint warna berganti di badan ---
        hue = int((t * 28) % 180)
        tint = cv2.cvtColor(
            np.uint8([[[hue, 190, 255]]]), cv2.COLOR_HSV2BGR
        )[0, 0].astype(np.float32) / 255

        person = frame.astype(np.float32)
        person = person * (0.35 + 0.65 * tint) * 0.8 + person * 0.2

        out = person * mask_full + bg_full * (1 - mask_full)

        return np.clip(out, 0, 255).astype(np.uint8)


# ================= HAND TRACKER =================

class HandTracker:
    def __init__(self):
        if not hasattr(mp, "solutions"):
            sys.exit(
                "Gunakan MediaPipe 0.10.x yang mendukung solutions."
            )

        self.hands = mp.solutions.hands.Hands(
            max_num_hands=2,
            model_complexity=0,
            min_detection_confidence=0.6,
            min_tracking_confidence=0.5
        )

        self.draw = mp.solutions.drawing_utils
        self.connections = mp.solutions.hands.HAND_CONNECTIONS

        self.segmenter = mp.solutions.selfie_segmentation.SelfieSegmentation(
            model_selection=1
        )

    def process(self, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = self.hands.process(rgb)

        hands = []

        if result.multi_hand_landmarks:
            for lm in result.multi_hand_landmarks:
                pts = [
                    (p.x * frame.shape[1], p.y * frame.shape[0])
                    for p in lm.landmark
                ]

                hands.append({
                    "pts": pts,
                    "lm": lm
                })

        return hands

    def draw_hands(self, frame, hands):
        for hand in hands:
            self.draw.draw_landmarks(
                frame,
                hand["lm"],
                self.connections,
                self.draw.DrawingSpec(
                    color=(0, 0, 255), thickness=-1, circle_radius=3
                ),
                self.draw.DrawingSpec(
                    color=(255, 255, 255), thickness=2
                )
            )

    def close(self):
        self.hands.close()
        self.segmenter.close()


# ================= MAIN =================

def main():
    cap = None
    tracker = None

    try:
        cap = cv2.VideoCapture(0)

        if not cap.isOpened():
            print("Kamera tidak ditemukan.")
            return

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

        tracker = HandTracker()

        hearts = HeartEffect()
        rain = RainEffect()
        disco = DiscoEffect()

        mode = None
        last = time.time()

        heart_timer = 0
        love_center = (VIEW_W // 2, 300)
        love_span = 160

        cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)

        while True:
            ok, frame = cap.read()

            if not ok:
                break

            frame = cv2.flip(frame, 1)

            height = int(
                frame.shape[0] * VIEW_W / frame.shape[1]
            )

            frame = cv2.resize(
                frame,
                (VIEW_W, height)
            )

            now = time.time()
            dt = min(now - last, 0.1)
            last = now

            hands = tracker.process(frame)
            gesture = detect_gestures(hands)

            # Mode berubah hanya saat gesture baru terdeteksi
            if gesture is not None:
                mode = gesture

            anchor = None

            # LOVE
            if mode == "love":
                if gesture == "love" and len(hands) == 2:
                    a = hands[0]["pts"]
                    b = hands[1]["pts"]

                    cx = np.mean([
                        a[4][0], a[8][0],
                        b[4][0], b[8][0]
                    ])

                    cy = np.mean([
                        a[4][1], a[8][1],
                        b[4][1], b[8][1]
                    ])

                    love_center = (cx, cy)

                    love_span = (
                        dist(a[0], a[12]) + dist(b[0], b[12])
                    ) / 2

                    # Hati besar berdenyut hanya saat pose hati aktif
                    anchor = (cx, cy, love_span)

                # Hati terus muncul sampai mode diganti
                heart_timer += dt

                if heart_timer >= 0.08:
                    hearts.emit(
                        love_center[0],
                        love_center[1],
                        love_span
                    )

                    heart_timer = 0

            # RAIN
            elif mode == "rain":
                frame = rain.draw(frame, dt)

            # DISCO
            elif mode == "disco":
                frame = disco.draw(
                    frame, dt, tracker.segmenter
                )

            # Hati digambar di semua mode, jadi sisa hati
            # tetap melayang dan fade saat pindah ke disco
            hearts.draw(frame, dt, anchor)

            tracker.draw_hands(frame, hands)

            cv2.putText(
                frame,
                f"MODE: {mode if mode else 'NORMAL'}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )

            cv2.imshow(WIN, frame)

            key = cv2.waitKey(1) & 0xFF

            # Keluar dengan Q atau ESC
            if key in (ord("q"), 27):
                break

            # Fullscreen
            if key == ord("f"):
                current = cv2.getWindowProperty(
                    WIN, cv2.WND_PROP_FULLSCREEN
                )

                cv2.setWindowProperty(
                    WIN,
                    cv2.WND_PROP_FULLSCREEN,
                    cv2.WINDOW_NORMAL if current else cv2.WINDOW_FULLSCREEN
                )

            # Deteksi tombol X
            try:
                visible = cv2.getWindowProperty(
                    WIN, cv2.WND_PROP_VISIBLE
                )

                if visible < 1:
                    break

            except cv2.error:
                break

    finally:
        if cap is not None:
            cap.release()

        if tracker is not None:
            tracker.close()

        cv2.destroyAllWindows()

        for _ in range(5):
            cv2.waitKey(1)


if __name__ == "__main__":
    main()
