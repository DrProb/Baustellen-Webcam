#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Testmodus ohne echtes YOLO-Modell
=================================

Start:   python test_anonymisierung.py          (oder: python main.py --selftest)
Demo:    python test_anonymisierung.py --demo demo_ausgabe/
         speichert ein synthetisches Testbild, das Ergebnis und eine Ansicht mit Kacheln/Boxen

Die YOLO-Attrappe "FakeSegModel" verhält sich nach außen wie ein Ultralytics-Modell
(model.predict(...) -> results[0].boxes / .masks), erkennt aber nur magentafarbene Figuren:
  * Sie bildet die YOLO-Vorverarbeitung nach (Skalieren + Letterbox-Rand) und sucht die
    Figuren IN DER MODELLEINGABE. Figuren, die dort kleiner als `min_height` Pixel sind,
    "übersieht" sie – so wie ein echtes Netz sehr kleine Personen übersieht.
  * Boxen rechnet sie wie Ultralytics auf die Eingabegröße (Ganzbild bzw. Kachel) zurück.
  * Masken liefert sie je nach Modus in Originalgröße (wie retina_masks=True), im
    Letterbox-Format oder absichtlich fehlerhaft (verschoben, leer, falsche Größe, fehlend).

Damit lassen sich Koordinatentransformationen, Kachelung, Maskenlogik, Fehlerbehandlung und
Benchmark prüfen. Über die Erkennungsqualität eines echten YOLO-Modells sagen diese Tests
NICHTS aus – dafür braucht es echte, annotierte Baustellenbilder.
"""

import contextlib
import io
import json
import logging
import os
import sys
import tempfile
import unittest
from unittest import mock

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import benchmark  # noqa: E402
import durchsehen  # noqa: E402
import evaluation  # noqa: E402
import main as core  # noqa: E402

MAGENTA = (255, 0, 255)          # BGR – kommt im synthetischen Hintergrund nie vor


# ---------------------------------------------------------------------------
# YOLO-Attrappe
# ---------------------------------------------------------------------------
class FakeBoxes:
    def __init__(self, xyxy, conf, cls):
        self.xyxy = xyxy
        self.conf = conf
        self.cls = cls

    def __len__(self):
        return len(self.xyxy)


class FakeMasks:
    def __init__(self, data):
        self.data = data


class FakeResult:
    def __init__(self, boxes, masks):
        self.boxes = boxes
        self.masks = masks


def magenta_pixels(image):
    return (image[:, :, 0] > 127) & (image[:, :, 1] < 128) & (image[:, :, 2] > 127)


class FakeSegModel:
    """YOLO-Attrappe: erkennt magentafarbene Figuren (siehe Moduldokumentation)."""
    task = "segment"

    def __init__(self, min_height=12, mask_mode="retina", fail=None):
        self.min_height = min_height     # Mindesthöhe in Pixeln der MODELLEINGABE
        self.mask_mode = mask_mode       # retina | letterbox | shifted | empty | none | wrongshape
        self.fail = fail                 # None | "predict" | "nan"
        self.calls = []                  # ((Breite, Höhe), imgsz) je Aufruf

    def predict(self, source, imgsz, conf, classes, retina_masks, device, verbose, **kwargs):
        if self.fail == "predict":
            raise RuntimeError("Simulierter Modellfehler " + "1234567890 " * 300)
        image = source
        h0, w0 = image.shape[:2]
        self.calls.append(((w0, h0), imgsz))
        r, new_w, new_h, top, left, out_h, out_w = core.letterbox_geometry(h0, w0, imgsz)
        # Vorverarbeitung wie YOLO: skalieren und mittig mit Grau (114) auffüllen
        resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        model_input = np.full((out_h, out_w, 3), 114, dtype=np.uint8)
        model_input[top:top + new_h, left:left + new_w] = resized
        # "Netz": zusammenhängende Magenta-Flächen in der Modelleingabe
        found = magenta_pixels(model_input).astype(np.uint8)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(found, connectivity=8)
        original_magenta = magenta_pixels(image)
        boxes = []
        confs = []
        masks = []
        for label in range(1, count):
            x, y, w, h = int(stats[label][0]), int(stats[label][1]), int(stats[label][2]), int(stats[label][3])
            if h < self.min_height:
                continue                                   # zu klein für das "Netz"
            confidence = min(0.95, 0.30 + h / 200.0)
            if confidence < conf:
                continue
            # Box zurück in Eingabekoordinaten (wie Ultralytics scale_boxes): (x - Rand) / r
            bx1 = min(max((x - left) / r, 0.0), w0)
            by1 = min(max((y - top) / r, 0.0), h0)
            bx2 = min(max((x + w - left) / r, 0.0), w0)
            by2 = min(max((y + h - top) / r, 0.0), h0)
            boxes.append([bx1, by1, bx2, by2])
            confs.append(confidence)
            if self.mask_mode == "letterbox":
                masks.append((labels == label).astype(np.float32))
            elif self.mask_mode == "wrongshape":
                masks.append(np.ones((17, 23), dtype=np.float32))
            else:
                # Retina-Maske in Originalgröße – unabhängig von main.unletterbox_mask aus dem
                # Originalbild bestimmt und (wie bei Ultralytics) auf die Box beschnitten.
                mask = np.zeros((h0, w0), dtype=np.float32)
                ix1 = int(np.floor(bx1))
                iy1 = int(np.floor(by1))
                ix2 = int(np.ceil(bx2))
                iy2 = int(np.ceil(by2))
                mask[iy1:iy2, ix1:ix2] = original_magenta[iy1:iy2, ix1:ix2]
                if self.mask_mode == "shifted":            # simulierter Koordinatenfehler
                    mask = np.roll(mask, 60, axis=1)
                    mask[:, :60] = 0
                if self.mask_mode == "empty":
                    mask[:] = 0
                masks.append(mask)
        if self.fail == "nan" and boxes:
            boxes[0][0] = float("nan")
        xyxy = np.array(boxes, dtype=np.float32).reshape(-1, 4)
        conf_array = np.array(confs, dtype=np.float32)
        cls_array = np.zeros(len(boxes), dtype=np.float32)
        mask_data = None
        if boxes and self.mask_mode != "none":
            mask_data = FakeMasks(np.stack(masks))
        return [FakeResult(FakeBoxes(xyxy, conf_array, cls_array), mask_data)]


def fake_loader(**options):
    def loader(model_name):
        return FakeSegModel(**options)
    return loader


# ---------------------------------------------------------------------------
# Synthetische Testszenen
# ---------------------------------------------------------------------------
def make_background(width, height, seed):
    rng = np.random.default_rng(seed)
    image = np.zeros((height, width, 3), dtype=np.uint8)
    image[:, :, 0] = 95      # B
    image[:, :, 1] = 100     # G
    image[:, :, 2] = 90      # R
    noise = rng.integers(-15, 16, size=(height, width, 3))
    image = np.clip(image.astype(np.int32) + noise, 0, 255).astype(np.uint8)
    # ein paar "Gebäudeteile" und ein "Kran" (dunkelgrau, nie magenta)
    cv2.rectangle(image, (int(width * 0.05), int(height * 0.1)), (int(width * 0.3), int(height * 0.5)), (60, 62, 58), -1)
    cv2.rectangle(image, (int(width * 0.55), int(height * 0.05)), (int(width * 0.95), int(height * 0.35)), (70, 72, 68), -1)
    cv2.line(image, (int(width * 0.4), 0), (int(width * 0.4), int(height * 0.6)), (40, 40, 40), 3)
    return image


def draw_person(image, cx, top, height, arms=False):
    """Zeichnet eine magentafarbene Figur (Kopf + Körper, optional ausgebreitete Arme).
    Rückgabe: (bool-Maske der Figur, Box x1, y1, x2, y2 mit exklusiven x2/y2)."""
    layer = np.zeros(image.shape[:2], dtype=np.uint8)
    head = max(1, int(round(height * 0.11)))
    body_h = max(2, height - 2 * head)
    body_w = max(2, int(round(height * 0.32)))
    cv2.circle(layer, (cx, top + head), head, 1, -1)
    cv2.ellipse(layer, (cx, top + 2 * head + body_h // 2), (max(1, body_w // 2), max(1, body_h // 2)),
                0, 0, 360, 1, -1)
    if arms:
        span = int(round(height * 0.3))
        y = top + 2 * head + body_h // 5
        cv2.rectangle(layer, (cx - span, y), (cx + span, y + max(2, height // 20)), 1, -1)
    mask = layer.astype(bool)
    image[mask] = MAGENTA
    x, y, w, h = cv2.boundingRect(layer)
    return mask, (x, y, x + w, y + h)


# (Mitte x, oberer Rand, Höhe, Arme) – bewusst gewählte Fälle für 1280x720 und 3x2 Kacheln:
DEFAULT_PERSONS = [
    (200, 420, 220, False),   # groß: findet schon die Ganzbildanalyse
    (640, 120, 90, False),    # mittel
    (443, 60, 200, True),     # mit Armen über der Kachelgrenze x=394..493 -> in beiden Kacheln abgeschnitten
    (1000, 150, 16, False),   # klein: Ganzbild (Faktor 0.5) übersieht sie, Kacheln (Faktor 1.3) nicht
    (1150, 390, 20, False),   # klein und quer über der Kachelgrenze y=320..400
    (880, 560, 34, False),    # klein, aber im Ganzbild noch erkennbar
    (60, 680, 7, False),      # winzig: übersieht auch die Kachelanalyse -> sichtbare Grenze des Verfahrens
]


def make_scene(width=1280, height=720, persons=None, seed=0):
    if persons is None:
        persons = DEFAULT_PERSONS
    image = make_background(width, height, seed)
    truth = []
    for (cx, top, person_h, arms) in persons:
        mask, box = draw_person(image, cx, top, person_h, arms)
        truth.append({"mask": mask, "box": box})
    return image, truth


def write_png(path, image):
    ok, data = cv2.imencode(".png", image)
    assert ok
    with open(path, "wb") as handle:
        handle.write(data.tobytes())


def expanded_boxes_mask(truth, indices, margin, height, width):
    allowed = np.zeros((height, width), dtype=bool)
    for index in indices:
        x1, y1, x2, y2 = truth[index]["box"]
        allowed[max(0, y1 - margin):y2 + margin, max(0, x1 - margin):x2 + margin] = True
    return allowed


def config(**values):
    return core.validate_config(values)


def make_dataset(images_dir, gt_dir):
    """Drei synthetische Testbilder; bild_a mit Polygon-, bild_b mit Box-Annotation,
    bild_c absichtlich ohne Annotation."""
    os.makedirs(images_dir, exist_ok=True)
    os.makedirs(gt_dir, exist_ok=True)
    scenes = [("bild_a.png", None, 0), ("bild_b.png", [(300, 300, 120, False), (900, 200, 18, False)], 1),
              ("bild_c.png", [(640, 400, 60, False)], 2)]
    for name, persons, seed in scenes:
        image, truth = make_scene(persons=persons, seed=seed)
        write_png(os.path.join(images_dir, name), image)
        stem = os.path.splitext(name)[0]
        if stem == "bild_c":
            continue
        entries = []
        for person in truth:
            x1, y1, x2, y2 = person["box"]
            entry = {"box": [x1, y1, x2, y2]}
            if stem == "bild_a":
                contours, _ = cv2.findContours(person["mask"].astype(np.uint8), cv2.RETR_EXTERNAL,
                                               cv2.CHAIN_APPROX_NONE)
                points = []
                for point in contours[0].reshape(-1, 2):
                    points.append([int(point[0]), int(point[1])])
                entry["polygon"] = points
            entries.append(entry)
        with open(os.path.join(gt_dir, stem + ".json"), "w", encoding="utf-8") as handle:
            json.dump({"image_size": [1280, 720], "persons": entries}, handle)


def write_config_file(path, configs, defaults=None):
    if defaults is None:
        defaults = {"grow": 6, "conf": 0.2}
    with open(path, "w", encoding="utf-8") as handle:
        json.dump({"_kommentar": "Test", "defaults": defaults, "configs": configs}, handle)


def run_quietly(test, function, argv, **kwargs):
    """Startet main.run/benchmark.run, fängt Logs und Bildschirmausgabe ab."""
    output = io.StringIO()
    with test.assertLogs("anonymisierung", level="INFO") as logs, contextlib.redirect_stdout(output):
        logging.getLogger("anonymisierung").info("Testaufruf %s", argv)
        code = function(argv, **kwargs)
    return code, "\n".join(logs.output), output.getvalue()


# ---------------------------------------------------------------------------
# Tests: Geometrie
# ---------------------------------------------------------------------------
class TestTiles(unittest.TestCase):
    def test_tiles_cover_every_pixel(self):
        sizes = [(1280, 720), (1920, 1080), (1000, 563), (641, 479), (720, 1280), (333, 257)]
        grids = [(1, 1), (2, 2), (3, 2), (3, 3), (4, 3), (5, 2)]
        overlaps = [0.0, 0.1, 0.2, 0.33, 0.5]
        for (width, height) in sizes:
            for (cols, rows) in grids:
                for overlap in overlaps:
                    tiles = core.compute_tiles(width, height, cols, rows, overlap)
                    self.assertEqual(len(tiles), cols * rows)
                    covered = np.zeros((height, width), dtype=np.uint8)
                    tile_w = tiles[0][2] - tiles[0][0]
                    tile_h = tiles[0][3] - tiles[0][1]
                    for (x0, y0, x1, y1) in tiles:
                        self.assertTrue(0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height)
                        self.assertEqual((x1 - x0, y1 - y0), (tile_w, tile_h), "alle Kacheln gleich groß")
                        covered[y0:y1, x0:x1] = 1
                    self.assertTrue(covered.all(), f"Lücke bei {width}x{height}, {cols}x{rows}, {overlap}")
                    xs = core.axis_windows(width, cols, overlap)
                    for index in range(1, len(xs)):
                        real_overlap = xs[index - 1][1] - xs[index][0]
                        self.assertGreaterEqual(real_overlap, int(overlap * tile_w) - 1)

    def test_example_geometry_1280x720_3x2(self):
        tiles = core.compute_tiles(1280, 720, 3, 2, 0.2)
        self.assertEqual(tiles[0], (0, 0, 493, 400))
        self.assertEqual(tiles[-1], (787, 320, 1280, 720))

    def test_image_too_small_for_tiles(self):
        with self.assertRaises(core.ConfigError):
            core.compute_tiles(60, 40, 3, 3, 0.2)


class TestLetterbox(unittest.TestCase):
    def forward_mask(self, mask, imgsz, auto):
        """Letterbox einer Maske genau wie die YOLO-Vorverarbeitung (Skalieren + Rand)."""
        h0, w0 = mask.shape
        r, new_w, new_h, top, left, out_h, out_w = core.letterbox_geometry(h0, w0, imgsz, auto=auto)
        resized = cv2.resize(mask.astype(np.float32), (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        out = np.zeros((out_h, out_w), dtype=np.float32)
        out[top:top + new_h, left:left + new_w] = resized
        return out >= 0.5

    def test_ultralytics_example_values(self):
        # 1280x720 bei imgsz 640: Faktor 0.5 -> 640x360, aufgefüllt auf 640x384 (12 px oben/unten)
        self.assertEqual(core.letterbox_geometry(720, 1280, 640), (0.5, 640, 360, 12, 0, 384, 640))
        # ohne auto (exportierte Modelle): quadratisch 640x640, 140 px Rand oben
        self.assertEqual(core.letterbox_geometry(720, 1280, 640, auto=False), (0.5, 640, 360, 140, 0, 640, 640))

    def test_roundtrip_without_shift(self):
        cases = [((720, 1280), 640), ((720, 1280), 1280), ((400, 493), 640), ((400, 712), 960),
                 ((1280, 720), 640), ((563, 1000), 320), ((479, 641), 640), ((277, 493), 640)]
        for (h0, w0), imgsz in cases:
            for auto in (True, False):
                mask = np.zeros((h0, w0), dtype=np.uint8)
                cv2.ellipse(mask, (int(w0 * 0.37), int(h0 * 0.61)), (int(w0 * 0.12), int(h0 * 0.2)), 15, 0, 360, 1, -1)
                mask = mask.astype(bool)
                back = core.unletterbox_mask(self.forward_mask(mask, imgsz, auto), h0, w0)
                self.assertEqual(back.shape, (h0, w0))
                inter = np.count_nonzero(back & mask)
                union = np.count_nonzero(back | mask)
                self.assertGreater(inter / union, 0.93, f"IoU zu klein bei {w0}x{h0}, imgsz {imgsz}")
                ys, xs = np.nonzero(mask)
                ys2, xs2 = np.nonzero(back)
                self.assertLess(abs(xs.mean() - xs2.mean()), 1.0, f"x verschoben bei {w0}x{h0}, {imgsz}")
                self.assertLess(abs(ys.mean() - ys2.mean()), 1.0, f"y verschoben bei {w0}x{h0}, {imgsz}")

    def test_without_padding_removal_mask_would_be_shifted(self):
        # Gegenprobe: Rand NICHT abschneiden -> deutliche Verschiebung (zeigt, dass der Test etwas prüft)
        h0, w0 = 720, 1280
        mask = np.zeros((h0, w0), dtype=bool)
        mask[600:700, 100:200] = True
        letterboxed = self.forward_mask(mask, 640, auto=False)               # 640x640, 140 px Rand oben
        naive = cv2.resize(letterboxed.astype(np.float32), (w0, h0)) >= 0.5   # falsch: Rand mitskaliert
        correct = core.unletterbox_mask(letterboxed, h0, w0)
        ys_naive, _ = np.nonzero(naive)
        ys_correct, _ = np.nonzero(correct)
        self.assertGreater(abs(ys_naive.mean() - 650), 30)
        self.assertLess(abs(ys_correct.mean() - 649.5), 1.0)


# ---------------------------------------------------------------------------
# Tests: Erkennung, Masken, Schwärzen (mit Attrappe)
# ---------------------------------------------------------------------------
class TestPipeline(unittest.TestCase):
    def process(self, image, cfg, model):
        work = image.copy()
        result, detections = core.process_image(model, work, cfg)
        return result, detections

    def assert_detected_fully_black(self, result, truth, indices):
        for index in indices:
            values = result.pixels[truth[index]["mask"]]
            self.assertEqual(int(values.max()), 0, f"Person {index} nicht vollständig geschwärzt")

    def assert_no_black_far_away(self, result, truth, indices, cfg):
        height, width = result.person_mask.shape
        allowed = expanded_boxes_mask(truth, indices, cfg.grow + 4, height, width)
        stray = np.count_nonzero(result.person_mask.astype(bool) & ~allowed)
        self.assertEqual(stray, 0, "geschwärzte Pixel weit weg von jeder Person -> Koordinatenfehler")

    def test_tiling_finds_small_persons_and_masks_align(self):
        image, truth = make_scene()
        for mode in ("retina", "letterbox"):
            cfg = config(tiles="3x2", grow=6)
            model = FakeSegModel(mask_mode=mode)
            result, detections = self.process(image, cfg, model)
            detected = [0, 1, 2, 3, 4, 5]
            self.assert_detected_fully_black(result, truth, detected)
            self.assert_no_black_far_away(result, truth, detected, cfg)
            # Blaukanal bleibt 255 = Figur ist NICHT geschwärzt (Magenta hat Grün = 0)
            self.assertEqual(int(result.pixels[truth[6]["mask"]][:, 0].min()), 255,
                             "winzige Person (7 px) wird von der Attrappe absichtlich übersehen")
            self.assertEqual(len(core.merge_detections(detections)), 6, f"Zählung falsch ({mode})")
            self.assertEqual(len(model.calls), 7)                 # 1 Ganzbild + 6 Kacheln
            self.assertEqual(model.calls[0], ((1280, 720), 640))
            self.assertEqual(model.calls[1], ((493, 400), 640))

    def test_without_tiles_small_persons_are_missed(self):
        image, truth = make_scene()
        cfg = config(tiles="1x1", grow=6)
        result, detections = self.process(image, cfg, FakeSegModel())
        self.assert_detected_fully_black(result, truth, [0, 1, 2, 5])
        for index in (3, 4):
            self.assertEqual(int(result.pixels[truth[index]["mask"]][:, 0].min()), 255)

    def test_border_person_is_merged_and_covered(self):
        image, truth = make_scene()
        cfg = config(tiles="3x2", grow=4)
        result, detections = self.process(image, cfg, FakeSegModel())
        truncated = 0
        for det in detections:
            if det.truncated:
                truncated += 1
        self.assertGreaterEqual(truncated, 3, "Teilfunde an Kachelkanten werden als abgeschnitten erkannt")
        x1, y1, x2, y2 = truth[2]["box"]
        clusters = core.merge_detections(detections)
        matching = 0
        for cluster in clusters:
            if core.box_iou(cluster.box(), (x1, y1, x2, y2)) > 0.8:
                matching += 1
                self.assertGreaterEqual(len(cluster.members), 3)
        self.assertEqual(matching, 1)
        self.assert_detected_fully_black(result, truth, [2])

    def test_odd_image_sizes(self):
        for (width, height) in ((1000, 563), (641, 479), (720, 1280)):
            persons = [(int(width * 0.3), int(height * 0.5), int(height * 0.3), False),
                       (int(width * 0.7), int(height * 0.2), 22, False),
                       (int(width * 0.5), int(height * 0.6), 60, True)]
            image, truth = make_scene(width, height, persons, seed=3)
            cfg = config(tiles="3x3", tile_overlap=0.25, grow=5)
            for mode in ("retina", "letterbox"):
                result, detections = self.process(image, cfg, FakeSegModel(mask_mode=mode))
                self.assert_detected_fully_black(result, truth, [0, 1, 2])
                self.assert_no_black_far_away(result, truth, [0, 1, 2], cfg)

    def test_bad_masks_fall_back_to_boxes(self):
        image, truth = make_scene()
        expected = {"shifted": "maske verschoben", "empty": "leere maske", "none": "keine maske"}
        for mode in ("shifted", "empty", "none", "wrongshape"):
            cfg = config(tiles="3x2", grow=3)
            result, detections = self.process(image, cfg, FakeSegModel(mask_mode=mode))
            self.assert_detected_fully_black(result, truth, [0, 1, 2, 3, 4, 5])
            reasons = set()
            for det in detections:
                if det.height >= core.MIN_MASK_PERSON_HEIGHT:
                    self.assertIsNone(det.mask, f"{mode}: unbrauchbare Maske wurde verwendet")
                    reasons.add(det.box_reason)
            if mode in expected:
                self.assertIn(expected[mode], reasons)

    def test_small_persons_always_get_their_box(self):
        image, truth = make_scene()
        cfg = config(tiles="3x2", grow=0)
        result, detections = self.process(image, cfg, FakeSegModel())
        for det in detections:
            if det.height < core.MIN_MASK_PERSON_HEIGHT:
                self.assertEqual(det.box_reason, "klein")
        x1, y1, x2, y2 = truth[3]["box"]
        # ohne Vergrößerung (grow=0): die ganze Box (bis auf Rundung am Rand) ist schwarz
        self.assertEqual(int(result.pixels[y1 + 1:y2 - 1, x1 + 1:x2 - 1].max()), 0,
                         "ganze Box der kleinen Person schwarz")

    def test_box_mode_blackens_whole_boxes(self):
        image, truth = make_scene()
        cfg = config(tiles="3x2", grow=2, box=True)
        result, detections = self.process(image, cfg, FakeSegModel())
        for index in (0, 1, 2, 3, 4, 5):
            x1, y1, x2, y2 = truth[index]["box"]
            self.assertEqual(int(result.pixels[y1:y2, x1:x2].max()), 0)
        for det in detections:
            self.assertEqual(det.box_reason, "box-modus")
        self.assert_no_black_far_away(result, truth, [0, 1, 2, 3, 4, 5], cfg)

    def test_grow_enlarges_mask(self):
        image, truth = make_scene()
        sizes = []
        for grow in (0, 5, 15):
            result, _ = self.process(image, config(tiles="1x1", grow=grow), FakeSegModel())
            sizes.append(int(np.count_nonzero(result.person_mask)))
            if grow > 0:
                big = truth[0]["mask"].astype(np.uint8)
                kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grow - 1, 2 * grow - 1))
                inner_grown = cv2.dilate(big, kernel).astype(bool)
                self.assertEqual(int(result.pixels[inner_grown].max()), 0, f"grow={grow} nicht wirksam")
        self.assertLess(sizes[0], sizes[1])
        self.assertLess(sizes[1], sizes[2])

    def test_no_detection_returns_untouched_but_valid_result(self):
        image = make_background(640, 480, 1)
        result, detections = self.process(image, config(tiles="2x2"), FakeSegModel())
        self.assertEqual(detections, [])
        self.assertEqual(result.black_fraction, 0.0)

    def test_nan_boxes_raise(self):
        image, _ = make_scene()
        with self.assertRaises(core.DetectionError):
            self.process(image, config(tiles="1x1"), FakeSegModel(fail="nan"))

    def test_raw_images_cannot_be_saved(self):
        image, _ = make_scene()
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(TypeError):
                core.save_atomic(image, os.path.join(folder, "x.jpg"))
            with self.assertRaises(TypeError):
                core.AnonymizedImage(image, None, 0.0)
            self.assertEqual(os.listdir(folder), [])


class TestMerge(unittest.TestCase):
    def det(self, box, conf, source, truncated=False):
        return core.Detection(box[0], box[1], box[2], box[3], conf, source,
                              (int(box[0]), int(box[1]), int(box[2]), int(box[3])), truncated)

    def test_same_person_in_full_and_tile(self):
        dets = [self.det((10, 10, 30, 60), 0.9, "ganzbild"), self.det((11, 10, 30, 61), 0.8, "kachel 1/6")]
        self.assertEqual(len(core.merge_detections(dets)), 1)

    def test_full_plus_two_truncated_halves(self):
        dets = [self.det((100, 10, 200, 210), 0.9, "ganzbild"),
                self.det((100, 10, 160, 210), 0.95, "kachel 1/6", truncated=True),
                self.det((140, 10, 200, 210), 0.85, "kachel 2/6", truncated=True)]
        clusters = core.merge_detections(dets)
        self.assertEqual(len(clusters), 1)
        self.assertEqual(clusters[0].box(), (100, 10, 200, 210))

    def test_two_people_in_same_pass_stay_separate(self):
        dets = [self.det((10, 10, 30, 60), 0.9, "ganzbild"), self.det((12, 12, 32, 62), 0.7, "ganzbild")]
        self.assertEqual(len(core.merge_detections(dets)), 2)

    def test_partly_hidden_second_person_stays_separate(self):
        dets = [self.det((10, 10, 40, 90), 0.9, "ganzbild"), self.det((30, 20, 55, 85), 0.6, "kachel 1/6")]
        self.assertEqual(len(core.merge_detections(dets)), 2)


class TestZonesAndBrightness(unittest.TestCase):
    def write_json(self, folder, data):
        path = os.path.join(folder, "zonen.json")
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(data, handle)
        return path

    def test_visible_and_black_zones(self):
        with tempfile.TemporaryDirectory() as folder:
            path = self.write_json(folder, {"image_size": [200, 100],
                                            "visible": [[[0, 0], [99, 0], [99, 99], [0, 99]]],
                                            "black": [[[10, 10], [30, 10], [30, 30], [10, 30]]]})
            zones = core.load_zones(path)
            mask = core.zone_mask_for(zones, 100, 200)
            self.assertEqual(int(mask[50, 150]), 1)    # außerhalb des sichtbaren Bereichs
            self.assertEqual(int(mask[50, 50]), 0)     # sichtbar
            self.assertEqual(int(mask[20, 20]), 1)     # Sperrzone
            double = core.zone_mask_for(zones, 200, 400)
            self.assertEqual(int(double[40, 40]), 1)   # proportional skaliert
            with self.assertRaises(core.ConfigError):
                core.zone_mask_for(zones, 100, 100)    # anderes Seitenverhältnis

    def test_invalid_zone_files(self):
        with tempfile.TemporaryDirectory() as folder:
            for data in ({"visible": []}, {"image_size": [200, 100]},
                         {"image_size": [200, 100], "black": [[[1, 2], [3, 4]]]},
                         {"image_size": [200, 100], "schwarz": []}):
                with self.assertRaises(core.ConfigError):
                    core.load_zones(self.write_json(folder, data))

    def test_brightness(self):
        dark = np.full((100, 100, 3), 20, dtype=np.uint8)
        self.assertAlmostEqual(core.mean_brightness(dark), 20.0, places=3)


# ---------------------------------------------------------------------------
# Tests: Kommandozeile, Fehlerbehandlung, Datenschutz
# ---------------------------------------------------------------------------
class TestCommandLine(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.dir = self.folder.name
        self.image, self.truth = make_scene()
        self.input = os.path.join(self.dir, "eingabe.png")
        write_png(self.input, self.image)
        self.out = os.path.join(self.dir, "ausgabe", "aktuell.png")
        with open(self.input, "rb") as handle:
            self.input_bytes = handle.read()

    def tearDown(self):
        self.folder.cleanup()

    def run_main(self, extra, loader=None):
        argv = ["--input", self.input, "--out", self.out]
        for item in extra:
            argv.append(item)
        if loader is None:
            loader = fake_loader()
        return run_quietly(self, core.run, argv, model_loader=loader)

    def make_old_output(self):
        """Simuliert das letzte gültige anonymisierte Bild."""
        os.makedirs(os.path.dirname(self.out), exist_ok=True)
        old = np.zeros((10, 10, 3), dtype=np.uint8)
        ok, data = cv2.imencode(".png", old)
        with open(self.out, "wb") as handle:
            handle.write(data.tobytes())
        with open(self.out, "rb") as handle:
            return handle.read()

    def output_dir_files(self):
        return sorted(os.listdir(os.path.dirname(self.out)))

    def assert_old_output_kept(self, old_bytes):
        with open(self.out, "rb") as handle:
            self.assertEqual(handle.read(), old_bytes, "letztes gültiges Bild wurde verändert")
        self.assertEqual(self.output_dir_files(), ["aktuell.png"], "Temp-Dateien nicht aufgeräumt")

    def test_success_writes_only_anonymized_image(self):
        code, logs, _ = self.run_main(["--tiles", "3x2", "--grow", "6"])
        self.assertEqual(code, 0, logs)
        self.assertEqual(self.output_dir_files(), ["aktuell.png"])
        written = core.load_image_file(self.out)
        for index in range(6):
            self.assertEqual(int(written[self.truth[index]["mask"]].max()), 0)
        with open(self.out, "rb") as handle:
            self.assertNotEqual(handle.read(), self.input_bytes)
        with open(self.input, "rb") as handle:
            self.assertEqual(handle.read(), self.input_bytes, "Eingabebild darf nicht verändert werden")
        self.assertIn("6 Person(en)", logs)

    def test_out_width_downscales(self):
        code, logs, _ = self.run_main(["--out-width", "640"])
        self.assertEqual(code, 0, logs)
        self.assertEqual(core.load_image_file(self.out).shape, (360, 640, 3))

    def test_model_error_keeps_last_valid_image(self):
        old = self.make_old_output()
        code, logs, _ = self.run_main([], loader=fake_loader(fail="predict"))
        self.assertEqual(code, 1)
        self.assert_old_output_kept(old)
        self.assertIn("NICHTS gespeichert", logs)
        for line in logs.splitlines():
            self.assertLess(len(line), 500, "überlange Fehlermeldung im Log")

    def test_nan_from_model_keeps_last_valid_image(self):
        old = self.make_old_output()
        code, _, _ = self.run_main([], loader=fake_loader(fail="nan"))
        self.assertEqual(code, 1)
        self.assert_old_output_kept(old)

    def test_model_load_error(self):
        def broken_loader(name):
            raise core.ModelError("Modell kaputt")
        code, logs, _ = self.run_main([], loader=broken_loader)
        self.assertEqual(code, 1)
        self.assertFalse(os.path.exists(self.out))
        self.assertIn("Modell kaputt", logs)

    def test_save_error_cleans_up_and_keeps_old_image(self):
        old = self.make_old_output()
        with mock.patch.object(core.os, "replace", side_effect=OSError(28, "No space left on device")):
            code, logs, _ = self.run_main([])
        self.assertEqual(code, 1)
        self.assert_old_output_kept(old)

    def test_encode_error_keeps_old_image(self):
        old = self.make_old_output()
        with mock.patch.object(core.cv2, "imencode", return_value=(False, None)):
            code, _, _ = self.run_main([])
        self.assertEqual(code, 1)
        self.assert_old_output_kept(old)

    def test_crash_during_masking_keeps_old_image(self):
        old = self.make_old_output()
        with mock.patch.object(core, "build_person_mask", side_effect=MemoryError()):
            code, _, _ = self.run_main([])
        self.assertEqual(code, 1)
        self.assert_old_output_kept(old)

    def test_dark_image_is_not_published(self):
        dark = (self.image // 6).astype(np.uint8)
        write_png(self.input, dark)
        old = self.make_old_output()
        code, logs, _ = self.run_main([])
        self.assertEqual(code, 1)
        self.assertIn("zu dunkel", logs)
        self.assert_old_output_kept(old)

    def test_corrupt_input(self):
        with open(self.input, "wb") as handle:
            handle.write(b"kein Bild")
        code, logs, _ = self.run_main([])
        self.assertEqual(code, 1)
        self.assertFalse(os.path.exists(self.out))
        self.assertIn("kein lesbares Bild", logs)

    def test_camera_not_available(self):
        out = os.path.join(self.dir, "webcam.jpg")
        code, logs, _ = run_quietly(self, core.run, ["--camera", "57", "--out", out], model_loader=fake_loader())
        self.assertEqual(code, 1)
        self.assertFalse(os.path.exists(out))
        self.assertIn("nicht erreichbar", logs)

    def test_folder_mode(self):
        in_dir = os.path.join(self.dir, "bilder")
        os.makedirs(in_dir)
        for name in ("b.png", "a.png", "c.jpg"):
            if name.endswith(".png"):
                write_png(os.path.join(in_dir, name), self.image)
            else:
                cv2.imwrite(os.path.join(in_dir, name), self.image)
        with open(os.path.join(in_dir, "notiz.txt"), "w") as handle:
            handle.write("kein Bild")
        out_dir = os.path.join(self.dir, "anon")
        code, logs, _ = run_quietly(self, core.run, ["--input", in_dir, "--out", out_dir],
                                    model_loader=fake_loader())
        self.assertEqual(code, 0, logs)
        self.assertEqual(sorted(os.listdir(out_dir)), ["a.jpg", "b.jpg", "c.jpg"])

    def test_invalid_parameters(self):
        cases = [
            (["--tiles", "abc"], "Kachelangabe"),
            (["--tiles", "9x1"], "Kachelangabe"),
            (["--conf", "2"], "--conf"),
            (["--conf", "hoch"], "--conf"),
            (["--imgsz", "641"], "Vielfaches von 32"),
            (["--tile-overlap", "0.9"], "--tile-overlap"),
            (["--grow", "-1"], "--grow"),
            (["--out-width", "0"], "--out-width"),
            (["--min-brightness", "300"], "--min-brightness"),
        ]
        for extra, expected in cases:
            code, logs, _ = self.run_main(extra)
            self.assertEqual(code, 2, extra)
            self.assertIn(expected, logs)
        self.assertFalse(os.path.exists(self.out))
        for argv, expected in ((["--out", self.out], "--input"),
                               (["--input", self.input, "--out", self.input], "nicht die Eingabedatei"),
                               (["--input", os.path.join(self.dir, "fehlt.jpg")], "existiert nicht"),
                               (["--input", self.input, "--out", os.path.join(self.dir, "x.gif")], ".jpg"),
                               (["--input", self.input, "--camera", "0"], "nicht beides")):
            code, logs, _ = run_quietly(self, core.run, argv, model_loader=fake_loader())
            self.assertEqual(code, 2, argv)
            self.assertIn(expected, logs)

    def test_config_values_from_json_and_text(self):
        cfg = core.validate_config({"conf": "0,25", "tiles": [3, 2], "imgsz": 960.0, "box": True})
        self.assertEqual((cfg.conf, cfg.tiles, cfg.imgsz, cfg.box), (0.25, "3x2", 960, True))
        self.assertEqual(core.parse_tiles("3×2"), (3, 2))
        with self.assertRaises(core.ConfigError):
            core.validate_config({"kacheln": "2x2"})
        with self.assertRaises(core.ConfigError):
            core.validate_config({"grow": True})


# ---------------------------------------------------------------------------
# Tests: Evaluation
# ---------------------------------------------------------------------------
class TestEvaluation(unittest.TestCase):
    def test_iou_and_ios(self):
        self.assertAlmostEqual(core.box_iou((0, 0, 10, 10), (5, 0, 15, 10)), 50 / 150)
        self.assertAlmostEqual(core.box_ios((0, 0, 10, 10), (0, 0, 5, 5)), 1.0)
        self.assertEqual(core.box_iou((0, 0, 1, 1), (2, 2, 3, 3)), 0.0)

    def make_cluster(self, box, conf, source="ganzbild"):
        det = core.Detection(box[0], box[1], box[2], box[3], conf, source,
                             (int(box[0]), int(box[1]), int(box[2]), int(box[3])))
        return core.PersonCluster(det)

    def test_tp_fp_fn_counting(self):
        gt = [evaluation.GTPerson(0, 0, 10, 20), evaluation.GTPerson(100, 100, 110, 130)]
        clusters = [self.make_cluster((0, 1, 10, 21), 0.9),           # trifft Person 1
                    self.make_cluster((1, 0, 11, 19), 0.5),           # Doppelfund -> FP
                    self.make_cluster((300, 300, 320, 340), 0.8)]     # nichts -> FP
        mask = np.zeros((400, 400), dtype=np.uint8)
        ev = evaluation.evaluate_image(gt, clusters, mask, 400, 400, 0.5, (32, 64))
        self.assertEqual((ev.tp, ev.fp, ev.fn), (1, 2, 1))
        summary = evaluation.summarize([ev], (32, 64))
        self.assertAlmostEqual(summary["precision"], 1 / 3)
        self.assertAlmostEqual(summary["recall"], 0.5)
        self.assertAlmostEqual(summary["f1"], 0.4)
        self.assertEqual(summary["nach_groesse"][0]["personen_gt"], 2)   # beide < 32 px hoch
        self.assertIsNone(summary["masken"])

    def test_size_groups(self):
        bins = (32, 64, 128)
        groups = []
        for height in (10, 32, 63, 64, 200):
            groups.append(evaluation.size_group(height, bins))
        self.assertEqual(groups, [0, 1, 1, 2, 3])
        self.assertEqual(evaluation.size_group_labels(bins), ["<32", "32-64", "64-128", ">=128"])

    def test_mask_coverage(self):
        polygon = [(10, 10), (29, 10), (29, 49), (10, 49)]
        gt = [evaluation.GTPerson(10, 10, 30, 50, polygon)]
        det = core.Detection(10, 10, 30, 50, 0.9, "ganzbild", (10, 10, 30, 50))
        cluster = core.PersonCluster(det)
        full = np.zeros((100, 100), dtype=np.uint8)
        full[5:55, 5:35] = 1
        half = np.zeros((100, 100), dtype=np.uint8)
        half[10:30, 10:30] = 1
        ev_full = evaluation.evaluate_image(gt, [cluster], full, 100, 100, 0.5, (32,))
        ev_half = evaluation.evaluate_image(gt, [cluster], half, 100, 100, 0.5, (32,))
        self.assertTrue(ev_full.mask_evaluated)
        self.assertEqual(ev_full.coverages, [1.0])
        self.assertAlmostEqual(ev_half.coverages[0], 0.5, places=2)
        summary = evaluation.summarize([ev_full, ev_half], (32,))
        self.assertEqual(summary["masken"]["vollstaendig_geschwaerzt"], 1)
        self.assertEqual(summary["masken"]["tp"], 2)

    def test_no_annotations_no_accuracy(self):
        self.assertIsNone(evaluation.summarize([], (32, 64, 128)))

    def test_json_ground_truth(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "bild.json")
            with open(path, "w", encoding="utf-8") as handle:
                json.dump({"image_size": [1280, 720], "persons": [
                    {"box": [10, 20, 30, 80]},
                    {"polygon": [[100, 100], [120, 100], [120, 160], [100, 160]]}]}, handle)
            persons = evaluation.load_ground_truth(path, 1280, 720)
            self.assertEqual(len(persons), 2)
            self.assertEqual(persons[1].box, (100, 100, 120, 160))
            with self.assertRaises(evaluation.GroundTruthError):
                evaluation.load_ground_truth(path, 1920, 1080)          # falsche Auflösung
            for broken in ({"persons": [{"box": [30, 20, 10, 80]}]}, {"personen": []},
                           {"persons": [{"polygon": [[1, 1], [2, 2]]}]}):
                with open(path, "w", encoding="utf-8") as handle:
                    json.dump(broken, handle)
                with self.assertRaises(evaluation.GroundTruthError):
                    evaluation.load_ground_truth(path, 1280, 720)
            with open(path, "w", encoding="utf-8") as handle:
                json.dump({"persons": []}, handle)
            self.assertEqual(evaluation.load_ground_truth(path, 1280, 720), [])

    def test_yolo_ground_truth(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "bild.txt")
            with open(path, "w", encoding="utf-8") as handle:
                handle.write("# Kommentar\n0 0.5 0.5 0.1 0.2\n2 0.1 0.1 0.05 0.05\n"
                             "0 0.1 0.1 0.2 0.1 0.2 0.3 0.1 0.3\n\n")
            persons = evaluation.load_ground_truth(path, 1000, 500)
            self.assertEqual(len(persons), 2)                            # Klasse 2 ignoriert
            box = persons[0].box
            self.assertAlmostEqual(box[0], 450.0)
            self.assertAlmostEqual(box[3], 300.0)
            self.assertIsNotNone(persons[1].polygon)
            for broken in ("0 0.5 0.5 0.1\n", "0 12 300 40 80\n", "x 0.5 0.5 0.1 0.1\n"):
                with open(path, "w", encoding="utf-8") as handle:
                    handle.write(broken)
                with self.assertRaises(evaluation.GroundTruthError):
                    evaluation.load_ground_truth(path, 1000, 500)

    def test_labelme_ground_truth(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "bild.json")
            data = {"version": "5.5.0", "imageWidth": 1280, "imageHeight": 720, "imageData": "QUJD",
                    "shapes": [{"label": "person", "shape_type": "rectangle", "points": [[30, 80], [10, 20]]},
                               {"label": "Person", "shape_type": "polygon",
                                "points": [[100, 100], [120, 100], [120, 160]]},
                               {"label": "bagger", "shape_type": "rectangle", "points": [[0, 0], [50, 50]]}]}
            with open(path, "w", encoding="utf-8") as handle:
                json.dump(data, handle)
            with self.assertLogs("anonymisierung", level="WARNING") as logs:
                persons = evaluation.load_ground_truth(path, 1280, 720)
            self.assertIn("--nodata", "\n".join(logs.output))
            self.assertEqual(len(persons), 2)
            self.assertEqual(persons[0].box, (10, 20, 30, 80))
            self.assertIsNotNone(persons[1].polygon)

    def test_windows_encodings(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "bild.json")
            text = '{"persons": [{"box": [10, 20, 30, 80]}]}'
            with open(path, "w", encoding="utf-8-sig") as handle:          # UTF-8 mit BOM (Editor)
                handle.write(text)
            self.assertEqual(len(evaluation.load_ground_truth(path, 1280, 720)), 1)
            with open(path, "w", encoding="utf-16") as handle:             # PowerShell 5: '>' / Out-File
                handle.write(text)
            with self.assertRaises(evaluation.GroundTruthError) as caught:
                evaluation.load_ground_truth(path, 1280, 720)
            self.assertIn("UTF-8", str(caught.exception))
            config_path = os.path.join(folder, "c.json")
            with open(config_path, "w", encoding="utf-8-sig") as handle:
                handle.write('{"configs": [{"name": "a", "tiles": "2x2"}]}')
            self.assertEqual(benchmark.load_config_file(config_path)[0][0], "a")

    def test_report_survives_limited_console(self):
        stream = io.TextIOWrapper(io.BytesIO(), encoding="cp1252")
        with contextlib.redirect_stdout(stream):
            benchmark.print_safely("Zyklus ≤ 120 s, Ø 3,2 s – geschwärzt")
        stream.flush()
        self.assertIn(b"Zyklus ? 120 s", stream.buffer.getvalue())

    def test_other_person_class_in_yolo_files(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "bild.txt")
            with open(path, "w", encoding="utf-8") as handle:
                handle.write("5 0.5 0.5 0.1 0.2\n0 0.2 0.2 0.05 0.05\n5 0.8 0.5 0.05 0.3\n")
            self.assertEqual(len(evaluation.load_ground_truth(path, 1000, 500)), 1)            # nur Klasse 0
            self.assertEqual(len(evaluation.load_ground_truth(path, 1000, 500, (5,))), 2)      # Person = 5
            self.assertEqual(len(evaluation.load_ground_truth(path, 1000, 500, (0, 5))), 3)
        self.assertEqual(benchmark.parse_classes("0,1,1"), (0, 1))
        for bad in ("-1", "x", "1,,2"):
            with self.assertRaises(core.ConfigError):
                benchmark.parse_classes(bad)

    def test_ambiguous_ground_truth_files(self):
        with tempfile.TemporaryDirectory() as folder:
            for name in ("bild.json", "bild.txt"):
                with open(os.path.join(folder, name), "w") as handle:
                    handle.write("")
            with self.assertRaises(evaluation.GroundTruthError):
                evaluation.find_gt_file(folder, "/irgendwo/bild.png")
            self.assertIsNone(evaluation.find_gt_file(folder, "anderes.png"))


# ---------------------------------------------------------------------------
# Tests: Benchmark
# ---------------------------------------------------------------------------
DEMO_CONFIGS = [{"name": "ohne_kacheln", "tiles": "1x1"},
                {"name": "kacheln_3x2", "tiles": "3x2"},
                {"name": "box_2x2", "tiles": "2x2", "box": True}]

class TestBenchmark(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.dir = self.folder.name
        self.images = os.path.join(self.dir, "testbilder")
        self.gt = os.path.join(self.dir, "gt")
        make_dataset(self.images, self.gt)
        self.config_path = os.path.join(self.dir, "configs.json")
        write_config_file(self.config_path, DEMO_CONFIGS)
        self.out = os.path.join(self.dir, "ergebnis")

    def tearDown(self):
        self.folder.cleanup()

    def test_full_benchmark_with_ground_truth(self):
        argv = ["--input", self.images, "--gt", self.gt, "--config", self.config_path, "--runs", "2",
                "--out-dir", self.out]
        code, logs, printed = run_quietly(self, benchmark.run, argv, model_loader=fake_loader())
        self.assertEqual(code, 0, logs)
        for name in ("ergebnisse.json", "zusammenfassung.csv", "pro_bild.csv", "bericht.md"):
            self.assertTrue(os.path.isfile(os.path.join(self.out, name)), name)
        with open(os.path.join(self.out, "ergebnisse.json"), encoding="utf-8") as handle:
            data = json.load(handle)
        self.assertEqual(data["meta"]["bilder"], ["bild_a.png", "bild_b.png", "bild_c.png"])
        self.assertEqual(data["meta"]["annotierte_bilder"], 2)
        by_name = {}
        for result in data["configs"]:
            by_name[result["name"]] = result
            self.assertIsNone(result["fehler"])
            order = []
            for record in result["bilder"]:
                if record["durchlauf"] == 1:
                    order.append(record["bild"])
            self.assertEqual(order, data["meta"]["bilder"], "alle Konfigurationen: gleiche Bilder, gleiche Reihenfolge")
            self.assertEqual(len(result["bilder"]), 6)
            self.assertEqual(result["zeiten"]["erster_durchlauf"]["gesamt"]["n"], 3)
            self.assertEqual(result["zeiten"]["folgende_durchlaeufe"]["gesamt"]["n"], 3)
            self.assertEqual(result["qualitaet"]["bilder"], 2)
        plain = by_name["ohne_kacheln"]["qualitaet"]
        tiled = by_name["kacheln_3x2"]["qualitaet"]
        self.assertLess(plain["recall"], tiled["recall"])
        self.assertEqual(tiled["recall"], 1.0 * tiled["tp"] / tiled["personen_gt"])
        # Personen unter 32 px: 16, 20 und 7 px (bild_a) sowie 18 px (bild_b).
        # Ohne Kacheln (Faktor 0.5) übersieht die Attrappe alle vier, mit 3x2 Kacheln nur die 7-px-Person.
        self.assertEqual(plain["nach_groesse"][0]["personen_gt"], 4)
        self.assertEqual(plain["nach_groesse"][0]["tp"], 0)
        self.assertEqual(tiled["nach_groesse"][0]["tp"], 3)
        self.assertIsNotNone(tiled["masken"])
        self.assertEqual(tiled["masken"]["bilder"], 1)
        with open(os.path.join(self.out, "pro_bild.csv"), encoding="utf-8-sig") as handle:
            lines = handle.read().splitlines()
        self.assertEqual(len(lines), 1 + 3 * 6)
        with open(os.path.join(self.out, "zusammenfassung.csv"), encoding="utf-8-sig") as handle:
            import csv
            rows = list(csv.reader(handle))
        self.assertEqual(rows[0][0], "konfiguration")
        for row in rows:
            self.assertEqual(len(row), len(rows[0]), "CSV-Spalten verrutscht")
        self.assertIn("Recall nach Personengröße", printed)
        self.assertEqual(len(os.listdir(os.path.join(self.out, "bilder", "kacheln_3x2"))), 3)
        code, _, shown = run_quietly(self, benchmark.run, ["--show", os.path.join(self.out, "ergebnisse.json")])
        self.assertEqual(code, 0)
        self.assertIn("kacheln_3x2", shown)

    def test_benchmark_without_ground_truth_claims_no_accuracy(self):
        argv = ["--input", self.images, "--tiles", "2x2", "--runs", "1", "--out-dir", self.out]
        code, logs, printed = run_quietly(self, benchmark.run, argv, model_loader=fake_loader())
        self.assertEqual(code, 0, logs)
        self.assertIn("KEINE Erkennungsgenauigkeit", printed)
        with open(os.path.join(self.out, "ergebnisse.json"), encoding="utf-8") as handle:
            data = json.load(handle)
        self.assertIsNone(data["configs"][0]["qualitaet"])
        self.assertIsNone(data["configs"][0]["zeiten"]["folgende_durchlaeufe"])
        with open(os.path.join(self.out, "zusammenfassung.csv"), encoding="utf-8-sig") as handle:
            import csv
            rows = list(csv.reader(handle))
        self.assertEqual(len(rows[1]), len(rows[0]))

    def test_benchmark_with_foreign_yolo_classes(self):
        # wie ein öffentlicher Datensatz: YOLO-txt, Person hat die Klassennummer 5, Helme Klasse 0
        yolo_dir = os.path.join(self.dir, "labels")
        os.makedirs(yolo_dir)
        image, truth = make_scene(persons=[(300, 300, 120, False), (900, 400, 80, False)], seed=4)
        only_dir = os.path.join(self.dir, "fremd_bilder")
        os.makedirs(only_dir)
        write_png(os.path.join(only_dir, "fremd.png"), image)
        lines = []
        for person in truth:
            x1, y1, x2, y2 = person["box"]
            lines.append(f"5 {(x1 + x2) / 2 / 1280:.6f} {(y1 + y2) / 2 / 720:.6f} "
                         f"{(x2 - x1) / 1280:.6f} {(y2 - y1) / 720:.6f}")
            lines.append(f"0 {(x1 + x2) / 2 / 1280:.6f} {(y1 + 5) / 720:.6f} 0.005 0.01")   # "Helm"
        with open(os.path.join(yolo_dir, "fremd.txt"), "w", encoding="utf-8") as handle:
            handle.write("\n".join(lines) + "\n")
        argv = ["--input", only_dir, "--gt", yolo_dir, "--gt-class", "5", "--tiles", "1x1", "--runs", "1",
                "--out-dir", self.out]
        code, logs, printed = run_quietly(self, benchmark.run, argv, model_loader=fake_loader())
        self.assertEqual(code, 0, logs)
        with open(os.path.join(self.out, "ergebnisse.json"), encoding="utf-8") as handle:
            data = json.load(handle)
        quality = data["configs"][0]["qualitaet"]
        self.assertEqual((quality["personen_gt"], quality["tp"], quality["fp"]), (2, 2, 0))
        self.assertIn("Personen-Klasse(n) in YOLO-txt-Annotationen: 5", printed)
        # falsche Klasse -> deutliche Warnung statt stiller Unsinnswerte
        code, logs, _ = run_quietly(self, benchmark.run, argv[:4] + ["--gt-class", "7"] + argv[6:],
                                    model_loader=fake_loader())
        self.assertIn("stimmt --gt-class", logs)

    def test_benchmark_rejects_bad_input(self):
        bad = os.path.join(self.dir, "bad.json")
        with open(bad, "w", encoding="utf-8") as handle:
            json.dump({"configs": [{"name": "x", "kacheln": "2x2"}]}, handle)
        cases = [["--input", self.images, "--config", bad],
                 ["--input", self.images, "--config", self.config_path, "--tiles", "2x2"],
                 ["--input", self.images, "--runs", "0"],
                 ["--input", self.images, "--size-bins", "64,32"],
                 ["--camera", "0", "--gt", self.gt]]
        for argv in cases:
            code, logs, _ = run_quietly(self, benchmark.run, argv + ["--out-dir", self.out],
                                        model_loader=fake_loader())
            self.assertEqual(code, 2, argv)
        self.assertFalse(os.path.exists(self.out))

    def test_failing_configuration_is_reported(self):
        argv = ["--input", self.images, "--runs", "1", "--out-dir", self.out]
        code, logs, printed = run_quietly(self, benchmark.run, argv, model_loader=fake_loader(fail="predict"))
        self.assertEqual(code, 1)
        self.assertIn("Abgebrochene Konfigurationen", printed)

    def test_statistics(self):
        stats = benchmark.describe([1.0, 2.0, 3.0, 10.0])
        self.assertEqual((stats["mittel"], stats["median"], stats["min"], stats["max"]), (4.0, 2.5, 1.0, 10.0))
        self.assertAlmostEqual(stats["std"], 4.0825, places=3)
        self.assertEqual(benchmark.describe([5.0])["std"], 0.0)


# ---------------------------------------------------------------------------
# Tests: Anbindung an Ultralytics (nachgebautes Modul mit torch-ähnlichen Tensoren)
# ---------------------------------------------------------------------------
class FakeTensor:
    """Verhält sich wie ein torch-Tensor: .detach().cpu().numpy()."""

    def __init__(self, array):
        self.array = array

    def detach(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self.array

    def __len__(self):
        return len(self.array)


class FakeSettings(dict):
    pass


def make_fake_ultralytics(mask_mode="retina"):
    module = type(sys)("ultralytics")
    module.settings = FakeSettings(sync=True)

    class YOLO:
        def __init__(self, path):
            if path == "kaputt.pt":
                raise FileNotFoundError("kaputt.pt does not exist")
            self.task = "segment"
            self.ckpt_path = path
            self.inner = FakeSegModel(mask_mode=mask_mode)

        def predict(self, **kwargs):
            result = self.inner.predict(**kwargs)[0]
            boxes = FakeBoxes(FakeTensor(result.boxes.xyxy), FakeTensor(result.boxes.conf),
                              FakeTensor(result.boxes.cls))
            masks = None
            if result.masks is not None:
                masks = FakeMasks(FakeTensor(result.masks.data))
            return [FakeResult(boxes, masks)]

    module.YOLO = YOLO
    return module


class TestUltralyticsGlue(unittest.TestCase):
    def test_load_model_and_detect_with_tensor_like_results(self):
        fake = make_fake_ultralytics()
        with mock.patch.dict(sys.modules, {"ultralytics": fake}):
            with self.assertLogs("anonymisierung", level="INFO") as logs:
                model = core.load_model("yolo11n-seg.pt")
            self.assertFalse(fake.settings["sync"], "Telemetrie muss abgeschaltet werden")
            self.assertIn("Telemetrie", "\n".join(logs.output))
            image, truth = make_scene()
            result, detections = core.process_image(model, image.copy(), config(tiles="3x2", grow=6))
        for index in range(6):
            self.assertEqual(int(result.pixels[truth[index]["mask"]].max()), 0)

    def test_missing_package_and_missing_file(self):
        with mock.patch.dict(sys.modules, {"ultralytics": None}):
            with self.assertRaises(core.ModelError) as caught:
                core.load_model("yolo11n-seg.pt")
            self.assertIn("nicht installiert", str(caught.exception))
        with mock.patch.dict(sys.modules, {"ultralytics": make_fake_ultralytics()}):
            with self.assertRaises(core.ModelError) as caught:
                core.load_model("kaputt.pt")
            self.assertIn("kaputt.pt", str(caught.exception))


class TestExamplesAndArchive(unittest.TestCase):
    def test_example_files_are_valid(self):
        folder = os.path.join(HERE, "beispiele")
        for name in ("benchmark_config.json", "benchmark_schnell.json"):
            configs = benchmark.load_config_file(os.path.join(folder, name))
            self.assertGreaterEqual(len(configs), 3)
        persons = evaluation.load_ground_truth(
            os.path.join(folder, "ground_truth", "beispiel_eigenes_format.json"), 1280, 720)
        self.assertGreaterEqual(len(persons), 2)
        persons = evaluation.load_ground_truth(
            os.path.join(folder, "ground_truth", "beispiel_yolo_format.txt"), 1280, 720)
        self.assertGreaterEqual(len(persons), 2)
        zones = core.load_zones(os.path.join(folder, "sperrzonen.json"))
        self.assertEqual(core.zone_mask_for(zones, 720, 1280).shape, (720, 1280))

    def test_archive_copy_and_current_image(self):
        image, truth = make_scene()
        with tempfile.TemporaryDirectory() as folder:
            archive = os.path.join(folder, "archiv")
            job = core.Job(inputs=[], camera="0", out=os.path.join(folder, "aktuell.jpg"), out_is_dir=False,
                           out_width=None, zones=None, min_brightness=40.0, cam_size=(1280, 720),
                           archive_dir=archive)
            core.process_and_save(FakeSegModel(), image.copy(), config(tiles="3x2"), job.out, job)
            self.assertTrue(os.path.isfile(job.out))
            self.assertEqual(len(os.listdir(archive)), 1)
            # Fehler beim Archiv -> aktuelles Bild wird NICHT ersetzt
            before = os.path.getmtime(job.out)
            with open(os.path.join(folder, "blockiert"), "w") as handle:
                handle.write("x")
            job.archive_dir = os.path.join(folder, "blockiert", "unterordner")
            with self.assertRaises(core.SaveError):
                core.process_and_save(FakeSegModel(), image.copy(), config(tiles="1x1"), job.out, job)
            self.assertEqual(os.path.getmtime(job.out), before)

    def test_archive_only_with_camera(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "x.png")
            write_png(path, make_background(64, 64, 0))
            code, logs, _ = run_quietly(self, core.run, ["--input", path, "--archive-dir", folder],
                                        model_loader=fake_loader())
            self.assertEqual(code, 2)
            self.assertIn("--archive-dir", logs)


# ---------------------------------------------------------------------------
# Tests: durchsehen.py (alle Fensterfunktionen werden ersetzt – kein echtes Fenster)
# ---------------------------------------------------------------------------
class TestDurchsehen(unittest.TestCase):
    def test_keys(self):
        cases = {2555904: "next", 2424832: "prev", 0xFF53: "next", 0xFF51: "prev", 0x10FF51: "prev",
                 0xF703: "next", 0xF702: "prev", ord("d"): "next", 32: "next", ord("a"): "prev",
                 ord("g"): "gt", ord("q"): "quit", 27: "quit", 0x100071: "quit", -1: None, ord("x"): None,
                 0xFF52: None}
        for key, expected in cases.items():
            self.assertEqual(durchsehen.key_action(key), expected, key)

    def test_view_marks_missed_persons_red(self):
        image, truth = make_scene()
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "szene.png")
            write_png(path, image)
            gt_dir = os.path.join(folder, "gt")
            os.makedirs(gt_dir)
            entries = []
            for person in truth:
                x1, y1, x2, y2 = person["box"]
                entries.append({"box": [x1, y1, x2, y2]})
            with open(os.path.join(gt_dir, "szene.json"), "w", encoding="utf-8") as handle:
                json.dump({"persons": entries}, handle)
            settings = durchsehen.ReviewSettings(paths=[path], gt_dir=gt_dir, gt_classes=(0,), iou=0.5,
                                                 min_brightness=40.0)
            entry = durchsehen.analyze(FakeSegModel(), config(tiles="3x2"), path, settings)
        self.assertIsNone(entry["error"])
        self.assertEqual(entry["found"], [True, True, True, True, True, True, False])   # 7-px-Figur übersehen
        height, width = entry["original"].shape[:2]
        red = np.array(durchsehen.RED, dtype=np.uint8)
        view = durchsehen.build_view(entry, 0, 1, True, 40.0)
        self.assertEqual(view.shape, (height + durchsehen.BAR_HEIGHT, 2 * width + durchsehen.GAP, 3))
        self.assertTrue(np.all(view == red, axis=2).any(), "übersehene Person muss rot markiert sein")
        view = durchsehen.build_view(entry, 0, 1, False, 40.0)
        self.assertFalse(np.all(view == red, axis=2).any(), "mit g ausgeschaltet: keine Markierung")

    def test_errors_are_shown_not_raised(self):
        image, _ = make_scene()
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "szene.png")
            write_png(path, image)
            settings = durchsehen.ReviewSettings(paths=[path], gt_dir=None, gt_classes=(0,), iou=0.5,
                                                 min_brightness=40.0)
            entry = durchsehen.analyze(FakeSegModel(fail="predict"), config(), path, settings)
        self.assertIn("RuntimeError", entry["error"])
        self.assertLessEqual(len(entry["error"]), 170)
        self.assertEqual(durchsehen.build_view(entry, 0, 1, True, 40.0).ndim, 3)

    def test_review_loop_with_mocked_window_saves_nothing(self):
        with tempfile.TemporaryDirectory() as folder:
            in_dir = os.path.join(folder, "bilder")
            os.makedirs(in_dir)
            for name, seed in (("a.png", 0), ("b.png", 1), ("c.png", 2)):
                image, _ = make_scene(persons=[(300, 300, 100, False)], seed=seed)
                write_png(os.path.join(in_dir, name), image)
            shown = []

            def fake_imshow(name, image):
                shown.append(image.shape)

            keys = [-1, 2555904, 2555904, 2555904, 2424832, ord("g"), ord("q")]
            with mock.patch.object(durchsehen, "display_available", return_value=True), \
                    mock.patch.object(cv2, "namedWindow"), \
                    mock.patch.object(cv2, "imshow", side_effect=fake_imshow), \
                    mock.patch.object(cv2, "waitKey", return_value=-1), \
                    mock.patch.object(cv2, "waitKeyEx", side_effect=keys), \
                    mock.patch.object(cv2, "getWindowProperty", return_value=1.0), \
                    mock.patch.object(cv2, "destroyAllWindows") as destroy:
                code, logs, _ = run_quietly(self, durchsehen.run, ["--input", in_dir, "--tiles", "2x2"],
                                            model_loader=fake_loader())
            self.assertEqual(code, 0, logs)
            self.assertTrue(destroy.called)
            self.assertGreaterEqual(len(shown), 6)
            self.assertEqual(sorted(os.listdir(in_dir)), ["a.png", "b.png", "c.png"], "nichts gespeichert")
            self.assertEqual(sorted(os.listdir(folder)), ["bilder"], "nichts gespeichert")

    def test_no_display_and_bad_parameters(self):
        image, _ = make_scene()
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "szene.png")
            write_png(path, image)
            with mock.patch.object(durchsehen, "display_available", return_value=False):
                code, logs, _ = run_quietly(self, durchsehen.run, ["--input", path], model_loader=fake_loader())
            self.assertEqual(code, 1)
            self.assertIn("Kein Bildschirm", logs)
            for argv in ([], ["--input", path, "--start", "5"], ["--input", path, "--tiles", "x"]):
                code, logs, _ = run_quietly(self, durchsehen.run, argv, model_loader=fake_loader())
                self.assertEqual(code, 2, argv)


# ---------------------------------------------------------------------------
# Demo: Bilder zum Anschauen (nur synthetische Daten)
# ---------------------------------------------------------------------------
def save_demo(folder):
    os.makedirs(folder, exist_ok=True)
    image, truth = make_scene()
    write_png(os.path.join(folder, "1_synthetisches_testbild.png"), image)
    cfg = config(tiles="3x2", grow=6)
    work = image.copy()
    result, detections = core.process_image(FakeSegModel(), work, cfg)
    write_png(os.path.join(folder, "2_anonymisiert.png"), result.pixels)
    view = result.pixels.copy()
    for (x0, y0, x1, y1) in core.compute_tiles(1280, 720, 3, 2, cfg.tile_overlap):
        cv2.rectangle(view, (x0, y0), (x1 - 1, y1 - 1), (255, 255, 0), 1)
    for det in detections:
        color = (0, 200, 0) if det.source == "ganzbild" else (0, 140, 255)
        if det.truncated:
            color = (0, 0, 255)
        x1, y1, x2, y2 = det.px
        cv2.rectangle(view, (x1, y1), (x2 - 1, y2 - 1), color, 1)
    write_png(os.path.join(folder, "3_kacheln_und_funde.png"), view)
    print(f"Demo-Bilder gespeichert in {folder}/ – grün: Ganzbild, orange: Kachel, rot: an Kachelkante "
          f"abgeschnitten, türkis: Kachelgrenzen. {len(core.merge_detections(detections))} Personen gezählt.")
    # Mini-Benchmark mit der Attrappe: zeigt Aufbau und Inhalt der Benchmark-Auswertung
    images_dir = os.path.join(folder, "testbilder")
    gt_dir = os.path.join(folder, "ground_truth")
    make_dataset(images_dir, gt_dir)
    config_path = os.path.join(folder, "demo_config.json")
    write_config_file(config_path, DEMO_CONFIGS)
    benchmark.run(["--input", images_dir, "--gt", gt_dir, "--config", config_path, "--runs", "3",
                   "--out-dir", os.path.join(folder, "benchmark")], model_loader=fake_loader())


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "--demo":
        save_demo(sys.argv[2])
        sys.exit(0)
    unittest.main(verbosity=2)
