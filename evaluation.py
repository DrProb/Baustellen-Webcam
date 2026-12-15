# -*- coding: utf-8 -*-
"""
Auswertung der Erkennungsqualität anhand manuell annotierter Testbilder (Ground Truth)
====================================================================================

Ground-Truth-Dateien: eine Datei pro Testbild mit gleichem Namen, aber anderer Endung,
im Ordner, der mit --gt angegeben wird.

1. Eigenes JSON-Format (Pixelkoordinaten), z. B. bild_001.json:
       {"image_size": [1280, 720],
        "persons": [ {"box": [x1, y1, x2, y2]},
                     {"polygon": [[x, y], [x, y], [x, y], ...]} ]}
   "image_size" ist optional, schützt aber vor Annotationen für eine andere Auflösung.
   Eine Person darf "box", "polygon" oder beides haben (ohne Box wird sie aus dem Polygon berechnet).

   Auch labelme-Dateien (.json mit "shapes", Label "person", Formen rectangle/polygon) werden
   erkannt. labelme bitte mit --nodata starten, sonst steckt das komplette Foto in der Datei!

2. YOLO-Format (normierte Koordinaten 0..1), z. B. bild_001.txt – so exportieren es
   CVAT, Label Studio, makesense.ai, Roboflow usw.:
       0 cx cy w h                  (Box)
       0 x1 y1 x2 y2 x3 y3 ...      (Polygon, mind. 3 Punkte)
   Standardmäßig gilt Klasse 0 als Person; bei fremden Datensätzen lässt sich das mit
   --gt-class ändern (z. B. 5). Zeilen mit '#' sind Kommentare.

WICHTIG: Eine LEERE Datei bedeutet "auf diesem Bild ist sicher keine Person" und ist eine
gültige Annotation (alle Funde dort sind False Positives). FEHLT die Datei, gilt das Bild
als nicht annotiert und wird bei der Qualitätsbewertung nicht berücksichtigt.

Metriken
--------
* Box-Bewertung: Zuordnung Ground Truth <-> Erkennung über IoU >= Schwelle (Greedy nach
  Konfidenz wie bei PASCAL VOC/COCO). TP = zugeordnet, FP = Erkennung ohne Person,
  FN = Person ohne Erkennung. Precision = TP/(TP+FP), Recall = TP/(TP+FN), F1.
* Größengruppen nach Personenhöhe im Originalbild (z. B. <32, 32-64, 64-128, >=128 px).
* Maskenbewertung (nur Bilder, in denen ALLE Personen als Polygon annotiert sind):
  Masken-IoU-Zuordnung (TP/FP/FN) sowie die Pixel-Abdeckung: welcher Anteil der Personenpixel
  ist im Ergebnis tatsächlich geschwärzt? Eine Person gilt als vollständig geschwärzt, wenn
  mindestens 95 Prozent ihrer Pixel schwarz sind.
"""

from __future__ import annotations

import json
import logging
import math
import os
from dataclasses import asdict, dataclass, field

import cv2
import numpy as np

from main import box_iou

LOG = logging.getLogger("anonymisierung.evaluation")

FULL_COVER = 0.95                # ab diesem Anteil gilt eine Person als vollständig geschwärzt
COORD_TOLERANCE = 0.02           # erlaubter Überstand normierter Koordinaten (Rundung der Tools)


class GroundTruthError(Exception):
    """Fehlerhafte oder unpassende Ground-Truth-Datei."""


@dataclass
class GTPerson:
    """Eine annotierte Person (Pixelkoordinaten im Originalbild)."""
    x1: float
    y1: float
    x2: float
    y2: float
    polygon: object = None       # Liste von (x, y) oder None

    @property
    def box(self):
        return (self.x1, self.y1, self.x2, self.y2)

    @property
    def height(self):
        return self.y2 - self.y1


class LocalMask:
    """bool-Maske eines Bildausschnitts: arr[y, x] gehört zum Pixel (x0 + x, y0 + y)."""

    def __init__(self, x0, y0, arr):
        self.x0 = int(x0)
        self.y0 = int(y0)
        self.arr = arr

    @property
    def x1(self):
        return self.x0 + self.arr.shape[1]

    @property
    def y1(self):
        return self.y0 + self.arr.shape[0]

    def count(self):
        return int(np.count_nonzero(self.arr))


# ---------------------------------------------------------------------------
# Ground Truth einlesen
# ---------------------------------------------------------------------------
def find_gt_file(gt_dir, image_path):
    """Sucht bildname.json oder bildname.txt im Ground-Truth-Ordner (None = nicht annotiert)."""
    stem = os.path.splitext(os.path.basename(image_path))[0]
    found = []
    for extension in (".json", ".txt"):
        candidate = os.path.join(gt_dir, stem + extension)
        if os.path.isfile(candidate):
            found.append(candidate)
    if len(found) > 1:
        raise GroundTruthError(f"Für '{stem}' gibt es eine .json- UND eine .txt-Annotation – "
                               f"bitte nur eine behalten.")
    if found:
        return found[0]
    return None


def load_ground_truth(path, img_w, img_h, person_classes=(0,)):
    """Liest eine Ground-Truth-Datei (.json oder .txt) für ein Bild der Größe img_w x img_h.
    person_classes: Klassennummern, die in YOLO-txt-Dateien als Person zählen."""
    extension = os.path.splitext(path)[1].lower()
    if extension == ".json":
        return _load_json(path, img_w, img_h)
    if extension == ".txt":
        return _load_yolo(path, img_w, img_h, person_classes)
    raise GroundTruthError(f"{path}: unbekanntes Annotationsformat (erlaubt: .json, .txt).")


def _number(value, where):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise GroundTruthError(f"{where}: {value!r} ist keine gültige Zahl.")
    return float(value)


def _clip_box(x1, y1, x2, y2, img_w, img_h, where):
    """Begrenzt eine Box aufs Bild; deutlich außerhalb liegende Boxen sind ein Fehler."""
    margin = 0.05 * max(img_w, img_h)
    if x1 < -margin or y1 < -margin or x2 > img_w + margin or y2 > img_h + margin:
        raise GroundTruthError(f"{where}: Box ({x1:.0f}, {y1:.0f}, {x2:.0f}, {y2:.0f}) liegt außerhalb "
                               f"des Bildes ({img_w}x{img_h}). Falsche Auflösung oder Koordinaten?")
    x1 = min(max(x1, 0.0), float(img_w))
    x2 = min(max(x2, 0.0), float(img_w))
    y1 = min(max(y1, 0.0), float(img_h))
    y2 = min(max(y2, 0.0), float(img_h))
    if x2 - x1 < 1.0 or y2 - y1 < 1.0:
        raise GroundTruthError(f"{where}: Box ist leer oder kleiner als 1 Pixel.")
    return x1, y1, x2, y2


def _polygon_box(points):
    xs_min = points[0][0]
    xs_max = points[0][0]
    ys_min = points[0][1]
    ys_max = points[0][1]
    for (x, y) in points:
        xs_min = min(xs_min, x)
        xs_max = max(xs_max, x)
        ys_min = min(ys_min, y)
        ys_max = max(ys_max, y)
    return xs_min, ys_min, xs_max, ys_max


def _load_json(path, img_w, img_h):
    name = os.path.basename(path)
    try:
        with open(path, "r", encoding="utf-8-sig") as handle:     # -sig: verträgt Windows-BOM
            data = json.load(handle)
    except OSError as exc:
        raise GroundTruthError(f"{name}: nicht lesbar ({exc.strerror}).") from exc
    except UnicodeDecodeError:
        raise GroundTruthError(f"{name}: Datei ist nicht als UTF-8 gespeichert (z. B. UTF-16 aus "
                               f"PowerShell) – bitte als UTF-8 speichern.") from None
    except json.JSONDecodeError as exc:
        raise GroundTruthError(f"{name}: kein gültiges JSON (Zeile {exc.lineno}).") from exc
    if not isinstance(data, dict):
        raise GroundTruthError(f"{name}: erwartet wird ein JSON-Objekt mit 'persons'.")
    if "shapes" in data:
        return _load_labelme(data, name, img_w, img_h)
    size = data.get("image_size")
    if size is not None:
        if not isinstance(size, list) or len(size) != 2:
            raise GroundTruthError(f"{name}: 'image_size' muss [Breite, Höhe] sein.")
        width = int(_number(size[0], name))
        height = int(_number(size[1], name))
        if width != img_w or height != img_h:
            raise GroundTruthError(f"{name}: Annotation gilt für {width}x{height} Pixel, "
                                   f"das Bild hat aber {img_w}x{img_h}.")
    entries = data.get("persons")
    if not isinstance(entries, list):
        raise GroundTruthError(f"{name}: Schlüssel 'persons' (Liste) fehlt. Für ein Bild ohne "
                               f"Personen bitte \"persons\": [] eintragen.")
    persons = []
    for number, entry in enumerate(entries, start=1):
        where = f"{name}, Person {number}"
        if not isinstance(entry, dict):
            raise GroundTruthError(f"{where}: muss ein Objekt mit 'box' und/oder 'polygon' sein.")
        polygon = None
        if "polygon" in entry:
            raw = entry["polygon"]
            if not isinstance(raw, list) or len(raw) < 3:
                raise GroundTruthError(f"{where}: 'polygon' braucht mindestens 3 Punkte [x, y].")
            polygon = []
            for point in raw:
                if not isinstance(point, list) or len(point) != 2:
                    raise GroundTruthError(f"{where}: Polygonpunkte müssen die Form [x, y] haben.")
                polygon.append((_number(point[0], where), _number(point[1], where)))
        if "box" in entry:
            raw = entry["box"]
            if not isinstance(raw, list) or len(raw) != 4:
                raise GroundTruthError(f"{where}: 'box' muss [x1, y1, x2, y2] sein.")
            x1 = _number(raw[0], where)
            y1 = _number(raw[1], where)
            x2 = _number(raw[2], where)
            y2 = _number(raw[3], where)
            if x2 <= x1 or y2 <= y1:
                raise GroundTruthError(f"{where}: Box braucht x2 > x1 und y2 > y1 "
                                       f"(Format [x1, y1, x2, y2], nicht Breite/Höhe).")
        elif polygon is not None:
            x1, y1, x2, y2 = _polygon_box(polygon)
        else:
            raise GroundTruthError(f"{where}: braucht 'box' oder 'polygon'.")
        x1, y1, x2, y2 = _clip_box(x1, y1, x2, y2, img_w, img_h, where)
        persons.append(GTPerson(x1, y1, x2, y2, polygon))
    return persons


def _parse_point_list(raw, where):
    if not isinstance(raw, list):
        raise GroundTruthError(f"{where}: 'points' muss eine Liste von [x, y] sein.")
    points = []
    for point in raw:
        if not isinstance(point, list) or len(point) != 2:
            raise GroundTruthError(f"{where}: Punkte müssen die Form [x, y] haben.")
        points.append((_number(point[0], where), _number(point[1], where)))
    return points


def _load_labelme(data, name, img_w, img_h):
    """labelme-Format: {"shapes": [{"label": "person", "shape_type": "rectangle"|"polygon",
    "points": [[x, y], ...]}], "imageWidth": ..., "imageHeight": ..., "imageData": ...}"""
    width = data.get("imageWidth")
    height = data.get("imageHeight")
    if width is not None and height is not None:
        if int(_number(width, name)) != img_w or int(_number(height, name)) != img_h:
            raise GroundTruthError(f"{name}: Annotation gilt für {int(width)}x{int(height)} Pixel, "
                                   f"das Bild hat aber {img_w}x{img_h}.")
    if data.get("imageData"):
        LOG.warning("%s enthält das komplette Foto (imageData). labelme mit --nodata verwenden und "
                    "diese Datei NICHT ins Repository legen!", name)
    shapes = data.get("shapes")
    if not isinstance(shapes, list):
        raise GroundTruthError(f"{name}: 'shapes' muss eine Liste sein.")
    persons = []
    for number, shape in enumerate(shapes, start=1):
        where = f"{name}, Form {number}"
        if not isinstance(shape, dict):
            raise GroundTruthError(f"{where}: muss ein Objekt sein.")
        if str(shape.get("label", "")).strip().lower() != "person":
            continue                                   # andere Labels (z. B. "bagger") ignorieren
        kind = shape.get("shape_type") or "polygon"
        points = _parse_point_list(shape.get("points"), where)
        polygon = None
        if kind == "rectangle":
            if len(points) != 2:
                raise GroundTruthError(f"{where}: ein Rechteck braucht genau 2 Punkte.")
        elif kind == "polygon":
            if len(points) < 3:
                raise GroundTruthError(f"{where}: ein Polygon braucht mindestens 3 Punkte.")
            polygon = points
        else:
            raise GroundTruthError(f"{where}: Form '{kind}' wird nicht unterstützt (nur rectangle, polygon).")
        x1, y1, x2, y2 = _polygon_box(points)
        x1, y1, x2, y2 = _clip_box(x1, y1, x2, y2, img_w, img_h, where)
        persons.append(GTPerson(x1, y1, x2, y2, polygon))
    return persons


def _load_yolo(path, img_w, img_h, person_classes=(0,)):
    name = os.path.basename(path)
    try:
        with open(path, "r", encoding="utf-8-sig") as handle:
            lines = handle.read().splitlines()
    except OSError as exc:
        raise GroundTruthError(f"{name}: nicht lesbar ({exc.strerror}).") from exc
    except UnicodeDecodeError:
        raise GroundTruthError(f"{name}: Datei ist nicht als UTF-8 gespeichert – bitte als UTF-8 "
                               f"speichern.") from None
    persons = []
    for line_number, line in enumerate(lines, start=1):
        text = line.strip()
        if not text or text.startswith("#"):
            continue
        where = f"{name}, Zeile {line_number}"
        values = []
        for part in text.split():
            try:
                values.append(float(part))
            except ValueError:
                raise GroundTruthError(f"{where}: '{part}' ist keine Zahl.") from None
        if not values[0].is_integer():
            raise GroundTruthError(f"{where}: Die erste Zahl muss die Klassennummer sein.")
        if int(values[0]) not in person_classes:
            continue                                   # andere Klassen (Helm, Weste, ...) ignorieren
        coords = values[1:]
        for value in coords:
            if value < -COORD_TOLERANCE or value > 1.0 + COORD_TOLERANCE:
                raise GroundTruthError(f"{where}: YOLO-Koordinaten müssen zwischen 0 und 1 liegen "
                                       f"(normiert). Gefunden: {value}.")
        polygon = None
        if len(coords) == 4:
            cx, cy, w, h = coords
            x1 = (cx - w / 2.0) * img_w
            x2 = (cx + w / 2.0) * img_w
            y1 = (cy - h / 2.0) * img_h
            y2 = (cy + h / 2.0) * img_h
        elif len(coords) >= 6 and len(coords) % 2 == 0:
            polygon = []
            for index in range(0, len(coords), 2):
                polygon.append((coords[index] * img_w, coords[index + 1] * img_h))
            x1, y1, x2, y2 = _polygon_box(polygon)
        else:
            raise GroundTruthError(f"{where}: {len(coords)} Koordinaten – erwartet 4 (Box) oder "
                                   f"eine gerade Anzahl >= 6 (Polygon).")
        x1, y1, x2, y2 = _clip_box(x1, y1, x2, y2, img_w, img_h, where)
        persons.append(GTPerson(x1, y1, x2, y2, polygon))
    return persons


# ---------------------------------------------------------------------------
# Masken
# ---------------------------------------------------------------------------
def polygon_mask(polygon, img_w, img_h):
    """Rastert ein Polygon (Pixelkoordinaten) in eine LocalMask."""
    bx1, by1, bx2, by2 = _polygon_box(polygon)
    x0 = max(0, int(math.floor(bx1)))
    y0 = max(0, int(math.floor(by1)))
    x1 = min(img_w, int(math.ceil(bx2)) + 1)
    y1 = min(img_h, int(math.ceil(by2)) + 1)
    if x1 <= x0 or y1 <= y0:                     # entartetes Polygon: leere Maske im Bild
        return LocalMask(min(x0, img_w - 1), min(y0, img_h - 1), np.zeros((1, 1), dtype=bool))
    points = []
    for (x, y) in polygon:
        points.append([int(round(x)) - x0, int(round(y)) - y0])
    canvas = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
    cv2.fillPoly(canvas, [np.array(points, dtype=np.int32)], 1)
    return LocalMask(x0, y0, canvas.astype(bool))


def cluster_mask(cluster):
    """Vorhergesagte Maske einer Person (alle Teilfunde vereinigt, OHNE Vergrößerung)."""
    x0 = None
    y0 = None
    x1 = None
    y1 = None
    regions = []
    for det in cluster.members:
        if det.mask is None:
            rx1, ry1, rx2, ry2 = det.px
        else:
            rx1 = det.mask_x
            ry1 = det.mask_y
            rx2 = det.mask_x + det.mask.shape[1]
            ry2 = det.mask_y + det.mask.shape[0]
        regions.append((det, rx1, ry1, rx2, ry2))
        x0 = rx1 if x0 is None else min(x0, rx1)
        y0 = ry1 if y0 is None else min(y0, ry1)
        x1 = rx2 if x1 is None else max(x1, rx2)
        y1 = ry2 if y1 is None else max(y1, ry2)
    canvas = np.zeros((y1 - y0, x1 - x0), dtype=bool)
    for (det, rx1, ry1, rx2, ry2) in regions:
        if det.mask is None:
            canvas[ry1 - y0:ry2 - y0, rx1 - x0:rx2 - x0] = True
        else:
            canvas[ry1 - y0:ry2 - y0, rx1 - x0:rx2 - x0] |= det.mask
    return LocalMask(x0, y0, canvas)


def mask_iou(a, b):
    """IoU zweier LocalMasks (rechnet nur im gemeinsamen Ausschnitt, nicht im ganzen Bild)."""
    if a.x1 <= b.x0 or b.x1 <= a.x0 or a.y1 <= b.y0 or b.y1 <= a.y0:
        return 0.0
    x0 = min(a.x0, b.x0)
    y0 = min(a.y0, b.y0)
    x1 = max(a.x1, b.x1)
    y1 = max(a.y1, b.y1)
    canvas_a = np.zeros((y1 - y0, x1 - x0), dtype=bool)
    canvas_b = np.zeros((y1 - y0, x1 - x0), dtype=bool)
    canvas_a[a.y0 - y0:a.y1 - y0, a.x0 - x0:a.x1 - x0] = a.arr
    canvas_b[b.y0 - y0:b.y1 - y0, b.x0 - x0:b.x1 - x0] = b.arr
    union = int(np.count_nonzero(canvas_a | canvas_b))
    if union == 0:
        return 0.0
    return int(np.count_nonzero(canvas_a & canvas_b)) / union


# ---------------------------------------------------------------------------
# Zuordnung und Zählung
# ---------------------------------------------------------------------------
def greedy_match(scores, pred_order, gt_count, threshold):
    """Greedy-Zuordnung wie bei PASCAL VOC/COCO: Vorhersagen nach absteigender Konfidenz;
    jede erhält die noch freie Ground-Truth-Person mit der höchsten Überlappung >= threshold.
    scores[p][g]: Überlappung zwischen Vorhersage p und Ground-Truth-Person g.
    Rückgabe: Liste von Paaren (p, g)."""
    taken = set()
    pairs = []
    for p in pred_order:
        best_g = -1
        best_score = -1.0
        for g in range(gt_count):
            if g in taken:
                continue
            score = scores[p][g]
            if score >= threshold and score > best_score:
                best_g = g
                best_score = score
        if best_g >= 0:
            taken.add(best_g)
            pairs.append((p, best_g))
    return pairs


def size_group_labels(bins):
    """(32, 64, 128) -> ['<32', '32-64', '64-128', '>=128'] (Personenhöhe in Pixeln)."""
    labels = []
    previous = None
    for edge in bins:
        if previous is None:
            labels.append(f"<{edge}")
        else:
            labels.append(f"{previous}-{edge}")
        previous = edge
    labels.append(f">={previous}")
    return labels


def size_group(height, bins):
    index = 0
    for edge in bins:
        if height < edge:
            return index
        index += 1
    return index


@dataclass
class ImageEval:
    """Zählwerte eines Bildes; summarize() fasst viele Bilder zusammen."""
    gt: int = 0
    tp: int = 0
    fp: int = 0
    fn: int = 0
    gt_by_size: list = field(default_factory=list)
    tp_by_size: list = field(default_factory=list)
    fp_by_size: list = field(default_factory=list)
    mask_evaluated: bool = False
    mask_tp: int = 0
    mask_fp: int = 0
    mask_fn: int = 0
    gt_pixels: int = 0
    covered_pixels: int = 0
    coverages: list = field(default_factory=list)      # Abdeckung je annotierter Person (0..1)
    covered_by_size: list = field(default_factory=list)  # vollständig geschwärzte Personen je Größe
    masked_by_size: list = field(default_factory=list)   # Personen mit Polygon je Größe

    def as_dict(self):
        return asdict(self)


def evaluate_image(gt_persons, clusters, person_mask, img_w, img_h, iou_threshold, size_bins):
    """Vergleicht die erkannten Personen (Cluster aus main.merge_detections) mit der Ground Truth.
    person_mask: endgültige Personenmaske (nach Vergrößerung) – für die Pixel-Abdeckung."""
    groups = len(size_bins) + 1
    result = ImageEval(gt=len(gt_persons))
    result.gt_by_size = [0] * groups
    result.tp_by_size = [0] * groups
    result.fp_by_size = [0] * groups
    result.covered_by_size = [0] * groups
    result.masked_by_size = [0] * groups

    order = []
    for index in range(len(clusters)):
        order.append(index)
    order.sort(key=lambda i: clusters[i].conf, reverse=True)

    # --- Box-Bewertung ---
    pred_boxes = []
    for cluster in clusters:
        pred_boxes.append(cluster.box())
    scores = []
    for p in range(len(clusters)):
        row = []
        for g in range(len(gt_persons)):
            row.append(box_iou(pred_boxes[p], gt_persons[g].box))
        scores.append(row)
    pairs = greedy_match(scores, order, len(gt_persons), iou_threshold)
    matched_gt = set()
    matched_pred = set()
    for (p, g) in pairs:
        matched_pred.add(p)
        matched_gt.add(g)
    result.tp = len(pairs)
    result.fp = len(clusters) - len(pairs)
    result.fn = len(gt_persons) - len(pairs)
    for g in range(len(gt_persons)):
        group = size_group(gt_persons[g].height, size_bins)
        result.gt_by_size[group] += 1
        if g in matched_gt:
            result.tp_by_size[group] += 1
    for p in range(len(clusters)):
        if p not in matched_pred:
            height = pred_boxes[p][3] - pred_boxes[p][1]
            result.fp_by_size[size_group(height, size_bins)] += 1

    # --- Maskenbewertung: nur wenn ALLE Personen als Polygon annotiert sind ---
    all_polygons = True
    for person in gt_persons:
        if person.polygon is None:
            all_polygons = False
    if not all_polygons:
        return result
    result.mask_evaluated = True
    gt_masks = []
    for person in gt_persons:
        gt_masks.append(polygon_mask(person.polygon, img_w, img_h))
    pred_masks = []
    for cluster in clusters:
        pred_masks.append(cluster_mask(cluster))
    mask_scores = []
    for p in range(len(clusters)):
        row = []
        for g in range(len(gt_persons)):
            row.append(mask_iou(pred_masks[p], gt_masks[g]))
        mask_scores.append(row)
    mask_pairs = greedy_match(mask_scores, order, len(gt_persons), iou_threshold)
    result.mask_tp = len(mask_pairs)
    result.mask_fp = len(clusters) - len(mask_pairs)
    result.mask_fn = len(gt_persons) - len(mask_pairs)

    # Pixel-Abdeckung: welcher Anteil der Personenpixel ist tatsächlich geschwärzt?
    black = person_mask.astype(bool)
    gt_union = np.zeros((img_h, img_w), dtype=bool)
    for g in range(len(gt_persons)):
        gm = gt_masks[g]
        gt_union[gm.y0:gm.y1, gm.x0:gm.x1] |= gm.arr
        pixels = gm.count()
        group = size_group(gt_persons[g].height, size_bins)
        result.masked_by_size[group] += 1
        if pixels == 0:
            result.coverages.append(1.0)
            result.covered_by_size[group] += 1
            continue
        covered = int(np.count_nonzero(gm.arr & black[gm.y0:gm.y1, gm.x0:gm.x1]))
        coverage = covered / pixels
        result.coverages.append(coverage)
        if coverage >= FULL_COVER:
            result.covered_by_size[group] += 1
    result.gt_pixels = int(np.count_nonzero(gt_union))
    result.covered_pixels = int(np.count_nonzero(gt_union & black))
    return result


def ratio(numerator, denominator):
    if denominator <= 0:
        return None
    return numerator / denominator


def f1_score(precision, recall):
    if precision is None or recall is None or precision + recall <= 0:
        return None
    return 2.0 * precision * recall / (precision + recall)


def summarize(evals, size_bins):
    """Fasst die ImageEval-Werte vieler Bilder zusammen. Rückgabe None, wenn kein Bild
    annotiert ist – dann wird bewusst KEINE Genauigkeit angegeben."""
    if not evals:
        return None
    groups = len(size_bins) + 1
    labels = size_group_labels(size_bins)
    total = {"bilder": len(evals), "personen_gt": 0, "tp": 0, "fp": 0, "fn": 0}
    gt_by_size = [0] * groups
    tp_by_size = [0] * groups
    fp_by_size = [0] * groups
    mask_images = 0
    mask = {"tp": 0, "fp": 0, "fn": 0, "gt_pixels": 0, "covered_pixels": 0}
    coverages = []
    covered_by_size = [0] * groups
    masked_by_size = [0] * groups
    for ev in evals:
        total["personen_gt"] += ev.gt
        total["tp"] += ev.tp
        total["fp"] += ev.fp
        total["fn"] += ev.fn
        for g in range(groups):
            gt_by_size[g] += ev.gt_by_size[g]
            tp_by_size[g] += ev.tp_by_size[g]
            fp_by_size[g] += ev.fp_by_size[g]
        if ev.mask_evaluated:
            mask_images += 1
            mask["tp"] += ev.mask_tp
            mask["fp"] += ev.mask_fp
            mask["fn"] += ev.mask_fn
            mask["gt_pixels"] += ev.gt_pixels
            mask["covered_pixels"] += ev.covered_pixels
            for value in ev.coverages:
                coverages.append(value)
            for g in range(groups):
                covered_by_size[g] += ev.covered_by_size[g]
                masked_by_size[g] += ev.masked_by_size[g]

    precision = ratio(total["tp"], total["tp"] + total["fp"])
    recall = ratio(total["tp"], total["tp"] + total["fn"])
    total["precision"] = precision
    total["recall"] = recall
    total["f1"] = f1_score(precision, recall)
    by_size = []
    for g in range(groups):
        by_size.append({"gruppe": labels[g], "personen_gt": gt_by_size[g], "tp": tp_by_size[g],
                        "fn": gt_by_size[g] - tp_by_size[g], "fp": fp_by_size[g],
                        "recall": ratio(tp_by_size[g], gt_by_size[g])})
    total["nach_groesse"] = by_size

    if mask_images == 0:
        total["masken"] = None
        return total
    mask_precision = ratio(mask["tp"], mask["tp"] + mask["fp"])
    mask_recall = ratio(mask["tp"], mask["tp"] + mask["fn"])
    fully = 0
    for value in coverages:
        if value >= FULL_COVER:
            fully += 1
    mask_by_size = []
    for g in range(groups):
        mask_by_size.append({"gruppe": labels[g], "personen": masked_by_size[g],
                             "vollstaendig_geschwaerzt": covered_by_size[g],
                             "anteil": ratio(covered_by_size[g], masked_by_size[g])})
    total["masken"] = {
        "bilder": mask_images, "tp": mask["tp"], "fp": mask["fp"], "fn": mask["fn"],
        "precision": mask_precision, "recall": mask_recall, "f1": f1_score(mask_precision, mask_recall),
        "pixel_abdeckung": ratio(mask["covered_pixels"], mask["gt_pixels"]),
        "personen": len(coverages), "vollstaendig_geschwaerzt": fully,
        "anteil_vollstaendig": ratio(fully, len(coverages)),
        "mittlere_abdeckung": ratio(sum(coverages), len(coverages)),
        "minimale_abdeckung": min(coverages) if coverages else None,
        "nach_groesse": mask_by_size,
    }
    return total
