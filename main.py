#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Baustellen-Webcam – Personen erkennen und schwärzen (Team B: Bildverarbeitung)
==============================================================================

Ablauf für jedes Bild:
  1. Bild laden (Datei oder Webcam). Das Original existiert NUR im Arbeitsspeicher.
  2. Personen erkennen (Ultralytics-YOLO-Segmentierung, COCO-Klasse 0):
       A) Ganzbildanalyse – ein Durchgang über das ganze Bild (findet größere Personen),
       B) Kachelanalyse   – zusätzlich überlappende Kacheln (für kleine, ferne Personen).
  3. Jede Personenmaske prüfen. Unbrauchbare Masken -> ganze Bounding Box schwärzen.
  4. Alle Personenbereiche vereinigen (logisches ODER) und vergrößern (dilate).
  5. Alle markierten Pixel schwarz setzen und das anschließend kontrollieren.
  6. Ergebnis atomar speichern (Temp-Datei im Zielordner -> os.replace).

Datenschutz-Grundsätze:
  * Es wird nie ein unbearbeitetes Bild gespeichert: save_atomic() akzeptiert nur
    AnonymizedImage-Objekte, und die erzeugt ausschließlich anonymize().
  * Bei jedem Fehler bleibt die Ausgabedatei unverändert (= letztes gültiges Bild).
  * Bilddaten erscheinen nie in Logs oder Fehlermeldungen (nur Größen, Zahlen, Pfade).

Aufruf-Beispiele: siehe README.md oder  python main.py --help
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import sys
import tempfile
import time
from dataclasses import asdict, dataclass, fields

import cv2
import numpy as np

LOG = logging.getLogger("anonymisierung")

# ---------------------------------------------------------------------------
# Konstanten
# ---------------------------------------------------------------------------
PERSON_CLASS = 0                          # COCO-Klasse "person"
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp")
OUTPUT_EXTENSIONS = (".jpg", ".jpeg", ".png")
JPEG_QUALITY = 90
DEFAULT_OUT_DIR = "anonymisiert"
TEMP_PREFIX = ".tmp_anon_"
TEMP_SUFFIX = ".part"                     # passt nicht auf *.jpg -> Upload-Skripte ignorieren Temp-Dateien
STALE_TEMP_SECONDS = 600                  # liegengebliebene Temp-Dateien (z. B. nach Stromausfall) löschen

DEFAULT_MIN_BRIGHTNESS = 40.0             # mittlere Helligkeit 0..255; darunter wird nichts veröffentlicht
DEFAULT_CAM_SIZE = "1280x720"
CAMERA_WARMUP_FRAMES = 10                 # erste Kamerabilder verwerfen (Belichtung stellt sich ein)

# Plausibilitätsprüfung der Segmentierungsmasken (siehe check_mask)
MIN_MASK_PERSON_HEIGHT = 48               # Personen unter 48 px Höhe: immer ganze Box (Maske zu grob)
MIN_MASK_FILL = 0.15                      # Maske muss mind. 15 Prozent ihrer Box füllen
MIN_MASK_INSIDE = 0.90                    # mind. 90 Prozent der Maskenpixel müssen in der Box liegen
BOX_TOLERANCE_PX = 3                      # Toleranz für "liegt in der Box"
MASK_THRESHOLD = 0.5

# Zusammenfassen von Mehrfachfunden derselben Person (nur für Zählung und Evaluation!)
EDGE_TOLERANCE_PX = 2.0                   # Box näher als 2 px an einem inneren Kachelrand -> abgeschnitten
MERGE_IOU = 0.5
MERGE_IOS = 0.6


# ---------------------------------------------------------------------------
# Fehlerklassen – jeder dieser Fehler bedeutet: nichts veröffentlichen
# ---------------------------------------------------------------------------
class AnonymizerError(Exception):
    """Basisklasse für alle erwarteten Fehler der Anonymisierung."""


class ConfigError(AnonymizerError):
    """Ungültige Parameter oder Konfigurationsdateien."""


class InputError(AnonymizerError):
    """Eingabebild fehlt, ist beschädigt oder hat ein falsches Format."""


class CameraError(AnonymizerError):
    """Webcam nicht erreichbar oder liefert kein Bild."""


class ModelError(AnonymizerError):
    """YOLO-Modell konnte nicht geladen werden."""


class DetectionError(AnonymizerError):
    """Das Modell lieferte unbrauchbare Ergebnisse."""


class MaskError(AnonymizerError):
    """Masken oder Schwärzung sind fehlerhaft."""


class UnsafeImageError(AnonymizerError):
    """Bild ist für eine zuverlässige Erkennung ungeeignet (z. B. zu dunkel)."""


class SaveError(AnonymizerError):
    """Ergebnis konnte nicht gespeichert werden."""


def short_error(exc, limit=300):
    """Kurze, einzeilige Fehlerbeschreibung. Die Längenbegrenzung verhindert, dass eine
    Fremdbibliothek versehentlich große Datenmengen (z. B. Array-Inhalte) ins Log schreibt."""
    text = str(exc)
    if not isinstance(exc, AnonymizerError):
        text = type(exc).__name__ + ": " + text
    text = " ".join(text.split())
    if len(text) > limit:
        text = text[:limit] + " ..."
    return text


# ---------------------------------------------------------------------------
# Konfiguration und Validierung
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Config:
    """Alle Parameter, die Erkennung und Schwärzung beeinflussen."""
    model: str = "yolo11n-seg.pt"
    imgsz: int = 640
    tile_imgsz: int = 640
    conf: float = 0.20
    tiles: str = "3x2"
    tile_overlap: float = 0.20
    grow: int = 8
    box: bool = False

    def grid(self):
        """(Spalten, Zeilen) der Kachelung."""
        return parse_tiles(self.tiles)

    def as_dict(self):
        return asdict(self)


DEFAULTS = Config()
CONFIG_KEYS = []
for _field in fields(Config):
    CONFIG_KEYS.append(_field.name)


def option_name(key):
    """'tile_imgsz' -> '--tile-imgsz' (für Fehlermeldungen)."""
    return "--" + key.replace("_", "-")


def as_int(value, name, low, high):
    """Wandelt value in eine ganze Zahl zwischen low und high um (sonst ConfigError)."""
    number = None
    if isinstance(value, bool):
        number = None
    elif isinstance(value, int):
        number = value
    elif isinstance(value, float) and value.is_integer():
        number = int(value)
    elif isinstance(value, str):
        try:
            number = int(value.strip())
        except ValueError:
            number = None
    if number is None:
        raise ConfigError(f"{name} muss eine ganze Zahl sein (erhalten: {value!r}).")
    if number < low or number > high:
        raise ConfigError(f"{name} muss zwischen {low} und {high} liegen (erhalten: {number}).")
    return number


def as_float(value, name, low, high):
    """Wandelt value in eine Kommazahl zwischen low und high um. '0,25' ist auch erlaubt."""
    number = None
    if isinstance(value, bool):
        number = None
    elif isinstance(value, (int, float)):
        number = float(value)
    elif isinstance(value, str):
        try:
            number = float(value.strip().replace(",", "."))
        except ValueError:
            number = None
    if number is None or math.isnan(number) or math.isinf(number):
        raise ConfigError(f"{name} muss eine Zahl sein (erhalten: {value!r}).")
    if number < low or number > high:
        raise ConfigError(f"{name} muss zwischen {low} und {high} liegen (erhalten: {number}).")
    return number


def as_bool(value, name):
    if isinstance(value, bool):
        return value
    if isinstance(value, str) and value.strip().lower() in ("true", "ja", "1"):
        return True
    if isinstance(value, str) and value.strip().lower() in ("false", "nein", "0"):
        return False
    raise ConfigError(f"{name} muss true oder false sein (erhalten: {value!r}).")


def parse_tiles(value):
    """'3x2' -> (3, 2) = 3 Spalten und 2 Zeilen. Aus JSON ist auch [3, 2] erlaubt."""
    parts = []
    if isinstance(value, (list, tuple)):
        for item in value:
            parts.append(item)
    elif isinstance(value, str):
        cleaned = value.strip().lower().replace("×", "x").replace("*", "x")
        parts = cleaned.split("x")
    message = (f"Ungültige Kachelangabe {value!r}. Erwartet wird SPALTENxZEILEN mit je 1 bis 8, "
               f"z. B. 1x1 (keine Kacheln), 2x2, 3x2 oder 3x3.")
    if len(parts) != 2:
        raise ConfigError(message)
    numbers = []
    for part in parts:
        try:
            number = int(str(part).strip())
        except ValueError:
            raise ConfigError(message) from None
        if number < 1 or number > 8:
            raise ConfigError(message)
        numbers.append(number)
    return numbers[0], numbers[1]


def parse_size(value, name):
    """'1280x720' -> (1280, 720)."""
    text = str(value).strip().lower().replace("×", "x")
    parts = text.split("x")
    if len(parts) != 2:
        raise ConfigError(f"{name} muss die Form BREITExHÖHE haben, z. B. 1280x720 (erhalten: {value!r}).")
    width = as_int(parts[0], name + " (Breite)", 32, 10000)
    height = as_int(parts[1], name + " (Höhe)", 32, 10000)
    return width, height


def validate_config(values):
    """Prüft alle Erkennungsparameter. Fehlende Werte (None) bekommen den Standardwert.
    Wird sowohl für die Kommandozeile als auch für Benchmark-Konfigurationsdateien verwendet."""
    for key in values:
        if key not in CONFIG_KEYS:
            raise ConfigError(f"Unbekannter Parameter '{key}'. Erlaubt sind: {', '.join(CONFIG_KEYS)}.")
    merged = asdict(DEFAULTS)
    for key in values:
        if values[key] is not None:
            merged[key] = values[key]

    model = merged["model"]
    if not isinstance(model, str) or not model.strip():
        raise ConfigError("--model darf nicht leer sein (z. B. yolo11n-seg.pt).")
    imgsz = as_int(merged["imgsz"], "--imgsz", 64, 4096)
    tile_imgsz = as_int(merged["tile_imgsz"], "--tile-imgsz", 64, 4096)
    for name, size in (("--imgsz", imgsz), ("--tile-imgsz", tile_imgsz)):
        if size % 32 != 0:
            raise ConfigError(f"{name} muss ein Vielfaches von 32 sein (z. B. 320, 640, 960, 1280), "
                              f"erhalten: {size}.")
    conf = as_float(merged["conf"], "--conf", 0.01, 0.95)
    cols, rows = parse_tiles(merged["tiles"])
    overlap = as_float(merged["tile_overlap"], "--tile-overlap", 0.0, 0.5)
    grow = as_int(merged["grow"], "--grow", 0, 200)
    box = as_bool(merged["box"], "--box")
    return Config(model=model.strip(), imgsz=imgsz, tile_imgsz=tile_imgsz, conf=conf,
                  tiles=f"{cols}x{rows}", tile_overlap=overlap, grow=grow, box=box)


def describe_config(cfg):
    text = (f"Modell={cfg.model}, imgsz={cfg.imgsz}, Kacheln={cfg.tiles}")
    if cfg.tiles != "1x1":
        text += f" (tile-imgsz={cfg.tile_imgsz}, Überlappung={cfg.tile_overlap:.2f})"
    text += f", conf={cfg.conf:.2f}, grow={cfg.grow}px, Modus={'Box' if cfg.box else 'Maske'}"
    return text


# ---------------------------------------------------------------------------
# Geometrie: Kacheln und Letterbox
# ---------------------------------------------------------------------------
def axis_windows(length, count, overlap):
    """Teilt eine Bildachse (Länge in Pixeln) in `count` gleich große, überlappende Abschnitte.

    Geometrie: count Abschnitte der Größe t, benachbarte überlappen um overlap*t, sollen
    die ganze Länge abdecken:
        count*t - (count-1)*overlap*t >= length   =>   t = ceil(length / (count - (count-1)*overlap))
    Die Startpunkte werden gleichmäßig zwischen 0 und length - t verteilt. Der erste Abschnitt
    beginnt also bei 0, der letzte endet genau bei length – es fehlt nie ein Randstreifen, und
    alle Kacheln sind gleich groß. Die tatsächliche Überlappung ist >= overlap*t (gerundet).
    """
    if count == 1:
        return [(0, length)]
    size = int(math.ceil(length / (count - (count - 1) * overlap)))
    if size > length:
        size = length
    windows = []
    for index in range(count):
        start = int(round(index * (length - size) / (count - 1)))
        windows.append((start, start + size))
    return windows


def compute_tiles(width, height, cols, rows, overlap):
    """Liefert die Kachelfenster (x0, y0, x1, y1) im Gesamtbild, zeilenweise von oben links.
    x1/y1 sind exklusiv (wie bei NumPy-Slices: bild[y0:y1, x0:x1])."""
    xs = axis_windows(width, cols, overlap)
    ys = axis_windows(height, rows, overlap)
    tiles = []
    for (y0, y1) in ys:
        for (x0, x1) in xs:
            if x1 - x0 < 32 or y1 - y0 < 32:
                raise ConfigError(f"Bild ({width}x{height}) ist zu klein für {cols}x{rows} Kacheln.")
            tiles.append((x0, y0, x1, y1))
    return tiles


def letterbox_geometry(src_h, src_w, imgsz, stride=32, auto=True):
    """Geometrie der YOLO-Vorverarbeitung ("Letterbox"), nachgebildet nach Ultralytics.

    1. Skalieren mit r = min(imgsz/h, imgsz/w): Das Seitenverhältnis bleibt erhalten,
       die längere Seite wird genau imgsz.
    2. Mittig mit grauem Rand auffüllen. Bei auto=True (PyTorch-Modelle) nur so weit, dass
       beide Seiten Vielfache von `stride` sind, sonst bis imgsz x imgsz (exportierte Modelle).
       Der Rand wird geteilt: oben round(rand/2 - 0.1), unten den Rest (genau wie Ultralytics).
    Rückgabe: (r, new_w, new_h, top, left, out_h, out_w)
    Diese Funktion erklärt die Umkehrung in unletterbox_mask() und wird in den Tests benutzt.
    """
    r = min(imgsz / src_h, imgsz / src_w)
    new_w = int(round(src_w * r))
    new_h = int(round(src_h * r))
    pad_w = imgsz - new_w
    pad_h = imgsz - new_h
    if auto:
        pad_w = pad_w % stride
        pad_h = pad_h % stride
    top = int(round(pad_h / 2 - 0.1))
    bottom = int(round(pad_h / 2 + 0.1))
    left = int(round(pad_w / 2 - 0.1))
    right = int(round(pad_w / 2 + 0.1))
    return r, new_w, new_h, top, left, new_h + top + bottom, new_w + left + right


def unletterbox_mask(mask, out_h, out_w):
    """Rechnet eine Maske im Letterbox-Format der Modelleingabe auf out_h x out_w zurück.

    Nur nötig, wenn das Modell Masken in Eingabegröße liefert (z. B. retina_masks=False oder
    manche Exportformate). Umkehrung von letterbox_geometry():
      * r = min(mh/out_h, mw/out_w): Die Seite ohne Rand bestimmt den Faktor, die andere Seite
        enthält zusätzlich den grauen Rand.
      * Der Bildinhalt ist new_w = round(out_w*r) breit und new_h = round(out_h*r) hoch und
        liegt mittig: Er beginnt bei left = round(rand_x/2 - 0.1), top = round(rand_y/2 - 0.1).
      * Nur diesen Inhalt ausschneiden (Rand weg!) und auf out_w x out_h skalieren.
    Würde man den Rand nicht abschneiden, wäre die Maske verschoben und falsch skaliert.
    Rückgabe: bool-Maske out_h x out_w.
    """
    if mask.ndim != 2:
        raise MaskError("Maske ist nicht zweidimensional.")
    mask_h, mask_w = mask.shape
    if (mask_h, mask_w) == (out_h, out_w):
        return mask >= MASK_THRESHOLD
    r = min(mask_h / out_h, mask_w / out_w)
    new_w = int(round(out_w * r))
    new_h = int(round(out_h * r))
    if new_w > mask_w:                 # Rundung kann 1 px Überstand erzeugen
        new_w = mask_w
    if new_h > mask_h:
        new_h = mask_h
    pad_w = mask_w - new_w
    pad_h = mask_h - new_h
    if new_w < 1 or new_h < 1:
        raise MaskError("Maskenformat passt nicht zum Bild.")
    top = int(round(pad_h / 2 - 0.1))
    left = int(round(pad_w / 2 - 0.1))
    content = mask[top:top + new_h, left:left + new_w].astype(np.float32)
    # Bilineare Skalierung der 0/1-Werte und Schwelle 0.5: die Kante liegt unverschoben in der Mitte.
    resized = cv2.resize(content, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
    return resized >= MASK_THRESHOLD


# ---------------------------------------------------------------------------
# Boxen und Erkennungen
# ---------------------------------------------------------------------------
def box_area(box):
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def box_intersection(a, b):
    width = min(a[2], b[2]) - max(a[0], b[0])
    height = min(a[3], b[3]) - max(a[1], b[1])
    if width <= 0 or height <= 0:
        return 0.0
    return width * height


def box_iou(a, b):
    """Intersection over Union zweier Boxen (x1, y1, x2, y2)."""
    inter = box_intersection(a, b)
    union = box_area(a) + box_area(b) - inter
    if union <= 0:
        return 0.0
    return inter / union


def box_ios(a, b):
    """Intersection over Smaller: Anteil der kleineren Box, der in der anderen liegt.
    Erkennt abgeschnittene Teilfunde (halbe Person an einer Kachelkante)."""
    inter = box_intersection(a, b)
    smaller = min(box_area(a), box_area(b))
    if smaller <= 0:
        return 0.0
    return inter / smaller


@dataclass(eq=False)
class Detection:
    """Eine gefundene Person in Koordinaten des Gesamtbildes."""
    x1: float
    y1: float
    x2: float
    y2: float
    conf: float
    source: str                 # "ganzbild" oder "kachel 3/6"
    px: tuple                   # Box als ganze Pixel (x1, y1, x2, y2), nach außen gerundet
    truncated: bool = False     # Box endet an einem inneren Kachelrand (Person abgeschnitten)
    mask: object = None         # bool-Ausschnitt oder None (dann wird die ganze Box geschwärzt)
    mask_x: int = 0             # linke obere Ecke des Maskenausschnitts im Gesamtbild
    mask_y: int = 0
    box_reason: str = ""        # warum die Box statt der Maske verwendet wird

    @property
    def box(self):
        return (self.x1, self.y1, self.x2, self.y2)

    @property
    def height(self):
        return self.y2 - self.y1


# ---------------------------------------------------------------------------
# Modell
# ---------------------------------------------------------------------------
def disable_ultralytics_telemetry():
    """Ultralytics sendet standardmäßig anonyme Nutzungsstatistiken (Einstellung sync=True).
    Für ein Datenschutzprojekt schalten wir das ab; die Einstellung wird dauerhaft gespeichert."""
    try:
        from ultralytics import settings
        if settings.get("sync", False):
            settings.update({"sync": False})
            LOG.info("Ultralytics-Telemetrie (sync) wurde deaktiviert.")
    except Exception as exc:  # nur eine Komfortfunktion – darf nie den Ablauf stören
        LOG.debug("Telemetrie-Einstellung nicht änderbar: %s", short_error(exc))


def load_model(model_path):
    """Lädt ein Ultralytics-YOLO-Modell (Inferenz auf der CPU)."""
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise ModelError("Das Paket 'ultralytics' ist nicht installiert "
                         "(pip install -r requirements.txt).") from exc
    disable_ultralytics_telemetry()
    try:
        model = YOLO(model_path)
    except Exception as exc:
        raise ModelError(f"Modell '{model_path}' konnte nicht geladen werden ({short_error(exc)}). "
                         f"Gibt es die Datei? Für den ersten Download wird Internet benötigt.") from exc
    task = getattr(model, "task", None)
    if task != "segment":
        LOG.warning("Modell '%s' liefert keine Segmentierungsmasken (task=%s) – es werden ganze "
                    "Bounding Boxes geschwärzt.", model_path, task)
    return model


def to_numpy(value):
    """torch-Tensor (oder Liste) -> NumPy-Array, ohne torch importieren zu müssen."""
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    return np.asarray(value)


def run_model(model, image, imgsz, cfg):
    """Ein YOLO-Durchlauf auf `image` (Ganzbild oder Kachel).

    Rückgabe (boxes Nx4, confs N, masks oder None) – alles im Koordinatensystem von `image`:
    Ultralytics rechnet Boxen selbst von der Modelleingabe (Letterbox) auf die Bildgröße
    zurück; mit retina_masks=True gilt das auch für die Masken (N x H x W).
    """
    results = model.predict(source=image, imgsz=imgsz, conf=cfg.conf, classes=[PERSON_CLASS],
                            retina_masks=not cfg.box, device="cpu", verbose=False)
    if results is None or len(results) != 1:
        raise DetectionError("Das Modell lieferte ein unerwartetes Ergebnis.")
    result = results[0]
    boxes = getattr(result, "boxes", None)
    if boxes is None or len(boxes) == 0:
        return np.zeros((0, 4)), np.zeros(0), None
    xyxy = to_numpy(boxes.xyxy).astype(np.float64).reshape(-1, 4)
    confs = to_numpy(boxes.conf).astype(np.float64).reshape(-1)
    classes = to_numpy(boxes.cls).reshape(-1)
    if len(confs) != len(xyxy) or len(classes) != len(xyxy):
        raise DetectionError("Anzahl der Boxen und Konfidenzen passt nicht zusammen.")
    if not np.all(np.isfinite(xyxy)) or not np.all(np.isfinite(confs)):
        raise DetectionError("Das Modell lieferte ungültige Koordinaten (NaN oder unendlich).")
    masks = None
    raw_masks = getattr(result, "masks", None)
    if not cfg.box and raw_masks is not None:
        masks = to_numpy(raw_masks.data)
        if masks.ndim != 3 or masks.shape[0] != len(xyxy):
            LOG.warning("Unerwartetes Maskenformat – für diesen Durchgang werden ganze Boxen geschwärzt.")
            masks = None
    keep = classes == PERSON_CLASS          # Sicherheitsfilter, falls ein Modell `classes` ignoriert
    if not np.all(keep):
        xyxy = xyxy[keep]
        confs = confs[keep]
        if masks is not None:
            masks = masks[keep]
    return xyxy, confs, masks


def check_mask(raw_mask, pixel_box, box_height, pass_w, pass_h, box_mode):
    """Prüft die Segmentierungsmaske einer Person (alles in Koordinaten des Durchgangs).

    Rückgabe (maske, x, y, grund): maske ist ein bool-Ausschnitt mit linker oberer Ecke (x, y),
    oder None – dann wird die ganze Bounding Box geschwärzt und `grund` sagt, warum.
    Eine Maske gilt als unbrauchbar, wenn sie fehlt, leer ist, nicht zur Box passt
    (verschoben, z. B. durch einen Koordinatenfehler) oder ihre Box kaum füllt.
    """
    if box_mode:
        return None, 0, 0, "box-modus"
    if raw_mask is None:
        return None, 0, 0, "keine maske"
    if box_height < MIN_MASK_PERSON_HEIGHT:
        return None, 0, 0, "klein"
    try:
        full = unletterbox_mask(raw_mask, pass_h, pass_w)
        x1, y1, x2, y2 = pixel_box
        total = int(np.count_nonzero(full))
        if total == 0:
            return None, 0, 0, "leere maske"
        tol = max(BOX_TOLERANCE_PX, int(0.05 * max(x2 - x1, y2 - y1)))
        ex1 = max(0, x1 - tol)
        ey1 = max(0, y1 - tol)
        ex2 = min(pass_w, x2 + tol)
        ey2 = min(pass_h, y2 + tol)
        inside_tol = int(np.count_nonzero(full[ey1:ey2, ex1:ex2]))
        if inside_tol < MIN_MASK_INSIDE * total:
            return None, 0, 0, "maske verschoben"
        inside_box = int(np.count_nonzero(full[y1:y2, x1:x2]))
        if inside_box < MIN_MASK_FILL * (x2 - x1) * (y2 - y1):
            return None, 0, 0, "maske zu klein"
        # Ausschnitt = erweiterte Box vereinigt mit allen Maskenpixeln: nichts geht verloren.
        rx, ry, rw, rh = cv2.boundingRect(full.view(np.uint8))
        cx1 = min(ex1, rx)
        cy1 = min(ey1, ry)
        cx2 = max(ex2, rx + rw)
        cy2 = max(ey2, ry + rh)
        return full[cy1:cy2, cx1:cx2].copy(), cx1, cy1, ""
    except Exception as exc:  # jede Unregelmäßigkeit -> sicherer Rückfall auf die Box
        LOG.warning("Maske unbrauchbar (%s) – ganze Box wird geschwärzt.", short_error(exc, 120))
        return None, 0, 0, "maskenfehler"


def extract_detections(raw, offset_x, offset_y, pass_w, pass_h, source, cfg, inner_edges):
    """Wandelt die Rohdaten eines Durchgangs in Detection-Objekte im Gesamtbild um.

    Koordinatentransformation Kachel -> Gesamtbild: Ultralytics hat Skalierung und
    Letterbox-Rand bereits auf die Kachelgröße zurückgerechnet. Übrig bleibt eine reine
    Verschiebung um die Lage der Kachel:  x_gesamt = x_kachel + offset_x,
                                          y_gesamt = y_kachel + offset_y.
    inner_edges: (links, oben, rechts, unten) – True, wenn diese Kachelkante im Bildinneren
    liegt (dort abgeschnittene Personen werden markiert; Bildränder sind echte Ränder).
    """
    xyxy, confs, masks = raw
    detections = []
    for index in range(len(xyxy)):
        # Box auf das Durchgangsbild begrenzen
        bx1 = min(max(float(xyxy[index][0]), 0.0), float(pass_w))
        by1 = min(max(float(xyxy[index][1]), 0.0), float(pass_h))
        bx2 = min(max(float(xyxy[index][2]), 0.0), float(pass_w))
        by2 = min(max(float(xyxy[index][3]), 0.0), float(pass_h))
        if bx2 < bx1:
            bx1, bx2 = bx2, bx1
        if by2 < by1:
            by1, by2 = by2, by1
        # Nach außen runden: lieber ein Pixel zu viel schwärzen als eines zu wenig.
        ix1 = int(math.floor(bx1))
        iy1 = int(math.floor(by1))
        ix2 = max(int(math.ceil(bx2)), ix1 + 1)
        iy2 = max(int(math.ceil(by2)), iy1 + 1)
        if ix2 > pass_w:
            ix1 = pass_w - 1
            ix2 = pass_w
        if iy2 > pass_h:
            iy1 = pass_h - 1
            iy2 = pass_h

        truncated = False
        if inner_edges is not None:
            left_inner, top_inner, right_inner, bottom_inner = inner_edges
            if left_inner and bx1 <= EDGE_TOLERANCE_PX:
                truncated = True
            if top_inner and by1 <= EDGE_TOLERANCE_PX:
                truncated = True
            if right_inner and bx2 >= pass_w - EDGE_TOLERANCE_PX:
                truncated = True
            if bottom_inner and by2 >= pass_h - EDGE_TOLERANCE_PX:
                truncated = True

        raw_mask = None
        if masks is not None:
            raw_mask = masks[index]
        mask, mask_x, mask_y, reason = check_mask(raw_mask, (ix1, iy1, ix2, iy2), by2 - by1,
                                                  pass_w, pass_h, cfg.box)
        detections.append(Detection(
            x1=bx1 + offset_x, y1=by1 + offset_y, x2=bx2 + offset_x, y2=by2 + offset_y,
            conf=float(confs[index]), source=source,
            px=(ix1 + offset_x, iy1 + offset_y, ix2 + offset_x, iy2 + offset_y),
            truncated=truncated, mask=mask, mask_x=mask_x + offset_x, mask_y=mask_y + offset_y,
            box_reason=reason))
    return detections


def add_time(timings, key, seconds):
    if timings is not None:
        timings[key] = timings.get(key, 0.0) + seconds


def detect_persons(model, image, cfg, timings=None):
    """Erkennt Personen per Ganzbildanalyse (A) und – falls konfiguriert – Kachelanalyse (B).

    Gibt alle Einzelfunde zurück (eine Person kann mehrfach vorkommen: im Ganzbild und in
    mehreren überlappenden Kacheln). Für das Schwärzen ist das egal (ODER-Vereinigung);
    zum Zählen fasst merge_detections() Mehrfachfunde zusammen.
    timings (optional): dict, in das die Zeiten 'full', 'tiles' und 'mask' addiert werden.
    """
    check_image(image)
    height, width = image.shape[:2]
    cols, rows = cfg.grid()
    detections = []

    # A) Ganzbildanalyse
    t0 = time.perf_counter()
    raw = run_model(model, image, cfg.imgsz, cfg)
    t1 = time.perf_counter()
    detections.extend(extract_detections(raw, 0, 0, width, height, "ganzbild", cfg, None))
    add_time(timings, "full", t1 - t0)
    add_time(timings, "mask", time.perf_counter() - t1)

    # B) Kachelanalyse
    if cols * rows > 1:
        tiles = compute_tiles(width, height, cols, rows, cfg.tile_overlap)
        number = 0
        for (x0, y0, x1, y1) in tiles:
            number += 1
            tile = np.ascontiguousarray(image[y0:y1, x0:x1])
            t0 = time.perf_counter()
            raw = run_model(model, tile, cfg.tile_imgsz, cfg)
            t1 = time.perf_counter()
            inner = (x0 > 0, y0 > 0, x1 < width, y1 < height)
            source = f"kachel {number}/{len(tiles)}"
            detections.extend(extract_detections(raw, x0, y0, x1 - x0, y1 - y0, source, cfg, inner))
            add_time(timings, "tiles", t1 - t0)
            add_time(timings, "mask", time.perf_counter() - t1)
            del tile
    return detections


class PersonCluster:
    """Alle Funde (Ganzbild und Kacheln), die vermutlich zu derselben Person gehören."""

    def __init__(self, detection):
        self.members = [detection]
        self.sources = {detection.source}
        self.conf = detection.conf
        self.union = detection.box

    def add(self, detection):
        self.members.append(detection)
        self.sources.add(detection.source)
        if detection.conf > self.conf:
            self.conf = detection.conf
        u = self.union
        self.union = (min(u[0], detection.x1), min(u[1], detection.y1),
                      max(u[2], detection.x2), max(u[3], detection.y2))

    def all_truncated(self):
        for member in self.members:
            if not member.truncated:
                return False
        return True

    def box(self):
        """Beste Box der Person: der sicherste nicht abgeschnittene Fund, sonst die Vereinigung
        aller (abgeschnittenen) Teilfunde."""
        best = None
        for member in self.members:
            if not member.truncated and (best is None or member.conf > best.conf):
                best = member
        if best is None:
            return self.union
        return best.box


def merge_detections(detections):
    """Fasst Mehrfachfunde derselben Person zusammen – NUR für Zählung und Evaluation.

    Regeln (Greedy, nach absteigender Konfidenz):
      * Ein Cluster enthält höchstens einen Fund pro Durchgang (Ganzbild bzw. Kachel). YOLO
        hat innerhalb eines Durchgangs schon entschieden, dass zwei Boxen zwei Personen sind.
      * Vollständige Funde gehören zusammen, wenn IoU >= 0.5.
      * Abgeschnittene Teilfunde (an inneren Kachelkanten) gehören dazu, wenn ihre Box zu
        mind. 60 Prozent in der Personenbox liegt (IoS >= 0.6).
    """
    order = sorted(detections, key=lambda det: det.conf, reverse=True)
    clusters = []
    for det in order:
        best = None
        best_score = 0.0
        for cluster in clusters:
            if det.source in cluster.sources:
                continue
            if det.truncated or cluster.all_truncated():
                score = box_ios(det.box, cluster.union)
                threshold = MERGE_IOS
            else:
                score = box_iou(det.box, cluster.box())
                threshold = MERGE_IOU
            if score >= threshold and score > best_score:
                best = cluster
                best_score = score
        if best is None:
            clusters.append(PersonCluster(det))
        else:
            best.add(det)
    return clusters


# ---------------------------------------------------------------------------
# Maske bauen, schwärzen
# ---------------------------------------------------------------------------
def build_person_mask(detections, height, width, grow):
    """Vereinigt alle Personenbereiche zu einer Maske (uint8, 1 = schwärzen) und vergrößert sie.

    Die Vereinigung ist ein logisches ODER. Deshalb ist es egal, ob eine Person mehrfach
    gefunden wurde (Ganzbild + mehrere überlappende Kacheln): doppelte Pixel bleiben einfach 1.
    Die Vergrößerung (dilate) mit einer runden Fläche vom Radius `grow` fängt ungenaue Ränder
    und nicht erkannte Körperteile am Rand ab.
    """
    mask = np.zeros((height, width), dtype=np.uint8)
    for det in detections:
        use_box = det.mask is None
        if not use_box:
            mask_h, mask_w = det.mask.shape
            region = mask[det.mask_y:det.mask_y + mask_h, det.mask_x:det.mask_x + mask_w]
            if det.mask_x < 0 or det.mask_y < 0 or region.shape != det.mask.shape:
                LOG.warning("Maskenausschnitt liegt außerhalb des Bildes – ganze Box wird geschwärzt.")
                use_box = True
            else:
                region |= det.mask
        if use_box:
            x1, y1, x2, y2 = det.px
            mask[max(0, y1):max(0, y2), max(0, x1):max(0, x2)] = 1
    if grow > 0:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grow + 1, 2 * grow + 1))
        mask = cv2.dilate(mask, kernel)
    return mask


_CREATED_BY_ANONYMIZE = object()


class AnonymizedImage:
    """Ein fertig geschwärztes Bild. save_atomic() speichert ausschließlich solche Objekte,
    und nur anonymize() kann sie erzeugen. So kann kein Rohbild versehentlich gespeichert werden."""

    def __init__(self, pixels, person_mask, black_fraction, _token=None):
        if _token is not _CREATED_BY_ANONYMIZE:
            raise TypeError("AnonymizedImage darf nur von anonymize() erzeugt werden.")
        self.pixels = pixels                  # geschwärztes Bild (BGR, uint8)
        self.person_mask = person_mask        # Personenmaske nach Vergrößerung, ohne Sperrzonen
        self.black_fraction = black_fraction  # Anteil geschwärzter Pixel (inkl. Sperrzonen)


def anonymize(image, detections, cfg, zone_mask=None):
    """Schwärzt alle Personenbereiche (und Sperrzonen) und gibt ein AnonymizedImage zurück.

    Achtung: Das übergebene Bild wird direkt verändert (in place). Das ist gewollt: Danach
    existiert das Original nicht mehr im Speicher, und es wird kein zweites Bild benötigt.
    """
    check_image(image)
    height, width = image.shape[:2]
    person_mask = build_person_mask(detections, height, width, cfg.grow)
    if zone_mask is not None:
        if zone_mask.shape != (height, width):
            raise MaskError("Sperrzonen-Maske passt nicht zur Bildgröße.")
        black = np.logical_or(person_mask, zone_mask)
    else:
        black = person_mask.astype(bool)
    # WICHTIG: eine bool-Maske verwenden. Eine uint8-Maske würde NumPy als Zeilennummern
    # interpretieren (image[mask] = Zeilen 0 und 1) und völlig falsche Pixel schwärzen.
    image[black] = 0
    # Kontrolle: Jeder markierte Pixel muss jetzt in allen drei Farbkanälen 0 sein.
    if np.any(image[black]):
        raise MaskError("Schwärzung unvollständig – Bild wird nicht gespeichert.")
    black_fraction = float(np.count_nonzero(black)) / float(height * width)
    return AnonymizedImage(image, person_mask, black_fraction, _token=_CREATED_BY_ANONYMIZE)


# ---------------------------------------------------------------------------
# Sperrzonen und Helligkeit (zusätzliche Sicherungen aus der Aufgabenbeschreibung)
# ---------------------------------------------------------------------------
def parse_polygons(value, name, path):
    if not isinstance(value, list):
        raise ConfigError(f"{path}: '{name}' muss eine Liste von Polygonen sein.")
    polygons = []
    for number, polygon in enumerate(value, start=1):
        if not isinstance(polygon, list) or len(polygon) < 3:
            raise ConfigError(f"{path}: Polygon {number} in '{name}' braucht mindestens 3 Punkte.")
        points = []
        for point in polygon:
            valid = isinstance(point, list) and len(point) == 2
            if valid:
                for coordinate in point:
                    if isinstance(coordinate, bool) or not isinstance(coordinate, (int, float)):
                        valid = False
            if not valid:
                raise ConfigError(f"{path}: Punkte müssen die Form [x, y] haben (Polygon {number} in '{name}').")
            points.append((float(point[0]), float(point[1])))
        polygons.append(points)
    return polygons


def load_zones(path):
    """Liest Sperrzonen aus einer JSON-Datei (Pixelkoordinaten des Kamerabildes):
        {"image_size": [1280, 720],
         "visible": [ [[x,y], ...] ],   # optional: NUR diese Bereiche bleiben sichtbar
         "black":   [ [[x,y], ...] ]}   # optional: diese Bereiche werden immer geschwärzt
    """
    try:
        with open(path, "r", encoding="utf-8-sig") as handle:     # -sig: verträgt Windows-BOM
            data = json.load(handle)
    except OSError as exc:
        raise ConfigError(f"Sperrzonen-Datei '{path}' nicht lesbar ({exc.strerror}).") from exc
    except UnicodeDecodeError:
        raise ConfigError(f"Sperrzonen-Datei '{path}' ist nicht als UTF-8 gespeichert.") from None
    except json.JSONDecodeError as exc:
        raise ConfigError(f"Sperrzonen-Datei '{path}' ist kein gültiges JSON (Zeile {exc.lineno}).") from exc
    if not isinstance(data, dict):
        raise ConfigError(f"Sperrzonen-Datei '{path}' muss ein JSON-Objekt enthalten.")
    for key in data:
        if key not in ("image_size", "visible", "black") and not key.startswith("_"):
            raise ConfigError(f"{path}: unbekannter Schlüssel '{key}' (erlaubt: image_size, visible, black).")
    size = data.get("image_size")
    if not isinstance(size, list) or len(size) != 2:
        raise ConfigError(f"{path}: 'image_size' muss [Breite, Höhe] sein, z. B. [1280, 720].")
    zone_w = as_int(size[0], "image_size (Breite)", 32, 10000)
    zone_h = as_int(size[1], "image_size (Höhe)", 32, 10000)
    visible = parse_polygons(data.get("visible", []), "visible", path)
    black = parse_polygons(data.get("black", []), "black", path)
    if not visible and not black:
        raise ConfigError(f"{path}: enthält weder 'visible' noch 'black'.")
    return {"size": (zone_w, zone_h), "visible": visible, "black": black}


def scaled_polygons(polygons, scale_x, scale_y):
    result = []
    for polygon in polygons:
        points = []
        for (x, y) in polygon:
            points.append([int(round(x * scale_x)), int(round(y * scale_y))])
        result.append(np.array(points, dtype=np.int32))
    return result


def zone_mask_for(zones, height, width):
    """Sperrzonen als Maske (uint8, 1 = schwärzen) für ein Bild der Größe width x height.
    Hat das Bild eine andere Auflösung als bei der Definition, wird proportional skaliert –
    aber nur bei gleichem Seitenverhältnis (sonst Fehler: lieber nichts veröffentlichen)."""
    zone_w, zone_h = zones["size"]
    scale_x = width / zone_w
    scale_y = height / zone_h
    if abs(scale_x - scale_y) > 0.01 * max(scale_x, scale_y):
        raise ConfigError(f"Sperrzonen gelten für {zone_w}x{zone_h}, das Bild hat {width}x{height} "
                          f"(anderes Seitenverhältnis).")
    mask = np.zeros((height, width), dtype=np.uint8)
    if zones["visible"]:
        visible = np.zeros((height, width), dtype=np.uint8)
        cv2.fillPoly(visible, scaled_polygons(zones["visible"], scale_x, scale_y), 1)
        mask[visible == 0] = 1
    if zones["black"]:
        cv2.fillPoly(mask, scaled_polygons(zones["black"], scale_x, scale_y), 1)
    return mask


def mean_brightness(image):
    """Mittlere Helligkeit 0..255 (Graustufen)."""
    return float(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).mean())


# ---------------------------------------------------------------------------
# Laden und Speichern
# ---------------------------------------------------------------------------
def check_image(image, what="Bild"):
    """Prüft, dass ein Bild ein 8-Bit-Farbbild ist. Gibt nie Bildinhalt aus."""
    if not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3 \
            or image.dtype != np.uint8:
        raise InputError(f"{what} hat ein unerwartetes Format (erwartet: Farbbild mit 8 Bit).")
    height, width = image.shape[:2]
    if height < 32 or width < 32:
        raise InputError(f"{what} ist zu klein ({width}x{height} Pixel).")


def decode_image_bytes(data, name):
    """Dekodiert Bilddaten im Arbeitsspeicher (keine Temp-Datei)."""
    image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise InputError(f"'{name}' ist kein lesbares Bild (beschädigt oder falsches Format).")
    check_image(image, f"'{name}'")
    return image


def load_image_file(path):
    """Liest eine Bilddatei in den Arbeitsspeicher. Es wird nichts kopiert oder zwischengespeichert."""
    try:
        with open(path, "rb") as handle:
            data = handle.read()
    except OSError as exc:
        raise InputError(f"Datei '{path}' kann nicht gelesen werden ({exc.strerror}).") from exc
    return decode_image_bytes(data, os.path.basename(path))


def camera_source(camera):
    """'0' -> 0 (Index); sonst Gerätepfad, z. B. /dev/video0 oder /dev/v4l/by-id/usb-...
    (by-id-Pfade bleiben auch nach einem Neustart gleich, Indizes nicht immer)."""
    text = str(camera).strip()
    if text.isdigit():
        return int(text)
    return text


def capture_frame(camera, width, height, warmup_frames=CAMERA_WARMUP_FRAMES):
    """Nimmt ein Bild von der Webcam auf. Das Bild bleibt im Arbeitsspeicher."""
    api = cv2.CAP_V4L2 if sys.platform.startswith("linux") else cv2.CAP_ANY
    capture = cv2.VideoCapture(camera_source(camera), api)
    ok = False
    frame = None
    try:
        if not capture.isOpened():
            raise CameraError(f"Kamera '{camera}' ist nicht erreichbar (angeschlossen? richtiger Index/Pfad?).")
        mjpg = ord("M") | (ord("J") << 8) | (ord("P") << 16) | (ord("G") << 24)
        capture.set(cv2.CAP_PROP_FOURCC, mjpg)        # MJPEG: 720p mit brauchbarer Bildrate
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        for _ in range(warmup_frames):                # Belichtung/Weißabgleich einschwingen lassen
            capture.grab()
        ok, frame = capture.read()
    finally:
        capture.release()
    if not ok or frame is None:
        raise CameraError("Die Kamera hat kein Bild geliefert.")
    check_image(frame, "Kamerabild")
    if frame.shape[1] != width or frame.shape[0] != height:
        LOG.warning("Kamera liefert %dx%d statt %dx%d Pixel.", frame.shape[1], frame.shape[0], width, height)
    return frame


def remove_stale_temp_files(directory):
    """Entfernt alte Temp-Dateien dieses Programms (z. B. nach einem Stromausfall)."""
    try:
        names = os.listdir(directory)
    except OSError:
        return
    now = time.time()
    for name in names:
        if name.startswith(TEMP_PREFIX) and name.endswith(TEMP_SUFFIX):
            path = os.path.join(directory, name)
            try:
                if now - os.path.getmtime(path) > STALE_TEMP_SECONDS:
                    os.remove(path)
            except OSError:
                pass


def fsync_directory(directory):
    """Macht das Umbenennen auch nach einem Stromausfall dauerhaft (Linux; sonst ohne Wirkung)."""
    try:
        handle = os.open(directory, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(handle)
    except OSError:
        pass
    finally:
        os.close(handle)


def save_atomic(result, out_path, out_width=None):
    """Speichert ein AnonymizedImage atomar: erst Temp-Datei im Zielordner, dann os.replace().

    os.replace() ist innerhalb eines Dateisystems atomar: Webserver und Upload-Skript sehen
    entweder die alte oder die neue Datei, nie eine halb geschriebene. Bei jedem Fehler wird
    die Temp-Datei gelöscht, und die alte Ausgabedatei bleibt unverändert.
    """
    if not isinstance(result, AnonymizedImage):
        raise TypeError("save_atomic() speichert nur anonymisierte Bilder (AnonymizedImage).")
    pixels = result.pixels
    if out_width is not None and out_width < pixels.shape[1]:
        new_height = max(1, int(round(pixels.shape[0] * out_width / pixels.shape[1])))
        pixels = cv2.resize(pixels, (out_width, new_height), interpolation=cv2.INTER_AREA)
    extension = os.path.splitext(out_path)[1].lower()
    if extension in (".jpg", ".jpeg"):
        params = [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY]
    elif extension == ".png":
        params = [cv2.IMWRITE_PNG_COMPRESSION, 3]
    else:
        raise SaveError(f"Nicht unterstütztes Ausgabeformat '{extension}' (erlaubt: .jpg, .jpeg, .png).")
    ok, encoded = cv2.imencode(extension, pixels, params)
    if not ok or encoded is None:
        raise SaveError("Das Bild konnte nicht kodiert werden.")

    directory = os.path.dirname(os.path.abspath(out_path))
    tmp_path = None
    try:
        os.makedirs(directory, exist_ok=True)
        remove_stale_temp_files(directory)
        handle, tmp_path = tempfile.mkstemp(prefix=TEMP_PREFIX, suffix=TEMP_SUFFIX, dir=directory)
        with os.fdopen(handle, "wb") as stream:
            stream.write(encoded.tobytes())
            stream.flush()
            os.fsync(stream.fileno())
        os.chmod(tmp_path, 0o644)                     # Webserver/Upload müssen lesen dürfen
        os.replace(tmp_path, out_path)
        tmp_path = None
        fsync_directory(directory)
    except OSError as exc:
        raise SaveError(f"Speichern nach '{out_path}' fehlgeschlagen ({exc.strerror or exc}).") from exc
    finally:
        if tmp_path is not None:
            try:
                os.remove(tmp_path)
            except OSError:
                pass


# ---------------------------------------------------------------------------
# Gesamtablauf
# ---------------------------------------------------------------------------
def process_image(model, image, cfg, zones=None, timings=None):
    """Erkennen und Schwärzen (ohne Speichern). Verändert `image` direkt."""
    detections = detect_persons(model, image, cfg, timings)
    t0 = time.perf_counter()
    zone_mask = None
    if zones is not None:
        zone_mask = zone_mask_for(zones, image.shape[0], image.shape[1])
    result = anonymize(image, detections, cfg, zone_mask)
    add_time(timings, "mask", time.perf_counter() - t0)
    return result, detections


def detection_summary(detections):
    """Text wie '3 Personen (5 Einzelfunde; Box statt Maske: klein=2)' für das Log."""
    clusters = merge_detections(detections)
    reasons = {}
    for det in detections:
        if det.mask is None and det.box_reason != "box-modus":
            reasons[det.box_reason] = reasons.get(det.box_reason, 0) + 1
    text = f"{len(clusters)} Person(en) ({len(detections)} Einzelfunde"
    if reasons:
        parts = []
        for reason in sorted(reasons):
            parts.append(f"{reason}={reasons[reason]}")
        text += "; Box statt Maske: " + ", ".join(parts)
    return text + ")"


def process_and_save(model, image, cfg, out_path, job):
    """Helligkeitsprüfung -> Erkennen -> Schwärzen -> atomar speichern."""
    if job.min_brightness > 0:
        brightness = mean_brightness(image)
        if brightness < job.min_brightness:
            raise UnsafeImageError(f"Bild zu dunkel (mittlere Helligkeit {brightness:.0f} < "
                                   f"{job.min_brightness:.0f}) – die Erkennung wäre unzuverlässig.")
    result, detections = process_image(model, image, cfg, job.zones)
    if job.archive_dir is not None:
        # Zuerst die Archivkopie (für den Zeitraffer), dann das aktuelle Bild. Schlägt die
        # Archivkopie fehl, wird auch das aktuelle Bild nicht ersetzt -> Exit-Code 1 bedeutet
        # immer "aktuelles Bild nicht aktualisiert".
        stamp = time.strftime("%Y-%m-%d_%H-%M-%S")
        save_atomic(result, os.path.join(job.archive_dir, stamp + ".jpg"), job.out_width)
    save_atomic(result, out_path, job.out_width)
    return result, detections


@dataclass
class Job:
    """Was verarbeitet und wohin geschrieben wird (aus den Kommandozeilenargumenten)."""
    inputs: list
    camera: object
    out: str
    out_is_dir: bool
    out_width: object
    zones: object
    min_brightness: float
    cam_size: tuple
    archive_dir: object = None

    def output_for(self, input_path):
        if not self.out_is_dir:
            return self.out
        stem = os.path.splitext(os.path.basename(input_path))[0]
        return os.path.join(self.out, stem + ".jpg")


def list_images(directory):
    """Alle Bilddateien eines Ordners, alphabetisch sortiert (immer gleiche Reihenfolge)."""
    names = []
    for name in os.listdir(directory):
        path = os.path.join(directory, name)
        if name.startswith(".") or not os.path.isfile(path):
            continue
        if os.path.splitext(name)[1].lower() in IMAGE_EXTENSIONS:
            names.append(name)
    names.sort()
    paths = []
    for name in names:
        paths.append(os.path.join(directory, name))
    return paths


def same_path(a, b):
    return os.path.realpath(a) == os.path.realpath(b)


def build_job(args):
    """Prüft Ein-/Ausgabe-Argumente und erzeugt einen Job (sonst ConfigError)."""
    if args.input is None and args.camera is None:
        raise ConfigError("Bitte --input (Bild oder Ordner) oder --camera angeben.")
    if args.input is not None and args.camera is not None:
        raise ConfigError("Bitte entweder --input oder --camera angeben, nicht beides.")
    out_width = None
    if args.out_width is not None:
        out_width = as_int(args.out_width, "--out-width", 16, 10000)
    min_brightness = as_float(args.min_brightness, "--min-brightness", 0.0, 255.0)
    cam_size = parse_size(args.cam_size, "--cam-size")
    zones = None
    if args.zones is not None:
        zones = load_zones(args.zones)
    archive_dir = None
    if args.archive_dir is not None:
        if args.camera is None:
            raise ConfigError("--archive-dir ist nur zusammen mit --camera sinnvoll.")
        archive_dir = args.archive_dir
        if os.path.isfile(archive_dir):
            raise ConfigError(f"--archive-dir muss ein Ordner sein ('{archive_dir}' ist eine Datei).")

    inputs = []
    camera = None
    if args.camera is not None:
        camera = str(args.camera).strip()
        if not camera:
            raise ConfigError("--camera darf nicht leer sein (z. B. 0 oder /dev/video0).")
        out = args.out or os.path.join(DEFAULT_OUT_DIR, "webcam.jpg")
        out_is_dir = False
    elif os.path.isdir(args.input):
        inputs = list_images(args.input)
        if not inputs:
            raise ConfigError(f"Im Ordner '{args.input}' gibt es keine Bilder ({', '.join(IMAGE_EXTENSIONS)}).")
        out = args.out or DEFAULT_OUT_DIR
        out_is_dir = True
        if os.path.isfile(out):
            raise ConfigError(f"Bei einem Eingabeordner muss --out ein Ordner sein ('{out}' ist eine Datei).")
        if same_path(out, args.input):
            raise ConfigError("Der Ausgabeordner darf nicht der Eingabeordner sein.")
        stems = set()
        for path in inputs:
            stem = os.path.splitext(os.path.basename(path))[0]
            if stem in stems:
                raise ConfigError(f"Mehrere Eingabebilder heißen '{stem}' (andere Endung) – "
                                  f"die Ausgabedateien würden sich überschreiben.")
            stems.add(stem)
    elif os.path.isfile(args.input):
        if os.path.splitext(args.input)[1].lower() not in IMAGE_EXTENSIONS:
            raise ConfigError(f"'{args.input}' hat keine unterstützte Bild-Endung ({', '.join(IMAGE_EXTENSIONS)}).")
        inputs = [args.input]
        stem = os.path.splitext(os.path.basename(args.input))[0]
        out = args.out or os.path.join(DEFAULT_OUT_DIR, stem + ".jpg")
        out_is_dir = False
        if os.path.isdir(out):
            out = os.path.join(out, stem + ".jpg")
        if same_path(out, args.input):
            raise ConfigError("Die Ausgabedatei darf nicht die Eingabedatei sein.")
    else:
        raise ConfigError(f"Eingabe '{args.input}' existiert nicht.")

    if not out_is_dir and os.path.splitext(out)[1].lower() not in OUTPUT_EXTENSIONS:
        raise ConfigError(f"--out muss auf .jpg, .jpeg oder .png enden (erhalten: '{out}').")
    return Job(inputs=inputs, camera=camera, out=out, out_is_dir=out_is_dir, out_width=out_width,
               zones=zones, min_brightness=min_brightness, cam_size=cam_size, archive_dir=archive_dir)


def run_file_job(model, cfg, job):
    failed = 0
    for path in job.inputs:
        out_path = job.output_for(path)
        name = os.path.basename(path)
        image = None
        try:
            t0 = time.perf_counter()
            image = load_image_file(path)
            result, detections = process_and_save(model, image, cfg, out_path, job)
            LOG.info("%s: %s, %.1f %% geschwärzt, %.2f s -> %s", name, detection_summary(detections),
                     result.black_fraction * 100.0, time.perf_counter() - t0, out_path)
        except Exception as exc:
            failed += 1
            LOG.error("%s: %s", name, short_error(exc))
            LOG.error("%s: NICHTS gespeichert – eine vorhandene Ausgabedatei bleibt unverändert.", name)
        finally:
            image = None
    if len(job.inputs) > 1:
        LOG.info("Fertig: %d von %d Bildern anonymisiert, %d Fehler.",
                 len(job.inputs) - failed, len(job.inputs), failed)
    if failed:
        return 1
    return 0


def run_camera_job(model, cfg, job):
    frame = None
    try:
        t0 = time.perf_counter()
        frame = capture_frame(job.camera, job.cam_size[0], job.cam_size[1])
        result, detections = process_and_save(model, frame, cfg, job.out, job)
        LOG.info("Webcam: %s, %.1f %% geschwärzt, %.2f s -> %s", detection_summary(detections),
                 result.black_fraction * 100.0, time.perf_counter() - t0, job.out)
        return 0
    except Exception as exc:
        LOG.error("Webcam: %s", short_error(exc))
        LOG.error("NICHTS gespeichert – das letzte gültige Bild '%s' bleibt erhalten.", job.out)
        return 1
    finally:
        frame = None


# ---------------------------------------------------------------------------
# Kommandozeile
# ---------------------------------------------------------------------------
def add_detection_arguments(parser):
    """Erkennungsparameter – gemeinsam für main.py und benchmark.py. Standardwert None heißt
    'nicht angegeben'; validate_config() setzt dann den Standard ein."""
    group = parser.add_argument_group("Erkennung")
    group.add_argument("--model", help=f"YOLO-Segmentierungsmodell, z. B. yolo11n-seg.pt oder "
                                       f"yolo26n-seg.pt (Standard: {DEFAULTS.model})")
    group.add_argument("--imgsz", help=f"Bildgröße der Ganzbildanalyse, Vielfaches von 32 "
                                       f"(Standard: {DEFAULTS.imgsz})")
    group.add_argument("--tile-imgsz", help=f"Bildgröße je Kachel, Vielfaches von 32 "
                                            f"(Standard: {DEFAULTS.tile_imgsz})")
    group.add_argument("--conf", help=f"Confidence-Schwelle 0.01-0.95; niedriger = mehr Treffer "
                                      f"(Standard: {DEFAULTS.conf})")
    group.add_argument("--tiles", help=f"Kacheln als SPALTENxZEILEN: 1x1 (keine), 2x2, 3x2, 3x3 ... "
                                       f"(Standard: {DEFAULTS.tiles})")
    group.add_argument("--tile-overlap", help=f"Überlappung der Kacheln als Anteil 0-0.5 "
                                              f"(Standard: {DEFAULTS.tile_overlap})")
    group.add_argument("--grow", help=f"Masken um so viele Pixel vergrößern, 0-200 "
                                      f"(Standard: {DEFAULTS.grow})")
    group.add_argument("--box", action="store_true", default=None,
                       help="ganze Bounding Boxes statt Segmentierungsmasken schwärzen")


def config_from_args(args):
    values = {"model": args.model, "imgsz": args.imgsz, "tile_imgsz": args.tile_imgsz,
              "conf": args.conf, "tiles": args.tiles, "tile_overlap": args.tile_overlap,
              "grow": args.grow, "box": args.box}
    return validate_config(values)


def build_parser():
    parser = argparse.ArgumentParser(
        prog="main.py",
        description="Baustellen-Webcam: Personen erkennen und schwärzen (Originale bleiben nur im RAM).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=("Beispiele:\n"
                "  python main.py --input testbild.jpg --out ergebnis.jpg\n"
                "  python main.py --input testbilder/ --out anonymisiert/\n"
                "  python main.py --camera 0 --out /home/pi/webcam/aktuell.jpg --archive-dir /home/pi/webcam/archiv\n"
                "  python main.py --selftest\n"
                "Exit-Code: 0 = gespeichert, 1 = Fehler (nichts gespeichert), 2 = ungültige Parameter"))
    io_group = parser.add_argument_group("Eingabe und Ausgabe")
    io_group.add_argument("--input", help="Bilddatei oder Ordner mit Bildern")
    io_group.add_argument("--camera", help="Webcam-Index (z. B. 0) oder Gerätepfad (z. B. /dev/video0)")
    io_group.add_argument("--cam-size", default=DEFAULT_CAM_SIZE,
                          help=f"gewünschte Kameraauflösung (Standard: {DEFAULT_CAM_SIZE})")
    io_group.add_argument("--out", help=f"Ausgabedatei (.jpg/.png); bei Eingabeordner ein Ausgabeordner "
                                        f"(Standard: {DEFAULT_OUT_DIR}/)")
    io_group.add_argument("--out-width", help="veröffentlichte Ausgabe auf diese Breite verkleinern (Pixel)")
    io_group.add_argument("--archive-dir", help="nur mit --camera: zusätzlich eine Kopie mit Zeitstempel "
                                                "in diesem Ordner ablegen (z. B. für den Zeitraffer)")
    add_detection_arguments(parser)
    safety = parser.add_argument_group("Zusätzliche Sicherungen")
    safety.add_argument("--zones", help="JSON-Datei mit Sperrzonen (z. B. Bereiche außerhalb der Baustelle)")
    safety.add_argument("--min-brightness", default=str(DEFAULT_MIN_BRIGHTNESS),
                        help=f"dunklere Bilder werden nicht veröffentlicht, 0 = aus "
                             f"(Standard: {DEFAULT_MIN_BRIGHTNESS:.0f})")
    other = parser.add_argument_group("Sonstiges")
    other.add_argument("--selftest", action="store_true",
                       help="Testmodus: prüft Masken- und Koordinatenlogik mit einer YOLO-Attrappe")
    other.add_argument("-v", "--verbose", action="store_true", help="ausführliche Ausgaben")
    return parser


def setup_logging(verbose=False):
    level = logging.INFO
    if verbose:
        level = logging.DEBUG
    logging.basicConfig(level=level, format="%(asctime)s %(levelname)-7s %(message)s",
                        datefmt="%Y-%m-%d %H:%M:%S", force=True)


def run_selftest():
    """Startet die Tests aus test_anonymisierung.py (kein echtes YOLO-Modell nötig)."""
    import unittest
    here = os.path.dirname(os.path.abspath(__file__))
    if here not in sys.path:
        sys.path.insert(0, here)
    try:
        import test_anonymisierung
    except ImportError as exc:
        LOG.error("test_anonymisierung.py nicht gefunden (%s).", short_error(exc))
        return 1
    suite = unittest.defaultTestLoader.loadTestsFromModule(test_anonymisierung)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if result.wasSuccessful():
        return 0
    return 1


def run(argv=None, model_loader=None):
    """Hauptfunktion. model_loader kann in Tests durch eine Attrappe ersetzt werden."""
    parser = build_parser()
    args = parser.parse_args(argv)
    setup_logging(args.verbose)
    if args.selftest:
        return run_selftest()
    try:
        cfg = config_from_args(args)
        job = build_job(args)
    except ConfigError as exc:
        LOG.error("Ungültige Parameter: %s", exc)
        return 2
    LOG.info("Konfiguration: %s", describe_config(cfg))
    if model_loader is None:
        model_loader = load_model
    try:
        model = model_loader(cfg.model)
    except Exception as exc:
        LOG.error("%s", short_error(exc))
        LOG.error("NICHTS gespeichert – eine vorhandene Ausgabedatei bleibt unverändert.")
        return 1
    if job.camera is not None:
        return run_camera_job(model, cfg, job)
    return run_file_job(model, cfg, job)


def main():
    sys.exit(run())


if __name__ == "__main__":
    main()
