#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Durchsehen – Bilder nacheinander anonymisieren und am Bildschirm prüfen
======================================================================

Zeigt Bild für Bild links das Original und rechts das geschwärzte Ergebnis – mit genau der
Erkennung von main.py. Es wird NICHTS gespeichert: Originale und Ergebnisse existieren nur im
Arbeitsspeicher und nur so lange, wie sie angezeigt werden.

Mit --gt werden die annotierten Personen eingezeichnet:
    grün = gefunden
    rot  = ÜBERSEHEN – diese Person wäre ungeschwärzt veröffentlicht worden

Tasten:  Pfeil rechts / Leertaste / d   nächstes Bild
         Pfeil links / a                vorheriges Bild
         g                              Annotationen ein/aus
         q / Esc                        beenden (oder Fenster schließen)

Beispiele:
    python durchsehen.py --input testbilder/
    python durchsehen.py --input testbilder/ --gt annotationen/ --tiles 3x2
    python durchsehen.py --input construction-ppe/images/val --gt construction-ppe/labels/val --gt-class 5

Braucht einen Bildschirm (Laptop oder Pi mit Desktop). Erkennungsparameter wie bei main.py.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from dataclasses import dataclass

import cv2
import numpy as np

import benchmark
import evaluation
import main as core

LOG = logging.getLogger("anonymisierung.durchsehen")

WINDOW = "Durchsehen: links Original, rechts anonymisiert"
MAX_VIEW_WIDTH = 1800          # größere Bilder werden nur für die Anzeige verkleinert
MAX_VIEW_HEIGHT = 900
GAP = 8                        # Abstand zwischen Original und Ergebnis
BAR_HEIGHT = 56                # Statuszeilen unter den Bildern
CACHE_SIZE = 30                # so viele verarbeitete Bilder bleiben für "zurück" im Speicher
GREEN = (0, 200, 0)            # BGR
RED = (0, 0, 255)


@dataclass
class ReviewSettings:
    paths: list
    gt_dir: object
    gt_classes: tuple
    iou: float
    min_brightness: float


# ---------------------------------------------------------------------------
# Tasten
# ---------------------------------------------------------------------------
def key_action(key):
    """Übersetzt einen Tastencode von cv2.waitKeyEx in eine Aktion (oder None).

    Pfeiltasten haben je nach System andere Codes: Windows 2555904/2424832 (rechts/links),
    Linux 0xFF53/0xFF51, macOS 0xF703/0xF702. Manche Linux-Systeme setzen zusätzliche Bits
    (z. B. bei NumLock), deshalb werden nur die unteren 16 bzw. 8 Bit verglichen.
    """
    if key is None or key < 0:
        return None
    low16 = key & 0xFFFF
    if key == 2555904 or low16 in (0xFF53, 0xF703):
        return "next"
    if key == 2424832 or low16 in (0xFF51, 0xF702):
        return "prev"
    low = key & 0xFF
    if low in (ord("d"), ord("D"), ord("n"), ord("N"), 32, 13):
        return "next"
    if low in (ord("a"), ord("A"), ord("p"), ord("P"), 8):
        return "prev"
    if low in (ord("g"), ord("G")):
        return "gt"
    if low in (27, ord("q"), ord("Q")):
        return "quit"
    return None


def display_available():
    """Unter Linux ohne Desktop (z. B. per SSH) würde OpenCV beim Öffnen eines Fensters
    das Programm hart abbrechen – deshalb vorher prüfen."""
    if sys.platform.startswith("linux"):
        return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
    return True


# ---------------------------------------------------------------------------
# Verarbeiten und Anzeige vorbereiten
# ---------------------------------------------------------------------------
def match_ground_truth(gt_persons, clusters, iou_threshold):
    """Welche annotierten Personen wurden gefunden? Gleiche Zuordnung wie im Benchmark
    (Box-IoU, Greedy nach Konfidenz). Rückgabe: Liste mit True/False je Person."""
    order = []
    for index in range(len(clusters)):
        order.append(index)
    order.sort(key=lambda i: clusters[i].conf, reverse=True)
    scores = []
    for cluster in clusters:
        box = cluster.box()
        row = []
        for person in gt_persons:
            row.append(core.box_iou(box, person.box))
        scores.append(row)
    found = []
    for _ in gt_persons:
        found.append(False)
    for (_, g) in evaluation.greedy_match(scores, order, len(gt_persons), iou_threshold):
        found[g] = True
    return found


def view_scale(width, height):
    """Faktor, mit dem Original und Ergebnis nebeneinander auf den Bildschirm passen."""
    return min(MAX_VIEW_WIDTH / (2 * width + GAP), (MAX_VIEW_HEIGHT - BAR_HEIGHT) / height, 1.0)


def shrink(image, scale):
    if scale >= 1.0:
        return image
    width = max(1, int(round(image.shape[1] * scale)))
    height = max(1, int(round(image.shape[0] * scale)))
    return cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)


def analyze(model, cfg, path, settings):
    """Verarbeitet ein Bild wie main.py (ohne zu speichern) und bereitet die Anzeige vor.
    Fehler werden nicht geworfen, sondern im Ergebnis vermerkt und später angezeigt."""
    entry = {"name": os.path.basename(path), "error": None, "original": None, "result": None,
             "scale": 1.0, "persons": 0, "black": 0.0, "seconds": 0.0, "brightness": None,
             "gt": None, "found": None, "gt_error": None}
    t0 = time.perf_counter()
    try:
        original = core.load_image_file(path)
    except Exception as exc:
        entry["error"] = core.short_error(exc, 160)
        return entry
    height, width = original.shape[:2]
    entry["scale"] = view_scale(width, height)
    entry["original"] = shrink(original, entry["scale"])
    entry["brightness"] = core.mean_brightness(original)
    if settings.gt_dir is not None:
        try:
            gt_file = evaluation.find_gt_file(settings.gt_dir, path)
            if gt_file is not None:
                entry["gt"] = evaluation.load_ground_truth(gt_file, width, height, settings.gt_classes)
        except evaluation.GroundTruthError as exc:
            entry["gt_error"] = core.short_error(exc, 160)
    try:
        work = original.copy()
        result, detections = core.process_image(model, work, cfg)
    except Exception as exc:
        entry["error"] = core.short_error(exc, 160)
        return entry
    entry["seconds"] = time.perf_counter() - t0
    clusters = core.merge_detections(detections)
    entry["persons"] = len(clusters)
    entry["black"] = result.black_fraction
    entry["result"] = shrink(result.pixels, entry["scale"])
    if entry["gt"] is not None:
        entry["found"] = match_ground_truth(entry["gt"], clusters, settings.iou)
    return entry


def ascii_text(text):
    """OpenCV kann nur ASCII zeichnen: Umlaute umschreiben, Rest durch '?' ersetzen."""
    replacements = {"ä": "ae", "ö": "oe", "ü": "ue", "Ä": "Ae", "Ö": "Oe", "Ü": "Ue", "ß": "ss"}
    result = ""
    for char in str(text):
        if char in replacements:
            result += replacements[char]
        elif 32 <= ord(char) < 127:
            result += char
        else:
            result += "?"
    return result


def draw_label(image, text, x, y, font_scale=0.55):
    """Weißer Text auf schwarzem Kasten (gut lesbar auf jedem Hintergrund)."""
    text = ascii_text(text)
    (text_w, text_h), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
    cv2.rectangle(image, (x - 4, y - text_h - 5), (x + text_w + 4, y + base + 2), (0, 0, 0), -1)
    cv2.putText(image, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), 1, cv2.LINE_AA)


def build_view(entry, index, total, show_gt, min_brightness):
    """Original | Ergebnis nebeneinander, darunter zwei Statuszeilen."""
    if entry["original"] is not None:
        height, width = entry["original"].shape[:2]
        left = entry["original"].copy()
    else:
        height, width = 360, 640
        left = np.full((height, width, 3), 60, dtype=np.uint8)
    if entry["result"] is not None:
        right = entry["result"].copy()
    else:
        right = np.full((height, width, 3), 60, dtype=np.uint8)

    missed = 0
    if entry["gt"] is not None and entry["found"] is not None:
        for flag in entry["found"]:
            if not flag:
                missed += 1
        if show_gt:
            thickness = max(1, int(round(width / 600)))
            scale = entry["scale"]
            for number in range(len(entry["gt"])):
                person = entry["gt"][number]
                color = GREEN
                pad = 0
                line = thickness
                if not entry["found"][number]:
                    # Übersehene Personen sollen sofort auffallen – auch winzige: Rahmen größer und dicker
                    color = RED
                    pad = 8
                    line = thickness + 1
                corner1 = (int(person.x1 * scale) - pad, int(person.y1 * scale) - pad)
                corner2 = (int(round(person.x2 * scale)) + pad, int(round(person.y2 * scale)) + pad)
                cv2.rectangle(left, corner1, corner2, color, line)
                cv2.rectangle(right, corner1, corner2, color, line)

    canvas = np.full((height + BAR_HEIGHT, 2 * width + GAP, 3), 40, dtype=np.uint8)
    canvas[0:height, 0:width] = left
    canvas[0:height, width + GAP:2 * width + GAP] = right
    draw_label(canvas, "Original (nur Anzeige)", 8, 22)
    draw_label(canvas, "anonymisiert - so wuerde es veroeffentlicht", width + GAP + 8, 22)
    if entry["error"]:
        draw_label(canvas, "FEHLER - main.py wuerde NICHTS speichern:", width + GAP + 8, 60)
        draw_label(canvas, entry["error"][:90], width + GAP + 8, 88, 0.45)

    line1 = f"Bild {index + 1}/{total}: {entry['name']}"
    if not entry["error"]:
        line1 += (f" | {entry['persons']} Person(en) erkannt | {entry['black'] * 100:.1f}% geschwaerzt"
                  f" | {entry['seconds']:.1f} s")
    if entry["gt"] is not None:
        line1 += f" | annotiert: {len(entry['gt'])}, UEBERSEHEN: {missed}"
    elif entry["gt_error"]:
        line1 += " | Annotation fehlerhaft"
    if entry["brightness"] is not None and entry["brightness"] < min_brightness:
        line1 += " | ZU DUNKEL: main.py wuerde nicht veroeffentlichen"
    line2 = "Pfeil rechts/Leertaste: weiter   Pfeil links: zurueck   g: Annotationen an/aus   q/Esc: Ende"
    if index + 1 == total:
        line2 += "   [letztes Bild]"
    draw_label(canvas, line1, 8, height + 22, 0.5)
    draw_label(canvas, line2, 8, height + 46, 0.45)
    return canvas


# ---------------------------------------------------------------------------
# Fenster
# ---------------------------------------------------------------------------
def show_busy(last_view, name):
    """Hinweis anzeigen, während das nächste Bild verarbeitet wird."""
    if last_view is None:
        view = np.full((200, 700, 3), 40, dtype=np.uint8)
    else:
        view = last_view.copy()
    draw_label(view, f"verarbeite {name} ...", 12, view.shape[0] // 2, 0.8)
    cv2.imshow(WINDOW, view)
    cv2.waitKey(1)


def wait_for_action():
    while True:
        action = key_action(cv2.waitKeyEx(100))
        if action is not None:
            return action
        try:
            visible = cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE)
        except cv2.error:
            return "quit"
        if visible < 1:                         # Fenster wurde geschlossen
            return "quit"


def review(model, cfg, settings, start_index):
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cache = {}
    cache_order = []
    index = start_index
    show_gt = True
    last_view = None
    total = len(settings.paths)
    try:
        while True:
            if index not in cache:
                show_busy(last_view, os.path.basename(settings.paths[index]))
                cache[index] = analyze(model, cfg, settings.paths[index], settings)
                cache_order.append(index)
                if len(cache_order) > CACHE_SIZE:
                    oldest = cache_order.pop(0)
                    del cache[oldest]
            view = build_view(cache[index], index, total, show_gt, settings.min_brightness)
            cv2.imshow(WINDOW, view)
            last_view = view
            action = wait_for_action()
            if action == "quit":
                break
            if action == "next" and index + 1 < total:
                index += 1
            elif action == "prev" and index > 0:
                index -= 1
            elif action == "gt":
                show_gt = not show_gt
    finally:
        cv2.destroyAllWindows()


# ---------------------------------------------------------------------------
# Kommandozeile
# ---------------------------------------------------------------------------
def build_parser():
    parser = argparse.ArgumentParser(
        prog="durchsehen.py",
        description="Bilder nacheinander anonymisieren und am Bildschirm prüfen (speichert nichts).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=("Beispiele:\n"
                "  python durchsehen.py --input testbilder/\n"
                "  python durchsehen.py --input testbilder/ --gt annotationen/\n"
                "  python durchsehen.py --input construction-ppe/images/val "
                "--gt construction-ppe/labels/val --gt-class 5\n"
                "Tasten: Pfeil rechts/links blättern, g Annotationen an/aus, q oder Esc beenden"))
    parser.add_argument("--input", help="Bilddatei oder Ordner mit Bildern")
    parser.add_argument("--gt", help="optional: Ordner mit Annotationen (grün = gefunden, rot = übersehen)")
    parser.add_argument("--gt-class", default="0", help="Klassennummer(n) der Personen in YOLO-txt (Standard: 0)")
    parser.add_argument("--iou", default="0.5", help="IoU-Schwelle für 'gefunden' (Standard: 0.5)")
    parser.add_argument("--start", default="1", help="mit diesem Bild beginnen, z. B. 50 (Standard: 1)")
    parser.add_argument("--min-brightness", default=str(core.DEFAULT_MIN_BRIGHTNESS),
                        help="nur zur Info: dunklere Bilder würde main.py nicht veröffentlichen")
    core.add_detection_arguments(parser)
    parser.add_argument("-v", "--verbose", action="store_true", help="ausführliche Ausgaben")
    return parser


def run(argv=None, model_loader=None):
    args = build_parser().parse_args(argv)
    core.setup_logging(args.verbose)
    try:
        cfg = core.config_from_args(args)
        if args.input is None:
            raise core.ConfigError("Bitte --input angeben (Bild oder Ordner).")
        if os.path.isdir(args.input):
            paths = core.list_images(args.input)
        elif os.path.isfile(args.input):
            paths = [args.input]
        else:
            raise core.ConfigError(f"Eingabe '{args.input}' existiert nicht.")
        if not paths:
            raise core.ConfigError(f"Im Ordner '{args.input}' gibt es keine Bilder.")
        if args.gt is not None and not os.path.isdir(args.gt):
            raise core.ConfigError(f"Annotationsordner '{args.gt}' existiert nicht.")
        settings = ReviewSettings(paths=paths, gt_dir=args.gt, gt_classes=benchmark.parse_classes(args.gt_class),
                                  iou=core.as_float(args.iou, "--iou", 0.05, 0.95),
                                  min_brightness=core.as_float(args.min_brightness, "--min-brightness", 0.0, 255.0))
        start_index = core.as_int(args.start, "--start", 1, len(paths)) - 1
    except core.ConfigError as exc:
        LOG.error("Ungültige Parameter: %s", exc)
        return 2
    if not display_available():
        LOG.error("Kein Bildschirm gefunden (z. B. Verbindung per SSH). durchsehen.py braucht einen Desktop; "
                  "ohne Bildschirm main.py verwenden und die Ergebnisbilder anderswo ansehen.")
        return 1
    LOG.info("%d Bild(er) – %s", len(paths), core.describe_config(cfg))
    if model_loader is None:
        model_loader = core.load_model
    try:
        model = model_loader(cfg.model)
    except Exception as exc:
        LOG.error("%s", core.short_error(exc))
        return 1
    try:
        review(model, cfg, settings, start_index)
    except cv2.error as exc:
        LOG.error("Es konnte kein Bildfenster geöffnet werden (%s).", core.short_error(exc, 200))
        return 1
    return 0


def main():
    sys.exit(run())


if __name__ == "__main__":
    main()
