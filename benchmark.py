#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Benchmark und Konfigurationsvergleich für die Baustellen-Webcam-Anonymisierung
==============================================================================

Misst für eine oder mehrere Konfigurationen auf IMMER DENSELBEN Testbildern (gleiche,
alphabetische Reihenfolge):
  * Laufzeiten je Phase: Bild laden/Kamera, Ganzbildanalyse, Kachelanalyse, Maskenverarbeitung
    und Schwärzen, Speichern, gesamt – mit Mittelwert, Median, Min, Max, Standardabweichung.
    Der 1. Durchlauf (Initialisierung/Aufwärmen) wird getrennt ausgewiesen.
  * Modellladezeit (einmal pro Konfiguration, getrennt von der Bildverarbeitung).
  * Spitzen-Arbeitsspeicher (RSS) je Konfiguration.
  * Erkennungsqualität – NUR wenn Ground-Truth-Annotationen vorhanden sind (--gt):
    TP/FP/FN, Precision, Recall, F1, Recall nach Personengröße, Maskenbewertung.
    Ohne Annotationen werden ausdrücklich keine Genauigkeitswerte angegeben.

Ergebnisse (im Ordner --out-dir):
  ergebnisse.json      vollständige Rohdaten inkl. Umgebung und Parametern
  zusammenfassung.csv  eine Zeile je Konfiguration
  pro_bild.csv         eine Zeile je Konfiguration x Durchlauf x Bild
  bericht.md           lesbarer Bericht mit Tabellen und Erläuterungen
  bilder/<konfig>/     anonymisierte Ergebnisbilder (nur intern verwenden!)

Beispiele: siehe README.md oder  python benchmark.py --help
"""

from __future__ import annotations

import argparse
import csv
import datetime
import gc
import hashlib
import json
import logging
import os
import platform
import statistics
import subprocess
import sys
import time
from dataclasses import dataclass

import cv2
import numpy as np

import evaluation
import main as core

LOG = logging.getLogger("anonymisierung.benchmark")

PHASES = ("laden", "ganzbild", "kacheln", "maske", "speichern", "gesamt")
PHASE_TITLES = {
    "laden": "Bild laden / Kamera",
    "ganzbild": "Ganzbildanalyse",
    "kacheln": "Kachelanalyse",
    "maske": "Masken + Schwärzen",
    "speichern": "Speichern",
    "gesamt": "Gesamt pro Bild",
}
DEFAULT_RUNS = 3
DEFAULT_IOU = 0.5
DEFAULT_SIZE_BINS = "32,64,128"
DEFAULT_BUDGET = 120.0
CAMERA_LABEL = "kamera"


@dataclass
class BenchSettings:
    images: list
    hashes: dict
    camera: object
    cam_size: tuple
    gt_dir: object
    out_dir: str
    out_width: object
    runs: int
    iou: float
    size_bins: tuple
    budget: float
    min_brightness: float
    gt_classes: tuple = (0,)


# ---------------------------------------------------------------------------
# Hilfsfunktionen: Statistik, Hashes, Umgebung, Speicher
# ---------------------------------------------------------------------------
def describe(values):
    """Mittelwert, Median, Min, Max und Standardabweichung (Stichprobe) einer Messreihe."""
    if not values:
        return None
    ordered = sorted(values)
    std = 0.0
    if len(values) >= 2:
        std = statistics.stdev(values)
    return {"n": len(values), "mittel": sum(values) / len(values), "median": statistics.median(values),
            "min": ordered[0], "max": ordered[-1], "std": std}


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(1 << 20)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def dataset_fingerprint(paths, hashes):
    """Ein Kurz-Hash über Namen und Inhalt aller Testbilder. Gleicher Fingerabdruck in zwei
    Ergebnisdateien = garantiert dieselben Testbilder in derselben Reihenfolge."""
    digest = hashlib.sha256()
    for path in paths:
        digest.update(os.path.basename(path).encode("utf-8"))
        digest.update(hashes[path].encode("ascii"))
    return digest.hexdigest()[:16]


def model_fingerprint(model, model_name):
    """Kurz-Hash der Modelldatei, damit Ergebnisse eindeutig einem Modellstand zugeordnet sind."""
    candidates = [getattr(model, "ckpt_path", None), model_name]
    for path in candidates:
        if not isinstance(path, str):
            continue
        if os.path.isfile(path):
            return file_sha256(path)[:16]
        if os.path.isdir(path):                       # z. B. exportiertes NCNN-Modell (Ordner)
            digest = hashlib.sha256()
            for name in sorted(os.listdir(path)):
                file_path = os.path.join(path, name)
                if os.path.isfile(file_path):
                    digest.update(name.encode("utf-8"))
                    digest.update(file_sha256(file_path).encode("ascii"))
            return digest.hexdigest()[:16]
    return None


def read_text(path):
    try:
        with open(path, "rb") as handle:
            return handle.read().decode("utf-8", "replace").replace("\x00", "").strip()
    except OSError:
        return None


def cpu_model():
    text = read_text("/proc/cpuinfo")
    if text:
        for line in text.splitlines():
            lower = line.lower()
            if lower.startswith("model name") or lower.startswith("hardware"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or None


def memory_total_mb():
    text = read_text("/proc/meminfo")
    if text:
        for line in text.splitlines():
            if line.startswith("MemTotal:"):
                return round(int(line.split()[1]) / 1024.0)
    return None


def cpu_temperature():
    text = read_text("/sys/class/thermal/thermal_zone0/temp")
    if text and text.isdigit():
        return int(text) / 1000.0
    return None


def throttled_state():
    """Raspberry Pi: 'throttled=0x0' bedeutet keine Drosselung (Temperatur/Unterspannung)."""
    try:
        done = subprocess.run(["vcgencmd", "get_throttled"], capture_output=True, text=True, timeout=3)
        return done.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def collect_environment():
    info = {
        "erstellt": datetime.datetime.now().isoformat(timespec="seconds"),
        "geraet": read_text("/proc/device-tree/model"),
        "cpu": cpu_model(),
        "cpu_kerne": os.cpu_count(),
        "ram_gesamt_mb": memory_total_mb(),
        "plattform": platform.platform(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "opencv": cv2.__version__,
        "temperatur_start_c": cpu_temperature(),
        "drosselung_start": throttled_state(),
    }
    return info


def add_library_versions(info):
    for module in ("ultralytics", "torch"):
        loaded = sys.modules.get(module)
        if loaded is not None:
            info[module] = getattr(loaded, "__version__", "?")


def reset_peak_memory():
    """Setzt den Spitzenwert des Arbeitsspeichers (VmHWM) zurück – Linux ab Kernel 4.0."""
    try:
        with open("/proc/self/clear_refs", "w") as handle:
            handle.write("5")
        return True
    except OSError:
        return False


def read_peak_memory_mb():
    text = read_text("/proc/self/status")
    if text:
        for line in text.splitlines():
            if line.startswith("VmHWM:"):
                return int(line.split()[1]) / 1024.0
    try:
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if sys.platform == "darwin":
            return peak / (1024.0 * 1024.0)
        return peak / 1024.0
    except (ImportError, OSError):
        return None


def measure_import_time():
    """Zeit für 'import ultralytics' (bei jedem cron-Aufruf von main.py fällt sie erneut an)."""
    if "ultralytics" in sys.modules:
        return None
    t0 = time.perf_counter()
    try:
        import ultralytics  # noqa: F401
    except ImportError:
        return None
    return time.perf_counter() - t0


def safe_name(name):
    result = ""
    for char in name:
        if char.isalnum() or char in "._-":
            result += char
        else:
            result += "_"
    return result


def auto_name(cfg):
    stem = os.path.splitext(os.path.basename(cfg.model.rstrip("/\\")))[0]
    name = f"{stem}_k{cfg.tiles}_i{cfg.imgsz}"
    if cfg.tiles != "1x1":
        name += f"_t{cfg.tile_imgsz}_o{cfg.tile_overlap:g}"
    name += f"_c{cfg.conf:g}_g{cfg.grow}"
    if cfg.box:
        name += "_box"
    return name


# ---------------------------------------------------------------------------
# Argumente und Konfigurationen
# ---------------------------------------------------------------------------
def parse_bins(text):
    bins = []
    for part in str(text).split(","):
        value = core.as_int(part, "--size-bins", 1, 10000)
        if bins and value <= bins[-1]:
            raise core.ConfigError("--size-bins muss aufsteigend sein, z. B. 32,64,128.")
        bins.append(value)
    return tuple(bins)


def parse_classes(text):
    """'5' -> (5,), '0,1' -> (0, 1): Klassennummern der Personen in YOLO-txt-Annotationen."""
    classes = []
    for part in str(text).split(","):
        number = core.as_int(part, "--gt-class", 0, 999)
        if number not in classes:
            classes.append(number)
    return tuple(classes)


def load_config_file(path):
    """Liest mehrere Konfigurationen aus JSON: {"defaults": {...}, "configs": [{...}, ...]}.
    Schlüssel, die mit '_' beginnen, sind Kommentare."""
    try:
        with open(path, "r", encoding="utf-8-sig") as handle:     # -sig: verträgt Windows-BOM
            data = json.load(handle)
    except OSError as exc:
        raise core.ConfigError(f"Konfigurationsdatei '{path}' nicht lesbar ({exc.strerror}).") from exc
    except UnicodeDecodeError:
        raise core.ConfigError(f"Konfigurationsdatei '{path}' ist nicht als UTF-8 gespeichert.") from None
    except json.JSONDecodeError as exc:
        raise core.ConfigError(f"'{path}' ist kein gültiges JSON (Zeile {exc.lineno}, Spalte {exc.colno}).") from exc
    if not isinstance(data, dict):
        raise core.ConfigError(f"'{path}': erwartet wird ein JSON-Objekt mit 'configs'.")
    for key in data:
        if key not in ("defaults", "configs") and not key.startswith("_"):
            raise core.ConfigError(f"'{path}': unbekannter Schlüssel '{key}' (erlaubt: defaults, configs).")
    defaults = data.get("defaults", {})
    if not isinstance(defaults, dict):
        raise core.ConfigError(f"'{path}': 'defaults' muss ein Objekt sein.")
    entries = data.get("configs")
    if not isinstance(entries, list) or not entries:
        raise core.ConfigError(f"'{path}': 'configs' muss eine nicht leere Liste sein.")
    configs = []
    names = set()
    for number, entry in enumerate(entries, start=1):
        if not isinstance(entry, dict):
            raise core.ConfigError(f"'{path}': Konfiguration {number} muss ein Objekt sein.")
        params = {}
        for key in defaults:
            if not key.startswith("_"):
                params[key] = defaults[key]
        name = None
        for key in entry:
            if key == "name":
                name = entry[key]
            elif not key.startswith("_"):
                params[key] = entry[key]
        label = f"Konfiguration {number}"
        if isinstance(name, str):
            label += f" ('{name}')"
        try:
            cfg = core.validate_config(params)
        except core.ConfigError as exc:
            raise core.ConfigError(f"'{path}', {label}: {exc}") from None
        if name is None:
            name = auto_name(cfg)
        if not isinstance(name, str) or not name.strip():
            raise core.ConfigError(f"'{path}', {label}: 'name' muss ein nicht leerer Text sein.")
        name = name.strip()
        if name in names:
            raise core.ConfigError(f"'{path}': Der Name '{name}' kommt mehrfach vor.")
        names.add(name)
        configs.append((name, cfg))
    return configs


def load_configs(args):
    cli_values = {"model": args.model, "imgsz": args.imgsz, "tile_imgsz": args.tile_imgsz,
                  "conf": args.conf, "tiles": args.tiles, "tile_overlap": args.tile_overlap,
                  "grow": args.grow, "box": args.box}
    if args.config:
        given = []
        for key in core.CONFIG_KEYS:
            if cli_values[key] is not None:
                given.append(core.option_name(key))
        if given:
            raise core.ConfigError(f"Mit --config bitte keine Erkennungsparameter auf der Kommandozeile "
                                   f"angeben ({', '.join(given)}) – trage sie in die Datei ein.")
        return load_config_file(args.config)
    cfg = core.validate_config(cli_values)
    return [(auto_name(cfg), cfg)]


def build_settings(args):
    if args.input is None and args.camera is None:
        raise core.ConfigError("Bitte --input (Testbild oder Ordner) oder --camera angeben.")
    if args.input is not None and args.camera is not None:
        raise core.ConfigError("Bitte entweder --input oder --camera angeben, nicht beides.")
    runs = core.as_int(args.runs, "--runs", 1, 1000)
    iou = core.as_float(args.iou, "--iou", 0.05, 0.95)
    size_bins = parse_bins(args.size_bins)
    budget = core.as_float(args.budget, "--budget", 1.0, 86400.0)
    min_brightness = core.as_float(args.min_brightness, "--min-brightness", 0.0, 255.0)
    gt_classes = parse_classes(args.gt_class)
    cam_size = core.parse_size(args.cam_size, "--cam-size")
    out_width = None
    if args.out_width is not None:
        out_width = core.as_int(args.out_width, "--out-width", 16, 10000)
    images = []
    hashes = {}
    camera = None
    if args.camera is not None:
        camera = str(args.camera).strip()
        if args.gt is not None:
            raise core.ConfigError("Mit --camera ist keine Ground-Truth-Auswertung möglich (jedes Bild ist neu).")
    elif os.path.isdir(args.input):
        images = core.list_images(args.input)
        if not images:
            raise core.ConfigError(f"Im Ordner '{args.input}' gibt es keine Bilder.")
    elif os.path.isfile(args.input):
        images = [args.input]
    else:
        raise core.ConfigError(f"Eingabe '{args.input}' existiert nicht.")
    for path in images:
        hashes[path] = file_sha256(path)
    if args.gt is not None and not os.path.isdir(args.gt):
        raise core.ConfigError(f"Ground-Truth-Ordner '{args.gt}' existiert nicht.")
    out_dir = args.out_dir
    if out_dir is None:
        stamp = datetime.datetime.now().strftime("%Y-%m-%d_%H%M%S")
        out_dir = os.path.join("benchmark_ergebnisse", stamp)
    return BenchSettings(images=images, hashes=hashes, camera=camera, cam_size=cam_size, gt_dir=args.gt,
                         out_dir=out_dir, out_width=out_width, runs=runs, iou=iou, size_bins=size_bins,
                         budget=budget, min_brightness=min_brightness, gt_classes=gt_classes)


def load_all_ground_truth(settings):
    """Liest alle Annotationen vorab ein. Rückgabe {bildpfad: [GTPerson, ...]} – nur annotierte Bilder."""
    ground_truth = {}
    if settings.gt_dir is None:
        return ground_truth
    for path in settings.images:
        gt_file = evaluation.find_gt_file(settings.gt_dir, path)
        if gt_file is None:
            continue
        image = core.load_image_file(path)            # nur für die Bildgröße, bleibt im RAM
        height, width = image.shape[:2]
        image = None
        ground_truth[path] = evaluation.load_ground_truth(gt_file, width, height, settings.gt_classes)
    return ground_truth


# ---------------------------------------------------------------------------
# Messung
# ---------------------------------------------------------------------------
def run_single(model, cfg, path, run_number, settings, image_dir, ground_truth):
    """Verarbeitet ein Bild komplett (wie main.py) und misst jede Phase."""
    timings = {"full": 0.0, "tiles": 0.0, "mask": 0.0}
    data = None
    t_start = time.perf_counter()
    if settings.camera is not None:
        image = core.capture_frame(settings.camera, settings.cam_size[0], settings.cam_size[1])
        label = CAMERA_LABEL
        out_name = f"{CAMERA_LABEL}_{run_number:02d}.jpg"
    else:
        with open(path, "rb") as handle:
            data = handle.read()
        label = os.path.basename(path)
        image = core.decode_image_bytes(data, label)
        out_name = os.path.splitext(label)[0] + ".jpg"
    t_loaded = time.perf_counter()
    height, width = image.shape[:2]
    brightness = core.mean_brightness(image)
    detections = core.detect_persons(model, image, cfg, timings)
    t_mask = time.perf_counter()
    result = core.anonymize(image, detections, cfg)
    timings["mask"] += time.perf_counter() - t_mask
    t_save = time.perf_counter()
    core.save_atomic(result, os.path.join(image_dir, out_name), settings.out_width)
    t_end = time.perf_counter()

    # Ab hier nicht mehr gemessen: Kontrolle der Eingabe und Auswertung
    if data is not None and hashlib.sha256(data).hexdigest() != settings.hashes[path]:
        raise core.InputError(f"Testbild '{label}' hat sich während des Benchmarks verändert.")
    clusters = core.merge_detections(detections)
    fallbacks = 0
    for det in detections:
        if det.mask is None and det.box_reason != "box-modus":
            fallbacks += 1
    record = {
        "bild": label, "durchlauf": run_number,
        "laden": t_loaded - t_start, "ganzbild": timings["full"], "kacheln": timings["tiles"],
        "maske": timings["mask"], "speichern": t_end - t_save, "gesamt": t_end - t_start,
        "personen": len(clusters), "einzelfunde": len(detections), "box_fallbacks": fallbacks,
        "geschwaerzt_prozent": result.black_fraction * 100.0, "helligkeit": brightness,
        "zu_dunkel": brightness < settings.min_brightness, "annotiert": path in ground_truth,
        "auswertung": None,
    }
    evaluated = None
    if path in ground_truth:
        evaluated = evaluation.evaluate_image(ground_truth[path], clusters, result.person_mask,
                                              width, height, settings.iou, settings.size_bins)
        record["auswertung"] = evaluated.as_dict()
    return record, evaluated


def benchmark_config(name, cfg, settings, ground_truth, model_loader, import_time):
    LOG.info("=== Konfiguration '%s': %s", name, core.describe_config(cfg))
    gc.collect()
    peak_resettable = reset_peak_memory()
    t0 = time.perf_counter()
    model = model_loader(cfg.model)
    model_load = time.perf_counter() - t0
    LOG.info("Modell geladen in %.2f s", model_load)
    model_hash = model_fingerprint(model, cfg.model)
    image_dir = os.path.join(settings.out_dir, "bilder", safe_name(name))
    sources = settings.images
    if settings.camera is not None:
        sources = [CAMERA_LABEL]
    records = []
    last_evals = []
    for run_number in range(1, settings.runs + 1):
        for path in sources:
            record, evaluated = run_single(model, cfg, path, run_number, settings, image_dir, ground_truth)
            records.append(record)
            if run_number == settings.runs and evaluated is not None:
                last_evals.append(evaluated)
            LOG.info("  Lauf %d/%d  %-28s %6.2f s  %d Person(en)", run_number, settings.runs,
                     record["bild"], record["gesamt"], record["personen"])
    peak = read_peak_memory_mb()
    model = None
    gc.collect()
    return build_config_result(name, cfg, model_load, model_hash, peak, peak_resettable, records,
                               last_evals, settings, import_time)


def build_config_result(name, cfg, model_load, model_hash, peak, peak_resettable, records,
                        last_evals, settings, import_time):
    first = []
    steady = []
    last = []
    for record in records:
        if record["durchlauf"] == 1:
            first.append(record)
        else:
            steady.append(record)
        if record["durchlauf"] == settings.runs:
            last.append(record)
    timing_first = {}
    timing_steady = None
    if steady:
        timing_steady = {}
    for phase in PHASES:
        values = []
        for record in first:
            values.append(record[phase])
        timing_first[phase] = describe(values)
        if steady:
            values = []
            for record in steady:
                values.append(record[phase])
            timing_steady[phase] = describe(values)

    cold_first_image = first[0]["gesamt"]
    cycle_cold = (import_time or 0.0) + model_load + cold_first_image
    warm_source = steady if steady else first
    cycle_warm = 0.0
    for record in warm_source:
        cycle_warm = max(cycle_warm, record["gesamt"])

    persons = []
    singles = []
    blackened = []
    fallbacks = 0
    too_dark = 0
    for record in last:
        persons.append(record["personen"])
        singles.append(record["einzelfunde"])
        blackened.append(record["geschwaerzt_prozent"])
        fallbacks += record["box_fallbacks"]
        if record["zu_dunkel"]:
            too_dark += 1
    deterministic = True
    first_counts = {}
    for record in records:
        key = record["bild"] if settings.camera is None else None
        if key is None:
            continue
        if key in first_counts and first_counts[key] != record["personen"]:
            deterministic = False
        first_counts[key] = record["personen"]

    return {
        "name": name,
        "parameter": cfg.as_dict(),
        "modell_sha256": model_hash,
        "modell_laden_s": model_load,
        "spitzen_ram_mb": peak,
        "ram_messung": "pro Konfiguration" if peak_resettable else "kumulativ (seit Programmstart)",
        "zeiten": {"erster_durchlauf": timing_first, "folgende_durchlaeufe": timing_steady},
        "kaltstart_erstes_bild_s": cold_first_image,
        "zyklus_kalt_s": cycle_cold,
        "zyklus_warm_s": cycle_warm,
        "budget_eingehalten": cycle_cold <= settings.budget,
        "erkennung": {
            "personen_pro_bild": sum(persons) / len(persons),
            "personen_gesamt": sum(persons),
            "einzelfunde_pro_bild": sum(singles) / len(singles),
            "box_fallbacks": fallbacks,
            "geschwaerzt_prozent": sum(blackened) / len(blackened),
            "zu_dunkel": too_dark,
            "deterministisch": deterministic,
        },
        "qualitaet": evaluation.summarize(last_evals, settings.size_bins),
        "bilder": records,
        "fehler": None,
    }


# ---------------------------------------------------------------------------
# Ausgabe: Tabellen, Bericht, CSV
# ---------------------------------------------------------------------------
def fmt(value, digits=3):
    if value is None:
        return "–"
    if isinstance(value, bool):
        return "ja" if value else "nein"
    return f"{value:.{digits}f}"


def pct(value):
    if value is None:
        return "–"
    return f"{value * 100.0:.1f} %"


def md_table(headers, rows):
    widths = []
    for header in headers:
        widths.append(len(header))
    for row in rows:
        for index in range(len(row)):
            widths[index] = max(widths[index], len(row[index]))
    lines = []
    cells = []
    for index in range(len(headers)):
        cells.append(headers[index].ljust(widths[index]))
    lines.append("| " + " | ".join(cells) + " |")
    dashes = []
    for width in widths:
        dashes.append("-" * width)
    lines.append("| " + " | ".join(dashes) + " |")
    for row in rows:
        cells = []
        for index in range(len(row)):
            cells.append(row[index].ljust(widths[index]))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def build_report(data):
    meta = data["meta"]
    configs = data["configs"]
    ok_configs = []
    for result in configs:
        if result.get("fehler") is None:
            ok_configs.append(result)
    out = []
    out.append("# Benchmark-Bericht Baustellen-Webcam")
    out.append("")
    env = meta["umgebung"]
    out.append(f"- Erstellt: {env.get('erstellt')}")
    out.append(f"- Gerät: {env.get('geraet') or '–'} | CPU: {env.get('cpu') or '–'} "
               f"({env.get('cpu_kerne')} Kerne) | RAM: {env.get('ram_gesamt_mb') or '–'} MB")
    out.append(f"- Software: Python {env.get('python')}, ultralytics {env.get('ultralytics', '–')}, "
               f"torch {env.get('torch', '–')}, OpenCV {env.get('opencv')}, NumPy {env.get('numpy')}")
    out.append(f"- Temperatur: Start {fmt(env.get('temperatur_start_c'), 1)} °C, "
               f"Ende {fmt(env.get('temperatur_ende_c'), 1)} °C | Drosselung: "
               f"{env.get('drosselung_start') or '–'} / {env.get('drosselung_ende') or '–'}")
    for key in ("drosselung_start", "drosselung_ende"):
        state = env.get(key)
        if state and not state.endswith("=0x0"):
            out.append(f"- **WARNUNG:** Der Pi meldet Drosselung ({state}) – Laufzeiten sind verfälscht "
                       f"(Kühlung/Netzteil prüfen).")
            break
    if meta["kamera"]:
        out.append(f"- Eingabe: Webcam '{meta['kamera']}' (jede Aufnahme ist ein neues Bild – nur Laufzeit)")
    else:
        out.append(f"- Testbilder: {len(meta['bilder'])} (Fingerabdruck {meta['datensatz_fingerabdruck']}), "
                   f"davon annotiert: {meta['annotierte_bilder']}")
    out.append(f"- Durchläufe: {meta['durchlaeufe']} (der 1. wird getrennt ausgewiesen) | "
               f"IoU-Schwelle: {meta['iou_schwelle']} | Größengruppen (Höhe in px): "
               f"{', '.join(evaluation.size_group_labels(meta['groessen_grenzen']))}")
    if meta.get("gt_klassen") and meta.get("annotierte_bilder"):
        classes = []
        for number in meta["gt_klassen"]:
            classes.append(str(number))
        out.append(f"- Personen-Klasse(n) in YOLO-txt-Annotationen: {', '.join(classes)}")
    out.append(f"- Import von ultralytics: {fmt(meta.get('import_s'), 2)} s (fällt bei jedem cron-Aufruf an)")
    out.append("")

    # --- Laufzeit ---
    out.append("## Laufzeit pro Bild (Sekunden)")
    out.append("")
    headers = ["Konfiguration", "Modell laden", "Ø gesamt", "Median", "Min", "Max", "Std",
               "1. Durchlauf Ø", "erstes Bild (kalt)", "Spitzen-RAM MB", "Zyklus kalt", "Zyklus warm",
               f"<= {meta['budget_s']:g} s"]
    rows = []
    for result in ok_configs:
        steady = result["zeiten"]["folgende_durchlaeufe"]
        total = None
        if steady is not None:
            total = steady["gesamt"]
        first_total = result["zeiten"]["erster_durchlauf"]["gesamt"]
        rows.append([result["name"], fmt(result["modell_laden_s"], 2),
                     fmt(total["mittel"] if total else None), fmt(total["median"] if total else None),
                     fmt(total["min"] if total else None), fmt(total["max"] if total else None),
                     fmt(total["std"] if total else None), fmt(first_total["mittel"]),
                     fmt(result["kaltstart_erstes_bild_s"]), fmt(result["spitzen_ram_mb"], 0),
                     fmt(result["zyklus_kalt_s"], 1), fmt(result["zyklus_warm_s"], 1),
                     fmt(result["budget_eingehalten"])])
    out.append(md_table(headers, rows))
    out.append("")
    if meta["durchlaeufe"] < 2:
        out.append("_Nur 1 Durchlauf: Für stabile Werte `--runs 3` oder mehr verwenden._")
        out.append("")

    out.append("### Phasen im Detail")
    for result in ok_configs:
        out.append("")
        out.append(f"**{result['name']}** – {core.describe_config(core.Config(**result['parameter']))}  ")
        out.append(f"Modell-Hash: {result['modell_sha256'] or '–'} | RAM-Messung: {result['ram_messung']}")
        out.append("")
        headers = ["Phase", "Ø", "Median", "Min", "Max", "Std", "1. Durchlauf Ø", "1. Durchlauf Max"]
        rows = []
        steady = result["zeiten"]["folgende_durchlaeufe"]
        first = result["zeiten"]["erster_durchlauf"]
        for phase in PHASES:
            stats = None
            if steady is not None:
                stats = steady[phase]
            rows.append([PHASE_TITLES[phase],
                         fmt(stats["mittel"] if stats else None), fmt(stats["median"] if stats else None),
                         fmt(stats["min"] if stats else None), fmt(stats["max"] if stats else None),
                         fmt(stats["std"] if stats else None),
                         fmt(first[phase]["mittel"]), fmt(first[phase]["max"])])
        out.append(md_table(headers, rows))
    out.append("")

    # --- Erkannte Personen (kein Qualitätsmaß) ---
    out.append("## Erkannte Personen (KEIN Qualitätsmaß)")
    out.append("")
    headers = ["Konfiguration", "Personen Ø/Bild", "Einzelfunde Ø/Bild", "Box statt Maske",
               "geschwärzt Ø", "zu dunkel", "Ergebnis stabil"]
    rows = []
    for result in ok_configs:
        det = result["erkennung"]
        rows.append([result["name"], fmt(det["personen_pro_bild"], 2), fmt(det["einzelfunde_pro_bild"], 2),
                     str(det["box_fallbacks"]), fmt(det["geschwaerzt_prozent"], 2) + " %",
                     str(det["zu_dunkel"]), fmt(det["deterministisch"])])
    out.append(md_table(headers, rows))
    out.append("")
    out.append("Mehr erkannte Personen bedeuten nicht automatisch eine bessere Erkennung – es können auch "
               "Fehlalarme sein. Aussagen zur Qualität sind nur mit annotierten Testbildern möglich.")
    out.append("")

    # --- Qualität ---
    out.append("## Erkennungsqualität")
    out.append("")
    with_quality = []
    for result in ok_configs:
        if result["qualitaet"] is not None:
            with_quality.append(result)
    if not with_quality:
        out.append("**Keine Ground-Truth-Annotationen vorhanden – es wird bewusst KEINE "
                   "Erkennungsgenauigkeit angegeben.** Angezeigt werden nur Laufzeiten und die Anzahl "
                   "erkannter Personen. Für eine Qualitätsaussage Testbilder annotieren und `--gt` angeben.")
        out.append("")
    else:
        headers = ["Konfiguration", "Bilder", "Personen", "TP", "FP", "FN", "Precision", "Recall", "F1"]
        rows = []
        for result in with_quality:
            q = result["qualitaet"]
            rows.append([result["name"], str(q["bilder"]), str(q["personen_gt"]), str(q["tp"]), str(q["fp"]),
                         str(q["fn"]), pct(q["precision"]), pct(q["recall"]), pct(q["f1"])])
        out.append(md_table(headers, rows))
        out.append("")
        out.append("### Recall nach Personengröße (Höhe im Originalbild)")
        out.append("")
        labels = evaluation.size_group_labels(meta["groessen_grenzen"])
        headers = ["Konfiguration"]
        for label in labels:
            headers.append(f"{label} px")
        rows = []
        for result in with_quality:
            row = [result["name"]]
            for group in result["qualitaet"]["nach_groesse"]:
                row.append(f"{pct(group['recall'])} ({group['tp']}/{group['personen_gt']})")
            rows.append(row)
        out.append(md_table(headers, rows))
        out.append("")
        with_masks = []
        for result in with_quality:
            if result["qualitaet"]["masken"] is not None:
                with_masks.append(result)
        if with_masks:
            out.append("### Maskenbewertung (nur Bilder, in denen alle Personen als Polygon annotiert sind)")
            out.append("")
            headers = ["Konfiguration", "Bilder", "Masken-TP", "FP", "FN", "Masken-Recall",
                       "Pixel-Abdeckung", "vollständig geschwärzt", "min. Abdeckung"]
            rows = []
            for result in with_masks:
                m = result["qualitaet"]["masken"]
                rows.append([result["name"], str(m["bilder"]), str(m["tp"]), str(m["fp"]), str(m["fn"]),
                             pct(m["recall"]), pct(m["pixel_abdeckung"]),
                             f"{pct(m['anteil_vollstaendig'])} ({m['vollstaendig_geschwaerzt']}/{m['personen']})",
                             pct(m["minimale_abdeckung"])])
            out.append(md_table(headers, rows))
            out.append("")

    errors = []
    for result in configs:
        if result.get("fehler") is not None:
            errors.append(result)
    if errors:
        out.append("## Abgebrochene Konfigurationen")
        out.append("")
        for result in errors:
            out.append(f"- **{result['name']}**: {result['fehler']}")
        out.append("")

    out.append("## Erläuterungen")
    out.append("")
    out.append("- Alle Zeiten in Sekunden pro Bild. „Ø/Median/Min/Max/Std“ beziehen sich auf die Durchläufe "
               "2 bis N; der 1. Durchlauf (Initialisierung, Aufwärmen) steht getrennt daneben.")
    out.append("- „Modell laden“ ist nicht in den Bildzeiten enthalten. Das Modell wird pro Konfiguration "
               "genau einmal geladen.")
    out.append("- „Zyklus kalt“ = Import von ultralytics + Modell laden + erstes Bild. So lange dauert "
               "ungefähr ein cron-Aufruf von main.py (zzgl. Python-Start und – bei Testbildern – Kamerazugriff). "
               "Genau messen: `time python main.py --camera 0 --out test.jpg`.")
    out.append("- „Zyklus warm“ = langsamstes Bild, wenn das Modell bereits geladen und aufgewärmt ist.")
    out.append("- „Spitzen-RAM“ = höchster Speicherverbrauch des gesamten Prozesses (inkl. Python und PyTorch).")
    out.append("- Recall = Anteil der annotierten Personen, die gefunden wurden. Für den Datenschutz die "
               "wichtigste Zahl: Jede nicht gefundene Person wäre ungeschwärzt. Precision = Anteil der Funde, "
               "die echte Personen sind (Fehlalarme kosten nur zusätzliche schwarze Fläche).")
    out.append("- Eine Person kann als gefunden (TP) zählen und trotzdem nicht vollständig geschwärzt sein. "
               "Das zeigt nur die Maskenbewertung (Polygon-Annotationen): „vollständig geschwärzt“ heißt, "
               f"mindestens {evaluation.FULL_COVER * 100:.0f} Prozent ihrer Pixel sind schwarz. Die "
               "Pixel-Abdeckung insgesamt wird von großen Personen dominiert – entscheidend ist der Anteil "
               "vollständig geschwärzter Personen.")
    out.append("- Im Box-Modus ist die Masken-IoU naturgemäß niedriger (Rechteck statt Umriss); dort zählen "
               "Pixel-Abdeckung und „vollständig geschwärzt“.")
    out.append("- Alle Qualitätswerte gelten nur für die verwendeten Testbilder. Wenige oder einseitige "
               "Testbilder (z. B. nur Sonnenschein) erlauben keine allgemeine Aussage.")
    out.append("- Die anonymisierten Bilder unter bilder/ können ungeschwärzte (übersehene) Personen enthalten: "
               "nur intern verwenden, nicht veröffentlichen.")
    out.append("")
    return "\n".join(out)


def write_csv(path, header, rows):
    # utf-8-sig (mit BOM): Excel erkennt dann Umlaute korrekt; LibreOffice und Python ebenso
    with open(path, "w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        for row in rows:
            writer.writerow(row)


def csv_value(value):
    if value is None:
        return ""
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, float):
        return f"{value:.6f}"          # keine wissenschaftliche Schreibweise (Tabellenprogramme)
    return value


def write_csv_files(data, out_dir):
    param_keys = core.CONFIG_KEYS
    labels = evaluation.size_group_labels(data["meta"]["groessen_grenzen"])

    # pro_bild.csv
    header = ["konfiguration"]
    for key in param_keys:
        header.append(key)
    for key in ("bild", "durchlauf"):
        header.append(key)
    for phase in PHASES:
        header.append(phase + "_s")
    for key in ("personen", "einzelfunde", "box_fallbacks", "geschwaerzt_prozent", "helligkeit",
                "zu_dunkel", "annotiert", "gt", "tp", "fp", "fn", "masken_ausgewertet", "pixel_abdeckung"):
        header.append(key)
    rows = []
    for result in data["configs"]:
        for record in result.get("bilder", []):
            row = [result["name"]]
            for key in param_keys:
                row.append(csv_value(result["parameter"][key]))
            row.append(record["bild"])
            row.append(record["durchlauf"])
            for phase in PHASES:
                row.append(csv_value(record[phase]))
            for key in ("personen", "einzelfunde", "box_fallbacks", "geschwaerzt_prozent", "helligkeit",
                        "zu_dunkel", "annotiert"):
                row.append(csv_value(record[key]))
            ev = record["auswertung"]
            if ev is None:
                for _ in range(6):
                    row.append("")
            else:
                coverage = None
                if ev["mask_evaluated"] and ev["gt_pixels"] > 0:
                    coverage = ev["covered_pixels"] / ev["gt_pixels"]
                for value in (ev["gt"], ev["tp"], ev["fp"], ev["fn"], ev["mask_evaluated"], coverage):
                    row.append(csv_value(value))
            rows.append(row)
    write_csv(os.path.join(out_dir, "pro_bild.csv"), header, rows)

    # zusammenfassung.csv
    header = ["konfiguration"]
    for key in param_keys:
        header.append(key)
    header.extend(["modell_sha256", "modell_laden_s", "spitzen_ram_mb", "erster_durchlauf_mittel_s",
                   "kaltstart_erstes_bild_s"])
    for phase in PHASES:
        header.append(phase + "_mittel_s")
    header.extend(["gesamt_median_s", "gesamt_min_s", "gesamt_max_s", "gesamt_std_s", "zyklus_kalt_s",
                   "zyklus_warm_s", "budget_eingehalten", "personen_pro_bild", "box_fallbacks",
                   "geschwaerzt_prozent", "annotierte_bilder", "personen_gt", "tp", "fp", "fn",
                   "precision", "recall", "f1"])
    for label in labels:
        header.append("recall_" + label)
    header.extend(["masken_bilder", "masken_recall", "pixel_abdeckung", "anteil_vollstaendig_geschwaerzt",
                   "fehler"])
    rows = []
    for result in data["configs"]:
        row = [result["name"]]
        for key in param_keys:
            row.append(csv_value(result["parameter"][key]))
        if result.get("fehler") is not None:
            while len(row) < len(header) - 1:
                row.append("")
            row.append(result["fehler"])
            rows.append(row)
            continue
        steady = result["zeiten"]["folgende_durchlaeufe"]
        first = result["zeiten"]["erster_durchlauf"]
        reference = steady if steady is not None else first
        row.extend([csv_value(result["modell_sha256"]), csv_value(result["modell_laden_s"]),
                    csv_value(result["spitzen_ram_mb"]), csv_value(first["gesamt"]["mittel"]),
                    csv_value(result["kaltstart_erstes_bild_s"])])
        for phase in PHASES:
            row.append(csv_value(reference[phase]["mittel"]))
        total = reference["gesamt"]
        det = result["erkennung"]
        row.extend([csv_value(total["median"]), csv_value(total["min"]), csv_value(total["max"]),
                    csv_value(total["std"]), csv_value(result["zyklus_kalt_s"]),
                    csv_value(result["zyklus_warm_s"]), csv_value(result["budget_eingehalten"]),
                    csv_value(det["personen_pro_bild"]), csv_value(det["box_fallbacks"]),
                    csv_value(det["geschwaerzt_prozent"])])
        q = result["qualitaet"]
        if q is None:
            for _ in range(8 + len(labels) + 4):
                row.append("")
        else:
            row.extend([q["bilder"], q["personen_gt"], q["tp"], q["fp"], q["fn"], csv_value(q["precision"]),
                        csv_value(q["recall"]), csv_value(q["f1"])])
            for group in q["nach_groesse"]:
                row.append(csv_value(group["recall"]))
            m = q["masken"]
            if m is None:
                row.extend(["", "", "", ""])
            else:
                row.extend([m["bilder"], csv_value(m["recall"]), csv_value(m["pixel_abdeckung"]),
                            csv_value(m["anteil_vollstaendig"])])
        row.append("")
        rows.append(row)
    write_csv(os.path.join(out_dir, "zusammenfassung.csv"), header, rows)


def write_outputs(data, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "ergebnisse.json"), "w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2)
    write_csv_files(data, out_dir)
    report = build_report(data)
    with open(os.path.join(out_dir, "bericht.md"), "w", encoding="utf-8") as handle:
        handle.write(report)
    return report


def print_safely(text):
    """Gibt Text aus, auch wenn die Ausgabe nicht alle Zeichen kann (z. B. Windows-Konsole,
    deren Ausgabe in eine Datei umgeleitet wird). Nicht darstellbare Zeichen werden zu '?'."""
    try:
        print(text)
    except UnicodeEncodeError:
        encoding = getattr(sys.stdout, "encoding", None) or "ascii"
        print(text.encode(encoding, errors="replace").decode(encoding, errors="replace"))


def show_report(path):
    try:
        with open(path, "r", encoding="utf-8-sig") as handle:
            data = json.load(handle)
        print_safely(build_report(data))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        LOG.error("Ergebnisdatei '%s' nicht lesbar: %s", path, core.short_error(exc))
        return 1
    return 0


# ---------------------------------------------------------------------------
# Kommandozeile
# ---------------------------------------------------------------------------
def build_parser():
    parser = argparse.ArgumentParser(
        prog="benchmark.py",
        description="Benchmark und Konfigurationsvergleich (Laufzeit, Speicher, Erkennungsqualität).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=("Beispiele:\n"
                "  python benchmark.py --input testbilder/ --runs 3\n"
                "  python benchmark.py --input testbilder/ --gt annotationen/ --tiles 3x2 --runs 3\n"
                "  python benchmark.py --input testbilder/ --gt annotationen/ "
                "--config beispiele/benchmark_config.json\n"
                "  python benchmark.py --camera 0 --runs 5\n"
                "  python benchmark.py --show benchmark_ergebnisse/2026-12-01_120000/ergebnisse.json"))
    io_group = parser.add_argument_group("Eingabe und Ausgabe")
    io_group.add_argument("--input", help="Testbild oder Ordner mit Testbildern")
    io_group.add_argument("--camera", help="Webcam statt Testbildern (nur Laufzeitmessung)")
    io_group.add_argument("--cam-size", default=core.DEFAULT_CAM_SIZE, help="Kameraauflösung (Standard: 1280x720)")
    io_group.add_argument("--gt", help="Ordner mit Ground-Truth-Annotationen (bildname.json oder bildname.txt)")
    io_group.add_argument("--gt-class", default="0",
                          help="Klassennummer(n) der Personen in YOLO-txt-Annotationen, z. B. 5 oder 0,1 "
                               "(Standard: 0)")
    io_group.add_argument("--out-dir", help="Ergebnisordner (Standard: benchmark_ergebnisse/DATUM_ZEIT)")
    io_group.add_argument("--out-width", help="Ergebnisbilder auf diese Breite verkleinern (wie main.py)")
    bench = parser.add_argument_group("Benchmark")
    bench.add_argument("--runs", default=str(DEFAULT_RUNS),
                       help=f"Anzahl Durchläufe über alle Bilder (Standard: {DEFAULT_RUNS})")
    bench.add_argument("--config", help="JSON-Datei mit mehreren Konfigurationen (siehe beispiele/)")
    bench.add_argument("--iou", default=str(DEFAULT_IOU),
                       help=f"IoU-Schwelle für die Zuordnung zur Ground Truth (Standard: {DEFAULT_IOU})")
    bench.add_argument("--size-bins", default=DEFAULT_SIZE_BINS,
                       help=f"Grenzen der Größengruppen in px Personenhöhe (Standard: {DEFAULT_SIZE_BINS})")
    bench.add_argument("--budget", default=str(DEFAULT_BUDGET),
                       help=f"Richtwert für einen Aufnahmezyklus in Sekunden (Standard: {DEFAULT_BUDGET:g})")
    bench.add_argument("--min-brightness", default=str(core.DEFAULT_MIN_BRIGHTNESS),
                       help="nur zur Info: Bilder darunter würde main.py nicht veröffentlichen")
    bench.add_argument("--show", help="Bericht aus einer vorhandenen ergebnisse.json erneut anzeigen")
    core.add_detection_arguments(parser)
    parser.add_argument("-v", "--verbose", action="store_true", help="ausführliche Ausgaben")
    return parser


def run(argv=None, model_loader=None):
    """Hauptfunktion. model_loader kann in Tests durch eine Attrappe ersetzt werden."""
    args = build_parser().parse_args(argv)
    core.setup_logging(args.verbose)
    if args.show:
        return show_report(args.show)
    try:
        settings = build_settings(args)
        configs = load_configs(args)
        ground_truth = load_all_ground_truth(settings)
    except (core.AnonymizerError, evaluation.GroundTruthError) as exc:
        LOG.error("Ungültige Parameter oder Dateien: %s", exc)
        return 2

    if settings.gt_dir is not None and not ground_truth:
        LOG.warning("Im Ordner '%s' wurde keine passende Annotation gefunden – keine Qualitätsbewertung.",
                    settings.gt_dir)
    if ground_truth:
        gt_persons = 0
        for path in ground_truth:
            gt_persons += len(ground_truth[path])
        class_texts = []
        for number in settings.gt_classes:
            class_texts.append(str(number))
        LOG.info("%d annotierte Bilder mit zusammen %d Personen (Personen-Klasse in YOLO-txt: %s).",
                 len(ground_truth), gt_persons, ",".join(class_texts))
        if gt_persons == 0:
            LOG.warning("Die Annotationen enthalten keine einzige Person – stimmt --gt-class?")
    import_time = None
    if model_loader is None:
        model_loader = core.load_model
        import_time = measure_import_time()
    environment = collect_environment()
    image_names = []
    for path in settings.images:
        image_names.append(os.path.basename(path))
    meta = {
        "umgebung": environment,
        "kamera": settings.camera,
        "bilder": image_names,
        "datensatz_fingerabdruck": dataset_fingerprint(settings.images, settings.hashes) if settings.images else None,
        "annotierte_bilder": len(ground_truth),
        "durchlaeufe": settings.runs,
        "iou_schwelle": settings.iou,
        "gt_klassen": list(settings.gt_classes),
        "groessen_grenzen": list(settings.size_bins),
        "budget_s": settings.budget,
        "import_s": import_time,
        "aufruf": " ".join(sys.argv),
    }
    LOG.info("%d Konfiguration(en), %d Bild(er), %d Durchläufe, Ergebnisse -> %s", len(configs),
             max(1, len(settings.images)), settings.runs, settings.out_dir)

    results = []
    failed = 0
    for name, cfg in configs:
        try:
            results.append(benchmark_config(name, cfg, settings, ground_truth, model_loader, import_time))
        except Exception as exc:
            failed += 1
            LOG.error("Konfiguration '%s' abgebrochen: %s", name, core.short_error(exc))
            results.append({"name": name, "parameter": cfg.as_dict(), "fehler": core.short_error(exc),
                            "bilder": []})
    add_library_versions(environment)
    environment["temperatur_ende_c"] = cpu_temperature()
    environment["drosselung_ende"] = throttled_state()
    data = {"meta": meta, "configs": results}
    report = write_outputs(data, settings.out_dir)
    print_safely(report)
    LOG.info("Ergebnisse gespeichert in %s", settings.out_dir)
    if failed:
        return 1
    return 0


def main():
    sys.exit(run())


if __name__ == "__main__":
    main()
