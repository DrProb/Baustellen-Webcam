# Baustellen-Webcam – Personen erkennen und schwärzen (Team B)

Dieses Paket macht aus jedem Rohbild der Baustellen-Webcam ein Bild, auf dem erkannte Personen
**vollständig schwarz** sind. Dazu kommt ein Benchmark, mit dem ihr Geschwindigkeit, Speicherbedarf
und – mit annotierten Testbildern – die **Erkennungsqualität** verschiedener Einstellungen auf eurem
Raspberry Pi vergleichen könnt.

> **Wichtig:** Das Programm kann nur Personen schwärzen, die das YOLO-Modell auch findet. Dass der Code
> läuft, heißt nicht, dass die Erkennung zuverlässig ist. Das müsst ihr mit echten, annotierten
> Baustellenbildern messen (Abschnitt [Benchmark](#5-benchmark)), bevor irgendetwas veröffentlicht wird.

**Datenschutz-Grundsätze im Code**

- Das Originalbild existiert nur im Arbeitsspeicher. Es wird nie auf die Festplatte kopiert, und es gibt keine
  Temp-Datei mit Rohdaten.
- Gespeichert werden kann nur ein `AnonymizedImage`. Solche Objekte erzeugt ausschließlich die Funktion, die
  vorher geschwärzt und das Ergebnis kontrolliert hat. Ein Rohbild an `save_atomic()` zu übergeben, löst
  einen Fehler aus.
- Bei **jedem** Fehler bleibt die Ausgabedatei unverändert, also das letzte gültige Bild. Das gilt für Kamera,
  Modell, NaN-Koordinaten, Masken, Speicherplatz, Kodierung und Speicherfehler.
- Gespeichert wird atomar: erst eine Temp-Datei im Zielordner (`.tmp_anon_*.part`), dann `os.replace`.
  Temp-Dateien werden auch im Fehlerfall gelöscht.
- In Logs stehen nur Dateinamen, Zahlen und Zeiten. Fehlermeldungen werden auf 300 Zeichen gekürzt.
- Die Ultralytics-Telemetrie (`sync`) wird beim Laden des Modells abgeschaltet.

---

## 1. Dateien

| Datei | Zweck |
|---|---|
| `main.py` | Hauptprogramm: Bild/Ordner/Webcam → erkennen → schwärzen → atomar speichern |
| `benchmark.py` | Laufzeit- und Speichermessung, Qualitätsbewertung, Vergleich mehrerer Konfigurationen |
| `durchsehen.py` | Ergebnisse Bild für Bild am Bildschirm prüfen: Original und anonymisiert nebeneinander, übersehene Personen rot (speichert nichts) |
| `evaluation.py` | Ground Truth einlesen (eigenes JSON, labelme, YOLO-txt), TP/FP/FN, Precision/Recall/F1, Masken |
| `test_anonymisierung.py` | Testmodus mit YOLO-Attrappe (66 Tests) und `--demo` |
| `requirements.txt` | Python-Pakete |
| `.gitignore` | hält Fotos und Modelle aus dem Git-Repository fern |
| `beispiele/benchmark_schnell.json` | erster Vergleich mit 3 Konfigurationen |
| `beispiele/benchmark_config.json` | großer Vergleich (13 Konfigurationen) |
| `beispiele/ground_truth/` | Beispiel-Annotationen im eigenen JSON- und im YOLO-Format |
| `beispiele/sperrzonen.json` | Beispiel für Sperrzonen |
| `beispiele/beispiel_bericht_attrappe.md` | so sieht ein Benchmark-Bericht aus (**nur Attrappe, keine echten Messwerte**) |

## 2. Welche Bibliothek macht was?

| Bibliothek | Aufgabe |
|---|---|
| **Ultralytics YOLO** | Lädt das Modell (`yolo11n-seg.pt` …). Übernimmt die Vorverarbeitung (Skalieren, Letterbox-Rand), die Erkennung und das Zurückrechnen von Boxen und Masken auf die Bildgröße (`retina_masks=True`). |
| **PyTorch** (kommt mit Ultralytics) | Rechnet das neuronale Netz, hier nur auf der CPU. |
| **OpenCV** (`cv2`) | Webcam-Zugriff, Bilder dekodieren/kodieren (im Speicher), Masken vergrößern (`dilate`), Polygone füllen, verkleinern. |
| **NumPy** | Bilder und Masken als Arrays: Masken vereinigen, Pixel schwarz setzen, Pixel zählen. |
| Python-Standardbibliothek | `argparse` (Parameter), `tempfile`/`os.replace` (atomares Speichern), `json`/`csv` (Ergebnisse), `statistics` (Kennzahlen), `logging`, `unittest` (Tests). |

## 3. Installation auf dem Raspberry Pi 4

**Voraussetzungen:**
- 64-Bit-Raspberry-Pi-OS, Bookworm oder neuer. Prüfen mit `uname -m` → muss `aarch64` ausgeben.
- Mindestens 2 GB RAM empfohlen.
- Kühlkörper oder Lüfter, sonst drosselt der Pi unter Dauerlast.
- Installation und Modell-Download brauchen **Internet**. Erledigt das, bevor der Pi ins abgeschlossene Testnetz kommt.

```bash
sudo apt update && sudo apt full-upgrade -y
sudo apt install -y python3-venv python3-pip libgl1 v4l-utils

# Projektordner (z. B. euer Team-B-Ordner im Git-Repository)
cd ~/baustellen-webcam

# Virtuelle Umgebung (auf Raspberry Pi OS nötig, pip ist systemweit gesperrt)
python3 -m venv ~/webcam-venv
source ~/webcam-venv/bin/activate
pip install -U pip
pip install -r requirements.txt          # dauert auf dem Pi 4 eine Weile
pip freeze > installierte_versionen.txt  # Versionen festhalten (Reproduzierbarkeit)

# Telemetrie von Ultralytics aus (macht main.py auch selbst)
yolo settings sync=False

# Modelle einmal herunterladen (landen im aktuellen Ordner)
python -c "from ultralytics import YOLO; YOLO('yolo11n-seg.pt'); YOLO('yolo26n-seg.pt'); YOLO('yolo11s-seg.pt')"

# Funktionstest ohne echtes Modell (dauert wenige Sekunden)
python main.py --selftest
```

Bei jeder neuen Konsole zuerst `source ~/webcam-venv/bin/activate` ausführen.

## 4. Bedienung von `main.py`

### Einzelnes Testbild
```bash
python main.py --input testbilder/bild_001.jpg --out ergebnis/bild_001.jpg
```

### Ganzer Testbildordner
```bash
python main.py --input testbilder/ --out anonymisiert/
```
Bilder werden alphabetisch verarbeitet. Jedes Ergebnis heißt wie das Eingabebild, mit Endung `.jpg`. Der
Ausgabeordner darf nicht der Eingabeordner sein.

### Ergebnisse Bild für Bild durchsehen
```bash
python durchsehen.py --input testbilder/
python durchsehen.py --input testbilder/ --gt annotationen/    # grün = gefunden, rot = übersehen
```
Links seht ihr das Original, rechts das geschwärzte Ergebnis. Die Erkennung ist dieselbe wie bei `main.py`,
mit denselben Parametern (`--tiles`, `--conf`, `--model` …). Es wird **nichts gespeichert**.

- **Tasten:** Pfeil rechts oder Leertaste = weiter, Pfeil links = zurück, `g` = Annotationen an/aus,
  `q`/Esc = Ende.
- **Statuszeile:** erkannte Personen, geschwärzter Anteil, Rechenzeit und, falls Annotationen vorhanden
  sind, die Zahl der übersehenen Personen.
- `--start 50` beginnt beim 50. Bild.
- Braucht einen Bildschirm (Laptop oder Pi mit Desktop).

### Webcam
```bash
v4l2-ctl --list-devices                       # welche Kameras gibt es?
python main.py --camera 0 --out ~/webcam/aktuell.jpg --out-width 1280
# stabiler als der Index 0 (bleibt nach Neustart gleich):
python main.py --camera /dev/v4l/by-id/usb-EURE-KAMERA-video-index0 --out ~/webcam/aktuell.jpg
```
Pro Aufruf wird **ein** Bild aufgenommen. Die ersten 10 Kamerabilder werden verworfen, damit sich die
Belichtung einstellen kann.

### Regelmäßig per cron (Team A)
```bash
crontab -e
# Mo–Fr 7–17 Uhr alle 5 Minuten; "pi" durch euren Benutzernamen ersetzen:
*/5 7-17 * * 1-5 cd /home/pi/baustellen-webcam && /usr/bin/flock -n /tmp/webcam.lock /usr/bin/timeout 280 /home/pi/webcam-venv/bin/python main.py --camera 0 --out /home/pi/webcam/aktuell.jpg --archive-dir /home/pi/webcam/archiv --out-width 1280 >> /home/pi/webcam/anonymisierung.log 2>&1
```
- `flock -n` verhindert, dass zwei Läufe gleichzeitig laufen.
- `timeout 280` beendet einen hängenden Lauf. In beiden Fällen wird nichts gespeichert.
- `--archive-dir` legt zusätzlich eine Kopie mit Zeitstempel ab, z. B. `2026-12-01_08-05-00.jpg`. Das ist
  das Material für den Zeitraffer von Team C.
- Das Upload-Skript von Team C am besten nur bei Erfolg starten: `python main.py … && ./upload.sh`.

**Exit-Codes:** `0` bedeutet gespeichert. `1` bedeutet Fehler: nichts gespeichert, das alte Bild bleibt.
`2` bedeutet ungültige Parameter.

### Parameter

| Parameter | Standard | Bedeutung |
|---|---|---|
| `--input` | – | Bilddatei oder Ordner |
| `--camera` | – | Webcam-Index (`0`) oder Gerätepfad |
| `--cam-size` | `1280x720` | gewünschte Kameraauflösung |
| `--out` | `anonymisiert/…` | Ausgabedatei (`.jpg`/`.png`); bei Ordnereingabe ein Ausgabeordner |
| `--out-width` | aus | Ergebnis auf diese Breite verkleinern. Geschwärzt wird vorher in voller Auflösung. |
| `--archive-dir` | aus | nur Webcam: zusätzliche Kopie mit Zeitstempel |
| `--model` | `yolo11n-seg.pt` | YOLO-**Segmentierungs**modell (z. B. `yolo26n-seg.pt`, `yolo11s-seg.pt`) |
| `--imgsz` | `640` | Eingabegröße der Ganzbildanalyse (Vielfaches von 32) |
| `--tiles` | `3x2` | Kacheln als SPALTENxZEILEN. `1x1` = nur Ganzbild. |
| `--tile-imgsz` | `640` | Eingabegröße je Kachel |
| `--tile-overlap` | `0.2` | Überlappung benachbarter Kacheln (Anteil der Kachelgröße, 0–0.5) |
| `--conf` | `0.2` | Mindest-Konfidenz. Niedriger findet mehr Personen, aber auch mehr Fehlalarme. |
| `--grow` | `8` | Masken um so viele Pixel vergrößern |
| `--box` | aus | ganze Bounding Boxes statt Umrisse schwärzen |
| `--zones` | aus | Sperrzonen-Datei (siehe unten) |
| `--min-brightness` | `40` | dunklere Bilder werden nicht veröffentlicht. `0` schaltet das ab. |
| `--selftest` | – | Testmodus ohne echtes Modell |
| `-v` | – | ausführliche Ausgaben |

Alle Werte werden geprüft. Ungültige Eingaben ergeben eine deutsche Fehlermeldung und Exit-Code 2.

### So funktioniert die Erkennung

1. **Ganzbildanalyse:** YOLO bekommt das ganze 1280×720-Bild. Bei `--imgsz 640` wird es auf 640×360
   verkleinert, eine 30 px große Person ist für das Netz also nur noch 15 px groß.
2. **Kachelanalyse:** Bei `3x2` wird das Bild in 6 überlappende Kacheln à 493×400 px geteilt. Jede wird auf
   640 px vergrößert (Faktor ≈ 1,3), kleine Personen werden dadurch größer. Ergebnisse der Kacheln werden
   per Verschiebung um die Kachelposition ins Gesamtbild zurückgerechnet. Skalierung und Letterbox-Rand
   rechnet Ultralytics schon selbst heraus.
3. **Masken prüfen:** Eine Maske wird verworfen und stattdessen die **ganze Box** geschwärzt, wenn sie
   fehlt, leer ist, nicht in ihrer Box liegt (ein Hinweis auf einen Koordinatenfehler) oder die Box kaum
   füllt. Personen unter 48 px Höhe bekommen immer die ganze Box, weil ihre Maske zu grob ist.
4. **Vereinigen, vergrößern, schwärzen:** Alle Bereiche werden mit ODER vereinigt. Mehrfachfunde derselben
   Person aus Ganzbild und mehreren Kacheln stören deshalb nicht. Danach wird um `--grow` px vergrößert,
   schwarz gesetzt und kontrolliert, dass jeder markierte Pixel wirklich 0 ist.
5. Zum **Zählen** (Log, Benchmark) fasst das Programm Mehrfachfunde zusammen. Abgeschnittene Teilfunde an
   Kachelkanten werden dabei erkannt. Die Zählung beeinflusst die Schwärzung nicht.

### Sperrzonen (Bereiche außerhalb der Baustelle)
```bash
python main.py --camera 0 --out ~/webcam/aktuell.jpg --zones beispiele/sperrzonen.json
```
In der JSON-Datei stehen Polygone in Pixelkoordinaten des Kamerabildes:
- `visible`: Nur diese Fläche bleibt sichtbar, alles außerhalb wird schwarz.
- `black`: Diese Flächen sind immer schwarz.

Die Beispielwerte passen nicht zu eurem Bild. Zeichnet die Polygone an einem echten Testbild ein und prüft
das Ergebnis. Hat das Kamerabild ein anderes Seitenverhältnis als `image_size`, wird nichts veröffentlicht.

### Helligkeitsprüfung
In der Dämmerung findet YOLO deutlich weniger Personen. Bilder mit mittlerer Helligkeit unter
`--min-brightness` (0–255) werden deshalb **nicht** veröffentlicht. Der Startwert 40 ist eine Schätzung.
Der Benchmark schreibt die Helligkeit jedes Bildes in `pro_bild.csv`. Damit könnt ihr anhand eurer
Dämmerungsbilder prüfen, ab wann Personen übersehen werden, und den Wert anpassen.

## 5. Benchmark

### 5.1 Testbilder – Datenschutz zuerst
- Testbilder zeigen erkennbare Personen. Sie bleiben im Kurs: nicht ins Git-Repository (dafür sorgt die
  `.gitignore`), nicht in Chats, nicht auf Online-Annotationsdienste.
- Aufnehmen könnt ihr sie z. B. mit `fswebcam -r 1280x720 --no-banner bild_001.jpg`
  (`sudo apt install fswebcam`). `main.py` speichert absichtlich nie Rohbilder.
- Nach der Testphase löschen.
- Sinnvoll sind **viele unterschiedliche** Bilder:
  - Sonne, Bewölkung, Regen, Dämmerung
  - viele Personen gleichzeitig
  - Personen in Warnwesten, hinter Zäunen oder Maschinen, gebückt, ganz klein in der Ferne
  - Bilder **ohne** Personen (für Fehlalarme)
- Faustregel: Mit nur 20 annotierten Personen zählt jede übersehene Person 5 Prozentpunkte Recall. Für
  belastbare Aussagen braucht ihr deutlich mehr, vor allem kleine.

### 5.2 Ground Truth annotieren
Für jedes Testbild legt ihr eine Datei mit **gleichem Namen** in einen Annotationsordner, z. B.
`annotationen/bild_001.json` zu `testbilder/bild_001.jpg`. Unterstützt werden drei Formate:

1. **Eigenes JSON** mit Pixelkoordinaten. Beispiel: `beispiele/ground_truth/beispiel_eigenes_format.json`.
   ```json
   {"image_size": [1280, 720],
    "persons": [ {"box": [612, 300, 638, 372]},
                 {"polygon": [[884, 402], [892, 400], [900, 425], [894, 470], [880, 470]]} ]}
   ```
2. **labelme** (`pip install labelme`, läuft lokal). Personen mit dem Label `person` als Rechteck oder
   Polygon zeichnen. **Unbedingt `labelme --nodata` starten.** Sonst speichert labelme das komplette Foto in
   der JSON-Datei. Das Programm warnt in diesem Fall.
3. **YOLO-txt** (Export aus CVAT, Label Studio u. a.): `0 cx cy b h` für Boxen oder
   `0 x1 y1 x2 y2 …` für Polygone, normiert auf 0–1. Beispiel: `beispiele/ground_truth/beispiel_yolo_format.txt`.
   Hat „Person“ in einem fremden Datensatz eine andere Klassennummer, gebt sie mit `--gt-class` an
   (z. B. `--gt-class 5` oder `--gt-class 0,1`).

Ein Bild **ohne** Personen braucht trotzdem eine Datei (`"persons": []` oder eine leere `.txt`). Fehlt die
Datei, gilt das Bild als nicht annotiert und zählt nicht zur Qualitätsbewertung. Wer Polygone statt Boxen
zeichnet, bekommt zusätzlich die **Maskenbewertung**: Sind die Personen wirklich vollständig schwarz?

### 5.3 Benchmark durchführen
```bash
# nur Laufzeit und Speicher (ohne Annotationen gibt es bewusst KEINE Genauigkeitsangabe)
python benchmark.py --input testbilder/ --runs 3

# eine Konfiguration mit Qualitätsbewertung
python benchmark.py --input testbilder/ --gt annotationen/ --tiles 3x2 --runs 3

# mehrere Modell- und Kachelkonfigurationen vergleichen
python benchmark.py --input testbilder/ --gt annotationen/ --config beispiele/benchmark_schnell.json --runs 3
python benchmark.py --input testbilder/ --gt annotationen/ --config beispiele/benchmark_config.json --runs 2

# Laufzeit mit der echten Webcam (jede Aufnahme ist ein anderes Bild, daher keine Qualitätsbewertung)
python benchmark.py --camera 0 --runs 5

# einen gespeicherten Bericht erneut anzeigen
python benchmark.py --show benchmark_ergebnisse/2026-12-01_120000/ergebnisse.json
```
Weitere Optionen:
- `--iou 0.5`: Zuordnungsschwelle. Für sehr kleine Personen ist 0.3 fairer.
- `--size-bins 32,64,128`: Größengruppen nach Personenhöhe in px.
- `--budget 120`: Richtwert für einen Aufnahmezyklus in Sekunden.

In einer Konfigurationsdatei steht unter `defaults`, was für alle gilt. Jede Konfiguration in `configs`
überschreibt einzelne Werte. Schlüssel mit `_` sind Kommentare. Erkennungsparameter auf der Kommandozeile
sind zusammen mit `--config` nicht erlaubt. So ist immer eindeutig, welche Werte gelten.

Alle Konfigurationen verarbeiten **dieselben Bilder in derselben Reihenfolge**. Ein Fingerabdruck über
Namen und Inhalt der Bilder steht im Bericht. Ändert sich ein Bild während der Messung, bricht der Benchmark ab.
Das Modell wird pro Konfiguration genau einmal geladen, und diese Zeit wird getrennt gemessen. Die
Ergebnisse jeder Zeile sind über Name, alle Parameter und einen Hash der Modelldatei eindeutig zugeordnet.

**Dauer:** Auf dem Pi 4 kann der große Vergleich mit vielen Bildern Stunden dauern. Fangt mit
`benchmark_schnell.json` und `--runs 2` an.

### 5.4 Ergebnisse auswerten
Im Ordner `benchmark_ergebnisse/DATUM_ZEIT/` liegen:

| Datei | Inhalt |
|---|---|
| `bericht.md` | lesbarer Bericht mit allen Tabellen und Erläuterungen (wird auch in der Konsole ausgegeben) |
| `zusammenfassung.csv` | eine Zeile je Konfiguration: alle Parameter, Zeiten, RAM, TP/FP/FN, Precision, Recall, F1, Recall je Größengruppe |
| `pro_bild.csv` | jede Messung einzeln (Konfiguration × Durchlauf × Bild), inkl. Helligkeit |
| `ergebnisse.json` | vollständige Rohdaten inkl. Umgebung (Pi-Modell, Versionen, Temperatur, Drosselung) |
| `bilder/<konfiguration>/` | Ergebnisbilder zum Anschauen. Sie können **übersehene Personen** enthalten: nur intern! |

Die CSV-Dateien nutzen Komma und Dezimalpunkt. In LibreOffice beim Import „Komma“ als Trennzeichen und
„Englisch (USA)“ als Sprache wählen. In Excel nicht per Doppelklick öffnen, sondern über
„Daten → Aus Text/CSV“ (Trennzeichen Komma).

**Worauf es ankommt** (für den Datenschutz in dieser Reihenfolge):
1. **Recall**, vor allem in der Gruppe der kleinen Personen. Jede übersehene Person wäre ungeschwärzt.
2. **„vollständig geschwärzt“** aus der Maskenbewertung. Eine gefundene Person kann trotzdem teilweise
   sichtbar sein, z. B. wenn der Maske der Kopf fehlt. Ist der Wert schlecht, `--grow` erhöhen oder `--box` nutzen.
3. **„Zyklus kalt“** ≤ Richtwert. Diese Zahl setzt sich zusammen aus Import von Ultralytics, Modell laden und
   erstem Bild, also ungefähr ein cron-Aufruf. Genau messen könnt ihr das mit
   `time python main.py --camera 0 --out test.jpg`.
4. **Spitzen-RAM:** Das ist der Speicher des ganzen Prozesses. Für exakte Werte je Konfiguration diese
   einzeln benchmarken.
5. Erst dann **Precision**. Fehlalarme kosten nur zusätzliche schwarze Fläche.

Die Tabelle „Erkannte Personen“ ist **kein** Qualitätsmaß. Steht im Bericht eine Drosselungswarnung, hat der
Pi wegen Temperatur oder Unterspannung gebremst, und die Zeiten sind verfälscht.

**Zur Zeitgrenze:** Die früher genannten ca. 2 Minuten pro Zyklus sind ein Richtwert, kein nachgewiesener
Wert. Ultralytics nennt für den **Pi 5** etwa 0,3 s pro Bild für das Erkennungsmodell YOLO26n in PyTorch
und etwa 0,07 s im NCNN-Format, jeweils bei 640 px und ohne Vor- und Nachverarbeitung. Für den Pi 4 gibt
es dort keine Zahlen. Er ist deutlich langsamer, Segmentierungsmodelle sind langsamer als reine
Erkennung, und mit `3x2` laufen 7 Durchgänge pro Bild. Wie lange es bei euch wirklich dauert, zeigt nur
der Benchmark.

### 5.5 Auf einem Windows-Laptop testen
Die **Erkennungsqualität** könnt ihr auch am Laptop messen. Das Modell ist dasselbe, die Ergebnisse sind
praktisch gleich wie auf dem Pi. **Laufzeiten und RAM** messt ihr dagegen nur auf dem Pi.

- Testbilder und Ergebnisse **nicht** in OneDrive- oder anderen Cloud-Ordnern ablegen. Desktop und
  Dokumente werden oft synchronisiert, also hochgeladen. Gut geeignet ist z. B. `$HOME\webcam-test\`,
  also `C:\Users\NAME\webcam-test`.
- Pfade mit Leerzeichen in Anführungszeichen setzen.

```powershell
python -m pip install -r requirements.txt
mkdir $HOME\webcam-test\testbilder, $HOME\webcam-test\annotationen
python main.py --input $HOME\webcam-test\testbilder --out $HOME\webcam-test\anonymisiert
python -m pip install labelme
python -m labelme $HOME\webcam-test\testbilder --output $HOME\webcam-test\annotationen --labels person --nodata --autosave
Set-Content -Path $HOME\webcam-test\annotationen\bild_007.json -Value '{"persons": []}' -Encoding ascii
python benchmark.py --input $HOME\webcam-test\testbilder --gt $HOME\webcam-test\annotationen --config beispiele\benchmark_schnell.json --runs 1 --out-dir $HOME\webcam-test\benchmark
```
Die Zeile mit `Set-Content` legt eine leere Annotation für ein Bild **ohne** Personen an (Name wie das Bild).
Die zwei OpenCV-Warnungen im Selbsttest (Test mit der nicht vorhandenen Kamera 57) sind normal.

### 5.6 Öffentlicher Testdatensatz (solange keine eigene Kamera läuft)
Der Ultralytics-Datensatz **Construction-PPE** (CC BY 4.0) enthält Fotos von Baustellen, Werkstätten und
Lagern mit fertigen YOLO-Annotationen. Der Validierungsteil hat 200 Bilder, „Person“ ist dort Klasse 5.
Damit lässt sich die ganze Kette ohne eigenes Annotieren ausprobieren.

1. Im Browser herunterladen (ca. 630 MB):
   `https://github.com/ultralytics/assets/releases/download/v0.0.0/construction-ppe.zip`
2. Entpacken und auswerten:
   ```powershell
   Expand-Archive -Path $HOME\Downloads\construction-ppe.zip -DestinationPath $HOME\webcam-test
   python benchmark.py --input $HOME\webcam-test\construction-ppe\images\val --gt $HOME\webcam-test\construction-ppe\labels\val --gt-class 5 --config beispiele\benchmark_schnell.json --runs 1 --out-dir $HOME\webcam-test\benchmark_ppe
   ```
   Zum Durchklicken mit Markierung übersehener Personen:
   ```powershell
   python durchsehen.py --input $HOME\webcam-test\construction-ppe\images\val --gt $HOME\webcam-test\construction-ppe\labels\val --gt-class 5
   ```
   Liegen die Annotationen nach dem Entpacken in einem anderen Ordner, `--gt` anpassen. Steht im Bericht
   „davon annotiert: 0“ oder erscheint die Warnung „stimmt --gt-class?“, stimmen Ordner oder Klassennummer nicht.

**Grenzen:** Auf diesen Fotos sind Personen meist nah oder mittelweit entfernt, es ist nicht eure Szene.
Die Annotationen folgen den Regeln des Datensatzes, Precision-Werte sind deshalb nur grob vergleichbar.
Für die Freigabe zählen nur Bilder vom echten Kamerastandort. Bis die Kamera läuft, gehen auch
Handyfotos aus dem Gang, verkleinert auf 1280×720, und gestellte Fotos von euch selbst in verschiedenen
Entfernungen. Den Datensatz nicht veröffentlichen und bei Verwendung Ultralytics als Quelle nennen.

## 6. Testmodus (ohne echtes YOLO-Modell)
```bash
python main.py --selftest                       # oder: python test_anonymisierung.py
python test_anonymisierung.py --demo demo_ausgabe/
```
Die Tests verwenden eine **YOLO-Attrappe**. Sie verhält sich nach außen wie Ultralytics, erkennt aber nur
magentafarbene Figuren in synthetischen Bildern. Dabei bildet sie die Letterbox-Vorverarbeitung nach und
übersieht Figuren, die in der Modelleingabe kleiner als 12 px sind.

`--demo` speichert drei Dinge:
- ein synthetisches Testbild
- das geschwärzte Ergebnis
- eine Ansicht mit Kachelgrenzen und Funden: grün = Ganzbild, orange = Kachel, rot = an einer Kachelkante abgeschnitten

Außerdem läuft ein Mini-Benchmark mit Bericht. Die Attrappe prüft die **Logik**, nicht die Erkennungsqualität.

## 7. Was getestet wurde – und was nicht

**Getestet** in meiner Umgebung (x86-64, Python 3.13, OpenCV 5.0, NumPy 2.5; **ohne** Raspberry Pi,
PyTorch, Ultralytics und Kamera):
- Syntax aller Module.
- **66 automatische Tests**, alle bestanden:
  - *Kacheln:* Für 6 Bildgrößen, 6 Raster und 5 Überlappungen ist jedes Pixel abgedeckt. Alle Kacheln sind
    gleich groß und liegen im Bild, die Überlappung stimmt.
  - *Letterbox:* Die Werte entsprechen Ultralytics (z. B. 1280×720 → 640×384 mit 12 px Rand). Der Hin- und
    Rückweg verschiebt um weniger als 1 px, geprüft für 8 Bild-/Eingabegrößen mit und ohne `auto`.
    Gegenprobe: Ohne Randentfernung wäre die Maske um über 30 px verschoben.
  - *Pipeline mit Attrappe:* Alle erkannten Figuren sind vollständig schwarz, und es gibt keine schwarzen
    Pixel weit weg von Personen, also keine verschobenen Masken. Das gilt mit Masken in Originalgröße und im
    Letterbox-Format, auch für 1000×563, 641×479 und Hochformat. Kleine Figuren findet nur die Kachelanalyse.
    Eine Figur über zwei Kachelgrenzen wird vollständig geschwärzt und einmal gezählt.
  - *Masken-Fallbacks:* verschobene, leere, fehlende Masken und Masken falscher Größe → ganze Box.
    Box-Modus, Vergrößerung, Mindestgröße.
  - *Fehlerbehandlung:* Modellfehler, NaN-Boxen, fehlendes Modell, fehlendes Paket, Kamera nicht
    erreichbar, beschädigtes Bild, zu dunkles Bild, Speicherfehler (`os.replace`), Kodierfehler und Absturz
    in der Maskenberechnung. In jedem Fall gilt: Exit-Code 1, das alte Bild bleibt byte-genau erhalten,
    keine Temp-Datei bleibt liegen, kein Rohbild wird gespeichert. Überlange Fehlermeldungen werden gekürzt.
  - *Rohbild-Schutz:* `save_atomic()` und `AnonymizedImage` lehnen Rohbilder ab.
  - *Parameterprüfung* (14 ungültige Fälle), Ordnermodus, `--out-width`, Sperrzonen, Archivkopie.
  - *Windows:* JSON-Dateien mit BOM werden gelesen, UTF-16 ergibt eine klare Meldung; der Bericht
    lässt sich auch auf einer eingeschränkten Konsole ausgeben.
  - *Evaluation:* IoU, TP/FP/FN/P/R/F1 an einem durchgerechneten Beispiel, Größengruppen,
    Pixel-Abdeckung, alle drei Annotationsformate inkl. Fehlerfällen.
  - *Benchmark:* Ende-zu-Ende mit 3 Konfigurationen. Gleiche Bildreihenfolge, 1. Durchlauf getrennt,
    Qualität nur über annotierte Bilder, CSV-Spalten konsistent. Ohne Annotationen gibt es keine
    Genauigkeitsangabe. Fehlerhafte Konfigurationen werden gemeldet.
  - *durchsehen.py:* Tastenbelegung (Windows, Linux, macOS), rote Markierung übersehener Personen,
    Anzeige von Fehlern, Blättern mit ersetzten Fensterfunktionen. Dabei wird nichts gespeichert.
  - *Ultralytics-Anbindung:* gegen ein nachgebautes `ultralytics`-Modul mit torch-ähnlichen Tensoren,
    inkl. Abschalten der Telemetrie.
- Kommandozeile: `--help`, `--selftest`, Lauf ohne installiertes Ultralytics (verständliche Meldung,
  Exit-Code 1, nichts gespeichert) und `--demo`.

**Nicht getestet**, weil Hardware oder Pakete fehlten:
- **echte YOLO-Inferenz** mit `yolo11n-seg.pt`/`yolo26n-seg.pt`. Die Anbindung folgt der
  Ultralytics-Dokumentation (`predict`, `boxes`, `masks.data`, `retina_masks`), wurde aber nicht mit der
  echten Bibliothek ausgeführt.
- **Raspberry Pi 4**: Laufzeiten, RAM, Temperatur. Auch die tatsächliche Dauer eines Zyklus ist offen.
- **echte Webcam**: Nur der Fall „Kamera nicht erreichbar“ ist getestet.
- das **echte Fenster** von `durchsehen.py`: In meiner Umgebung gibt es keinen Bildschirm.
- **Erkennungsqualität auf echten Baustellenbildern** – völlig offen. Das ist die wichtigste offene Frage.
- exportierte Modelle (NCNN/ONNX), Windows und macOS.

**Erster Schritt auf dem Pi:** `python main.py --selftest`. Danach ein Testbild mit sichtbaren Personen
verarbeiten und das Ergebnis **mit eigenen Augen** prüfen.

## 8. Grenzen und Hinweise
- **Geschwärzt wird nur, was erkannt wird.** Übersehene Personen bleiben sichtbar. Vor der Freigabe
  durch Schulleitung und Datenschutzbeauftragte/n deshalb viele Testbilder per Hand prüfen.
- Die vortrainierten Modelle kennen „Personen“ aus Alltagsfotos (COCO-Datensatz). Sehr kleine, verdeckte,
  gebückte oder ungewöhnlich gekleidete Personen werden schlechter erkannt. Wenn der Recall nicht reicht:
  - mehr oder größere Kacheln (`--tile-imgsz 960`)
  - kleinere `--conf`
  - größeres Modell
  - `--box`
  - langfristig Nachtrainieren mit eigenen annotierten Bildern
- Schwarz statt Verpixeln ist Absicht. Verpixelte Bereiche lassen Umrisse, Kleidung und Farben erkennen,
  Schwarz nicht.
- Die Helligkeitsgrenze ist eine einfache Heuristik und ersetzt keine Prüfung von Dämmerungsbildern.
- `main.py` schreibt nie Rohbilder. Das Löschen von Testbildern auf dem Pi liegt bei euch.

## 9. Fehlerbehebung

| Problem | Lösung |
|---|---|
| `ImportError: libGL.so.1` | `sudo apt install -y libgl1` |
| `externally-managed-environment` | virtuelle Umgebung verwenden (siehe Installation) |
| `Illegal instruction` beim Import von torch (Pi 4) | CPU-Variante installieren: `pip install --force-reinstall torch torchvision --index-url https://download.pytorch.org/whl/cpu` |
| Modell-Download schlägt fehl (Testnetz) | Modelle vorher mit Internet laden oder die `.pt`-Datei per USB kopieren und mit `--model pfad/datei.pt` angeben |
| Kamera nicht erreichbar | `ls /dev/video*`, `v4l2-ctl --list-devices`; Benutzer in Gruppe `video`? Andere Programme mit offener Kamera beenden |
| zu langsam | weniger Kacheln, kleinere `--tile-imgsz`, NCNN-Export (unten), schnellerer Pi |
| zu wenig Speicher | Swap vergrößern, weniger Kacheln, Raspberry Pi OS Lite |

**Optional, nicht getestet: NCNN-Export für mehr Geschwindigkeit.** NCNN ist laut Ultralytics das
schnellste Format auf dem Raspberry Pi.

```bash
yolo export model=yolo11n-seg.pt format=ncnn imgsz=640     # erzeugt den Ordner yolo11n-seg_ncnn_model/
python main.py --model yolo11n-seg_ncnn_model --imgsz 640 --tile-imgsz 640 --input testbild.jpg
```

Exportierte Modelle haben eine feste Eingabegröße. Setzt `--imgsz` und `--tile-imgsz` auf die
Exportgröße und vergleicht im Benchmark Geschwindigkeit **und** Recall mit dem `.pt`-Modell.
