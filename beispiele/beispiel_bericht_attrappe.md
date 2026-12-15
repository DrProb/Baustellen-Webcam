> **BEISPIELAUSGABE – KEINE MESSUNG FÜR EUER SYSTEM.** Dieser Bericht wurde in Claudes Testumgebung
> (x86-Server ohne PyTorch/Ultralytics) mit der **YOLO-Attrappe** auf **synthetischen** Bildern erzeugt
> (`python test_anonymisierung.py --demo demo_ausgabe/`). Er zeigt nur Aufbau und Inhalt der Auswertung.
> Laufzeiten, RAM und Qualitätswerte sagen **nichts** über YOLO oder den Raspberry Pi aus.

# Benchmark-Bericht Baustellen-Webcam

- Erstellt: 2026-12-01T12:10:08
- Gerät: – | CPU: Intel(R) Xeon(R) Processor @ 2.10GHz (2 Kerne) | RAM: 8024 MB
- Software: Python 3.13.18, ultralytics –, torch –, OpenCV 5.0.0, NumPy 2.5.3
- Temperatur: Start – °C, Ende – °C | Drosselung: – / –
- Testbilder: 3 (Fingerabdruck 8799dbcb8d8a6b42), davon annotiert: 2
- Durchläufe: 3 (der 1. wird getrennt ausgewiesen) | IoU-Schwelle: 0.5 | Größengruppen (Höhe in px): <32, 32-64, 64-128, >=128
- Import von ultralytics: – s (fällt bei jedem cron-Aufruf an)

## Laufzeit pro Bild (Sekunden)

| Konfiguration | Modell laden | Ø gesamt | Median | Min   | Max   | Std   | 1. Durchlauf Ø | erstes Bild (kalt) | Spitzen-RAM MB | Zyklus kalt | Zyklus warm | ≤ 120 s |
| ------------- | ------------ | -------- | ------ | ----- | ----- | ----- | -------------- | ------------------ | -------------- | ----------- | ----------- | ------- |
| ohne_kacheln  | 0.00         | 0.041    | 0.041  | 0.035 | 0.047 | 0.005 | 0.044          | 0.047              | 184            | 0.0         | 0.0         | ja      |
| kacheln_3x2   | 0.00         | 0.070    | 0.071  | 0.061 | 0.076 | 0.005 | 0.066          | 0.065              | 184            | 0.1         | 0.1         | ja      |
| box_2x2       | 0.00         | 0.062    | 0.060  | 0.058 | 0.067 | 0.004 | 0.057          | 0.067              | 184            | 0.1         | 0.1         | ja      |

### Phasen im Detail

**ohne_kacheln** – Modell=yolo11n-seg.pt, imgsz=640, Kacheln=1x1, conf=0.20, grow=6px, Modus=Maske  
Modell-Hash: – | RAM-Messung: pro Konfiguration

| Phase               | Ø     | Median | Min   | Max   | Std   | 1. Durchlauf Ø | 1. Durchlauf Max |
| ------------------- | ----- | ------ | ----- | ----- | ----- | -------------- | ---------------- |
| Bild laden / Kamera | 0.018 | 0.017  | 0.016 | 0.019 | 0.001 | 0.019          | 0.019            |
| Ganzbildanalyse     | 0.008 | 0.008  | 0.006 | 0.012 | 0.002 | 0.010          | 0.012            |
| Kachelanalyse       | 0.000 | 0.000  | 0.000 | 0.000 | 0.000 | 0.000          | 0.000            |
| Masken + Schwärzen  | 0.006 | 0.006  | 0.005 | 0.008 | 0.001 | 0.007          | 0.008            |
| Speichern           | 0.007 | 0.007  | 0.006 | 0.010 | 0.001 | 0.008          | 0.009            |
| Gesamt pro Bild     | 0.041 | 0.041  | 0.035 | 0.047 | 0.005 | 0.044          | 0.047            |

**kacheln_3x2** – Modell=yolo11n-seg.pt, imgsz=640, Kacheln=3x2 (tile-imgsz=640, Überlappung=0.20), conf=0.20, grow=6px, Modus=Maske  
Modell-Hash: – | RAM-Messung: pro Konfiguration

| Phase               | Ø     | Median | Min   | Max   | Std   | 1. Durchlauf Ø | 1. Durchlauf Max |
| ------------------- | ----- | ------ | ----- | ----- | ----- | -------------- | ---------------- |
| Bild laden / Kamera | 0.018 | 0.018  | 0.016 | 0.019 | 0.001 | 0.017          | 0.018            |
| Ganzbildanalyse     | 0.009 | 0.008  | 0.007 | 0.012 | 0.002 | 0.009          | 0.011            |
| Kachelanalyse       | 0.027 | 0.028  | 0.023 | 0.029 | 0.002 | 0.025          | 0.028            |
| Masken + Schwärzen  | 0.007 | 0.006  | 0.005 | 0.009 | 0.002 | 0.006          | 0.007            |
| Speichern           | 0.008 | 0.008  | 0.006 | 0.009 | 0.001 | 0.007          | 0.008            |
| Gesamt pro Bild     | 0.070 | 0.071  | 0.061 | 0.076 | 0.005 | 0.066          | 0.068            |

**box_2x2** – Modell=yolo11n-seg.pt, imgsz=640, Kacheln=2x2 (tile-imgsz=640, Überlappung=0.20), conf=0.20, grow=6px, Modus=Box  
Modell-Hash: – | RAM-Messung: pro Konfiguration

| Phase               | Ø     | Median | Min   | Max   | Std   | 1. Durchlauf Ø | 1. Durchlauf Max |
| ------------------- | ----- | ------ | ----- | ----- | ----- | -------------- | ---------------- |
| Bild laden / Kamera | 0.018 | 0.018  | 0.018 | 0.019 | 0.000 | 0.019          | 0.020            |
| Ganzbildanalyse     | 0.009 | 0.008  | 0.008 | 0.012 | 0.002 | 0.008          | 0.012            |
| Kachelanalyse       | 0.018 | 0.018  | 0.017 | 0.019 | 0.001 | 0.016          | 0.019            |
| Masken + Schwärzen  | 0.006 | 0.005  | 0.005 | 0.008 | 0.001 | 0.005          | 0.007            |
| Speichern           | 0.008 | 0.008  | 0.007 | 0.008 | 0.000 | 0.007          | 0.007            |
| Gesamt pro Bild     | 0.062 | 0.060  | 0.058 | 0.067 | 0.004 | 0.057          | 0.067            |

## Erkannte Personen (KEIN Qualitätsmaß)

| Konfiguration | Personen Ø/Bild | Einzelfunde Ø/Bild | Box statt Maske | geschwärzt Ø | zu dunkel | Ergebnis stabil |
| ------------- | --------------- | ------------------ | --------------- | ------------ | --------- | --------------- |
| ohne_kacheln  | 2.00            | 2.00               | 1               | 1.46 %       | 0         | ja              |
| kacheln_3x2   | 3.00            | 6.33               | 7               | 1.52 %       | 0         | ja              |
| box_2x2       | 3.00            | 6.00               | 0               | 2.35 %       | 0         | ja              |

Mehr erkannte Personen bedeuten nicht automatisch eine bessere Erkennung – es können auch Fehlalarme sein. Aussagen zur Qualität sind nur mit annotierten Testbildern möglich.

## Erkennungsqualität

| Konfiguration | Bilder | Personen | TP | FP | FN | Precision | Recall | F1     |
| ------------- | ------ | -------- | -- | -- | -- | --------- | ------ | ------ |
| ohne_kacheln  | 2      | 9        | 5  | 0  | 4  | 100.0 %   | 55.6 % | 71.4 % |
| kacheln_3x2   | 2      | 9        | 8  | 0  | 1  | 100.0 %   | 88.9 % | 94.1 % |
| box_2x2       | 2      | 9        | 8  | 0  | 1  | 100.0 %   | 88.9 % | 94.1 % |

### Recall nach Personengröße (Höhe im Originalbild)

| Konfiguration | <32 px       | 32-64 px      | 64-128 px     | >=128 px      |
| ------------- | ------------ | ------------- | ------------- | ------------- |
| ohne_kacheln  | 0.0 % (0/4)  | 100.0 % (1/1) | 100.0 % (2/2) | 100.0 % (2/2) |
| kacheln_3x2   | 75.0 % (3/4) | 100.0 % (1/1) | 100.0 % (2/2) | 100.0 % (2/2) |
| box_2x2       | 75.0 % (3/4) | 100.0 % (1/1) | 100.0 % (2/2) | 100.0 % (2/2) |

### Maskenbewertung (nur Bilder, in denen alle Personen als Polygon annotiert sind)

| Konfiguration | Bilder | Masken-TP | FP | FN | Masken-Recall | Pixel-Abdeckung | vollständig geschwärzt | min. Abdeckung |
| ------------- | ------ | --------- | -- | -- | ------------- | --------------- | ---------------------- | -------------- |
| ohne_kacheln  | 1      | 4         | 0  | 3  | 57.1 %        | 99.3 %          | 57.1 % (4/7)           | 0.0 %          |
| kacheln_3x2   | 1      | 6         | 0  | 1  | 85.7 %        | 99.9 %          | 85.7 % (6/7)           | 0.0 %          |
| box_2x2       | 1      | 5         | 1  | 2  | 71.4 %        | 99.9 %          | 85.7 % (6/7)           | 0.0 %          |

## Erläuterungen

- Alle Zeiten in Sekunden pro Bild. „Ø/Median/Min/Max/Std“ beziehen sich auf die Durchläufe 2 bis N; der 1. Durchlauf (Initialisierung, Aufwärmen) steht getrennt daneben.
- „Modell laden“ ist nicht in den Bildzeiten enthalten. Das Modell wird pro Konfiguration genau einmal geladen.
- „Zyklus kalt“ = Import von ultralytics + Modell laden + erstes Bild. So lange dauert ungefähr ein cron-Aufruf von main.py (zzgl. Python-Start und – bei Testbildern – Kamerazugriff). Genau messen: `time python main.py --camera 0 --out test.jpg`.
- „Zyklus warm“ = langsamstes Bild, wenn das Modell bereits geladen und aufgewärmt ist.
- „Spitzen-RAM“ = höchster Speicherverbrauch des gesamten Prozesses (inkl. Python und PyTorch).
- Recall = Anteil der annotierten Personen, die gefunden wurden. Für den Datenschutz die wichtigste Zahl: Jede nicht gefundene Person wäre ungeschwärzt. Precision = Anteil der Funde, die echte Personen sind (Fehlalarme kosten nur zusätzliche schwarze Fläche).
- Eine Person kann als gefunden (TP) zählen und trotzdem nicht vollständig geschwärzt sein. Das zeigt nur die Maskenbewertung (Polygon-Annotationen): „vollständig geschwärzt“ heißt, mindestens 95 Prozent ihrer Pixel sind schwarz. Die Pixel-Abdeckung insgesamt wird von großen Personen dominiert – entscheidend ist der Anteil vollständig geschwärzter Personen.
- Im Box-Modus ist die Masken-IoU naturgemäß niedriger (Rechteck statt Umriss); dort zählen Pixel-Abdeckung und „vollständig geschwärzt“.
- Alle Qualitätswerte gelten nur für die verwendeten Testbilder. Wenige oder einseitige Testbilder (z. B. nur Sonnenschein) erlauben keine allgemeine Aussage.
- Die anonymisierten Bilder unter bilder/ können ungeschwärzte (übersehene) Personen enthalten: nur intern verwenden, nicht veröffentlichen.
