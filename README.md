# Zarathustra Feature Space Lab

Ein kleines, lokal laufendes Labor: Ein Mini-LLM wird auf Nietzsches
*Also sprach Zarathustra* trainiert. Danach werden die Aktivierungen pro Layer
und pro Aktivierungstyp extrahiert, in Grid-/Voronoi-Cluster einsortiert und als
Novelty-/Unsicherheitsmaß visualisiert.

Die GUI ist eine offline laufende HTML/JS-Seite, die von einem Python-Server
ausgeliefert wird. Formeln werden mit [Temml](https://temml.org/) direkt im
Browser gerendert. Das Skript startet sich mit `uv` selbst neu, sodass du es
einfach mit `python3` ausführen kannst.

## Was das Tool kann

- Mini-GPT mit wenigen Layern, Byte-Level-BPE und kleinem Vokabular.
- **Zweistufiges, getrennt gestartetes Training:**
  1. **Pre-Training** lernt auf dem Zarathustra-Text selbst (Next-Token).
  2. **Post-Training** trainiert separat auf 20.000 Fragen & Antworten aus
     zufälligen Absätzen (inkl. Tippfehler/Noise). Der Loss zählt nur auf den
     Antwort-Tokens (Answer-Only-Masking, Frage-Tokens werden ignoriert).
     Beide Stufen müssen manuell gestartet werden und haben eigene Loss-Plots,
     Checkpoints, Autosaves und Run-Historie.
- **Geführter Workflow auf der Startseite:** 1 Daten → 2 Pre-Training →
  3 Post-Training → 4 Analyse auf allen Daten → 5 Fragen, mit klaren Status-
  Badges und passenden Buttons je Schritt.
- **Run-Historie & Vergleich:** jeder Pre-/Post-/Analyse-Lauf wird mit Loss,
  Perplexity, Dauer, Batch, Parametern sowie QA-Token-Accuracy, Exact-Match und
  QA-Perplexity protokolliert (inkl. Aufschlüsselung nach Fragetyp und
  clean/noisy); im Training-Tab lassen sich zwei Runs vergleichen.
- **Sauberes QA-Training:** Stage 2 nutzt Beispiel-Batching mit Padding und
  Answer-Only-Maske (keine zufälligen Fenster ohne Antwort-Tokens), Epochen-
  Sampler und deterministische Val-Auswertung.
- **Val-/Train-basierte Trainingssteuerung:** Konvergenz-Stopp mit
  `convergence_patience = 4`; weitertrainiert, solange Val-Loss **oder**
  Train-Loss sich signifikant verbessert (getrennte Schwellen
  `min_improvement_*` für Val und `min_train_improvement_*` für Train). Stärkere Regularisierung (`dropout 0.25`, `weight_decay 0.08`,
  `label_smoothing 0.08`).
- **Weiter trainieren (+N Steps):** Im Autosave-Dialog können zusätzliche Steps
  angegeben werden; Modell, Optimizer, RNG, Sampler, LR-Zustand und Loss-Kurve
  werden exakt fortgesetzt. `max_steps`/`qa_max_steps` blockieren das nicht mehr.
- **QA-Browser, Presets, Import/Export:** Suche/Filter im QA-Datensatz mit
  Quellabsatz, Config-Presets (Schnell/CPU/GPU/Qualität) sowie Config-Export
  und -Import im Pipeline-Tab.
- **Analyse-Cache:** Aktivierungen, Stats, Cluster, Metriken und Voronoi werden
  per Fingerprint gecacht und bei unverändertem Modell/Config wiederverwendet.
- **Netzwerk-Schutz:** optionaler `server.auth_token`; wenn gesetzt, sind alle
  `/api/*`-Endpunkte token-geschützt (`X-Auth-Token` oder `?token=...`).
- **Ehrliche QA-Evals:** Paragraph-disjunkter Train/Val/Test-Split
  (`qa_test_fraction`), Test-Metriken nur am Ende, Aufschlüsselung nach
  Fragetyp/Stil sowie freie Greedy-Generierung (Exact, Token-F1, Grounding,
  Antwortlänge).
- **Exaktes Batching:** Attention-Maske für Padding, antwort-erhaltende
  Kontextkürzung, optionales QA-Kurriculum.
- **GPU-Robustheit:** automatische OOM-Recovery (Batch halbieren + Retry),
  RAM-/VRAM-Batchplanung, `nvidia-smi` mit Server-Cache.
- **Autosave-Rotation & Status:** `autosave_keep` Versionen, Status
  (`running`/`finished`/`stopped`), +N-Steps-Fortsetzung und getrennter
  Warmstart aus geladenem Modell mit neuer Config.
- **Trainingsplan-Vorschau & nächster Schritt:** Startseite zeigt den
  empfohlenen nächsten Schritt; Pipeline zeigt Schritte, Batch, Tokens/Step,
  Epochen-Schätzung. Runs lassen sich als ZIP exportieren/importieren.
- **Mehrwerks-Korpus:** Neben *Also sprach Zarathustra* werden sechs weitere
  gemeinfreie Nietzsche-Werke von Project Gutenberg automatisch geladen und
  mit-trainiert: *Jenseits von Gut und Böse*, *Götzen-Dämmerung*, *Ecce homo*,
  *Menschliches, Allzumenschliches*, *Die Geburt der Tragödie* und *Der Wille
  zur Macht* (zusammen ~2,8 Mio. Zeichen, ~7.000 Absätze). Alle Texte werden
  zu einem Korpus kombiniert (`data/nietzsche_all.txt`); QA-Fragen werden aus
  allen Werken erzeugt.
- Aktivierungen pro Layer:
  - Residualstream (Embedding + nach jedem Block)
  - Attention-Ausgabe
  - MLP-Ausgabe (Hidden oder Output)
  - Next-Token-Logits
- Grid-/Voronoi-Cluster in vier Modi:
  - `full`: wörtliches Grid im vollen Aktivierungsraum (Default, bewusst mit
    Warndung wegen Cluster-Explosion)
  - `pca`: Grid auf den Top-k-PCA-Achsen
  - `pq`: Product Quantization über Block-Codebooks
  - `kmeans`: k-Means mit exakt `k` Clustern
- Grid-Sweep: zeigt, wie viele Cluster bei welchem `n_bins` entstehen.
- Per-Dimension-Statistik: min, max, mean, std, Quantile, genutzte Bin-Ranges.
- Novelty-Metriken:
  - Coverage der getroffenen Zelle
  - Zell-Distanz-Perzentil
  - kNN-Distanz-Perzentil
  - globale Distanz-Perzentil
  - Anteil Dimensionen außerhalb des Trainingsbereichs
  - Composite-Score (Gewichte konfigurierbar)
- **Kein Auto-Training:** Die App startet im Idle-Zustand; Training beginnt erst
  über „Training starten“ oder `--train`.
- **Stoppen:** Training und laufende Live-Builds lassen sich kooperativ beenden.
  Der aktuelle Schritt wird noch abgeschlossen, der Checkpoint bleibt erhalten.
- **Hyperparameter-Formular** mit Validierung: Layer, Heads, `d_model`, `d_ff`,
  Kontext, Training, Aktivierungen, Cluster, Metriken und Live-Parameter.
  Ungültige Kombinationen (z. B. Heads, die `d_model` nicht teilen) werden
  verhindert und erklärt.
- **Live-Feature-Space:** Cluster-Zählungen und Novelty-Scores schon während des
  Trainings, auf Stichprobe oder auf allen Daten.
- **Modellbibliothek:** Checkpoints speichern und laden; Laden startet
  automatisch einen Live-Feature-Space für das geladene Modell.
- **Alle Layer auf einen Blick:** Layer-Übersicht, Cluster-Zählung pro Cluster
  und All-Layer-Tabellen für jedes ausgewählte Token mit Cluster-ID,
  Zellbelegung, Distanz und Score.
- **Modell-Summary:** Parameter gesamt/trainierbar, Aufschlüsselung pro Block
  und Modul, Modell-/AdamW-Speicher, Kontext, Vokabular, Weight Tying, grobe
  Forward-FLOPs pro Token und KV-Cache-Größe — auch live für den aktuellen
  Formular-Entwurf, ohne Training.
- **Voronoi-Feature-Space:** Alle Trainingspunkte der gewählten Spaces
  (Default: Residualstrom und FFN/MLP) sind exakte Seeds. Für jeden Token wird
  der nächste echte Trainingspunkt, die lokale Coverage-Ball-Distanz und das
  Seed-Token berechnet. Zusätzlich gibt es pro Layer grobe k-Means-Regionen für
  Belegung, Hit/Unhit und Dichte.
- **Lokale Coverage + Halluzinationsrisiko:** Pro Prompt/Generierung/Gesamt
  werden exakte Coverage, Coarse-Coverage, Gap-Ratio, getroffene Regionen,
  Zellanteil, Seed-Distanz und das kombinierte Halluzinationsrisiko angezeigt.
  Die Modell-Likelihood ist ein separater Risiko-Term; bei exaktem
  Trainingskontext zählt für den Prompt nur die Feature-Coverage.
- **Trainingskontext-Alignment:** Wird ein Prompt in der exakten
  Trainings-Tokensequenz gefunden, werden seine gespeicherten
  Trainings-Aktivierungen und der damalige Kontext verwendet. So wird
  Trainierungstext nicht wegen eines anderen Prompt-Kontexts fälschlich als
  ungedeckt markiert.
- **3D-Explainer:** Eine wortlose, interaktive 3D-Bubble-Animation mit 50
  fiktiven Kernen, transparenter Tiefe, Frequenzfarbe und Seeds.
- GUI:
  - Pipeline-Fortschritt und Logs
  - actionable Readiness-Meldungen (Titel, Grund, nächste Aktion)
  - Daten-/Tokenizer-Ansicht
  - eigener Modell-Tab mit Summary des geladenen Checkpoints, Block-/Modul-Tabelle und aktiven Feature-Spaces
  - Loss-Kurven
  - PCA-Tab über alle Layer gleichzeitig: pro Layer eine PCA-Karte mit Voronoi-Regionen, Token-Punkten und Generator-Trajektorie
  - Token-Klick markiert dasselbe Token in allen Layern und zeigt die nächsten Voronoi-Regionen ringsum
  - Voronoi-Tab mit exakter Punkt-Voronoi + k-Means-Regionen
  - PCA-Scatter mit Dichte, Voronoi, Seeds und Generator-Trajektorie
  - Hit/Unhit-Heatmap pro Layer und Regionen-Tabelle
  - reale 2D-Dimensionsschnitte mit Live-Update
  - Cluster-Belegung, Sweep-Kurve, Dimensionsstatistik
  - Token-Inspector mit eingesetzten Zahlen und Temml-Formeln
  - Generator: Prompt analysieren oder Token für Token vervollständigen
  - Score-Heatmap, All-Layer-Tabelle und Voronoi-Trace pro Layer

## Schnellstart

```bash
python3 zarathustra.py
```

Beim Start passiert Folgendes:

1. Das Skript erkennt, dass es nicht unter `uv` läuft, und startet sich mit
   `uv run --python 3.12` neu.
2. `uv` installiert die Inline-Abhängigkeiten (`torch`, `numpy`, `tokenizers`)
   in einer isolierten, gecachten Umgebung.
3. Die GUI ist im Netzwerk unter `http://<IP>:8765/` bzw. lokal unter
   `http://127.0.0.1:8765/` erreichbar (Bind `0.0.0.0`); beim Start werden
   lokale, LAN- und öffentliche IP angezeigt. In SSH-/Headless-Sitzungen
   (oder ohne X11/Wayland) wird kein Browser automatisch geöffnet.
4. **Es wird nicht automatisch trainiert.** Die App lädt passende vorhandene
   Artefakte oder bleibt im Idle-Zustand.
5. Du stellst die Hyperparameter ein und klickst im Pipeline-Tab auf
   **„Training starten“**. Erst dann beginnt das Training.

Alternativ startest du das Training direkt per CLI:

```bash
python3 zarathustra.py --train
```

Der erste Lauf dauert je nach CPU einige Minuten; unter hoher Systemlast kann
es deutlich länger dauern. Das Modell ist absichtlich klein; es soll den
Feature-Space zeigen, kein perfektes Sprachmodell sein. Wenn du zuerst nur die
Pipeline testen willst, nimm `--quick --train`.

Während des Trainings:

- Live-Loss-Kurve im Pipeline-Tab.
- Nach Step 1 wird ein Early-Checkpoint geladen; der Generator funktioniert
  sofort (anfangs mit Nonsens).
- Nach jedem Checkpoint startet ein **Live-Feature-Space** auf einer
  Token-Stichprobe. Die GUI zeigt dann schon Cluster-Zählungen und
  Feature-Space-Scores, während das Training weiterläuft.
- Der Button **„Auf allen Daten berechnen“** zählt die Cluster für den
  kompletten Korpus mit dem aktuellen Checkpoint.
- Volle Scores (alle Trainingsdaten, alle Layer) kommen automatisch nach
  Training, Aktivierungen, Statistik, Clustern und Metriken.

Schneller Smoke-Test:

```bash
python3 zarathustra.py --quick --train --no-browser
```

Nur Pipeline, ohne Server:

```bash
python3 zarathustra.py --no-server --quick --train
```

Vorhandene Artefakte laden, ohne neu zu trainieren:

```bash
python3 zarathustra.py --no-train
```

Idle starten, ohne Training (dann in der GUI „Training starten“):

```bash
python3 zarathustra.py
```

Neu trainieren:

```bash
python3 zarathustra.py --retrain
```

## Fragen an das Modell (Stufe 2)

Der QA-Datensatz liegt unter `data/qa.jsonl` und enthält 20.000 eindeutige
Frage/Antwort-Paare aus zufällig gewählten Absätzen. Er wird beim ersten
Lauf automatisch erzeugt, falls er fehlt. Manuell neu erzeugen:

```bash
python3 generate_qa.py --count 20000 --seed 42
```

Die Fragen werden aus verschiedenen Blickwinkeln an zufällige Absätze gestellt:
zu Schlüsselbegriffen, Satzergänzungen, wörtlichen Textstellen, vorherigen und
nächsten Sätzen sowie Absatzanfang und -ende. Etwa die Hälfte der Fragen ist
absichtlich verrauscht wie echte Nutzereingaben (Tippfehler, fehlende oder
doppelte Fragezeichen, Kleinschreibung, Füllwörter, Umlaut-Schreibweisen).
Die Antworten sind kurze, belegte Sätze aus dem Quellabsatz. Im Training sieht
das Modell jedes Paar als:

```text
Frage: <Frage>
Antwort: <Antwort>
```

Training getrennt starten:

```bash
python3 zarathustra.py --pretrain --no-server   # nur Stufe 1 (Text)
python3 zarathustra.py --posttrain --no-server  # nur Stufe 2 (Fragen), nutzt Stufe 1
```

Fragen stellen:

```bash
python3 zarathustra.py --ask "Was sagt der Text über Zarathustra?"
python3 zarathustra.py --ask          # interaktiv
```

In der GUI gibt es dafür den eigenen Tab **„Fragen“** (direkt neben *Pipeline*)
mit Fragefeld, Antwortausgabe und klickbaren Beispielfragen aus dem Datensatz;
per HTTP ist es `POST /api/ask` mit `{"question": "..."}`.

Die beiden Stufen speichern ihre Checkpoints getrennt als
`model_stage1_best.pt` / `model_stage2_best.pt`; das aktive Modell
(`model_best.pt` bzw. `model_last.pt`) ist am Ende Stufe 2. Die QA-Historie
steht in `qa_training_history.json`. Die Startseite zeigt beide Loss-Plots und
je einen eigenen Start-Button für Pre- und Post-Training.

## Autosave & Weitertrainieren

Mit `train.autosave = true` (Default) speichert das Training automatisch einen
vollständigen Wiederherstellungsstand unter `runs/<run>/autosave_pretrain.*`
bzw. `autosave_posttrain.*` (Intervall `train.autosave_interval`, plus bei
jedem Eval und am Ende):

- Modellgewichte, Optimizer-Zustand (AdamW-Momente)
- Trainingsschritt, Loss-/Val-Historie und Loss-Kurve (`running_loss`)
- adaptive LR inkl. `loss_ema`, `loss_slope_ema`, Stagnation/Cooldown
- RNG-Zustände (Torch, NumPy, Python) und Batch-Generator-Zustand
- Config-/Tokenizer-/QA-Fingerprints und Stage-Metadaten

Beim nächsten Start der GUI erscheint automatisch ein Dialog mit Stage, Step,
Val-Loss und Zeitpunkt. Dort kann man **wiederherstellen & weiter trainieren**
(exakt ab dem gespeicherten Schritt), **nur das Modell laden** oder den
Autosave **verwerfen**. Der Autosave wird auch während des Trainings
aktualisiert, sodass die Loss-Kurve nach einem Neustart erhalten bleibt.

## Tests

```bash
python -m unittest discover -s tests -v
```

Die Tests prüfen Config-Defaults, QA-Dataset/Masken, Answer-Only-Training,
Autosave/Resume mit +N Steps und QA-Eval-Metriken.

## Voraussetzungen

- Python 3.11 oder 3.12 (das Bootstrap nutzt `uv` mit Python 3.12)
- `uv` (https://docs.astral.sh/uv/)
- Internet beim ersten Lauf für Abhängigkeiten und den Gutenberg-Text
- Optional: CUDA/MPS für schnelleres Training; sonst CPU

Falls `uv` fehlt:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Wenn du bereits eine passende Python-Umgebung hast:

```bash
ZARA_NO_BOOTSTRAP=1 python3 zarathustra.py
```

Dann müssen `torch`, `numpy` und `tokenizers` bereits installiert sein.

## CLI-Optionen

| Option | Bedeutung |
|---|---|
| `--config PFAD` | JSON-Config laden |
| `--run-dir PFAD` | Artefaktverzeichnis (Default `runs/default`) |
| `--host`, `--port` | Server-Adresse (Default `0.0.0.0:8765`, im Netzwerk erreichbar) |
| `--no-browser` | Browser nicht öffnen |
| `--no-server` | Nur Pipeline ausführen |
| `--train` | Training direkt beim Start beginnen |
| `--no-train` | Nur vorhandene Artefakte laden, nicht trainieren |
| `--retrain` | Modell neu trainieren (impliziert `--train`) |
| `--refresh-data` | Text erneut herunterladen/bereinigen |
| `--quick` | Kleiner Smoke-Test-Modus (startet allein kein Training) |
| `--max-chars N` | Text auf N Zeichen begrenzen (`0` = alles) |
| `--val-fraction F` | Holdout-Anteil, z.B. `0.08` |
| `--split-mode M` | `contiguous`, `random` oder `none` |
| `--steps N` | Trainingsschritte |
| `--batch-size N` | Trainings-Batchsize |
| `--device D` | `auto`, `cpu`, `cuda`, `mps` |
| `--context-length N` | Kontextfenster |
| `--d-model N` | Modellbreite |
| `--n-layers N` | Anzahl Transformer-Blöcke |
| `--n-heads N` | Attention-Heads |
| `--vocab-size N` | BPE-Vokabular |
| `--n-bins N` | Grid-Bins / Modus-Parameter |
| `--grid-mode M` | `full`, `pca`, `pq`, `kmeans` |
| `--spaces LISTE` | z.B. `residual,attention,mlp,logits` |
| `--print-config` | aufgelöste Config ausgeben |

Beispiel:

```bash
python3 zarathustra.py \
  --run-dir runs/zarathustra \
  --max-chars 0 \
  --steps 800 \
  --val-fraction 0.08 \
  --grid-mode pca \
  --n-bins 6
```

## Pipeline

Die Pipeline hat diese Stages:

1. **Daten**: Download, Gutenberg-Header entfernen, Paragraphen splitten,
   Train/Val aufteilen.
2. **Tokenizer**: Byte-Level-BPE, trainiert auf den Train-Paragraphen.
3. **Training**: getrennt und manuell — Pre-Training auf dem Text, danach
   optional Post-Training auf 20.000 Fragen/Antworten; jeweils
   Next-Token-Cross-Entropy, AdamW, Cosine-Schedule, Early Stopping und
   Best-Checkpoint.
4. **Aktivierungen**: Fensterweise Extraktion pro Layer und Space, als
   `float16`-Memmap gespeichert.
5. **Statistik**: per-Dimension min/max/mean/std/Quantile, PCA, globale
   Distanzverteilung, kNN-Kalibrierung.
6. **Cluster** *(manuell über „Analyse auf allen Daten“)*: Grid/Voronoi/k-Means
   für jeden Space/Layer.
7. **Metriken** *(manuell)*: Novelty-Scores für Training und Holdout.
8. **Voronoi** *(manuell)*: Exakte Punkt-Seeds für alle Trainingspunkte der in
   `voronoi.spaces` gewählten Spaces (Default: `residual`, `mlp`) plus grobe
   k-Means-Regionen pro Layer, inkl. Occupancy und Distanzverteilung.
9. **Bereit**: Nach dem manuellen Analyse-Lauf sind GUI, Generator und
   Voronoi-Analyse vollständig geladen.

Jeder Schritt wird im Pipeline-Tab live angezeigt. Logs stehen in
`runs/default/pipeline.log`.

## Daten und Holdout

Der Text wird aus mehreren Project-Gutenberg-Spiegeln geladen, weil
`www.gutenberg.org` zeitweise wegen Wartung nicht erreichbar sein kann. Die
relevanten URLs stehen in `config.example.json` unter `data.urls`.

- Das Inhaltsverzeichnis wird vor dem Training entfernt, damit kleine Modelle
  nicht die „Von der …“-TOC-Zeilen statt Prosa lernen.
- **Spotlight-Satz:** Der Satz `Der Mensch ist ein Seil,` wird standardmäßig
  50× an die Trainingssequenz angehängt (`data.spotlight_text`,
  `data.spotlight_repeats`). Das stellt sicher, dass das Default-Modell den
  Beispielsatz vervollständigen kann. Die Feature-Space-Aktivierungen werden
  weiterhin auf dem Originaltext berechnet, nicht auf den Wiederholungen.
- Standard-Holdout: 8% der Paragraphen, zufällig über das Buch verteilt
  (`split_mode = "random"`), damit Val-Loss und Train-Loss vergleichbar bleiben.
- `split_mode = "contiguous"` hält den Schluss des Buchs zurück.
- `split_mode = "none"` trainiert alles; dann gibt es keine Holdout-Kalibrierung.
- Der Tokenizer wird nur auf den Train-Paragraphen trainiert, damit das
  Holdout nicht über das Vokabular beeinflusst wird.
- Der Holdout wird nie trainiert, aber seine Aktivierungen werden mit demselben
  Modell berechnet. Er dient als „bekannt vs. unbekannt“-Referenz.

Wichtig: Bei `contiguous` ist der Holdout der Schluss des Buchs. Das ist
absichtlich konservativ, kann aber thematisch anders sein als der Anfang.


### GPU automatisch nutzen

`train.device = "auto"` prüft CUDA mit einem echten Mini-Tensor-Test und wählt
bei verfügbarer GPU automatisch `cuda` (Fallback: MPS/CPU). Auf CUDA werden
automatisch `bfloat16` (falls unterstützt) oder `float16`-Autocast, TF32 und
`cudnn.benchmark` aktiviert. Die Auto-Batch-Größe nutzt bei GPU den freien
VRAM als Budget und zielt mit `train.gpu_memory_fraction = 0.8` auf ca. 80 %
des verfügbaren GPU-Speichers (gedeckelt durch `train.batch_size_max`). Die
Startseite zeigt GPU-Name, VRAM-Budget und Batch-Größe; ohne GPU läuft alles
mit der RAM-basierten Planung auf CPU weiter.

### Automatische Batch-Größe aus RAM

Mit `train.auto_batch_size = true` (Default) wird die Batch-Größe vor jedem
Training aus dem verfügbaren physischen RAM berechnet: maximal
`train.batch_ram_fraction` (Default 70 %) des Gesamt-RAM, abzüglich Prozess-RSS
und genutztem Swap; Swap zählt nicht als nutzbarer Speicher. Die Schätzung
berücksichtigt Modell- und AdamW-Zustände sowie Aktivierungen pro Sequenz mit
Sicherheitsfaktor und begrenzt auf `train.batch_size_max`. Die Startseite zeigt
die wirksame Batch-Größe und das RAM-Budget; Details im Tooltip und im
Pipeline-Status. `train.batch_size` dient als Fallback bzw. bei deaktivierter
Automatik als fester Wert.

## Modell und Tokenizer

Default (CPU-tauglich, aber auf Memorieren des Beispielsatzes ausgelegt):

- 4 Transformer-Blöcke
- `d_model = 128`, 4 Heads, `d_ff = 512`
- Kontext 160 Tokens
- BPE-Vokabular 2048
- Batch 24, 3500 Schritte, AdamW, Cosine-Schedule
- Start-Lernrate `3e-3` mit **adaptiver LR**: Nach kurzem Warmup wird die LR
  nicht nach Steps heruntergefahren, sondern anhand der aktuellen
  Loss-Ableitung (EMA-Slope) reduziert, wenn der Loss stagniert
  (`adaptive_lr`, `lr_decay`, `lr_patience`, `lr_stagnation_threshold`).
  Weight Decay `0.03` regularisiert gegen Overfitting
- `dropout = 0.15` in Attention, MLP und Residualverbindungen
- `num_threads = 2` (auf 2-Kern-CPUs oft schneller als 4 Threads)
- `patience = 0` (kein vorzeitiges Early Stopping)
- Aktives Checkpoint: `best` (das Modell mit dem besten Val-Loss; `last` ist
  weiter über die Modellbibliothek ladbar)
- **Live-Feature-Space standardmäßig aus** (`live.enabled = false`):
  Aktivierungen, Cluster, Metriken und Voronoi werden weder nach jedem
  Trainings-Checkpoint noch automatisch nach dem Training berechnet. Nach dem
  Training erscheint der Status „Analyse ausstehend“ und der Button
  **„Analyse auf allen Daten“** (Startseite + Pipeline-Tab) geht den kompletten
  Trainingskorpus einmal durch und baut Statistik, Cluster, Metriken und
  Voronoi. Ist die Analyse schon berechnet, zeigt der Button das an und bleibt
  deaktiviert.
- Val-Anteil 8%

Diese Defaults sind bewusst größer als der frühere Mini-Smoke-Test. Ziel ist,
dass das Modell den Beispielsatz

> „Der Mensch ist ein Seil, geknüpft zwischen Tier und Übermensch …“

aus dem Training reproduzieren kann. Auf einer CPU kann der erste volle Lauf
lange dauern (je nach Last und Kernen deutlich über 30 Minuten). Du kannst ihn
jederzeit über **„Stoppen“** beenden. Der letzte/beste Checkpoint bleibt
erhalten.

Für schnelle Experimente nimm `--quick --train`. Für bessere Texte erhöhe
`model.d_model`, `model.n_layers`, `train.max_steps` und ggf.
`model.context_length`.

Die Byte-Level-BPE kann einzelne Tokens mitten in einem UTF-8-Zeichen haben.
Die GUI zeigt deshalb pro Token ggf. eine leere Zelle und den vollständigen
Text separat. Die Generierung filtert Tokens so, dass die erzeugte Bytefolge
gültiges UTF-8 ergibt.

## Feature-Spaces

Für jeden Layer werden standardmäßig vier Typen gespeichert:

| Space | Was | Dimension |
|---|---|---|
| `residual` | Embedding (L0) und Residualstream nach jedem Block | `d_model` |
| `attention` | Ausgabe des Attention-Moduls vor dem Residual-Add | `d_model` |
| `mlp` | Hidden-Aktivierung nach GELU (oder Output) | `d_ff` bzw. `d_model` |
| `logits` | Next-Token-Logits des letzten Blocks | `vocab_size` |

Die Aktivierungen werden in überlappenden Fenstern mit relativen Positionen
berechnet. Jeder Token wird genau einmal „besessen“; Token am Rand eines
Fensters haben weniger Kontext. Das ist ein bewusster Kompromiss zwischen
Genauigkeit und Rechenzeit.

## Hyperparameter-Formular

Im Pipeline-Tab gibt es ein Formular mit allen wesentlichen Hyperparametern:

- Daten: Val-Anteil, Split-Modus, Max-Zeichen, Seeds
- Tokenizer: Vokabular, Min-Frequenz
- Modell: Layer, `d_model`, Heads, `d_ff`, Kontextlänge, Dropout, Weight Tying
- Training: Device, Batch, Steps, Eval-Intervall, LR, Weight Decay, Warmup,
  Grad-Clipping, Patience, Threads
- Aktivierungen: Spaces, MLP-Modus, Overlap, kNN-Parameter, Stichproben
- Clustering: Modus, `n_bins`, PCA/PQ/k-Means-Parameter, Bin-Quantile,
  Sweep-Liste, Seeds
- Metriken: alle Gewichte und Distanzräume
- Live-Feature-Space: aktiv, Stichprobengröße, Auto-Intervall, Builds behalten

Die Validierung passiert doppelt: im Browser und auf dem Server. Ungültige
Kombinationen werden verhindert oder klar gemeldet. Insbesondere:

- `n_heads` ist ein Dropdown der Teiler von `d_model`.
- `d_ff` wird auf mindestens `d_model` begrenzt.
- `q_low < q_high`, nicht-negative Gewichte, positive Steps/Batches usw.
- Der Server validiert noch einmal mit derselben Logik.

„Config prüfen“ validiert ohne Training. „Config speichern“ speichert nur.
„Training starten“ speichert die Config und startet den Lauf. Die JSON-Ansicht
bleibt als Experten-Fallback erhalten.

## Live-Feature-Space

Der Live-Feature-Space ist eine Mini-Pipeline auf einem zusammenhängenden
Token-Fenster (Default: 3000 Tokens) mit dem aktuellen Checkpoint:

1. Aktivierungen für alle Layer/Spaces extrahieren
2. Per-Dimension-Statistik, PCA und kNN kalibrieren
3. Cluster bauen und pro Cluster zählen
4. Metriken berechnen

Das läuft nach jedem Checkpoint automatisch (sofern `live.enabled`) und kann
jederzeit manuell gestartet werden:

- **„Auf Stichprobe berechnen“**: schnell, Default-Fenstergröße.
- **„Auf allen Daten berechnen“**: alle Tokens; kann dauern, zählt aber die
  Cluster für den kompletten Korpus.

Quelle und Umfang werden in der GUI angezeigt:

- `Live · Step X · N Tokens` — Live-Stichprobe oder Full-Build
- `Volle Artefakte` — abgeschlossene Haupt-Pipeline

Während der Haupt-Pipeline noch läuft, nutzt die GUI automatisch die
Live-Scores, sobald sie verfügbar sind. Volle Scores haben Vorrang, sobald die
Haupt-Pipeline fertig ist.

## Modellbibliothek

Im Pipeline-Tab können Modelle gespeichert und geladen werden:

- **Speichern:** Das aktuelle Modell (letzter geladener Checkpoint) wird unter
  `runs/<run>/checkpoints/<name>.pt` plus Metadaten-JSON gespeichert.
- **Laden:** Das Modell wird für den Generator aktiv. Die vollen
  Feature-Space-Artefakte gehören zu einem anderen Checkpoint und werden
  invalidiert; die App startet automatisch einen Live-Feature-Space für das
  geladene Modell. Für alle Daten danach „Auf allen Daten berechnen“ klicken.
- Während des Trainings ist Laden gesperrt (sonst würde der nächste
  Trainings-Checkpoint das geladene Modell überschreiben). Speichern geht.
- Checkpoints mit anderem Tokenizer oder anderer Modell-Config werden mit
  einer klaren Meldung abgelehnt.

## Alle Layer anzeigen

Die GUI zeigt Layer nicht nur einzeln, sondern auch gesammelt:

- **Layer-Übersicht:** alle Spaces/Layer mit Train/Val-Mittel, p90, p99 und
  Coverage.
- **Cluster-Zählung:** die häufigsten Cluster des gewählten Space/Layers mit
  Token-Count und Anteil.
- **Generator → Alle Layer für das ausgewählte Token:** pro Layer/Space
  Cluster-ID, `n_cell`, Zellanteil, Coverage, Distanz zum Zellzentrum,
  `p_cell`, `p_global`, `p_knn`, Range und Score.
- **Token-Inspector:** dieselbe Tabelle für Trainings-/Val-Tokens.

## Clustering

### `full`: wörtliches Full-Space-Grid

Der Default, weil du ihn explizit wolltest. Jede Dimension wird anhand ihrer
Trainings-Quantile in `n_bins` Bins geteilt. Die Zelle ist das Tupel aller
Bin-Indizes. Die Zell-ID ist ein 128-bit-Hash dieses Tupels.

Das ist mathematisch ehrlich, aber in hohen Dimensionen praktisch meist
unbrauchbar: Bei `d = 64` und `n = 4` gibt es theoretisch `4^64` Zellen. Fast
jeder Token bekommt seine eigene Zelle. Die GUI warnt, wenn die Clusterzahl
gegen die Tokenzahl geht.

```text
Zelle(x) = (b_1, ..., b_d)
b_d = min(n-1, floor(n * clip((x_d - q_low,d) / (q_high,d - q_low,d), 0, 1)))
```

### `pca`: Grid auf den Top-k-PCA-Achsen

Statt aller Dimensionen werden nur die ersten `clustering.pca_grid_dims`
PCA-Achsen gebinnt. Das ist der praktische Modus für kompakte Regionen. Der
Rest der Dimensionen fließt weiterhin in die Distanz- und Novelty-Metriken ein.

### `pq`: Product Quantization

Der Vektor wird in Blöcke geteilt. Pro Block wird ein Codebook mit
`pq_codebook_size` Zentren per k-Means gelernt. Die Zelle ist die Kombination
der Block-Codes. Das ist näher am vollen Raum als ein PCA-Grid, aber je nach
Blockzahl und Codebook-Größe ebenfalls schnell sehr fein.

### `kmeans`: exakt `k` Cluster

k-Means im standardisierten vollen Raum oder in den Top-`kmeans_dims`
PCA-Achsen. Die Clusterzahl ist exakt `kmeans_clusters`.

### Voronoi und Visualisierung

- Im `full`-Grid ist die Zuordnung der exakte Bin-Tupel-Hash.
- In `pca`/`pq` ist die Zuordnung ebenfalls der exakte Zell-Code.
- Die 2D-Darstellung zeigt die Projektion der belegten Zellzentren als
  Voronoi-Raster (nächster Seed in der Projektion).
- Die 2D-Voronoi-Flächen sind eine Approximation; die echten Zellgrenzen im
  vollen Raum können anders aussehen.
- Für exakte 2D-Schnitte gibt es den Tab „Reale Dimensionsschnitte“: dort
  werden zwei Rohdimensionen der Aktivierung geplottet.

### Grid-Sweep: n_bins wählen

Der Sweep berechnet auf einer Trainingsstichprobe für
`n_bins ∈ {2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 24, 32}`:

- Anzahl belegter Cluster
- effektive Clusterzahl (Perplexität der Clusterverteilung)
- Anzahl Cluster, die 90% der Tokens abdecken

Damit kannst du beantworten: „Welches `n_bins` brauche ich, um ungefähr X
Cluster zu bekommen?“ Im Full-Space-Grid sättigt die Kurve meist bei der
Tokenzahl.

## Novelty-Metriken

Alle Formeln stehen auch in der GUI unter „Formeln & Methodik“ und werden mit
Temml gerendert. Die Zahlenwerte im Token-Inspector erlauben das Nachrechnen.

### Per-Dimension-Normalisierung und Bins

```math
\tilde{x}_d = \operatorname{clip}\left(
\frac{x_d - q_{\text{low},d}}{q_{\text{high},d} - q_{\text{low},d}},
0, 1
\right)
```

`q_low` und `q_high` sind per Default das 0.5%- und 99.5%-Quantil der
Trainingsdaten pro Dimension.

```math
b_d = \min\left(n-1, \left\lfloor n \tilde{x}_d \right\rfloor\right)
```

### Coverage

```math
\mathrm{cov}(x) = \mathbf{1}[c(x) \in \mathcal{C}]
```

`C` ist die Menge der im Training belegten Zellen. Coverage = 0 ist ein starkes
OOD-Signal, aber nicht jedes OOD-Token fällt in eine leere Zelle.

### Zell-Distanz-Perzentil

```math
p_{\text{cell}}(x) =
\frac{1}{N_c}
\sum_{i:\,c_i=c}
\mathbf{1}\left[d(x,\mu_c) \ge d(x_i,\mu_c)\right]
```

`mu_c` ist das geometrische Zentrum der Grid-Zelle (bzw. das k-Means-Zentrum).
Die Trainingsdistanzen werden pro Zelle gespeichert, daher ist das Perzentil
exakt für die gespeicherten Tokens. Bei leeren Zellen wird `p_cell = 1` gesetzt.

### kNN-Perzentil

```math
d_k(x) = \text{Distanz zum } k\text{-ten nächsten Punkt in } \mathcal{R}
```

```math
p_{\text{knn}}(x) =
\frac{1}{|\mathcal{C}|}
\sum_{i \in \mathcal{C}}
\mathbf{1}[d_k(x_i) \le d_k(x)]
```

`R` ist die gespeicherte kNN-Referenzstichprobe, `C` die Kalibrierungsstichprobe.
Bei hohen Dimensionen (z.B. Logits) wird auf PCA-Koordinaten gerechnet. Die
Größen (`ref_size`, `calib_size`, `k`, `dims`) stehen in der GUI.

### Globale Distanz

```math
d_{\text{glob}}(x) = \left\lVert \frac{x - \mu}{\sigma} \right\rVert_2
```

```math
p_{\text{glob}}(x) =
\frac{1}{N}\sum_{i=1}^{N}
\mathbf{1}[d_{\text{glob}}(x_i) \le d_{\text{glob}}(x)]
```

Damit siehst du, ob ein Token eher im Zentrum oder am Rand der Trainingswolke
liegt.

### Range-Fraction

```math
r(x) = \frac{1}{d}\sum_{j=1}^{d}
\mathbf{1}[x_j < q_{\text{low},j} \;\text{oder}\; x_j > q_{\text{high},j}]
```

Das ist der Anteil der Dimensionen, die außerhalb des robusten
Trainingsbereichs liegen.

### Composite-Score

```math
S(x) =
\frac{
w_{\text{cov}}(1-\mathrm{cov})
+ w_{\text{cell}} p_{\text{cell}}
+ w_{\text{knn}} p_{\text{knn}}
+ w_{\text{glob}} p_{\text{glob}}
+ w_{\text{range}} r
}{
\sum w
}
```

Default-Gewichte:

| Komponente | Gewicht |
|---|---:|
| Coverage | 0.25 |
| Zell-Distanz | 0.20 |
| kNN | 0.25 |
| Global | 0.15 |
| Range | 0.15 |

Fehlt eine Komponente (z.B. kNN), wird über die verfügbaren Gewichte
renormiert. Die Gewichte sind in `metrics.weights` konfigurierbar.

### Aggregation über Layer und Spaces

```math
S_{\max}(x) = \max_{\ell} S_\ell(x)
\qquad
S_{\text{mean}}(x) = \frac{1}{L}\sum_{\ell=1}^{L} S_\ell(x)
```

`S_max` ist der „worst layer“, `S_mean` der Durchschnitt. Die GUI zeigt beide.

### Nächste-Token-Unsicherheit

```math
H(p) = -\sum_v p_v \log p_v
\qquad
p = \operatorname{softmax}(z/T)
```

Das ergänzt die Feature-Space-Novelty um die Unsicherheit des Modells über das
nächste Token.

### Voronoi-Trainingsnähe

Die primäre Metrik ist der Abstand zu echten Trainingspunkten im vollen
Feature-Raum des gewählten Space (Residualstrom, FFN/MLP, Attention oder
Logits). Für einen Token \(x\) im Layer \(\ell\):

```math
d_{\mathrm{nn}}(x)=\min_{s\in\mathcal{S}_\ell}\lVert x-s\rVert_2,
\qquad
p_{\mathrm{nn}}(x)=\frac{1}{|\mathcal{C}_\ell|}\sum_{i\in\mathcal{C}_\ell}\mathbf{1}[d_{\mathrm{nn}}(x_i)\le d_{\mathrm{nn}}(x)]
```

Dabei ist \(\mathcal{S}_\ell\) die Menge aller Trainingspunkte im Layer; jeder
Trainingspunkt ist ein exakter Voronoi-Kern. Die angezeigte Trainingsnähe ist
jetzt eine echte per-Cluster-Messung und **kein** binärer Coverage-Wert:

```math
\text{cluster\_likeness}
=1-\operatorname{mean}_{t,\ell}\left(0.6\,p_{\mathrm{nn}}+0.4\,p_{\mathrm{cell}}\right)
```

Jeder Token wird also gegen die empirische Verteilung seiner Voronoi-Region
gemessen. \(p_{\mathrm{nn}}\) und \(p_{\mathrm{cell}}\) werden kontinuierlich
über alle Tokens und Layer gemittelt; es gibt keinen Exact-Train-Shortcut, der
den Score auf 100 % springen lässt. Der lokale Coverage-Ball bleibt als
Diagnosegröße erhalten:

Zusätzlich gibt es pro Layer grobe k-Means-Regionen mit Zentren \(c_j\):

```math
a(x)=\arg\min_j\lVert x-c_j\rVert_2,
\qquad
p_{\mathrm{cell}}(x)=\text{Perzentil der Distanz in Region }a(x)
```

Die lokale Coverage eines Tokens ist:

```math
r(x)=\frac{d_{\mathrm{nn}}(x)}{d_{\mathrm{knn}}(s^*)},
\qquad
\text{covered\_exact}(x)=\mathbf{1}[r(x)\le f],
```

wobei \(s^*\) der nächste Trainings-Seed und \(d_{\mathrm{knn}}(s^*)\) der
Abstand dieses Seeds zu seinem k-ten Nachbarn ist. \(f\) ist
`voronoi.coverage_knn_factor` (Default 1.0). Ein random String landet oft in
einer dichten Region häufiger Tokens; der globale NN-Perzentilwert kann dort
trotzdem niedrig sein. Der lokale Coverage-Ball verhindert diesen Fehlschluss.

Die grobe k-Means-Region liefert zusätzlich:

```math
\rho(x)=\frac{\lVert x-c_{a(x)}\rVert}{R_{a(x)}^{95}},
\qquad
\text{covered\_coarse}(x)=\mathbf{1}[\rho\le r_f \land p_{\mathrm{cell}}\le p_f].
```

Feature-Risiko (0 = gut gedeckt, 1 = ungedeckt):

```math
\text{coverage\_risk}
=0.6\,(1-\overline{\text{covered\_exact}})
+0.4\,\min\!\left(1,\overline{\text{gap\_ratio}}\right),
```

wobei `gap_ratio` = \(\max(0,r(x)-1)\) ist. Die Modell-Likelihood wird über
eine Kalibrierung gegen Trainingsfenster zu \(p_{\text{likelihood}}\in[0,1]\)
und als \(1-p_{\text{likelihood}}\) zum Halluzinationsrisiko:

```math
\text{hallucination\_risk}
=0.5\,\text{coverage\_risk}
+0.5\,(1-p_{\text{likelihood}}).
```

Das Halluzinationsrisiko bleibt eine separate Diagnose. Der große Score ist
jetzt die **Cluster-Trainingsnähe** aus der per-Cluster-Messung; Prompt,
Generierung und Gesamt werden getrennt ausgewiesen. Zusätzlich zeigt die GUI
den vollständigen Prompt, die Fortsetzung und eine Satz-für-Satz-Tabelle mit
eigenem Cluster-Score.

Pro Layer wird zusätzlich die Hit-Rate der groben Regionen ausgegeben:

```math
H_\ell=\frac{\left|\{j:\text{Region }j\text{ von der Generierung getroffen}\}\right|}{k_\ell}
```

Die Tabelle zeigt Prompt, Generierung und Gesamt getrennt mit exakter
Coverage, Coarse-Coverage, Gap-Ratio, Modell-Perzentil, Coverage-Risiko und
Halluzinationsrisiko. Exakte Texttreffer werden ausschließlich zum Auffinden
des Trainingskontexts verwendet, nicht als Score. Details stehen in
[`VORONOI_METRIK.md`](VORONOI_METRIK.md).

## GUI

### Übersicht & Navigation

Die GUI hat eine feste **Sidebar links** mit allen Bereichen in Gruppen
(Start, Training, Daten & Modell, Analyse, Doku). Beim Öffnen landet man auf
der **Übersicht**: Status-Kacheln, Pipeline-Fortschritt, Live-Loss-Plots für
Pre- und Post-Training, GPU-Monitor mit `nvidia-smi`-Zeitreihen (Auslastung,
Speicherbus, VRAM, Temperatur, Power), Live-Feature-Space-Status, Log-Ausschnitt,
Schnellaktionen (Training starten, neu trainieren, vorhandenes laden, stoppen),
eine direkte Frage-Box mit Beispielfragen sowie Kacheln zu jedem Bereich. Jeder Bereich ist
damit mit einem Klick erreichbar; auf kleinen Bildschirmen wird die Sidebar
zur horizontalen Leiste.

### Pipeline

Zeigt Stage-Fortschritt, Gesamtfortschritt, Logs, Laufzeit und Artefaktgröße.
Das Training startet **nicht automatisch**: Du klickst „Training starten“,
„Vorhandenes laden“ oder „Neu trainieren“. Während des Trainings läuft hier
eine Live-Loss-Kurve mit Step, Train/Val-Loss, Learning Rate und Laufzeit mit.
Mit **„Stoppen“** kannst du Training und laufende Live-Builds kooperativ
beenden; der aktuelle Schritt wird noch abgeschlossen, dann bricht der Lauf ab.
Zusätzlich gibt es:

- eine **Readiness-Box** mit Titel, Erklärung und konkreter Handlungsanweisung
- den **Live-Feature-Space**-Status mit Fortschritt und Buttons
- das **Hyperparameter-Formular** mit Validierung
- die komplette JSON-Config als Experten-Fallback

### Daten & Tokens

Korpusstatistik, Train/Val-Balken, Tokenizer-Info, Beispiel-Tokenisierung und
Textauszug.

### Modell

- **Modell-Summary:** Parameteranzahl gesamt/trainierbar, Modell- und
  AdamW-Speicher, Kontext, Vokabular, Weight Tying, grobe FLOPs pro Token,
  KV-Cache-Größe sowie Tabellen pro Block und pro Modul.
- **Geladenes Modell:** Checkpoint-Quelle, Step, Val-Loss, echte Parameterzahl
  des aktiven Modells und die verfügbaren Live-Feature-Spaces.
- **Modellbibliothek:** Checkpoints speichern und laden.

### Training

- Loss-Kurve (Train/Val), Checkpoints und History-Tabelle.

### PCA · Alle Layer

- pro Space/Layer eine eigene PCA-Karte mit Trainings-/Val-Punkten
- grobe Voronoi-Regionen (bzw. PCA-Grid-Zellen, wenn kein Voronoi-Artefakt
  existiert) als Farbflächen
- Generierungs-Trajektorie pro Layer, sobald eine Generierung vorliegt
- Klick auf einen Punkt markiert dasselbe Token in allen Layern und zeigt die
  nächsten Voronoi-Regionen rund um dieses Token

### Feature Space

- Space/Layer wählen.
- Cluster-Modus und `n_bins`/`K` wählen.
- Alle Sicht-Controls (Space, Layer, Farbe, Sample, PCA/3D, Rohdimensionen)
  aktualisieren live. Schwere Cluster-/Metrik-Änderungen laufen debounced im
  Hintergrund; die alte Ansicht bleibt bis zur neuen Antwort sichtbar.
- Scatter:
  - Hintergrundpunkte: Train (blau) / Val (gelb)
  - Punkte mit Metriken: nach Wunsch nach Split, Score, Coverage, Cluster oder
    `p_global` gefärbt
  - Dichte-Heatmap und Voronoi-Raster
  - Generierungs-Trajektorie, falls vorhanden
- Layer-Übersicht: alle Spaces/Layer mit Novelty-Mittel/p90/p99 für Train und
  Val sowie Coverage-Raten. Das ist die „pro Layer und insgesamt“-Ansicht.
- Cluster-Karte: belegte Zellen, effektive Clusterzahl, Top-Cluster.
- Grid-Sweep: Clusterzahl vs. `n_bins`.
- Dimensionen: z-skalierte min/q_low/mean/q_high/max-Bereiche; ausgewählte
  Rohdimensionen sind markiert.
- 3D-PCA: Checkbox im Feature-Space-Tab; mit der Maus ziehen zum Drehen.
  Voronoi und Dichte werden nur in 2D gerendert, die 3D-Ansicht zeigt die
  ersten drei PCA-Koordinaten als Punktewolke mit Trajektorie.
- Reale Dimensionsschnitte: zwei Rohdimensionen als Scatter; Änderungen an
  `Dim X`/`Dim Y` aktualisieren den Plot sofort (debounced), ohne Button.
- Token-Inspector: klick auf einen Punkt. Zeigt Token, Cluster, Coverage,
  alle Score-Komponenten, PCA-Koordinaten und die Formel mit eingesetzten
  Zahlen.

### Voronoi

- Space (Residualstrom, FFN/MLP, Attention, Logits), Layer, `k` Regionen,
  Punktzahl und Färbung live umschaltbar.
- PCA-Scatter zeigt Trainingspunkte, grobe k-Means-Voronoi-Zellen, exakte
  Seeds und die Generator-Trajektorie.
- **Exakte Punkt-Voronoi:** Jeder Trainingspunkt ist ein Seed; angezeigt werden
  nächster Trainingspunkt, Distanz, NN-Perzentil und Seed-Token.
- **Grobe k-Means-Regionen:** Belegung, Zellanteil, Radius, mittlere Distanz,
  `p_cell` und Hit/Unhit.
- **Hit/Unhit-Heatmap:** alle Layer des gewählten Space × Regionen; Blau = Training,
  Grün = von der Generierung getroffen, Grau = unbelegt.
- **Regionen-Tabelle:** Trainings-Count, Anteil, Radius, mittlere Distanz,
  Generation-Treffer.
- **Seed-Tabelle:** die tatsächlichen nächsten Trainingspunkte der Generierung.
- **Token-Labels:** Checkbox „Tokens“; zeigt echte Token-Texte an
  Trainingspunkten (ausgedünnt) und entlang der Generator-Trajektorie.

### Generator

- Prompt eingeben.
- „Nur analysieren“: schiebt den Prompt durch das Modell und zeigt die
  Cluster-/Novelty-Werte der Prompt-Tokens.
- „Vervollständigen“: generiert Token für Token (mit Temperatur, Top-k, Seed).
- Der Generator wird nach dem Early-Checkpoint (Step 1) nutzbar und ab dann
  mit jedem besseren Eval-Checkpoint aktualisiert — ggf. schon während das
  Training weiterläuft, und erst recht, während Aktivierungen, Statistik und
  Cluster noch berechnet werden. In dieser Phase gibt es schon Text und
  Next-Token-Entropie; die Feature-Space-Scores werden nachgereicht. Vor dem
  ersten Checkpoint erscheint eine klare Wartemeldung statt eines Tracebacks.
- Step-Slider und Play: Token für Token abspielen.
- Score-Heatmap: Tokens × Spaces/Layer.
- Trajektorie: Generierungsverlauf im PCA-Raum des gewählten Space/Layers,
  inklusive Hintergrund und Voronoi.
- Token-Tabelle: aggregierter Score plus Details für den gewählten Space/Layer.
- Formel-Panel: eingesetzte Zahlen für das ausgewählte Token.
- **Trainingskontext:** Checkbox „Trainingskontext automatisch“. Wird der
  Prompt in der exakten Trainings-Tokensequenz gefunden, nutzt der Generator
  die gespeicherten Trainings-Aktivierungen und den damaligen Kontext; im
  Train-Split wird der Prompt nicht als Halluzination gewertet.
- **Immer Generieren + Messen:** Der frühere Button „Nur analysieren“ ist
  entfernt. Jede Analyse erzeugt sofort eine Fortsetzung und misst Prompt und
  Generierung.
- **Automatische Analyse:** Feature-Space, Voronoi-Layer, Cluster-Score,
  Satzaufteilung und 3D-Universum werden automatisch geladen. Wird ein neues
  Modell oder ein Live-Build fertig, wiederholt die GUI die Messung mit den
  neuen Scores.
- **Trainingsnähe des Satzes (Cluster-Perzentil):** großer Score für die
  per-Cluster-Trainingsnähe, Prompt- und Fortsetzungstext, Tabelle mit
  Prompt/Generiert/Gesamt plus Satz-für-Satz-Tabelle.
- **3D-Universum:** gestapelte Layer-Würfel (unten Layer 0), PCA-Seifenblasen
  pro Layer, Farbe nach Korpus-Häufigkeit, Token-Pfade durch alle Layer.
  Mausziehen dreht, Mausrad zoomt. Button berechnet die vollen Daten für das
  aktuelle Modell.
- **Voronoi pro Layer:** Heatmap der getroffenen Regionen pro Space/Layer
  plus Tabelle mit Coverage exakt/coarse, Gap-Ratio, Hit-Rate, Unhit,
  NN-Perzentil, Coarse-`p_cell`, Zellanteil und Anzahl exakter Seeds.
- **All-Layer-Tabelle:** zusätzlich Voro-Region, `d_nn`, `p_nn`, Zellanteil,
  Voro-`p_cell` und Seed-Token.

### Explainer

- **`explainer.html`**: wortlose, interaktive 3D-Visualisierung auf fiktiven
  Daten. 50 transparente Bubbles mit je einem leuchtenden Seed, Frequenzfarbe
  und -größe, Tiefensortierung, Auto-Rotation, Maus-Drag, Zoom und einer
  animierten Query-Trajektorie. Keine externen Abhängigkeiten.
- **`explainer_real.html`**: optionale 2D-Version mit echten Daten aus einem
  Run (Punkte, Voronoi-Regionen, Generator-Trajektorie).
- **`make_explainer.py`**: erzeugt `explainer_real.html` aus einem laufenden
  Server; das 3D-Bubble-Explainer bleibt unberührt.
- Im Pipeline-Tab öffnet der Button **„Explainer“** die 3D-Version.

### Formeln & Methodik

Alle Formeln, Default-Gewichte, Sampling-Hinweise und Caveats.

## Konfiguration

Die aufgelöste Config liegt in `runs/default/config.json`. Die GUI schreibt
Änderungen dorthin. `config.example.json` zeigt alle Defaults.

Wichtige Felder:

| Feld | Bedeutung |
|---|---|
| `data.val_fraction` | Holdout-Anteil |
| `data.split_mode` | `contiguous`, `random`, `none` |
| `data.max_chars` | Text begrenzen (0 = alles) |
| `data.spotlight_text` | Satz, der beim Training wiederholt wird |
| `data.spotlight_repeats` | Anzahl der Spotlight-Wiederholungen (0 = aus) |
| `data.use_training_context` | exakten Trainingskontext automatisch nutzen |
| `data.min_context_chars` / `min_context_tokens` | Mindestlänge für Kontext-Match |
| `model.context_length` | Kontextfenster |
| `model.n_layers`, `model.d_model` | Modellgröße |
| `train.learning_rate` | Start-Lernrate |
| `train.adaptive_lr` | Adaptive LR anhand Loss-Ableitung |
| `train.autosave` | Automatischer vollständiger Trainingsstand |
| `train.autosave_interval` | Steps zwischen Autosaves |
| `train.lr_decay` / `lr_patience` / `lr_stagnation_threshold` | Wie stark/wann die LR bei Stagnation sinkt |
| `train.lr_min_factor` | Minimale LR relativ zum Startwert |
| `train.max_steps` | Trainingsschritte Stufe 1 (Text) |
| `train.qa_enabled` | Stufe 2 (Fragen/Antworten) aktivieren |
| `train.qa_max_steps` | Trainingsschritte Stufe 2 (Q&A) |
| `train.qa_learning_rate` | Lernrate Stufe 2 |
| `train.qa_val_fraction` | Validierungsanteil der QA-Paare |
| `data.qa_path` | Pfad zum QA-Datensatz (`data/qa.jsonl`) |
| `data.qa_count` | Zielanzahl QA-Paare (Default 20000) |
| `data.extra_texts_enabled` | weitere Nietzsche-Werke automatisch mitladen |
| `data.combined_text_path` | kombinierter Gesamtkorpus |
| `train.batch_size` | Batchsize (Fallback bzw. fix) |
| `train.auto_batch_size` | Batchsize automatisch aus RAM berechnen |
| `train.batch_ram_fraction` | RAM-Anteil für Auto-Batch (Default 0.7 = 70 %) |
| `train.batch_size_max` | Obergrenze für Auto-Batch (Default 512) |
| `train.gpu_memory_fraction` | Ziel-VRAM-Anteil auf GPU (Default 0.8 = 80 %) |
| `train.epoch_sampler` | Epochen-Sampler ohne Zurücklegen |
| `train.val_lr_patience` / `val_lr_stagnation_threshold` | Val-basierte LR-Reduktion |
| `server.auth_token` | Optionaler API-Token für Netzwerkbetrieb |
| `train.device` | `auto`, `cpu`, `cuda`, `mps` |
| `activations.spaces` | zu extrahierende Spaces |
| `activations.mlp_mode` | `hidden` oder `out` |
| `activations.overlap` | Fenster-Overlap |
| `activations.knn_k` | k für kNN |
| `clustering.grid_mode` | `full`, `pca`, `pq`, `kmeans` |
| `clustering.n_bins` | Bins pro Dimension |
| `clustering.pca_grid_dims` | PCA-Dimensionen für das PCA-Grid |
| `clustering.pq_blocks`, `pq_codebook_size` | PQ-Parameter |
| `clustering.kmeans_clusters`, `kmeans_dims` | k-Means-Parameter |
| `clustering.bin_low_q`, `bin_high_q` | robuste Bin-Ranges |
| `clustering.sweep_n_bins` | Sweep-Liste |
| `metrics.weights` | Composite-Gewichte |
| `metrics.aggregate` | `max`, `mean`, `both` |
| `live.enabled` | Live-Feature-Space automatisch nach Checkpoints |
| `live.sample_tokens` | Token-Fenster für automatische Live-Builds |
| `live.auto_every_checkpoint` | jeder N-te Checkpoint startet einen Build |
| `live.keep_builds` | wie viele Live-Build-Verzeichnisse behalten werden |
| `voronoi.enabled` | exakte Punkt-Voronoi + k-Means-Regionen bauen |
| `voronoi.spaces` | Spaces für Punkt-Voronoi (Default `residual`, `mlp`) |
| `voronoi.k_per_layer` | grobe k-Means-Regionen pro Space/Layer |
| `voronoi.k_overrides` | per-Layer-Overrides für k |
| `voronoi.kmeans_sample` | Stichprobe zum Fitten der k-Means-Regionen |
| `voronoi.kmeans_iterations` | k-Means-Iterationen |
| `voronoi.exact_calibration_samples` | Stichprobe für NN-Perzentile |
| `voronoi.exact_knn_k` | k für Seed-Dichte |
| `voronoi.coverage_knn_factor` | Faktor für lokalen Coverage-Ball |
| `voronoi.coverage_radius_factor` | Faktor für Coarse-Radius |
| `voronoi.coverage_pcell_threshold` | p_cell-Schwelle für Coarse-Coverage |
| `voronoi.build_full` / `build_live` | Voronoi auf vollen Daten / Live-Sample |

Wenn du im GUI-Editor Modell-/Daten-/Aktivierungsfelder änderst, startet die
Pipeline neu (und trainiert ggf. neu). Reine Cluster-/Metrik-Änderungen werden
ohne Retraining neu berechnet.

## Artefakte

```text
runs/default/
  config.json
  dataset.json
  paragraphs.json
  split.json
  tokenizer.json
  tokenizer_meta.json
  tokens.npy
  split.npy
  special.npy
  paragraph_ids.npy
  train_ids.npy
  val_ids.npy
  token_meta.json
  qa_train_ids.npy
  qa_val_ids.npy
  qa_meta.json
  model_best.pt
  model_last.pt
  model_stage1_best.pt
  model_stage1_last.pt
  model_stage2_best.pt
  model_stage2_last.pt
  model_meta.json
  training_history.json
  qa_training_history.json
  activations/
    index.json
    residual_L0.npy
    residual_L1.npy
    ...
  stats/
    index.json
    residual_L1.npz
    ...
  pca/
    residual_L1.npy
    ...
  clusters/
    residual_L1__<hash>.npz
    residual_L1__<hash>.json
    ...
  metrics/
    index.json
    residual_L1.npz
    overall.npz
    ...
  checkpoints/
    <name>.pt
    <name>.json
  live/
    sample_<step>_<timestamp>/
    full_<step>_<timestamp>/
  ready.json
  pipeline.log
```

Aktivierungen werden als `float16`-Memmap gespeichert. Die Logits können bei
großem Vokabular viel Platz brauchen; mit `activations.spaces` kannst du sie
abwählen.

## Reproduzierbarkeit

- Alle Seeds stehen in der Config (`data.seed`, `train.seed`,
  `activations.seed`, `clustering.seed`).
- `ready.json` enthält Fingerprints für Modell, Aktivierungen, Statistik und
  Cluster. Bei Änderungen wird automatisch neu gerechnet.
- `config.json` wird vor jedem Lauf gespeichert.
- Der Text-Hash steht in `dataset.json`.

## Caveats und Grenzen

- **Exakte Punkt-Voronoi vs. Regionen.** Jeder Trainingspunkt ist ein exakter
  Seed; die Occupancy einer exakten Einzelzelle ist deshalb meist 1. Für
  „wie oft besucht / Hit-Unhit“ ist die grobe k-Means-Ebene gedacht. Distanz,
  Coverage-Ball und Gap-Ratio nutzen die exakten Punkte.
- **PCA ist nur die Darstellung.** Distanzen und Regionen werden im vollen
  Feature-Raum des gewählten Space berechnet; die 2D-Voronoi-Flächen sind eine
  Projektion.
- **Hit/Unhit hängt von k ab.** Eine andere Anzahl k-Means-Regionen ergibt
  andere Regionen und andere Hit-Raten.
- **Full-Space-Grid explodiert.** Das ist mathematisch korrekt, aber für
  „Regionen“ oft unbrauchbar. Nutze `pca`, `pq` oder `kmeans`, wenn du kompakte
  Cluster willst.
- **Voronoi in 2D ist eine Projektion.** Die echten Zellgrenzen im vollen Raum
  können anders aussehen.
- **PCA-Achsen sind pro Space/Layer unterschiedlich.** Die Scatter-Plots sind
  innerhalb eines Layers vergleichbar, nicht direkt zwischen Layern. Die
  erklärte Varianz steht in den Achsenlabels.
- **kNN ist eine Stichprobe.** Die Perzentile sind gegen eine gespeicherte
  Referenzmenge kalibriert, nicht gegen alle Trainingspunkte. Die Größen stehen
  in der GUI.
- **Fensterkontext.** Aktivierungen werden in Fenstern mit relativen Positionen
  berechnet. Token am Fensterrand haben weniger Kontext.
- **Holdout-Kalibrierung.** Der Holdout ist nicht trainiert, aber seine
  Aktivierungen kommen vom selben Modell. Er ist eine gute, aber keine perfekte
  OOD-Referenz.
- **Train-Metriken sind in-sample.** `p_cell` kann für Train-Tokens durch
  Selbstinklusion hoch sein (besonders in Zellen mit nur einem Token); bei
  kNN kann ein Train-Token in der Referenzstichprobe liegen und dann eine sehr
  kleine Distanz haben. Für „bekannt vs. unbekannt“ sind Val- und Query-Werte
  aussagekräftiger; vergleiche Verteilungen, nicht nur Einzelwerte.
- **Byte-Level-BPE.** Einzelne Tokens können mitten in UTF-8-Zeichen liegen. Die
  GUI zeigt den vollständigen Text korrekt; die Token-Zellen können leer sein.
  Die Generierung filtert auf gültiges UTF-8.
- **Mini-Modell.** Die erzeugte Prosa ist bei den Defaults oft schlecht. Das ist
  erwartbar. Erhöhe Schritte/Modellgröße für bessere Texte.
- **Score ist eine Heuristik.** Der Composite-Score ist kein kalibrierter
  probabilistischer Unsicherheitswert. Die Einzelkomponenten und die
  Next-Token-Entropie sind oft aussagekräftiger.
- **Kein Produktionsmodell.** Das Tool ist zum Messen und Visualisieren von
  Feature-Space-Regionen gedacht, nicht als Chat- oder Produktions-LLM.

## Status- und Fehlermeldungen

Die GUI soll nie nur „nicht bereit“ sagen. Jede Readiness-Meldung hat:

- **Titel:** was gerade passiert
- **Detail:** warum es passiert und was der aktuelle Schritt bedeutet
- **Was tun:** die konkrete nächste Aktion

Beispiele:

- Idle: „Noch kein Lauf gestartet“ → „Training starten“ oder „Vorhandenes laden“.
- Training: „Live-Scores starten nach dem ersten Checkpoint“ → warten oder
  Eval-Intervall senken.
- Metriken: „Volle Scores sind fast fertig“ → warten oder Live-Build starten.
- Live-Build: „Live-Feature-Space wird berechnet“ → warten; Generator
  funktioniert bereits.
- Geladener Checkpoint: „Live-Scores verfügbar (Step X, N Tokens)“ → Feature
  Space/Generator nutzen oder Full-Build starten.
- Fehler: „Pipeline-Fehler“ → Log im Pipeline-Tab lesen und Lauf neu starten.

Auch API-Fehler liefern eine `readiness`-Struktur mit Titel, Detail und
Handlungsanweisung. Die GUI zeigt diese direkt an, statt einen Traceback
auszugeben. Unerwartete Fehler landen zusätzlich im Pipeline-Log.

## Troubleshooting

### `uv` fehlt

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

### Gutenberg ist down

Das Skript probiert mehrere Spiegel. Falls alle scheitern, lege den Text
manuell unter `data/zarathustra.txt` ab oder setze `data.download = false`.
Der Text ist gemeinfrei.

### Training ist zu langsam

- `--quick --train` für einen Smoke-Test.
- Im Pipeline-Tab **„Stoppen“** drücken; der aktuelle Schritt wird noch beendet.
- `train.eval_interval` erhöhen, damit seltener Checkpoints/Live-Builds laufen.
- `live.sample_tokens` reduzieren, damit Live-Builds schneller sind.
- `--max-chars 50000` für einen kleineren Korpus.
- `--steps 300` für weniger Schritte.
- `--n-layers 1 --d-model 48 --context-length 32` für ein winziges Modell.
- Prüfe, ob andere Prozesse die CPU auslasten.

### Port belegt

Der Server sucht automatisch einen freien Port in der Nähe von `--port` und
gibt die URL im Terminal aus.

### Alles zurücksetzen

```bash
rm -rf runs/default data/zarathustra.txt data/zarathustra_raw.txt
```

Beim nächsten Start wird alles neu aufgebaut.

### Nur neu clustern, nicht neu trainieren

Im GUI: Cluster-Modus/`n_bins` ändern und „Cluster neu berechnen“. Oder per
Config-Editor mit Action `clusters`. Der Server erkennt, ob Modell/Daten
betroffen sind.

## Dateistruktur

```text
zarathustra.py              Self-bootstrapping uv entry point
zarathustra_lab/
  cli.py                    Argumente, Start
  config.py                 Config-Dataclasses, Validierung, Fingerprints
  data.py                   Download, Cleanup, Paragraph-Split
  tokenizer.py              Byte-Level-BPE, Token-Sequenzen, UTF-8-Display
  model.py                  TinyGPT
  train.py                  Trainingsloop
  activations.py            Aktivierungsextraktion
  stats.py                  Dimensionstats, PCA, globale Distanz, kNN
  clustering.py             Full/PCA/PQ/k-Means, Voronoi, Sweep
  voronoi.py                Exakte Punkt-Seeds + k-Means-Regionen, Hit/Unhit
  metrics.py                Novelty-Scores, Metrik-Artefakte
  pipeline.py               Orchestrierung, Runtime, Generator
  server.py                 Lokaler HTTP-Server + JSON-API
  utils.py                  Helfer
static/
  index.html                GUI
  app.js                    Canvas-Charts, Interaktion, Generator
  style.css                 Dark Theme
  vendor/temml.min.js       Offline-Formelrendering
config.example.json         Alle Defaults
explainer.html              3D-Bubble-Explainer (fiktive Daten, offline)
explainer_real.html         optionale 2D-Version mit echten Run-Daten
explainer_template.html     Template für echte Daten
make_explainer.py           erzeugt explainer_real.html aus einem Run
README.md
```

## Textquelle

Friedrich Nietzsche, *Also sprach Zarathustra. Ein Buch für Alle und Keinen*.
Project Gutenberg eBook #7205, gemeinfrei. Das Skript nutzt mehrere
Gutenberg-Spiegel und entfernt den Gutenberg-Header/Footer automatisch.

## Lizenz

Der Code in diesem Repository steht unter der MIT-Lizenz, sofern nicht anders
angegeben. Der Zarathustra-Text ist gemeinfrei; die Project-Gutenberg-Marken
und -Bedingungen gelten für die Textquelle.
