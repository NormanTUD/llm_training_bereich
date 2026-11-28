# Voronoi-Coverage und Halluzinationsrisiko

Diese Datei beschreibt die **aktuell implementierte** Metrik. Sie ersetzt die
alte Kombination aus globalem NN-Perzentil und Coarse-`p_cell`, die
Trainierungstext fälschlich schlechter bewertete als zufällige Zeichenketten.

## Kurzfassung

Für jeden Token wird im **vollen Feature-Raum** eines gewählten Space
(`residual`, `mlp`, optional `attention`/`logits`) geprüft:

1. Wie weit ist der Token vom nächsten **echten Trainingspunkt** entfernt?
2. Ist diese Distanz im Verhältnis zur **lokalen Dichte** des Trainingspunkts
   plausibel? (Coverage-Ball)
3. Liegt der Token zusätzlich innerhalb einer groben k-Means-Region?
4. Wie wahrscheinlich ist der Token unter dem Modell? (separater Risiko-Term)

Daraus entstehen `coverage_exact`, `coverage_coarse`, `gap_ratio`,
`coverage_risk`, `model_risk` und `hallucination_risk`.

PCA wird **nur zur Visualisierung** verwendet. Alle Distanzen, Coverage-Bälle
und Regionen werden im vollen Raum berechnet.

## Warum die alte Metrik falsch lag

Die alte Metrik nutzte im Wesentlichen:

- globales NN-Perzentil `p_nn`,
- Coarse-`p_cell`,
- und kombinierte beides mit der Modell-Likelihood.

Problem 1: Ein zufälliger String kann in einer **dichten Region häufiger
Tokens** landen. Dort ist die absolute NN-Distanz klein und das globale
Perzentil niedrig, obwohl der String nie im Training vorkam.

Problem 2: Ein echter Trainingssatz kann in einem **anderen Prompt-Kontext**
andere Residual-Aktivierungen haben. Dann ist die NN-Distanz groß, obwohl der
Text exakt im Training steht.

Problem 3: Das globale NN-Perzentil vergleicht gegen alle Trainingspunkte. Es
sagt nichts darüber, ob die Distanz für die **lokale Nachbarschaft** des
nächsten Seeds normal ist.

## Datenstruktur

Pro Space und Layer gibt es ein `VoronoiLayer`:

- `S_l`: alle Trainingspunkte des Layers (ohne Spezial-Tokens, ohne Val-Split).
- Jeder Trainingspunkt ist ein **exakter Seed**. Es gibt keine genäherten
  Zellzentren für die exakte Metrik.
- Zusätzlich: grobe k-Means-Regionen mit Zentren `c_j`, Zellanteilen,
  `radius_q95` und `p_cell`-Verteilung.
- `exact_knn_k` (Default 10): k für die lokale Seed-Dichte.

Die Seeds sind die tatsächlichen Aktivierungen aus
`runs/<run>/activations/<space>_L<layer>.npy`, nicht Rekonstruktionen.

## Exakte Coverage

Für einen Token `x`:

```math
d_{\mathrm{nn}}(x)=\min_{s\in S_l}\lVert x-s\rVert_2
```

Sei `s*` der nächste Seed. Seine lokale Dichte ist der Abstand zu seinem
k-ten Nachbarn unter den Trainingspunkten:

```math
d_{\mathrm{knn}}(s^*)=\text{Abstand von }s^*\text{ zu seinem }k\text{-ten Nachbarn}
```

Der lokale Coverage-Ball ist:

```math
r(x)=\frac{d_{\mathrm{nn}}(x)}{\max(d_{\mathrm{knn}}(s^*),\varepsilon)}
```

```math
\text{covered\_exact}(x)=\mathbf{1}[r(x)\le f_{\mathrm{knn}}]
```

`f_knn` ist `voronoi.coverage_knn_factor` (Default `1.0`). Ist `d_nn` fast
null (z. B. der Prompt ist ein exakter Trainingspunkt), wird `r=0` gesetzt.
Damit ist der Trainingspunkt selbst immer gedeckt, auch wenn ein anderer
Trainingspunkt exakt dieselbe Aktivierung hat und `d_knn=0` wäre.

Der Gap misst, wie weit ein Token **außerhalb** seines lokalen Balls liegt:

```math
\text{gap\_ratio}(x)=\max(0,r(x)-1)
```

## Coarse-Coverage

Die grobe k-Means-Region `a(x)` liefert zusätzlich:

```math
\rho(x)=\frac{\lVert x-c_{a(x)}\rVert}{R_{a(x)}^{95}}
```

```math
\text{covered\_coarse}(x)=
\mathbf{1}[\rho(x)\le f_{\mathrm{radius}}\land p_{\mathrm{cell}}(x)\le p_{\mathrm{threshold}}]
```

Die Coarse-Coverage ist eine **zweite, robustere** Sicht: Sie erkennt, ob der
Token überhaupt in einer belegten Region mit plausibler Distanz liegt. Die
exakte Coverage bleibt die primäre Metrik, weil nur sie echte Trainingspunkte
als Seeds verwendet.

## Feature-Risiko

Pro Segment (Prompt, Generierung, Gesamt) werden die Tokenwerte gemittelt:

```math
\text{coverage\_risk}
=0.6\,(1-\overline{\text{covered\_exact}})
+0.4\,\min\!\left(1,\overline{\text{gap\_ratio}}\right)
```

Interpretation:

- `0.0`: alle Tokens liegen in lokalen Trainings-Coverage-Bällen.
- `1.0`: viele Tokens liegen weit außerhalb, mit großem Gap.

## Modell-Risiko

Die Modell-Likelihood wird gegen Trainingsfenster kalibriert:

```math
p_{\text{likelihood}}\in[0,1]
```

Das Modell-Risiko ist:

```math
\text{model\_risk}=1-p_{\text{likelihood}}
```

Die Kalibrierung nutzt `voronoi`-unabhängige Trainingsfenster
(`_likelihood_calibration`). Sie ist **kein** Ersatz für die Feature-Coverage:
Das Modell kann auf zufälligen Strings selbstsicher sein, und ein echter
Trainingssatz kann für ein kleines/untertrainiertes Modell unwahrscheinlich
sein.

## Kombiniertes Halluzinationsrisiko

Für generierte Tokens und das Gesamtsegment:

```math
\text{hallucination\_risk}
=0.5\,\text{coverage\_risk}
+0.5\,\text{model\_risk}
```

Für den **Prompt** gilt:

- exakt im **Train-Split** gefunden → `hallucination_risk = 0`
- exakt im Datensatz, aber **Val/Unknown** → `hallucination_risk = coverage_risk`

Begründung: Wenn der Prompt nachweislich in der Trainings-Tokensequenz steht,
ist er kein halluzinierter Text. Die Feature-Coverage bleibt als Diagnose
sichtbar; bei einer Live-Stichprobe kann sie niedriger sein, weil nur ein Teil
der Trainingspunkte als Seeds im Sample liegt. Ein exakter Treffer im
Val-Split wird dagegen weiterhin über die Feature-Coverage bewertet.

Der große Score ist jetzt die **per-Cluster-Trainingsnähe**, nicht mehr
\(1-\text{hallucination\_risk}\):

```math
\text{cluster\_likeness}
=1-\operatorname{mean}_{t,\ell}\left(0.6\,p_{\mathrm{nn}}+0.4\,p_{\mathrm{cell}}\right)
```

Jeder Token wird gegen die empirische Verteilung seiner Voronoi-Region
gemessen. Das Halluzinationsrisiko bleibt als separate Diagnose sichtbar und
wird nicht mehr für den großen Score verwendet. Die Tabelle zeigt Prompt,
Generierung und Gesamt getrennt; zusätzlich gibt es eine Satz-für-Satz-Tabelle.

## Labels

| Risiko | Label |
|---|---|
| `< 0.25` | gut durch Trainingsdaten gedeckt |
| `< 0.50` | teilweise gedeckt / leicht untypisch |
| `< 0.75` | hohes Risiko / untypisch |
| `>= 0.75` | halluzinationsverdächtig |

## Trainingskontext-Alignment

Residual-Aktivierungen sind kontextabhängig. Ein Trainingssatz, der in einem
anderen Prompt-Kontext eingegeben wird, kann deshalb außerhalb seiner
Trainings-Nachbarschaft liegen.

Die Implementierung löst das ohne Text-Score:

1. Der Prompt wird mit dem Tokenizer in Token-IDs übersetzt.
2. Diese Tokensequenz wird **exakt** in `token_data["tokens"]` gesucht
   (die tatsächliche Trainings-Tokensequenz inkl. Spezial-Tokens).
3. Bei einem Treffer werden die **gespeicherten Trainings-Aktivierungen** an
   genau diesen Tokenpositionen verwendet.
4. Der Generator startet mit dem damaligen Trainings-Kontext und den
   gespeicherten Prompt-Aktivierungen.
5. Die Modell-Likelihood wird aus den gespeicherten Logits (falls vorhanden)
   oder aus einem Fenster am Prompt-Ende berechnet.

Damit ist ein exakter Trainingssatz im Prompt per Konstruktion gedeckt. Das ist
kein Text-Matching-Score: Der Treffer dient nur dazu, die richtigen
Aktivierungen und den richtigen Kontext zu finden. Die eigentliche Bewertung
bleibt die Voronoi-Coverage im Feature-Raum.

Wird der Prompt nicht gefunden (Paraphrase, neuer Text, zufälliger String),
wird der normale Prompt-Kontext verwendet. Dann misst die Coverage die
tatsächliche Feature-Space-Nähe — auch wenn das bedeutet, dass ein
Trainingssatz in falschem Kontext ungedeckt sein kann.

## Debug-Vergleich

Quick-Modell (1 Layer, `d_model=64`, 800 Steps, 30k Zeichen, k=16,
`spaces=residual,mlp`). Die Tabelle zeigt das Prompt-Segment im Modus
„Nur analysieren“; bei echten Generierungen kommt das Generierungssegment
hinzu und das Top-Level-Risiko ist das Maximum der Segmente.

| Prompt | Kontext | Coverage exakt | Gap | Modell-Perzentil | Risiko | Score |
|---|---|---|---|---|---|---|
| `Der Mensch ist ein Seil,` | gefunden | 1.00 | 0.00 | 0.92 | 0.00 | 1.00 |
| `blah blarg zzzz qqqq` | nicht gefunden | 0.51 | 0.20 | 0.00 | 0.69 | 0.31 |
| `asdasdASDAQdWEREWQDAWDWADASDASdasdAsdASd` | nicht gefunden | 0.65 | 0.17 | 0.00 | 0.64 | 0.36 |
| `Also sprach Zarathustra` | gefunden | 1.00 | 0.00 | 0.00 | 0.00 | 1.00 |
| `Zarathustra aber sahe das Volk an und wunderte sich.` | gefunden | 1.00 | 0.00 | 0.56 | 0.00 | 1.00 |

Bei einer echten Generierung wird zusätzlich das Generierungssegment bewertet;
das Top-Level-Risiko ist das Maximum der Segmente. Beispiel
`Der Mensch ist ein Seil,` mit 8 generierten Tokens:

- Prompt: Coverage 1.00, Risiko 0.00
- Generiert: Coverage 1.00, Risiko 0.04
- Top-Level: Score 0.96 → „gut durch Trainingsdaten gedeckt“

Zufälliger Prompt mit Generierung:

- Prompt: Coverage 0.51, Risiko 0.69
- Generiert: Coverage 0.25, Risiko 0.36
- Top-Level: Score 0.28 → „hohes Risiko / untypisch“

Die exakten Zahlen hängen vom Checkpoint, Space, Layer und k ab. Die
Rangordnung ist das Ziel: Trainingsmaterial wird gedeckt, neue/random Texte
werden als Risiko sichtbar.

## Spaces und Layer

- `residual`: Embedding (L0) und Residualstrom nach jedem Block.
- `mlp`: FFN/MLP-Ausgabe (Default `hidden`; `output` ist konfigurierbar).
- `attention`: Attention-Ausgabe vor dem Residual-Add.
- `logits`: Next-Token-Logits.

Default für Voronoi: `residual` und `mlp` (`voronoi.spaces`). Attention und
Logits können im Hyperparameter-Formular oder per Config aktiviert werden.
Für jeden Space/Layer werden eigene Seeds, Coverage-Bälle und k-Means-Regionen
gebaut.

## Reproduktion

Voller Lauf über die GUI:

```bash
python3 zarathustra.py
```

Danach im Pipeline-Tab „Training starten“ (oder vorhandene Artefakte laden).
Voronoi wird für `voronoi.spaces` gebaut, standardmäßig `residual` und `mlp`.

Quick-Smoke-Test:

```bash
python3 zarathustra.py \
  --run-dir /tmp/zara_smoke \
  --no-server --quick --train --steps 15 --max-chars 8000 \
  --spaces residual,mlp --no-browser
```

API:

```bash
curl 'http://127.0.0.1:8765/api/voronoi/layers?k=16'
curl 'http://127.0.0.1:8765/api/voronoi/layer?space=mlp&layer=1&k=16&sample=2000&pca_dims=2'
curl -X POST 'http://127.0.0.1:8765/api/generate' \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"Der Mensch ist ein Seil,","max_tokens":16,"use_training_context":true}'
```

Wichtige Dateien:

- `zarathustra_lab/voronoi.py` — Seeds, Coverage-Bälle, k-Means-Regionen.
- `zarathustra_lab/pipeline.py` — Kontext-Alignment, Segment-Risiko, API-Payload.
- `zarathustra_lab/live.py` — Live-Voronoi für alle gewählten Spaces.
- `static/app.js` / `static/index.html` — Space-Auswahl, Risiko-Tabelle,
  Trainingskontext-Checkbox.

## Grenzen

- Coverage ist nur so gut wie die verwendeten Aktivierungen und den Checkpoint.
- Ein kleines/untertrainiertes Modell kann Trainingssätze mit niedriger
  Modell-Likelihood bewerten; bei gefundenem Kontext wird das für den Prompt
  nicht als Halluzination gewertet.
- Ein hoher Coverage-Wert bedeutet nicht automatisch „wahr“ oder „sinnvoll“;
  er bedeutet „im Feature-Raum durch Trainingspunkte gedeckt“.
- Die Coarse-Regionen sind eine zweite, gröbere Sicht; die exakte Coverage
  bleibt die primäre Metrik.
