# AION-U1 Capability-first: Iteration 2

> **Update 29.11.2026:** Die 384 neuen Beispiele sind jetzt ausdrücklich vom
> Projektinhaber freigegeben; die neue Dokumentation zu Freigabe und Training
> steht in [CAPABILITY_V3.md](CAPABILITY_V3.md). Die folgende Anleitung
> dokumentiert den damaligen Stand *vor* der Freigabe.

Status: **Datenfabrik, Verifier und unabhängige Vergleichsmessung vorbereitet**.
Das ist noch **kein** erfolgreiches weiteres GPU-Training.

## Ausgangspunkt: geprüfter Qwen2.5-1.5B-GPU-Adapter

Die vom Projektinhaber bereitgestellte ZIP `aion-u1-qwen25-free-gpu-results (1).zip`
enthält den erfolgreichen FP32-LoRA-Run mit 270 Trainings- und 30 internen
Evaluationszeilen (Run-Manifest `completed`, 196/196 nicht-null LoRA-B-Matrizen,
keine nicht-finiten Adaptergewichte). Im **kleinen** 18-Fall-Holdout wurden
8/18 strenge Treffer gemessen: 5/6 simulierte Tool-Auswahl, 3/6 JSON und
0/6 logisches Rechnen. Dieser Stand ist ein Meilenstein, aber kein
13-Capability-Nachweis oder Produktionsmodell.

## Neuer Datenpool: 384 Kandidaten, zwölf Familien

```sh
python -m aion_u1.training.offline_v2 \
  --output-dir build/offline_v2 \
  --count-per-family 32 \
  --seed 20261129
```

Ohne Teacher-API erzeugen und prüfen wir:

| Capability | Vier voneinander verschiedene Aufgabenfamilien |
|---|---|
| `reasoning.logical` | lineare Gleichungen, Zahlenfolgensummen, gerade Zahlen zählen, Matrixsummen |
| `instruction.structured_output` | Zahlen filtern, min/max/sum, verschachtelte Kontaktdaten, boolesche Regeln |
| `agent.tool_use` | öffentliche Suche auswählen, Dateimetadaten abfragen, Rechner auswählen, Zwei-Schritt-Plan |

**Alle 384 Beispiele sind lediglich `verified` und
`training_approved: false`.** Sie werden nicht durch den
früheren Owner-Review für die 300 offline-v1-Sätze freigegeben. Die Datei
`best_pending_approval.jsonl` wird nach erfolgreicher CI als
`aion-u1-offline-v2-pending-review` für 30 Tage bereitgestellt.

Die deterministischen Antworten können reproduziert werden. Vor einer
Freigabe sind dennoch Qualität, Lizenz, Datenschutz und etwaige
Daten-Duplikate zu überprüfen. Beispielsweise werden simulierter Toolplan
und echte Toolausführung bewusst getrennt ausgewertet.

## Evaluation

- Der **alte** 18er-Holdout `independent_holdout_v1.json` bleibt zur
  historischen Vergleichbarkeit unverändert, ist aber bereits eine
  bekannte Entwicklungsmessung.
- Der neue `independent_holdout_v2.json` wurde **vor** einem weiteren
  Training eingefroren; seine 18 neuen, separat formulierten
  Aufgabenfamilien werden nie als Trainingszeilen importiert.
- Der Evaluator schreibt ab jetzt *drei unterschiedliche Messgrößen*:
  `passed` (strenge Korrektheit inklusive Format), `semantic_correct`
  (eindeutig erkennbare richtige Antwort trotz Formatfehler),
  `format_compliant` (Format ohne Aussage über Richtigkeit).
  Semantische Diagnose mit Erklärtext ist **keine** Änderung des
  ursprünglichen strengen Scores und kann konservativ falsch-negative
  Fälle haben.

## Echte Familiendisjunktion für das künftige Training

Nach **neuer ausdrücklicher Freigabe** der v2-Daten können wir eine
Familiendisjunktion herstellen:

```sh
python -m aion_u1.training.family_split \
  --input build/offline_v2/approved.jsonl \
  --train-output build/offline_v2/sft_train.jsonl \
  --eval-output build/offline_v2/sft_eval.jsonl \
  --report reports/offline-v2-family-split.json
```

Die interne Evaluation enthält je eine ganze Aufgabenfamilie pro Capability,
die nicht in den Trainingsdaten vorkommt. Die **separate** 18-Fälle-Suite
bleibt davon ebenfalls unabhängig. Der Splitschutz verweigert
`training_approved: false`, unklare Lizenzen, doppelte Prompts,
unbekannte Generatoren oder eine fehlende Aufgabe-/Capability-Familie.

## Als nächstes – erst nach Freigabe

1. V2-Kandidaten kritisch prüfen und **explizite** neue Owner-Freigabe dokumentieren.
2. Family-Split und neue CUDA-Konfiguration für Qwen2.5-1.5B erstellen.
3. Auf tatsächlich verfügbarer kostenloser Colab/Kaggle-GPU trainieren,
   mit weiter aktivierten FP32-/NaN-/LoRA-Gewichtsgates.
4. Basismodell, bisherigen V2-Adapter und neuen Adapter auf identischen
   unabhängigen Tests vergleichen. Wichtig: alte Adapter auf andere
   Trainingsdaten **nicht ungeprüft überschreiben**.
5. Nur nach ausgewiesenem Fortschritt, Regressionstests und
   Sicherheitsprüfung für TankAICore zulassen.

Es werden **keine** kostenpflichtigen Modelle oder GPU-Zeiten gebucht,
und keine unfreigegebenen neuen Sätze trainiert.
