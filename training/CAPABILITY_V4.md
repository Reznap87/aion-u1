# AION-U1 V4: genehmigte Mathematik und Replay

Am 29.11.2026 hat der Projektinhaber die 384 verifizierten Mathematikbeispiele aus `math-curriculum-v1` (Seed 20261130, 48 pro Familie) ausdrücklich freigegeben. Die Freigabe gilt nur diesem Datensatz. Zusätzlich werden die bereits freigegebenen 384 `offline-v2`-Beispiele erneut verwendet. Keine Teacher-API oder kostenpflichtige GPU.

Der FP32-LoRA-Pilot startet neu vom unveränderten Qwen2.5-1.5B-Instruct-Basismodell. Die V3-Gewichte dienen ausschließlich als Vergleich, bleiben unverändert und werden nicht weitertrainiert. Der neue Pilot trainiert mit 3e-5 Lernrate; diese konservative Wahl ist experimentell und keine nachgewiesene Optimierung.

- Training: 576 Beispiele (384 Mathematik, 96 JSON, 96 simulierte Tool-Auswahl).
- Validierung: 192 Beispiele (128 Mathematik, 32 JSON, 32 Tool-Auswahl). Ganze Familien bleiben getrennt.
- Drei separate Testkataloge: 18 + 18 + 20 = 56 Aufgaben. Der neue Katalog enthält 12 Mathe-, 4 JSON-, 4 Tool-Aufgaben. Keine blinde oder umfassende Leistungsbewertung.

## Kostenlos in Colab

[Notebook öffnen](https://colab.research.google.com/github/Reznap87/aion-u1/blob/main/training/notebooks/free_gpu_qwen25_v4.ipynb). In einer frischen Laufzeit eine tatsächlich verfügbare kostenlose GPU auswählen; keine Compute Units erwerben. Alle Zellen ausführen und bei Aufforderung die unveränderte Originaldatei `aion-u1-qwen25-v3-results.zip` hochladen. Deren SHA-256 wird geprüft. Nur zwei Adapterdateien werden aus dem Archiv extrahiert; keine Pickle-Dateien werden ausgeführt. Der Upload bleibt in der eigenen Notebook-Sitzung.

Der Runner prüft die freigegebenen Daten, trainiert den neuen Adapter, prüft endliche und geänderte Gewichte und wertet V3 und V4 auf denselben drei Suites unter denselben Bedingungen aus. Der technische Fortschrittscheck verlangt einen zusätzlichen korrekten Rechenfall in der neuen Suite ohne verlorene korrekte Fälle auf allen drei Suites. Die bisherigen Suites sind bekannte Entwicklungstests. Das Ergebnis ist keine Produktionsfreigabe.

Die exportierte Datei `aion-u1-qwen25-v4-results.zip` enthält Adapter, Manifest, Preflight und Vergleichsberichte. Ein technisch erfolgreicher Lauf mit abgelehnter Qualitätsbewertung wird ebenfalls exportiert. `decision.json` dokumentiert die Entscheidung. CI überprüft ausschließlich den CPU-Datenpreflight und die Notebook-Syntax; ein GPU-Ergebnis ist erst nach echter Notebook-Ausführung nachgewiesen.
