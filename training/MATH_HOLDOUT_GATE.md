# AION-U1 – unabhängiger Mathematik-Holdout und Regression-Gate

Stand: 29.11.2026. **Vorbereitung und Qualitätssicherung – kein weiteres GPU-Training.**

## Warum dieser Schritt nötig ist

Der bisherige V3-LoRA-Adapter war bei JSON und simulierten Toolaufrufen
besser als Qwen2.5-1.5B, zeigte aber auch Rechenfehler und Regressionen.
Die früheren Tests enthalten nur sechs Mathematikaufgaben je Suite. Ein
nochmaliges Training auf denselben Aufgaben würde deren Aussagekraft weiter
verringern.

Deshalb wurde **vor einer eventuellen nächsten Trainingsrunde** die neue
Datei `evaluations/offline_v1/independent_holdout_v3.json` fixiert:
**12 mathematische Aufgabenfamilien** plus **4 JSON- und 4 Tool-Aufgaben**
als Schutz gegen Regressionen. Die Aufgaben und Familien sind getrennt von
`offline-v2`, `math-curriculum-v1` und den bisher benutzten Holdouts.

Die neue Suite misst u. a. ggT/kgV, Median, Dreiecksfläche, Kombinationen,
Zahlenreihen, Verhältnisse, Primzahlen und Geschwindigkeitsrechnung.
Sie enthält keine gewollten Trainingsantworten und ist keine Grundlage für
einen neuen Daten-Freigabeentscheid. Zwölf Mathematikaufgaben sind weiterhin
eine kleine, durch die Entwicklung sichtbare Stichprobe.

## Exakter Modellvergleich

Ein künftiger Adapter wird auf exakt **derselben** gefrorenen Suite wie der
letzte Adapter getestet, unter gleichen Decoding-Parametern, derselben
fixierten Basismodell-Revision und denselben Eingaben. Ein CLI-Gate
übernimmt **nur echte Auswertungsberichte**, keine Modellgewichte:

```bash
python -m aion_u1.training.regression_gate \
  --reference reports/holdout-v3-previous-adapter.json \
  --candidate reports/holdout-v3-new-adapter.json \
  --output reports/math-promotion-gate.json
```

Die beiden Pfade sind **Beispiele**; diese Auswertungen existieren erst
nachdem die Adapter auf derselben Suite tatsächlich ausgeführt wurden.
Die ZIP-Dateien des Nutzers wurden nicht nach GitHub hochgeladen.

Das Gate verlangt:
- identische Suite (SHA-256), Basismodell-Identität, Tokenbudget und
  deterministische Decoding-Einstellung,
- vollständige, eindeutige IDs mit dokumentierten Antworten und
  Baseline-Verifikation; keine geänderten Base-Antworten,
- verschiedene, per SHA-256 identifizierte Adaptergewichte,
- mindestens einen zusätzlichen **streng korrekt beantworteten** Rechenfall,
- **keine** verlorenen bislang richtigen Antworten bei Rechnen, JSON oder
  simulierter Tool-Auswahl – inklusive semantischer Richtigkeit,
- keine fehlenden Capability-Familien und keine unvollständigen Ergebnisse.

Bei Ablehnung werden die Gründe und regressierten Case-IDs gespeichert.
Die CLI gibt einen Fehlercode zurück. Selbst ein `pass` ist **keine**
automatische Produktionsfreigabe: dafür braucht es neue, möglichst blinde
Tests, Sicherheitsprüfung und eine explizite Produktfreigabe.

## Status der Trainingsdaten

Die **384 neuen math-curriculum-v1-Beispiele** (Seed 20261130,
48 pro Familie) bleiben *nicht freigegeben*:
`training_approved: false`, `license: unreviewed`. Die ältere Freigabe für
384 Offline-v2-Kandidaten (Seed 20261129) ist nicht übertragbar.

Es wird weder ein neuer LoRA-Adapter trainiert noch ein kostenpflichtiges
Modell-API oder GPU-Angebot aufgerufen. Bestehende V2- und V3-Gewichte werden
nicht überschrieben.
