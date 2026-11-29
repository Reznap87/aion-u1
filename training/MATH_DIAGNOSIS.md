# AION-U1 – Mathematik-Diagnose nach den GPU-Runs V2/V3

Stand: 29.11.2026. Basis sind die vom Projektinhaber in diesem Chat
bereitgestellten ZIP-Dateien. **Kein neuer GPU-Trainingslauf**.

## Quellen und Reproduzierbarkeit

- V2 ZIP: `aion-u1-qwen25-free-gpu-results (1).zip`,
  SHA256 `5e11beb7763cc5b9d8e6bdffe20ad8936d9b15edaa1e9239c916e9dcd494490e`.
- V3 ZIP: `aion-u1-qwen25-v3-results.zip`,
  SHA256 `451f02cddc8bf474d5f08179e357b65f50e7cd6ed30c80d933f938c3acbd3e89`.
- V2 V1-Testbericht SHA256:
  `8430bae16d9718e8a44eb5592063920c31061158d2159a77f487fb9a0937fb2b`.
- V3 V1-Testbericht SHA256:
  `716003fdc56e5608d980d3d4da8cc6e8346798130413455ca1a62d8496855522`.
- V3 neuer V2-Testbericht SHA256:
  `aa994cfa0df34611598c4145f9f90c377aa897f9927d0043c3189a57de69327c`.

Die ZIP-Dateien sind **nicht** ins öffentliche GitHub-Repository hochgeladen
worden. Die Quelldateien bleiben beim Projektinhaber. Die folgenden Zahlen
wurden aus den enthaltenen JSON-Berichten gelesen.

## Kleiner Vergleich (strenge Wertung)

| Getestetes Modell | Holdout V1: Gesamt | Rechnen | JSON | simulierte Tool-Auswahl |
| --- | ---: | ---: | ---: | ---: |
| Gepinntes Basismodell Qwen2.5-1.5B | 0/18 | 0/6 | 0/6 | 0/6 |
| LoRA V2 | 8/18 | 0/6 | 3/6 | 5/6 |
| LoRA V3 | 9/18 | 0/6 | 3/6 | 6/6 |

V3 auf der **neuen** Holdout-V2-Suite: **8/18**, davon
**1/6** Rechnen, **5/6** JSON, **2/6** simulierte Tool-Auswahl.
Auf dieser zweiten Suite wurde der frühere LoRA-V2-Adapter **nicht**
ausgeführt; ein direkter V2/V3-Vergleich wäre hier unzulässig.

## Echte mathematische Schwachstellen

- Holdout V2 `reason.ratio` (18 von 45 in Prozent):
  Basismodell `40` korrekt, V3 `32` falsch.
- Holdout V2 `reason.average`:
  Basismodell nicht bestandene/abgeschnittene Antwort, V3 `10` korrekt.
- Holdout V1 `math.division` (936 ÷ 12):
  Basismodell `Die ganze Zahl, die 936 geteilt durch 12 ergibt, ist 78.`
  **inhaltlich korrekt**, aber wegen Formatvorgabe nicht bestanden;
  V2 `45`, V3 `47`, beide inhaltlich falsch.
- V3 auf Holdout V1 blieb bei Rechnen **0/6**. Ein allgemeiner
  Mathematikfortschritt ist nicht nachgewiesen.

Der bisherige semantische Diagnostik-Regex erkannte den Satz
`... ergibt, ist 78.` nicht, obwohl das explizit formulierte Endergebnis
korrekt ist. Der Code erkennt nun auch Verben wie `ist`, `lautet`,
`ergibt` und `beträgt`, jeweils nur direkt vor einer **am Antwortende**
stehenden Zahl. Die strenge Endwertung **bleibt unverändert**.
Diese Diagnose ist konservativ; sie ersetzt keine mathematische
Herleitung oder komplette Verifikation.

## Neue, zunächst gesperrte Datenfabrik

```bash
python -m aion_u1.training.math_curriculum \
  --output-dir build/math_curriculum_v1 \
  --count-per-family 48 --seed 20261130
```

Es entstehen 384 verifizierbare Beispiele in **acht** Familien:
Rabatt/Prozentrechnung, ganzzahlige Division, Ziffernsummen, Uhrzeiten,
Divisionsrest, Rundung, Lagerbestandsrechnung und Schnittmengen.

Jedes Ergebnis wird deterministisch berechnet und mit `exact_match`
verifiziert. Der Export enthält ausschließlich
`training_approved: false` und `license: unreviewed`.
Die CI kontrolliert Anzahl, Duplikate, Datenschutz, Provenienz, den
Verifier, exakte Prompt-Überschneidungen und eigene Familien gegen die
bisherigen Holdouts. Keine kostenpflichtigen API- oder GPU-Aufrufe.

**Wichtig:** Die bereits erfolgte Freigabe der 384 früheren
`offline-v2`-Beispiele gilt **nicht** für diese neuen
`math-curriculum-v1`-Beispiele. Es ist noch keine mathematische
Weiterbildungsrunde genehmigt oder gestartet. Der nächste Schritt ist eine
erneute, klar begrenzte Owner-Prüfung und Freigabe, danach ein
familiengetrennter Train/Eval-Split und ein neuer unabhängiger
Mathematik-Holdout **vor** einem späteren GPU-Training.

Weder der V2- noch der V3-Adapter wurde überschrieben oder produktiv
in TankAICore eingesetzt.
