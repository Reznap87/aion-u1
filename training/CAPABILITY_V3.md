# AION-U1 – V3 Qwen GPU-Training: Besitzerfreigabe und reproduzierbarer Start

## Neue ausdrückliche Freigabe (29. November 2026)

Der Projektinhaber hat im Gespräch die **384 selbst erzeugten, verifizierten
Offline-v2-Kandidaten** ausdrücklich für Training freigegeben („ja“).
Der Geltungsbereich ist eng begrenzt:

- Generator: `offline-v2`, `count_per_family=32`, `seed=20261129`
- Exakt zwölf Familien über `reasoning.logical`,
  `instruction.structured_output`, `agent.tool_use`
- Keine externen Teacher-Ausgaben und keine externen Modell-API-Anfragen
- Keine personenbezogenen Daten oder Secrets
- Kein anderes Modell, keine anderen später erzeugten Datensätze durch diese
  Freigabe automatisch genehmigt
- Keine Freigabe bezahlter Dienste oder Compute-Ressourcen

Die Online-CI erzeugt die 384 Beispiele **reproduzierbar erneut**, prüft IDs,
Provenienz, Aufgabenfamilien, Datenschutz, Verifier-Ergebnisse und die beiden
unabhängigen 18-Fall-Holdouts. Erst dann zeichnet sie die Freigabe über
`aion-u1-approve-sft --license AION-U1-self-generated-owner-approved-v2
--operator Reznap87 --confirm-all --block-pii` auf. Das ist eine
Freigabe-/Provenienzkennzeichnung für selbst erzeugte Daten, kein
automatischer Rechtsnachweis für fremde Daten.

## Datenaufteilung für V3

| Daten | Beispiele |
|---|---:|
| Autorisierte und verifizierte Beispiele | 384 |
| Training | **288** (je 3 Familien pro Capability) |
| Interne Validation | **96** (je 1 vollständige Familie pro Capability) |
| Separate, eingefrorene Holdouts | **2 × 18** Beispiele; nicht in Training oder Validation |

Dieses Verfahren ist stärker als der bisherige zufällige 90/10-Split.
Die bisherigen Adapter und Auswertungen bleiben unverändert.

## Trainieren – nur mit verfügbarer Gratis-GPU

[Neues V3-Notebook in Colab öffnen](https://colab.research.google.com/github/Reznap87/aion-u1/blob/main/training/notebooks/free_gpu_qwen25_v3.ipynb)

1. Eine **kostenlose** Colab-/Kaggle-GPU-Laufzeit (z. B. T4 mit 16 GB) wählen.
   Kein Colab Pro, keine kostenpflichtigen Compute Units und kein Paid-API-Key.
2. Notebook **in einer frischen Laufzeit** öffnen und alle Zellen ausführen.
3. Das Skript `training/run_free_gpu_v3.py` generiert, verifiziert, genehmigt
   und splittet die exakt erlaubten Daten. Bei Abweichungen bricht es ab.
4. Die Trainingskonfiguration verwendet Qwen2.5-1.5B-Instruct mit gepinnter
   Revision, stabilem Float32-LoRA, einer Epoche und 5e-5 Lernrate.
   `health.py` blockiert NaN/Inf und LoRA-Adapter ohne Gewichtsänderung.
5. Nach Training werden **beide** unabhängigen Test-Suites mit demselben
   Basismodell und dem neuen Adapter, 48 Ausgabetokens, überprüft.
6. Nur bei vollständig erfolgreichem Training das ZIP
   `aion-u1-qwen25-v3-results.zip` herunterladen und zur Bewertung bereitstellen.

Der Ausgabeordner `artifacts/sft/offline_v2_qwen25_free_gpu_v3` ist
**neu und getrennt**. Dieser V3-Versuch startet erneut vom gepinnten
Qwen-Basismodell: Er **setzt das vorangegangene V2-LoRA-Training nicht direkt
fort**. Für einen direkten V2-vs-V3-Gewichtevergleich muss der vorherige
Adapter separat bereitgestellt und bei identischer Suite ausgewertet werden.

Es ist *keine* automatisierte GPU-Zuteilung über den GitHub-Connector
möglich. CI führt nur die Datenfreigabe und den Preflight auf CPU durch.
`training --completed` darf erst nach tatsächlicher kostenloser
GPU-Ausführung behauptet werden.

## Online-CI und sicherer Betrieb

```bash
python training/run_free_gpu_v3.py --prepare-only
```

Dieses Kommando benötigt keine GPU, lädt keine externen Modellgewichte und
verlangt kein Teacher-API-Guthaben. Es prüft alles bis zur Trainingsbereitschaft
und hinterlegt `build/offline_v2/approval_preflight.json`. Der GitHub-Job
`offline-v2-approved-v3-preflight` archiviert die Ergebnisse 30 Tage.

Kein Production-Deployment in TankAICore, bevor Vergleich, Sicherheitsprüfung
und kritische Regressionstests erfolgreich abgeschlossen sind.
