# SFT in Google Colab (kostenlos)

**Aktueller Capability-first-Einstieg:** [FREE_GPU.md](FREE_GPU.md) und das
[GPU-Notebook](notebooks/free_gpu_qwen25.ipynb). Dort werden ausschließlich die
300 ausdrücklich freigegebenen Offline-v1-Daten ohne externe Teacher-API
verwendet. Die nachfolgenden Abschnitte dokumentieren den früheren
Open-Weight-Teacher-Piloten.

Wenn keine eigene NVIDIA-GPU verfügbar ist, kann Colab Free zeitweise eine GPU
(z. B. Tesla T4 mit 16 GB) bereitstellen. **Kostenloser GPU-Zugang ist nicht
garantiert**; GPU-Typ, Limits und Verfügbarkeit wechseln. Vor Ausführung immer
kontrollieren, dass keine kostenpflichtige Laufzeit ausgewählt wurde.

Voraussetzungen: ein Google-Konto. Die GPU-Auswahl faellt unter
`Laufzeit > Laufzeittyp aendern > T4 GPU`.

## 1. Repo klonen

```python
!git clone https://github.com/Reznap87/aion-u1.git
%cd aion-u1
```

Falls das Repo privat ist, zuerst einen Token in Colab hinterlegen und die URL
damit bauen; den Token nicht hier hineinschreiben.

## 2. Train-Extras installieren

```python
!pip install -e '.[train]'
```

Python 3.10–3.13 verwenden: `transformers==4.46.3` pinnt
`tokenizers>=0.20,<0.21`, und davon gibt es keine Wheels fuer Python 3.14+.

## 3. Trainingsdaten einlegen

`data/generated/` ist in `.gitignore`; die freigegebenen Saetze der Open-Weight-
Piloten sind versioniert und landen mit dem Klon:

- `data/verified/pilot_open_train.jsonl`
- `data/verified/pilot_open_eval.jsonl`

Die Config `training/configs/sft_lora_open.yaml` verweist bereits auf diese
Pfade. Eine Ablehnung durch `require_training_approval` bedeutet: eine Zeile hat
`training_approved: false` — dann keine freigegebenen Daten erzeugen, nicht die
Pruefung abschalten.

## 4. Config: fp16 fuer Turing

Die T4 (Turing, sm_75) unterstuetzt **kein bf16** — die Config hat
`bf16: false, fp16: false`. Fuer Colab:

```python
import pathlib
p = pathlib.Path("training/configs/sft_lora.yaml")
p.write_text(
    p.read_text(encoding="utf-8").replace("fp16: false", "fp16: true"),
    encoding="utf-8",
)
```

`model.license_acknowledged: true` steht in der Committeden Config; die
Grundlage ist Apache-2.0 (Qwen2.5 bis 1.5B) ohne MAU-Schwelle —
<https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/blob/main/LICENSE>. Ohne
diese Freigabe weigert sich `train-sft`.

## 5. Training starten

```python
!aion-u1-train-sft --config training/configs/sft_lora_open.yaml
```

Ergebnis: `artifacts/sft/pilot_open/run_manifest.json` (Datenhash, Revision,
Paketversionen, Seed, Git-Commit, Metriken). `status` muss `completed` sein;
ein Abbruch steht als `failed`.

Die freigegebenen Trainingssaetze stammen aus `configs/teachers.open.yaml`
(Apache-2.0, MIT, NVIDIA Open Model License); der Befund steht in
`reports/licence-review.md`.

## 6. Ergebnis messen

```python
!aion-u1-evaluate-model \
  --base-model Qwen/Qwen2.5-1.5B-Instruct \
  --adapter artifacts/sft/pilot_open/final_model \
  --suite evaluations/capability_suite/benchmark_hard_v1.yaml \
  --device cuda \
  --output reports/eval-pilot.json
```

Dasselbe laeuft lokal ohne GPU (nur langsam) und ohne Adapter gegen das
Basismodell als Baseline. Der Report traegt denselben AION-Index und dieselbe
Aggregation wie die Lehrer-Messung — dafuer ist der Wert vergleichbar.

Auf CPU dauert ein Fall mehrere Minuten; `--limit 3` gibt einen Schnelltest.
Multimodale Faelle werden lokal noch nicht ausgefuehrt (`latency_ms 0`,
`error` gesetzt) — auf GPU mit einem sehenden Modell laufen sie.

## 7. Artefakte sichern

```python
from google.colab import files
!zip -r sft_pilot.zip artifacts/sft/pilot
files.download("sft_pilot.zip")
```

Die Session loescht den Arbeitsspeicher nach der Laufzeit — Manifest und
Checkpoints herunterladen, bevor die Verbindung dropt.
