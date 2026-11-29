# Capability-first: kostenlose Modelle, APIs und GPU-Training (29.11.2026)

## Korrektur nach dem ersten echten GPU-Lauf (29.11.2026)

Der erste Qwen2.5-1.5B-Run mit FP16 war ein **technischer Scheinerfolg**:
das Run-Manifest meldete `completed`, aber der Trainer loggte
`grad_norm: NaN` und `eval_loss: NaN`, alle 196 LoRA-B-Matrizen blieben
Null und die 18 Holdout-Antworten waren unverändert (0/18 gegen 0/18).
Der Adapter aus diesem Lauf darf **nicht** in Produktion eingesetzt werden.

Der korrigierte `v2`-Lauf lädt Qwen in `float32` und trainiert ohne
FP16/BF16-Autocast. Das ist langsamer und benötigt mehr VRAM, soll aber
numerische Über-/Unterläufe auf T4/P100 vermeiden. Zusätzlich prüft die
Trainingspipeline nun Loss, Eval-Loss, Gradientennorm und **tatsächliche
nicht-null, endliche LoRA-B-Gewichte**. Jeder Fehler bricht den Run ab und
hinterlässt `status: failed` statt `completed`.

**Wichtig:** Die Korrektur ist eine zu testende technische Maßnahme,
**kein** Nachweis einer stabilen neuen GPU-Schulung oder höherer
Modellqualität. Kostenfreie GPU-Laufzeiten sind nicht garantiert.
Ein fehlerfreier Trainingslauf mit unveränderten Fähigkeiten wäre zwar
ein technischer Erfolg, aber noch kein Capability-Gewinn.

Der neue Output-Pfad ist
`artifacts/sft/offline_v1_qwen25_free_gpu_v2` (nicht den alten FP16-Adapter
überschreiben). Der ZIP-Export verwendet denselben neuen Pfad.

## Sofortiger Trainingspfad

**Die erste GPU-Runde benutzt Qwen/Qwen2.5-1.5B-Instruct, nicht SmolLM2-135M.**
Das Open-Weight-Modell steht unter Apache-2.0. Der Basismodell-Commit
`989aa7980e4cf806f80c7fef2b1adb7bc71aa306` ist unveränderlich fixiert;
`transformers==4.46.3` aus dem Repository unterstützt Qwen2.5.

- Skript: `python training/run_free_gpu.py`
- Notebook: [training/notebooks/free_gpu_qwen25.ipynb](notebooks/free_gpu_qwen25.ipynb)
- Konfiguration: [sft_lora_offline_v1_qwen25_free_gpu.yaml](configs/sft_lora_offline_v1_qwen25_free_gpu.yaml)
- Eingabedaten: ausschließlich 300 algorithmisch erzeugte offline-v1-Aufgaben
  (Seed 42, 100 Mathematik / 100 JSON / 100 simulierte Tool-Auswahl)
  nach dem bereits dokumentierten Owner-Review.
- 90/10-Pilot-Split mit `--require-approved`. Ein solcher zufälliger Split
  ersetzt **keinen** unabhängigen Benchmark. Daher wird zusätzlich die
  separate 18-Fall-Suite `evaluations/offline_v1/independent_holdout_v1.json`
  gegen Basismodell und LoRA verglichen.
- LoRA, ein Epochendurchlauf, niedrige Lernrate 5e-5, float32 (kein FP16), CUDA und
  Gradient-Checkpointing. Auf einer 16-GB-GPU als Pilot ausgelegt;
  tatsächlicher Speicherbedarf und Laufzeit sind erst bei Ausführung bekannt.
- Kein Pretraining von Grund auf und kein Trainieren eines Frontier-Modells.
  Eine messbare Änderung auf 18 Beispielen ist noch kein genereller
  Qualitätsbeweis.

## Kostenlose GPU: Priorität

1. **Kaggle Notebooks:** Gratis-Notebook-GPU (laut offiziellen Kaggle-Dokumenten
   Tesla P100). GPU-Zuteilung, Quote und verfügbare Sitzung müssen im
   angemeldeten Konto geprüft werden. [Kaggle-Dokumentation](https://www.kaggle.com/docs/notebooks).
2. **Google Colab Free:** kostenlose GPU/TPU-Nutzung, aber GPU-Typ, Zeit,
   Quote und Verfügbarkeit variieren. Eine gratis T4 darf nicht als garantiert
   dargestellt werden. [Offizielle Colab-FAQ](https://research.google.com/colaboratory/faq.html).
3. **GitHub Actions:** Nur für Offline-Daten-Generierung und kleine CPU-Smokes,
   **keine gratis NVIDIA-GPU** im bestehenden Standard-Workflow.
4. **Hetzner-Server:** Nicht automatisch mit NVIDIA-GPU ausgestattet. Kein
   kostenpflichtiger GPU-Server ohne ausdrückliche Owner-Freigabe.

**Der Assistent kann ohne Zugriff auf eine laufende Kaggle-/Colab-Sitzung keine
GPU-Zeit zuteilen oder auf deren Konto einen Trainingslauf starten.** Die
Notebook-Vorlage benötigt daher einmal das Starten in einem tatsächlich
kostenlosen GPU-Runtime. Alles ab der ersten Zelle ist dann reproduzierbar.

## Beste offene Basis-Kandidaten für AION-U1

| Modell | Rolle | Einschränkung |
|---|---|---|
| [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) | Jetzt ausführbarer LoRA-Pilot, Apache-2.0 | Nur Text, kein Nachweis von Frontier-Niveau |
| [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) | Nächste Architekturkandidatur, Apache-2.0 | Benötigt `transformers>=4.51`; bestehender Pin 4.46.3 muss separat aktualisiert und getestet werden |
| [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) | Günstiger Kompatibilitäts-/Trainings-Smoke, Apache-2.0 | Kleines Modell, ebenfalls neuere Transformers |
| [SmolLM3-3B](https://huggingface.co/HuggingFaceTB/SmolLM3-3B) | Mittelfristig leistungsfähigerer Open-Weight-Pilot, Apache-2.0 | Höherer VRAM-Bedarf; 16 GB ggf. Quantisierung/QLoRA |
| [Gemma 3 1B](https://huggingface.co/google/gemma-3-1b-it) | Alternative nur nach Lizenzprüfung | Gemma Terms statt Apache-2.0, Zugang verlangt Zustimmung |

Keine dieser Modellwahlen ersetzt den Fähigkeitstest, Datenqualität oder die
Lizenzprüfung für die jeweiligen Datensätze. Größer ist nicht zwangsläufig
besser auf unserem spezifischen Holdout.

## Free API ist nicht Free Training

- [OpenRouter Free](https://openrouter.ai/collections/free-models/) ist
  **Inference**, nicht GPU-Zugang zum Verändern eigener Gewichte. Das
  `:free`-Kontingent ist begrenzt; Modellauswahl und Konditionen ändern sich.
  `openrouter/free` ist ein kostenloser Inferenz-Router.
- [Groq](https://console.groq.com/docs/rate-limits) bietet modellabhängige
  kostenlose API-Kontingente, aber keine beliebige GPU-Zeit zum Finetunen.
- [NVIDIA Build](https://build.nvidia.com/) bietet Test-Endpunkte, keine
  allgemein zugesicherte kostenlose externe Trainings-GPU.
- [Cloudflare Workers AI](https://developers.cloudflare.com/workers-ai/platform/pricing/)
  bietet einen täglichen Free-Neuron-Rahmen, aber mehrere neue leistungsstarke
  Modelle verlangen ausdrücklich einen kostenpflichtigen Plan.

**Verbindliches Gate:** Kostenfreie Modellantworten sind nicht automatisch
zur Distillation/Fine-Tuning unseres konkurrierenden Modells erlaubt. Nur
nachgewiesen berechtigte Quellen dürfen in Training wandern. Bis dahin nutzen
wir die algorithmisch selbst erzeugten und ausdrücklich freigegebenen Daten.

## Starten

1. Auf [Colab](https://colab.research.google.com/) oder
   [Kaggle](https://www.kaggle.com/code) anmelden und **kostenlose**
   NVIDIA-GPU-Laufzeit auswählen.
2. Das Notebook über GitHub öffnen bzw. importieren; Internetzugang für
   das öffentliche Repository und Hugging-Face-Modelldownload zulassen.
3. Alle Notebook-Zellen ausführen. Das Skript bricht ohne CUDA, mit zu wenig
   VRAM, falscher Modellrevision, fehlender Lizenzfreigabe, PII oder unprüfbaren
   Trainingsdaten ab.
4. Nach `status: completed` werden Base und Adapter auf der 18-Fälle-Suite
   verglichen. Report und LoRA-Safetensors-Adapter sichern.
5. Vor Übernahme in TankAICore sind größere **wirklich unabhängige**
   Evaluationssuites sowie Sicherheits- und Deploymenttests erforderlich.

**Nicht automatisch bezahlen**: keine zusätzlichen Compute Units, kein
Colab Pro/Pay-as-you-go, keine Kreditkarten-Hinterlegung, kein NVIDIA-GPU-
Cloud-Server, keine OpenRouter-Paid-Modelle.
