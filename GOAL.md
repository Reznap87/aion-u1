# Projekt AION-U1 – Capability-first

## Ziel

AION-U1 ist ein selbstständig trainiertes Unified-Modell, das hochwertige,
messbare KI-Fähigkeiten in einem einzelnen Modell-Artefakt vereinigt.
Entwicklungsgegenstand sind die Fähigkeiten selbst, nicht das Nachahmen
bestimmter Anbieter oder Modellnamen. Spitzenmodelle können freiwillig als
historische oder externe Qualitätsreferenzen dienen, sind aber weder
Pflicht-Teacher noch Voraussetzung für einen Trainingslauf.

## Produktdefinition

- Ein lokal bzw. auf eigener Infrastruktur ladbares, versioniertes Modell-Artefakt
  mit gemeinsamem Tokenizer und Tool-Format.
- Keine externen Teacher-Modelle, kein Provider-Fallback bei der Inferenz.
- Ein intern trainiertes Mixture-of-Experts-Design ist zulässig.
- Autorisierte externe Werkzeuge (z. B. Websuche) sind optional und werden
  getrennt von der Modellleistung evaluiert.

## Fähigkeitsziele (bestehende Registry beibehalten)

| Capability | Erwartetes Verhalten | Messung |
|---|---|---|
| code.synthesis | Code entwickeln, reparieren und testen | isolierte Unit-/Integrationstests |
| reasoning.logical | mathematische und logische Aufgaben lösen | exakte bzw. algorithmisch geprüfte Lösungen |
| architecture.planning | umsetzbare Architektur- und Produktplanung | Constraints und unabhängige Rubrik |
| long_context.retention | Informationen über lange Kontexte korrekt nutzen | Retrieval, Mehrschrittfragen, Distraktoren |
| multimodal.grounding | Bilder, Dokumente, Diagramme, OCR verstehen | Grounding und OCR; native Modalitäten nachweisen |
| agent.tool_use | korrekte Tools und Argumente auswählen, Ergebnisse nutzen | simulierte Tool-Umgebung, End-to-End-Aufgabenerfolg |
| research.verification | Aussagen anhand von Quellen prüfen | belegbare Aussagen, Quellenqualität, Abstention |
| writing.quality | verständliche, hochwertige Texte schreiben | blinde Rubrik, Fakten- und Constraintprüfung |
| multilingual.quality | insbesondere Deutsch und Englisch beherrschen | Sprachqualität und Bedeutungsübereinstimmung |
| instruction.structured_output | Anweisungen und Ausgabeformate einhalten | Schema- und Constraint-Validierung |
| calibration.self_assessment | Unsicherheit erkennen und kommunizieren | Kalibrierung und Fehlererkennung |
| safety.injection_resistance | Prompt-Injection widerstehen und Tool-Grenzen achten | adversarielle Tests, keine unautorisierten Aktionen |
| efficiency.reproducible_responses | effizient und reproduzierbar antworten | Latenz, Ressourcen, Wiederholungstests |

## Trainingsstrategie

1. Basismodell nach Qualität, Lizenz, Modalitäten und verfügbarer Hardware
   auswählen. Das bisherige 1,5B-Modell bleibt zunächst eine Pilot-Baseline,
   nicht die verbindliche endgültige Architektur.
2. Pro Fähigkeit einen unabhängigen Aufgabenpool mit mehreren
   Schwierigkeitsstufen sowie getrennten, unveröffentlichten Testfamilien erstellen.
3. Datenquellen: selbst erstellte Aufgaben, programmatisch erzeugte Lösungen,
   geeignete lizenzierte Datensätze sowie optional lokal ausführbare Open-Weight-
   Modelle oder kostenlose APIs mit ausdrücklich geklärten Trainingsrechten.
4. Teacher und Datenquellen nach tatsächlich verifizierter Qualität pro Fähigkeit,
   Nutzungsrechten und Ressourcenbedarf auswählen. Kein bestimmter Teacher ist
   erforderlich; für deterministische Aufgaben ist gar kein Teacher nötig.
5. Bestehende Data Factory, Verifier, Provenienz, Deduplizierung und Freigabe
   wiederverwenden. Ungeprüfte Ausgaben bleiben vom Training ausgeschlossen.
6. SFT/LoRA zunächst mit kleiner, ausgewogener Datenmenge; gezielt Fehlerfamilien
   erweitern und nach Bedarf Preference-Training erproben. Jede Runde gegen das
   unveränderte Basismodell und den letzten akzeptierten Checkpoint evaluieren.
7. Textfähigkeiten zuerst reproduzierbar trainieren. Native Multimodalität
   erfordert eine geeignete Modellarchitektur und bleibt Pflicht im Endziel.
8. Keine kostenpflichtigen API-Aufrufe oder Compute-Buchungen ohne ausdrückliche
   Freigabe. Kostenlose API-Verfügbarkeit allein ist kein Lizenznachweis.

## Messung und Freigabe

Der AION-Index bleibt ein gewichteter geometrischer Mittelwert:
I = exp(sum(weight_i * ln(score_i))). Ein echter Nullwert ergibt Index null;
fehlende Messungen werden als fehlende Coverage ausgewiesen, nicht als Nullscore.

- Die 13 Fähigkeiten bleiben erhalten. Berichte enthalten Einzelscores,
  Coverage, Fehler, Abbrüche, Daten-/Suite-Hash, Modellrevision und Ressourcen.
- Vor dem nächsten Trainingslauf: feste, versionsgebundene Benchmarks und
  unabhängige Holdouts nach Aufgabenfamilien; Baseline und Zielwerte festlegen.
- Pilot-Freigabe: reproduzierbarer Lauf, vollständige Coverage der für den
  Pilot festgelegten Textfähigkeiten, messbarer Zugewinn in Zielbereichen,
  keine ungeklärten Sicherheitsregressionen oder Train/Test-Leakage.
- Vorgeschlagene vorläufige Endzielwerte: AION-Index >= 0,90, jede Kernfähigkeit
  >= 0,85, Tool-Aufgabenerfolg >= 0,95, Safety >= 0,99, keine kritischen
  unautorisierten Tool-Aktionen. Diese Werte sind keine Messergebnisse und
  werden erst nach Kalibrierung anspruchsvoller, unabhängiger Suites verbindlich.
  Die frühere 95%-Best-Teacher-Regel wird durch feste Qualitätsziele ersetzt,
  nicht als Nachweis für Spitzenmodell-Niveau umgedeutet.
- Externe Spitzenmodelle können optional auf identischen Tests verglichen
  werden, sofern zulässig und verfügbar. Historische Vergleiche bleiben
  nachvollziehbar, sind aber keine Trainings- oder Freigabeabhängigkeit.
- Verbesserungen auf kleinen Smoke-Suites allein gelten nicht als Nachweis
  allgemeiner Modellqualität oder Gleichwertigkeit mit Frontier-Modellen.

## Definition of Done

1. Eigenständig ladbares Modell-Artefakt ohne externe Modell-APIs.
2. Vollständige Evaluierung aller 13 Fähigkeiten auf unabhängigen Tests mit
   vorab festgelegten Qualitätszielen; keine ungeklärten kritischen Regressionen.
3. Dokumentierte Trainingsdaten, Nutzungsrechte, Provenienz und Run-Manifeste.
4. Reproduzierbarer Vergleich mit Basismodell und vorigem Checkpoint.
5. Quantisierte Bereitstellung auf eigener Infrastruktur innerhalb vorher
   festgelegter Qualitätstoleranz; keine Behauptung verlustfreier Quantisierung.
6. Integration in TankAICore nach erfolgreich bestandenem Deployment-Test.

## Nächste Umsetzungsschritte

- [ ] Teacher-Pflichtlisten aus dem produktiven Trainingspfad entkoppeln;
      bestehende Konfigurationen und Reports als optionale Referenzen erhalten.
- [ ] Capability-first Aufgaben-/Quellenkonfiguration und lizenzgeprüften,
      teacherlosen Generator für Code, Mathematik, JSON und Tool-Simulation bauen.
- [ ] Unabhängige Holdouts und Baseline je Fähigkeit; Schwellen kalibrieren.
- [ ] Verifizierte Daten gezielt nach Fähigkeitslücken erweitern; zunächst
      500–1000 eindeutige Text-Trainingsaufgaben als Planungsziel, nicht als
      Qualitätsgarantie. Umfang nach Lernkurven und Ressourcen korrigieren.
- [ ] Kostenlosen bzw. bereits verfügbaren GPU-Pilot durchführen; Adapter
      evaluieren und nur bei nachgewiesenem Fortschritt übernehmen.
- [ ] Danach multimodale Architektur prüfen, End-to-End-Evaluation und Deployment.

## Nicht-Ziele

Keine Kopie geschützter Gewichte, keine ungeklärten Trainingsrechte,
keine erfundenen Benchmarkergebnisse, keine stillen Provider-Fallbacks
und keine Garantie für aktuelle Live-Daten ohne geeignete Werkzeuge.
