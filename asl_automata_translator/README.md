# Automata-Based ASL Translator (limited-vocabulary prototype)

Webcam → MediaPipe hand landmarks → SVM classifiers → **DFA / NFA / subset construction / FST** → English text, in a Tkinter desktop app.

> **Scope and honesty.** This is *not* a general ASL translator. It supports (1) fingerspelling A–Z, (2) 30 configurable vocabulary signs, (3) 9 predefined multi-sign phrase patterns. ASL grammar, facial expression, and unrestricted sentences are out of scope.
> **No trained models, datasets, or accuracy numbers ship with this project.** You record the data (`docs/DATA_COLLECTION_GUIDE.md`), train, and measure. The sign descriptions in `config/vocabulary.json` are an *unverified draft* — check them against a reliable reference or a Deaf/fluent signer before recording.

## What was verified here, and what was not
| Verified in the development sandbox | Not verified (needs your machine) |
|---|---|
| All automata (DFA, NFA, subset construction, FST), diagrams, segmentation logic, trajectory (J/Z) logic, pipeline wiring, dataset I/O, preprocessing, training and benchmark scripts — 75 automated tests pass (Python 3.12, synthetic landmarks / stub classifiers) | Live webcam capture, MediaPipe detection (`mediapipe` was not installable/runnable in the sandbox), the Tkinter GUI (no display), real-world recognition accuracy, latency on your hardware, threshold tuning |

## Architecture
```
asl_automata_translator/
├── main.py                    entry point (GUI, or --check)
├── requirements.txt
├── config/                    settings.json, alphabet.json, vocabulary.json, phrases.json
├── core/                      HandFrame/HandObservation types, config loader
├── camera/capture.py          webcam with clean errors
├── detection/                 MediaPipe wrapper, features.py (all feature maths), drawing, model download
├── recognition/               classifier.py (SVMs), clip.py, segmentation.py, trajectory.py (J/Z),
│                              alphabet.py, sign.py, labels.py
├── automata/                  dfa.py nfa.py subset.py fst.py models.py dot.py demo.py
├── translation/               fingerspelling.py vocabulary.py phrases.py pipeline.py
├── dataset/                   collect.py inventory.py preprocess.py train.py io.py
├── evaluation/benchmark.py    end-to-end measurements on held-out recordings
├── interface/                 app.py (Tkinter), worker.py (camera thread)
├── diagrams/                  generate.py render.py output/ (Graphviz .dot/.png/.svg + tables)
├── models/                    trained .joblib files, metrics, confusion matrices (created by you)
├── data/raw  data/processed   recordings and feature matrices (created by you)
├── tests/                     75 tests
└── docs/                      REPORT.md, STAGES.md, DATA_COLLECTION_GUIDE.md, automata_demo_output.txt
```
Data flow: `camera → HandDetector → HandFrame → TranslationPipeline` (`recognition` produces *symbols*; `automata`/`translation` consume only symbols and never see images) `→ GUI snapshot`. Camera/detection/recognition run in a worker thread; the GUI only reads snapshots from a queue.

### Where each automaton is really used
| Automaton | File | Used for |
|---|---|---|
| Gesture lifecycle **DFA** (IDLE/TRACKING/COMMITTED) | `automata/models.py` | Drives both gesture segmenters; a symbol is emitted only on entering COMMITTED, so a held gesture cannot repeat |
| Fingerspelling **DFA** | same | Validates letter/SPACE/END sequences before they reach the FST (e.g. END with no letters is rejected) |
| Fingerspelling **FST** | same | Letters → text (`H E L L O <END>` → `HELLO`, auto-space between words) |
| Dictionary (trie) **DFA** | same | Live "prefix / known word / not in dictionary" status |
| Stroke **NFA → DFA** (J, Z) | same + `subset.py` | NFA with ε-joined alternative stroke patterns; the DFA from subset construction runs at runtime on quantised fingertip trajectories |
| Sentence **DFA** + Gloss **FST** | same | Vocabulary mode: validates sign sequences, word-by-word English (explicitly *not* grammatical translation) |
| Phrase **NFA → DFA** + Phrase **FST** | same + `translation/phrases.py` | Prefix matching of buffered signs; FST emits the English sentence on `<END>` |

## Install
Python 3.10–3.12 (developed for 3.11).
```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m detection.download_model   # downloads models/hand_landmarker.task (if offline: download manually)
python main.py --check               # environment report
```
Extras: **Graphviz program** (diagrams): Windows `winget install graphviz` or the installer from graphviz.org (tick "add to PATH"); macOS `brew install graphviz`; Ubuntu `sudo apt install graphviz`. **Tkinter**: bundled with python.org installers; Ubuntu `sudo apt install python3-tk`.
If `mediapipe` + `opencv-python` conflict on your platform, use the versions pip resolves for `mediapipe` and `pip install opencv-python-headless` only if you do not need `cv2.imshow` (the collection tool needs the GUI build).

## Run (no data needed)
```bash
python -m automata.demo              # console demo of every automaton
python -m diagrams.generate          # writes diagrams/output/*.png|svg|dot + transition tables
pytest -q                            # 75 tests (2 need a real webcam / are skipped otherwise)
python main.py                       # GUI; works without models (shows red indicators, J/Z stroke analysis still active)
```

## Full workflow (needs your data)
```bash
python -m dataset.collect --participant P01 --set letters --clips 10          # 24 static letters
python -m dataset.collect --participant P01 --set dynamic_letters --clips 10  # J, Z
python -m dataset.collect --participant P01 --set signs --clips 10            # 30 vocabulary signs
python -m dataset.collect --participant P01 --set idle --clips 5              # rest / non-sign activity
python -m dataset.inventory                                                    # what is missing?
python -m dataset.preprocess
python -m dataset.train --target static
python -m dataset.train --target dynamic
python -m evaluation.benchmark                                                 # measured end-to-end results
python main.py
```
Repeat collection for ≥3 participants (see the guide) so the test set contains people the model never saw.

## Using the GUI
* **Start camera**, pick a **mode**. Frames are mirrored (selfie view); hold your signing hand in view.
* **Alphabet:** hold a letter ~0.4 s → it is committed once. For double letters (LL) lower the hand briefly or make a small sideways bounce. **J/Z:** form I (J) or D (Z) and start moving immediately. Buttons: *Add space*, *Finish word*, *Backspace*, *Finish sentence*.
* **Vocabulary:** raise hand(s), perform one sign, then lower hands or hold still ~0.5 s. Gloss and word-by-word English appear.
* **Phrases:** sign the gloss sequence; partial matches show candidates; completion is immediate if unambiguous, otherwise on timeout (3 s) or *Finish sentence*.
* **Show automaton diagram** opens a live Graphviz view with the current state highlighted. **Reset automata** clears all machines.

## Tuning
All thresholds are in `config/settings.json` (override locally in `config/settings.local.json`). Motion thresholds are in *palm sizes per second*. Run `python main.py --debug` to log automaton transitions.

## Known limitations
* Hand landmarks only: no face/body location, no facial grammar. Location-dependent sign pairs (EAT/FOOD, etc.) will confuse the classifier.
* Static letters M/N/S/T/A/E and U/V/R, K/P, G/Q are visually close; expect them to dominate the confusion matrix.
* Two-hand dynamic signs need both hands detected; heavy overlap causes MediaPipe dropouts.
* Frame-count-based resampling makes clips fps-independent, but very low fps (<15) degrades segmentation.
* Left-handed signers: set `signer.dominant_hand` to `Left`; static letters are mirrored automatically.
