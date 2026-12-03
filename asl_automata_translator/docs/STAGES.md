# Development stages

Each stage lists its files, commands, expected output, and how to test it. Run everything from the project root. "Expected output" for stages that need a camera is described, not captured, because the build sandbox had no webcam.

## Stage 1 – Project setup and webcam detection
Files: `requirements.txt`, `main.py`, `core/*`, `camera/capture.py`, `detection/hand_detector.py`, `detection/download_model.py`, `detection/drawing.py`.
```bash
pip install -r requirements.txt && python -m detection.download_model && python main.py --check
```
Expected: `[ok]` lines for each package, Graphviz status, model files (`[missing]` for the two trained models is normal), `cameras found: [0]`.
Test: `pytest tests/test_config_camera_diagrams.py` (camera failure is a clean `CameraError`; real-camera test runs only if a webcam exists).

## Stage 2 – Landmark extraction and dataset collection
Files: `detection/features.py`, `dataset/io.py`, `dataset/collect.py`, `dataset/inventory.py`.
```bash
python -m dataset.collect --participant P01 --labels A B --kind static --clips 3
python -m dataset.inventory
```
Expected: an OpenCV window with landmarks drawn; console prints `saved A 1/3: 61 frames, hand in 100%`; inventory lists counts.
Test: `pytest tests/test_features.py tests/test_dataset_and_training.py -k "roundtrip or features or dimensions or invariance or mirrored or resample or speed or missing"`.

## Stage 3 – Alphabet recognition A–Z
Files: `recognition/classifier.py`, `recognition/segmentation.py` (static), `recognition/trajectory.py`, `recognition/alphabet.py`, `dataset/preprocess.py`, `dataset/train.py`.
```bash
python -m dataset.collect --participant P01 --set letters --clips 10   # repeat for ≥3 participants
python -m dataset.preprocess && python -m dataset.train --target static
```
Expected: `split mode: participant-independent`, per-class report, `models/static_svm.joblib`, `models/static_confusion_test.png`. (Numbers depend on your data.) J and Z need no training: the stroke automata are rule-based; collect them only to measure them.
Test: `pytest tests/test_segmentation.py tests/test_trajectory.py tests/test_pipeline.py`.

## Stage 4 – Vocabulary recognition (30 signs)
Files: `recognition/clip.py`, `recognition/sign.py`, `recognition/segmentation.py` (dynamic), `config/vocabulary.json`.
```bash
python -m dataset.collect --participant P01 --set signs --clips 10
python -m dataset.preprocess && python -m dataset.train --target dynamic
```
Expected: `models/dynamic_svm.joblib`, metrics JSON. Test: `pytest tests/test_pipeline.py -k vocabulary`.

## Stage 5 – DFA and NFA
Files: `automata/dfa.py`, `nfa.py`, `subset.py`, `dot.py`, `models.py`, `demo.py`.
```bash
python -m automata.demo
```
Expected: the real output is saved in `docs/automata_demo_output.txt` (fingerspelling DFA table; Z-stroke NFA table; the subset construction trace D0…D7; DFA/NFA agreement on test strings).
Test: `pytest tests/test_dfa.py tests/test_nfa.py tests/test_subset.py tests/test_automata_models.py`.

## Stage 6 – FST and phrase recognition
Files: `automata/fst.py`, `translation/fingerspelling.py`, `vocabulary.py`, `phrases.py`.
Expected (from the demo): `H E L L O <END> <SPACE> W O R L D <END>` → `HELLO WORLD`; `I-ME NEED HELP <END>` → `I need help.`
Test: `pytest tests/test_fst.py tests/test_phrases.py`.

## Stage 7 – Desktop interface
Files: `interface/app.py`, `interface/worker.py`. Run `python main.py`. Expected: window with video, status dots (red until models exist), mode radio buttons, panels for fingerspelling, vocabulary, phrases, history, automata states.

## Stage 8 – Integration and automata visualisation
Files: `translation/pipeline.py`, `diagrams/generate.py`, `diagrams/render.py`.
```bash
python -m diagrams.generate
```
Expected: 12 diagrams in `diagrams/output/` (alphabet DFA + FST, lifecycle DFA, sentence DFA, Z and J NFAs and their subset DFAs, gloss FST, phrase FST, phrase NFA and DFA) plus `*_table.txt`. In the GUI, *Show automaton diagram* highlights the active state.
Test: `pytest tests/test_pipeline.py tests/test_config_camera_diagrams.py`.

## Stage 9 – Testing and documentation
```bash
pytest -q                       # last run in the build sandbox: 75 passed, 2 skipped
python -m evaluation.benchmark  # measured accuracy / false triggers / latency on YOUR held-out data
```
Documentation: `README.md`, `docs/REPORT.md`, `docs/DATA_COLLECTION_GUIDE.md`.

## Demonstration scenarios
1. *Fingerspelling:* spell H-E-L-L-O (lower the hand between the two L's), press *Finish word* → `HELLO`, dictionary status "known word". Watch Fingerspelling DFA go F0→F1→F2.
2. *Dynamic letter:* form D, immediately trace a Z in the air → `Z` and the diagram of the Z stroke DFA.
3. *Vocabulary:* sign I-ME, WANT, WATER; gloss `I-ME WANT WATER`, word-by-word English `I want water`.
4. *Phrase:* sign HELLO, HOW, YOU → "Hello, how are you?"; sign THANK-YOU and wait 3 s → "Thank you." (prefix of "Thank you, friend.").
5. *Errors:* press *Finish word* with nothing spelled (DFA rejects it, message shown); cover the camera (no hand → no output); hold a letter for 10 s (exactly one output); unplug the camera (clear error message).
