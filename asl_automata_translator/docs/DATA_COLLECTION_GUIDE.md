# Data collection guide

Nothing is bundled. The classifiers are only as good as the recordings you make, and **every accuracy figure in your report must come from `dataset.train` / `evaluation.benchmark` run on your own held-out data.**

## 0. Before recording
1. Verify each sign in `config/vocabulary.json` (and the letters in `config/alphabet.json`) against a reliable reference — Lifeprint/ASL University, Handspeak, Signing Savvy — or a Deaf/fluent signer. Fix the config, then set `"verified": true` and add who verified it.
2. Decide the signing hand (`signer.dominant_hand`). Keep it consistent per participant.
3. Run `python main.py --check` and make sure the hand model is present and the camera is found.

## 1. What to record
| Set | Labels | Kind | Clips per label per participant | Clip length |
|---|---|---|---|---|
| `letters` | A B C D E F G H I K L M N O P Q R S T U V W X Y (24) | static | **10** | 2 s hold, move/rotate hand slightly |
| `dynamic_letters` | J, Z | dynamic | **10** | one full stroke (trajectory automata need no training, but clips are used to *measure* them) |
| `signs` | the 30 vocabulary IDs | dynamic | **10** | one sign per clip, 1–3 s |
| `idle` | `_IDLE` | idle | **5** | 10 s of resting hands, adjusting posture, waving, gesturing that is *not* a sign |

Approximate effort per participant: letters ≈ 25 min, signs ≈ 40 min, J/Z + idle ≈ 10 min.

**Participants:** at least **3, ideally 5+**. With ≥3 participants `dataset.train` holds out whole people for validation and test (participant-independent evaluation). With fewer it falls back to a recording-level split and *labels the result as not participant-independent*; report it that way.

## 2. How to record well
* Vary: distance (arm's length ± 20 cm), small rotations, left/right position in frame, lighting (day/lamp), background, sleeves. Do not record all clips of one label back-to-back in identical posture.
* Keep the whole hand inside the frame, wrist visible, good light, plain background.
* Static clips: form the handshape *before* pressing SPACE, hold for the full 2 s, drift slowly.
* Dynamic clips: start with hands raised and ready, press SPACE, perform the sign **once** at natural speed, press SPACE (or lower the hands).
* Two-handed signs: both hands must be visible for most of the clip. Clips are rejected if a hand is seen in <60 % of frames.
* Idle clips matter: they teach the models to say "no sign" when your hand is simply resting. Without them the static SVM will always answer with *some* letter.
* Delete a bad clip immediately with **D**; skip a label with **S**; quit with **Q**.

## 3. Commands
```bash
python -m dataset.collect --participant P01 --set letters --clips 10
python -m dataset.collect --participant P01 --set dynamic_letters --clips 10
python -m dataset.collect --participant P01 --set signs --clips 10
python -m dataset.collect --participant P01 --set idle --clips 5
# custom subset:
python -m dataset.collect --participant P01 --labels HELLO HELP --kind dynamic --clips 10
python -m dataset.inventory          # per-label counts, shows what is below the recommended minimum
python -m dataset.preprocess         # -> data/processed/static.npz, dynamic.npz
python -m dataset.train --target static
python -m dataset.train --target dynamic
python -m evaluation.benchmark       # held-out end-to-end metrics -> evaluation/results/*.json
```
Raw clips are stored as `data/raw/<participant>/<label>/<timestamp>.json` with: participant ID, label, kind, dominant hand, recording time/duration/fps estimate, resolution, camera index, per-frame landmarks (21×3), handedness and score, per-frame orientation (palm normal and hand direction), and a wrist-speed motion sequence.

## 4. Reading the results
* `models/<target>_metrics.json` — split mode, participants per split, accuracy, macro-F1, per-class precision/recall/F1 on validation and test.
* `models/<target>_confusion_test.png`, `models/<target>_report_test.txt`.
* `evaluation/results/benchmark_*.json` — letter and sign accuracy through the full pipeline, J/Z accuracy, phrase accuracy (held-out sign clips concatenated), false triggers per minute on idle recordings, decision latency and processing time per frame.
* If a class has F1 near 0, look at the confusion matrix first (typical pairs: M/N/S/T/A/E, U/V/R, K/P, G/Q, EAT/FOOD), then record more varied data for those labels. Do **not** quote validation numbers as final results; the test split is for the report.

## 5. Phrase evaluation
`evaluation.benchmark` builds phrase trials by concatenating held-out clips of each phrase's signs with 1 s gaps. A phrase is only tested if clips exist for all of its signs. If you want a more realistic phrase test, record whole phrases with a live session and count correct/incorrect outputs by hand, then report those counts separately and label them as manual trials.
