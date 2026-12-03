# Development of an Automata-Based American Sign Language (ASL) Translator Using Computer Vision, Finite Automata, and Finite State Transducers

*University project report (template filled with the implemented design). Sections marked **[YOUR DATA]** must be completed from your own experiments; this report contains no measured recognition results because none had been collected when it was generated.*

---
## Chapter 1 – Introduction
### 1.1 Background
American Sign Language (ASL) is a natural language with its own phonology, morphology and grammar, expressed through handshape, location, movement, palm orientation and non-manual signals such as facial expression (Stokoe, 1960; Valli & Lucas, 2000). Automatic sign language recognition is an active research area; consumer webcams plus real-time hand-landmark detectors such as MediaPipe Hands (Zhang et al., 2020) make small-vocabulary prototypes feasible on a laptop.

### 1.2 Problem statement
Pure machine-learning pipelines output isolated labels frame by frame. Turning those labels into stable, meaningful text requires sequence logic: when is a gesture "finished", is a letter sequence valid, which phrase is being signed, what English text results. Formal language theory offers exactly these tools: finite automata recognise valid sequences, nondeterministic automata describe alternative gesture patterns, subset construction makes them executable deterministically, and finite state transducers map recognised symbols to output text.

### 1.3 Objectives
1. Build a real-time desktop application translating ASL fingerspelling (A–Z, with temporal J and Z), 30 vocabulary signs and 9 predefined phrases to English text.
2. Implement DFA, NFA, subset construction and FST as working Python modules that are actually used at runtime, separate from the computer-vision classifier.
3. Provide data-collection, training and evaluation tools so that every reported number comes from measured experiments.
4. Generate Graphviz diagrams from the implemented transition rules and show the active state in the GUI.

### 1.4 Scope
In scope: single signer, webcam, MediaPipe landmarks of up to two hands, closed vocabulary, predefined phrase patterns. **Out of scope:** unrestricted ASL, ASL grammar (topic-comment structure, classifiers, role shift, facial grammar), continuous natural signing, face/body-location features, multi-signer scenes.

### 1.5 Significance
The project demonstrates, in one understandable code base, how theory-of-computation constructs solve practical interface problems (debouncing a held gesture, validating spelled input, matching phrase prefixes, translating symbols to text).

### 1.6 Limitations
Hand landmarks alone cannot represent location on the face/body or facial grammar; signs distinguished mainly by those cues are expected to be confused. Gloss-to-English output is word-by-word or a fixed phrase table; it is not grammatical translation. Accuracy depends entirely on user-collected data.

---
## Chapter 2 – Literature review
### 2.1 ASL and fingerspelling
ASL signs are described by parameters: handshape, location, movement, orientation and non-manual markers (Stokoe, 1960). Fingerspelling represents English letters with 26 handshapes; J and Z involve movement. Fingerspelling is a borrowing mechanism and does not constitute ASL grammar.

### 2.2 Computer vision and hand landmarks
MediaPipe Hands uses a palm detector followed by a landmark model that regresses 21 3D landmarks per hand with handedness (Zhang et al., 2020; Lugaresi et al., 2019). Landmarks provide a compact, background-invariant representation versus raw pixels. Normalising by wrist origin and palm size gives translation and scale invariance (implemented in `detection/features.py`).

### 2.3 Machine learning
Support vector machines (Cortes & Vapnik, 1995) with an RBF kernel are strong baselines for small, medium-dimensional datasets; scikit-learn provides standardisation and probability calibration (Pedregosa et al., 2011). Here an SVM classifies single-frame hand features (letters) and resampled clip features (signs).

### 2.4 DFA
A DFA is M = (Q, Σ, δ, q0, F) with δ: Q × Σ → Q (Hopcroft, Motwani & Ullman, 2006; Sipser, 2012). It accepts a string iff the unique run ends in F. Used here for the gesture lifecycle, fingerspelling validation, the dictionary trie and the sentence structure.

### 2.5 NFA and subset construction
An NFA allows δ: Q × (Σ ∪ {ε}) → P(Q). Every NFA has an equivalent DFA obtained by subset construction (Rabin & Scott, 1959): DFA states are sets of NFA states, the start state is the ε-closure of q0, and a set is accepting if it contains an NFA accepting state. The number of DFA states can grow exponentially in theory; here it is small (Z: 8 states, phrases: see Appendix).

### 2.6 Finite state transducers
A (sequential) FST adds an output string to every transition: δ: Q × Σ → Q × Γ* (Mohri, 1997). The translation of an input is the concatenation of the outputs along the run. FSTs are standard in morphology and speech processing and are well suited to symbol-to-text mapping.

### 2.7 Related work
Systems for static fingerspelling with landmark features and classical classifiers are widely reported; isolated sign recognition on larger vocabularies typically uses sequence models and datasets such as WLASL. This project does not compete with them in coverage; its contribution is the explicit automata layer. **[YOUR DATA / reading]** add 5–10 further peer-reviewed sources you have read.

---
## Chapter 3 – Requirements and design
### 3.1 Requirements
Functional: webcam capture; two-hand landmarks; A–Z incl. J/Z; 30 signs; 9 phrases; GUI with start/stop, live preview, landmarks, current symbol, automata state, FST output, fingerspelling/vocabulary/phrase panels, history, clear/reset/finish; graceful errors. Non-functional: responsive GUI (separate worker thread), modular code, configuration in JSON, reproducible tests, no fabricated data.

### 3.2 Architecture
Layers: *camera → detection → recognition (classifier + segmentation) → symbols → automata/translation → GUI*. The automata layer receives only strings; it can be unit-tested without any camera. See README for the folder structure and data flow.

### 3.3 Input alphabets
* Fingerspelling: Σ = {A…Z, <SPACE>, <END>}.
* Gesture lifecycle: Σ = {NO_HAND, CAND, READY, HOLD, REARM} (per-frame events).
* Strokes: Σ = {R, UR, U, UL, L, DL, D, DR} (eight quantised directions, y axis up).
* Vocabulary/phrases: Σ = the 30 sign IDs plus <END>.

### 3.4 Dataset design
Raw JSON per clip (`data/raw/<participant>/<label>/<timestamp>.json`): participant ID, label, kind, dominant hand, time stamps, resolution, per-frame landmarks, handedness, score, orientation and wrist-speed motion. Processed: `static.npz` (one row per frame) and `dynamic.npz` (one row per clip) with participant and recording IDs. Splits are by participant when ≥3 participants exist, otherwise by recording; the mode is stored in the metrics file. An explicit `_IDLE` class models "no sign".

### 3.5 Feature extraction
Per hand (99 values): 63 normalised landmark coordinates, 15 finger-joint angles, 15 relative distances (10 fingertip pairs, 5 tip–wrist), 6 orientation values (palm normal, hand direction). Per frame (210 values): dominant hand + 3D wrist position, other hand + wrist, 4 inter-hand values, 2 presence flags (missing hands are zeros with flag 0). Per clip (3369 values): 16 linearly resampled frame vectors + 9 motion summary values (path length and net displacement per hand, duration). Left hands are mirrored (static) so one model serves both hands; dominant-hand mirroring is applied to clips for left-dominant signers.

### 3.6 Automata design
**Gesture lifecycle DFA** (drives segmentation; accepting = COMMITTED; a symbol is emitted only on entering COMMITTED from another state):
```text
Gesture lifecycle DFA: start=IDLE  accepting=['COMMITTED']
state     | symbol            | next
--------------------------------------
IDLE      | HOLD, NO_HAND     | IDLE
IDLE      | CAND, REARM       | TRACKING
IDLE      | READY             | COMMITTED
TRACKING  | NO_HAND           | IDLE
TRACKING  | CAND, HOLD, REARM | TRACKING
TRACKING  | READY             | COMMITTED
COMMITTED | NO_HAND           | IDLE
COMMITTED | CAND, REARM       | TRACKING
COMMITTED | HOLD, READY       | COMMITTED
```
Meaning of the events: READY = a candidate passed the majority-vote, duration and confidence tests and the cooldown elapsed; HOLD = same gesture still held or nothing to do; REARM = a different gesture or a movement after a commit; CAND = candidate still forming; NO_HAND = hand absent longer than the tolerance. Counters (votes, durations) live in the segmenter because a finite automaton cannot count unboundedly; the DFA holds the *phase*, which is what makes duplicate suppression a structural property rather than ad-hoc code.

**Fingerspelling DFA** (F0 = between words, F1 = inside word, F2 = word finished; accepting {F0, F2}):
```text
Fingerspelling DFA: start=F0  accepting=['F0', 'F2']
state | symbol  | next
------------------------
F0    | A–Z     | F1
F1    | <SPACE> | F0
F1    | A–Z     | F1
F1    | <END>   | F2
F2    | <SPACE> | F0
F2    | A–Z     | F1
```
**Fingerspelling FST** (same states; output on every edge; · = space):
```text
Fingerspelling FST: start=F0 accepting=['F0', 'F2']  (· = space, ε = no output)
state              | input          | next               | output
----------------------------------------------------------------------
F0                 | A              | F1                 | A
F0                 | B              | F1                 | B
F0                 | C              | F1                 | C
F0                 | D              | F1                 | D
F0                 | E              | F1                 | E
F0                 | F              | F1                 | F
F0                 | G              | F1                 | G
F0                 | H              | F1                 | H
F0                 | I              | F1                 | I
F0                 | J              | F1                 | J
F0                 | K              | F1                 | K
F0                 | L              | F1                 | L
F0                 | M              | F1                 | M
F0                 | N              | F1                 | N
F0                 | O              | F1                 | O
F0                 | P              | F1                 | P
F0                 | Q              | F1                 | Q
F0                 | R              | F1                 | R
F0                 | S              | F1                 | S
F0                 | T              | F1                 | T
F0                 | U              | F1                 | U
F0                 | V              | F1                 | V
F0                 | W              | F1                 | W
F0                 | X              | F1                 | X
F0                 | Y              | F1                 | Y
F0                 | Z              | F1                 | Z
F1                 | <END>          | F2                 | ε
F1                 | <SPACE>        | F0                 | ·
F1                 | A              | F1                 | A
F1                 | B              | F1                 | B
F1                 | C              | F1                 | C
F1                 | D              | F1                 | D
F1                 | E              | F1                 | E
F1                 | F              | F1                 | F
F1                 | G              | F1                 | G
F1                 | H              | F1                 | H
F1                 | I              | F1                 | I
F1                 | J              | F1                 | J
F1                 | K              | F1                 | K
F1                 | L              | F1                 | L
F1                 | M              | F1                 | M
F1                 | N              | F1                 | N
F1                 | O              | F1                 | O
F1                 | P              | F1                 | P
F1                 | Q              | F1                 | Q
F1                 | R              | F1                 | R
F1                 | S              | F1                 | S
F1                 | T              | F1                 | T
F1                 | U              | F1                 | U
F1                 | V              | F1                 | V
F1                 | W              | F1                 | W
F1                 | X              | F1                 | X
F1                 | Y              | F1                 | Y
F1                 | Z              | F1                 | Z
F2                 | <SPACE>        | F0                 | ·
F2                 | A              | F1                 | ·A
F2                 | B              | F1                 | ·B
F2                 | C              | F1                 | ·C
F2                 | D              | F1                 | ·D
F2                 | E              | F1                 | ·E
F2                 | F              | F1                 | ·F
F2                 | G              | F1                 | ·G
F2                 | H              | F1                 | ·H
F2                 | I              | F1                 | ·I
F2                 | J              | F1                 | ·J
F2                 | K              | F1                 | ·K
F2                 | L              | F1                 | ·L
F2                 | M              | F1                 | ·M
F2                 | N              | F1                 | ·N
F2                 | O              | F1                 | ·O
F2                 | P              | F1                 | ·P
F2                 | Q              | F1                 | ·Q
F2                 | R              | F1                 | ·R
F2                 | S              | F1                 | ·S
F2                 | T              | F1                 | ·T
F2                 | U              | F1                 | ·U
F2                 | V              | F1                 | ·V
F2                 | W              | F1                 | ·W
F2                 | X              | F1                 | ·X
F2                 | Y              | F1                 | ·Y
F2                 | Z              | F1                 | ·Z
```
The DFA is the *recogniser* of valid input; the FST is the *translator*. Tests prove that the FST is defined on exactly the language of the DFA.

**J and Z by NFA → DFA.** The hand's fingertip path is smoothed, simplified (Ramer–Douglas–Peucker), segments shorter than 0.9 palm sizes are dropped, and the remaining segments are quantised to the eight direction symbols. A pattern variant is a list of symbol groups, each meaning "one or more strokes from this set". Z has two variants (3 strokes: right, down-left, right; 4 strokes with a two-piece diagonal), joined by ε-moves from q0 – a genuine NFA:
```text
Z stroke NFA: start=q0 accepting=['a3', 'b4']
state          | symbol | next-set
q0             | ε    | {a0,b0}
a0             | DR   | {a1}
a0             | R    | {a1}
a0             | UR   | {a1}
a1             | D    | {a2}
a1             | DL   | {a2}
a1             | DR   | {a1}
a1             | L    | {a2}
a1             | R    | {a1}
a1             | UR   | {a1}
a2             | D    | {a2}
a2             | DL   | {a2}
a2             | DR   | {a3}
a2             | L    | {a2}
a2             | R    | {a3}
a2             | UR   | {a3}
a3             | DR   | {a3}
a3             | R    | {a3}
a3             | UR   | {a3}
b0             | DR   | {b1}
b0             | R    | {b1}
b0             | UR   | {b1}
b1             | D    | {b2}
b1             | DL   | {b2}
b1             | DR   | {b1}
b1             | R    | {b1}
b1             | UR   | {b1}
b2             | D    | {b2}
b2             | DL   | {b2,b3}
b2             | L    | {b3}
b3             | DL   | {b3}
b3             | DR   | {b4}
b3             | L    | {b3}
b3             | R    | {b4}
b3             | UR   | {b4}
b4             | DR   | {b4}
b4             | R    | {b4}
b4             | UR   | {b4}
```
Subset construction (first lines of the trace in `diagrams/output/Z_subset_construction_steps.txt`) yields the 8-state DFA that runs at runtime:
```text
Z stroke DFA (from subset construction): start=D0  accepting=['D5', 'D7']
state | symbol    | next
--------------------------
D0    | DR, R, UR | D1
D1    | DR, R, UR | D1
D1    | D, DL     | D2
D1    | L         | D3
D2    | D         | D2
D2    | DL        | D4
D2    | DR, R, UR | D5
D2    | L         | D6
D3    | D, DL, L  | D3
D3    | DR, R, UR | D5
D4    | D         | D2
D4    | DL        | D4
D4    | L         | D6
D4    | DR, R, UR | D7
D5    | DR, R, UR | D5
D6    | D         | D3
D6    | DL, L     | D6
D6    | DR, R, UR | D7
D7    | DR, R, UR | D7
```
The handshape (I for J, D for Z by default, configurable) must also be the majority classifier label at the start of the movement.

**Phrase NFA → DFA → FST.** One ε-joined chain of states per phrase gives the phrase NFA; subset construction gives the DFA used for prefix matching (`translation/phrases.py`): a state that is accepting *and* has outgoing transitions (e.g. THANK-YOU, a prefix of THANK-YOU FRIEND) completes on timeout or *Finish*; one with no outgoing transitions completes immediately; an invalid sign discards the partial phrase and is retried from the start. The phrase FST is a trie over sign tokens that emits the English sentence on <END>.
Phrases (gloss → English): see `config/phrases.json`.

### 3.7 Gesture segmentation
Static: sliding window of 9 labelled frames, majority ≥ 70 %, confidence ≥ 0.6, minimum duration 0.35 s, cooldown 0.5 s, movement boundary (wrist speed > 1.2 palm/s resets the window), absence ≥ 0.2 s re-arms the same letter. Dynamic: a clip starts when a hand has been visible for 3 frames and ends on absence (0.5 s), stillness after movement (0.5 s), a long hold (1.2 s) or 3.5 s maximum; the clip is trimmed, resampled and classified; low-confidence or `_IDLE` results are discarded.

### 3.8 Interface design
Tkinter window: video with landmarks; status indicators (camera, detector, static model, dynamic model); current frame label and confidence; last recognised symbol; symbols fed to the automata; current state of every active automaton; tabs for fingerspelling, vocabulary, phrases and history; buttons Start/Stop, Add space, Finish word, Backspace, Finish sentence, Reset automata, Clear history; a Graphviz viewer with the active state highlighted. A worker thread owns the camera, detector and pipeline; the GUI reads snapshots from a bounded queue.

---
## Chapter 4 – Implementation
| Component | Module | Notes |
|---|---|---|
| Capture | `camera/capture.py` | mirrored frames, `CameraError` with actionable text |
| Detection | `detection/hand_detector.py` | MediaPipe Tasks `HandLandmarker` (VIDEO mode); falls back to legacy `solutions.hands`; one hand per side; score filter |
| Features | `detection/features.py` | pure NumPy; unit-tested for invariances |
| Classifiers | `recognition/classifier.py` | `StandardScaler` + RBF `SVC(probability=True)`; Joblib persistence with metadata and kind check |
| Segmentation | `recognition/segmentation.py` | both segmenters drive the lifecycle DFA |
| Dynamic letters | `recognition/trajectory.py`, `alphabet.py` | stroke quantiser + subset-constructed DFAs |
| Automata | `automata/*` | explicit transition dictionaries, recovery policies (ignore/reset/retry/trap), timeouts with injectable clocks, debug logging, table and DOT export |
| Translation | `translation/*` | fingerspelling, vocabulary, phrase matcher, pipeline |
| Dataset/ML | `dataset/*`, `evaluation/benchmark.py` | collection, inventory, preprocessing, training with metrics and confusion matrices, offline replay benchmark |
| GUI | `interface/*` | Tkinter + worker thread |
Key design decisions: (1) all timing uses frame timestamps so recorded clips replay identically offline; (2) landmarks are mirrored before detection so MediaPipe's handedness is the signer's real hand; (3) the recogniser and the automata communicate only through symbols; (4) J/Z do not depend on training data; (5) `_IDLE` is an explicit class.
Full file-by-file explanations are the docstrings at the top of each module; `docs/STAGES.md` gives commands per stage.

---
## Chapter 5 – Testing and evaluation
### 5.1 Software verification (measured in the build sandbox)
`pytest -q` → **75 passed, 2 skipped** (Python 3.12, no webcam, no MediaPipe, synthetic landmarks and stub classifiers; skipped tests need a physical camera). These establish *correctness of the code*, not recognition accuracy:
| Area | What is checked |
|---|---|
| DFA | acceptance, all four invalid-input policies, timeout (injected clock), validation errors, DOT edge count equals transition groups |
| NFA | ε-closure, multiple active states, acceptance, recovery |
| Subset construction | NFA ≡ DFA on all strings up to length 6 (toy), 1500 random strings each for J and Z, all phrases |
| FST | outputs, acceptance, FST domain ≡ DFA language on random strings, gloss and phrase FSTs for every configured phrase |
| Segmentation | held gesture emits once; short/low-confidence/moving gestures emit nothing; label change; double letter needs release or bounce; dropout tolerance; dynamic clip end by absence/still/max |
| Trajectory | 8 directions, Z polyline, jitter ignored, mirrored Z |
| Pipeline | HELLO spelling, dictionary status, invalid END rejected, backspace, Z and J (and handshape check), vocabulary mode, phrase mode, missing models, idle class, reset, every diagram generates |
| Data/ML | JSON round-trip, participant-independent split, no recording split across sets, preprocess→train→save→load→predict on synthetic data |

### 5.2 Recognition evaluation **[YOUR DATA]**
Run `python -m dataset.train --target static|dynamic` and `python -m evaluation.benchmark`. Report: participants and clips per split; split mode; overall accuracy and macro-F1 on the **test** split; per-class precision/recall/F1 (table); confusion matrices; the most confused pairs with an explanation (see 3.x and README limitations).
| Metric | Value | Source file |
|---|---|---|
| Static letter accuracy (test) | **[YOUR DATA]** | `models/static_metrics.json` |
| Dynamic sign accuracy (test) | **[YOUR DATA]** | `models/dynamic_metrics.json` |
| J / Z trajectory accuracy | **[YOUR DATA]** | `evaluation/results/benchmark_*.json` |
| Phrase accuracy (replayed) | **[YOUR DATA]** | same |
| Phrase accuracy (live manual trials, n = …) | **[YOUR DATA]** | your notes |

### 5.3 Latency **[YOUR DATA]**
Two figures are measured: *decision latency* (recording time from first hand frame to committed symbol, dominated by the configured minimum duration) and *processing time per frame* (wall-clock). Report mean and 95th percentile on your hardware.

### 5.4 False-trigger testing **[YOUR DATA]**
Record `_IDLE` clips (resting, posture changes, waving) from participants not used for training; the benchmark replays them in all three modes and reports commits per minute. Also run the manual checks: no hand → no output; one held letter for 10 s → one output; repeated gestures; wrong sign in a phrase → discard message.

### 5.5 Discussion **[YOUR DATA]**
Discuss: which classes failed and why (hand-landmark ambiguity, missing location cues); effect of the participant-independent split versus recording-level split; role of thresholds; lighting/background sensitivity; value of the automata layer (duplicate suppression, invalid-sequence rejection, phrase prefix handling); threats to validity (few participants, same room, single camera).

---
## Chapter 6 – Conclusion
### 6.1 Conclusion
The system implements a complete, modular pipeline in which DFA, NFA, subset construction and FST are executable components that govern segmentation, J/Z recognition, fingerspelling validation/translation and phrase matching. The achieved recognition quality is whatever Chapter 5.2 reports for your data.
### 6.2 Limitations
Closed vocabulary; hand-only features; no facial grammar; gloss order and sign descriptions need linguistic verification; single-camera 2D+relative-depth data; frame-based thresholds need tuning per setup.
### 6.3 Future work
Add MediaPipe Pose/Face landmarks for location features; sequence models (1D-CNN/LSTM/transformer) for the dynamic classifier compared against the SVM baseline; weighted/probabilistic automata to combine classifier confidences with grammar constraints; larger vocabularies and public datasets; continuous-signing segmentation; user study with Deaf participants and linguistic review.

---
## References
* Cortes, C. & Vapnik, V. (1995). Support-vector networks. *Machine Learning*, 20(3), 273–297.
* Hopcroft, J. E., Motwani, R. & Ullman, J. D. (2006). *Introduction to Automata Theory, Languages, and Computation* (3rd ed.). Pearson.
* Lugaresi, C. et al. (2019). MediaPipe: A framework for building perception pipelines. arXiv:1906.08172.
* Mohri, M. (1997). Finite-state transducers in language and speech processing. *Computational Linguistics*, 23(2), 269–311.
* Pedregosa, F. et al. (2011). Scikit-learn: Machine learning in Python. *JMLR*, 12, 2825–2830.
* Rabin, M. O. & Scott, D. (1959). Finite automata and their decision problems. *IBM Journal of Research and Development*, 3(2), 114–125.
* Sipser, M. (2012). *Introduction to the Theory of Computation* (3rd ed.). Cengage.
* Stokoe, W. C. (1960). *Sign Language Structure*. Studies in Linguistics, Occasional Papers 8.
* Valli, C. & Lucas, C. (2000). *Linguistics of American Sign Language* (3rd ed.). Gallaudet University Press.
* Zhang, F. et al. (2020). MediaPipe Hands: On-device real-time hand tracking. arXiv:2006.10214.
* Sign references to verify the vocabulary: Lifeprint/ASL University (lifeprint.com), Handspeak (handspeak.com), Signing Savvy (signingsavvy.com).

---
## Appendices
### A. Installation guide, user manual, stages
See `README.md` (install, run, GUI usage, tuning) and `docs/STAGES.md` (commands and expected output per stage, demonstration scenarios).
### B. Data collection guide
`docs/DATA_COLLECTION_GUIDE.md`.
### C. Diagrams (generated from the implemented automata: `python -m diagrams.generate`)
| File | Content |
|---|---|
| `01_alphabet_fingerspelling_dfa` | fingerspelling DFA |
| `02_alphabet_fingerspelling_fst` | fingerspelling FST |
| `03_vocabulary_gesture_lifecycle_dfa` | gesture lifecycle DFA |
| `04_vocabulary_sentence_dfa` | vocabulary sentence DFA |
| `05_nfa_alternative_patterns_Z`, `07_..._J` | stroke NFAs with alternative patterns |
| `06_nfa_to_dfa_Z`, `08_..._J` | DFAs from subset construction |
| `09_fst_gloss_translation` | gloss FST (label truncated to 8 lines per edge; full table in `*_table.txt`) |
| `10_fst_phrase_translation` | phrase FST |
| `11_phrase_nfa`, `12_phrase_dfa` | phrase NFA and its subset DFA (`phrase_dfa_state_map.txt` maps D-states to NFA subsets) |
### D. Source code explanation
Each module starts with a docstring stating its role and formal definition (for automata). Start reading at `automata/dfa.py`, `automata/models.py`, `recognition/segmentation.py`, `translation/pipeline.py`.
### E. Console output of the automata demo
Saved verbatim in `docs/automata_demo_output.txt`.
