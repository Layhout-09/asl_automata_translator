"""Console demonstration of every automaton (run:  python -m automata.demo)."""
from __future__ import annotations

from core.config import load_phrases, load_vocabulary
from .models import (END, SPACE, build_fingerspelling_dfa, build_fingerspelling_fst,
                     build_gesture_lifecycle_dfa, build_gloss_fst, build_phrase_dfa,
                     build_phrase_fst, build_trajectory_nfa, build_trajectory_recognizers)
from .subset import nfa_to_dfa


def banner(t: str) -> None:
    print("\n" + "=" * 72 + f"\n{t}\n" + "=" * 72)


def main() -> None:
    banner("A. DFA - fingerspelling validation")
    dfa = build_fingerspelling_dfa()
    print(dfa.format_table())
    seq = list("HELLO") + [END]
    print("trace H-E-L-L-O + END :", dfa.run(seq), "accepted =", dfa.accepts(seq))
    print("END with no letters   :", dfa.accepts([END]))

    banner("B. NFA - alternative stroke patterns for the letter Z")
    nfa = build_trajectory_nfa("Z")
    print(nfa.format_table())
    for strokes in (["R", "DL", "R"], ["R", "D", "L", "R"], ["R", "DL"], ["D", "L"]):
        print(f"{' '.join(strokes):<12} accepted by NFA: {nfa.accepts(strokes)}   active-state sets: "
              f"{[sorted(s) for s in nfa.trace(strokes)]}")

    banner("C. NFA -> DFA by subset construction (letter Z)")
    res = nfa_to_dfa(nfa, short_names=True)
    print(res.format_steps())
    print("\nDFA state = NFA subset:\n" + res.format_mapping())
    print("\n" + res.dfa.format_table())
    for strokes in (["R", "DL", "R"], ["R", "D", "L", "R"], ["R", "DL"]):
        print(f"{' '.join(strokes):<12} NFA={nfa.accepts(strokes)}  DFA={res.dfa.accepts(strokes)}")

    banner("D. FST - fingerspelling H E L L O <END> SPACE W O R L D <END>")
    fst = build_fingerspelling_fst()
    print(fst.format_table())
    seq = list("HELLO") + [END, SPACE] + list("WORLD") + [END]
    print("output:", repr(fst.transduce(seq)[0]), " accepted:", fst.transduce(seq)[1])

    banner("E. Gesture lifecycle DFA (segmentation)")
    lc = build_gesture_lifecycle_dfa()
    print(lc.format_table())
    print("trace:", lc.run(["CAND", "CAND", "READY", "HOLD", "HOLD", "REARM", "READY", "NO_HAND"]))

    banner("F. Phrase NFA -> DFA -> FST")
    phrases, vocab = load_phrases(), load_vocabulary()
    pres, pnfa = build_phrase_dfa(phrases)
    print(f"phrase NFA: {len(pnfa.states)} states; subset DFA: {len(pres.dfa.states)} states")
    pf = build_phrase_fst(phrases)
    for ph in phrases[:4]:
        out, ok = pf.transduce(ph["gloss"] + [END])
        print(f"{' '.join(ph['gloss']):<22} -> {out!r} (accepted={ok})")
    gf = build_gloss_fst(vocab)
    out, ok = gf.transduce(["I-ME", "WANT", "WATER", END])
    print("gloss FST (word-by-word, NOT grammatical):", repr(out), ok)


if __name__ == "__main__":
    main()
