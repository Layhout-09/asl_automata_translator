"""Tkinter desktop application."""
from __future__ import annotations

import queue
import threading
import tkinter as tk
from tkinter import messagebox, ttk
from typing import Optional

import cv2
from PIL import Image, ImageTk

from core.config import load_phrases, load_settings, load_vocabulary, resolve
from diagrams.render import dot_to_bytes, graphviz_available
from recognition.classifier import DynamicClassifier, ModelUnavailable, StaticClassifier
from translation.pipeline import MODES, TranslationPipeline
from .worker import ProcessingWorker

GREEN, RED, GREY = "#2e9e4f", "#c0392b", "#999999"
MODE_TEXT = {"alphabet": "Alphabet (fingerspelling A-Z)", "vocabulary": "Vocabulary (30 signs)",
             "phrase": "Phrases (9 predefined patterns)"}


class App(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("Automata-Based ASL Translator (limited vocabulary prototype)")
        self.geometry("1280x800")
        self.settings = load_settings()
        self.static_model = self._load(StaticClassifier, self.settings["models"]["static"])
        self.dynamic_model = self._load(DynamicClassifier, self.settings["models"]["dynamic"])
        self.pipeline = TranslationPipeline(self.settings, load_vocabulary(), load_phrases(),
                                            self.static_model, self.dynamic_model)
        self.q: "queue.Queue" = queue.Queue(maxsize=2)
        self.worker: Optional[ProcessingWorker] = None
        self.photo = None
        self.diagram_win: Optional[tk.Toplevel] = None
        self._diagram_key = None
        self._build()
        self.after(30, self._poll)
        self.protocol("WM_DELETE_WINDOW", self._close)

    def _load(self, cls, path):
        try:
            return cls.load(resolve(path))
        except ModelUnavailable:
            return None

    # ------------------------------------------------------------------ UI
    def _build(self) -> None:
        top = ttk.Frame(self, padding=6); top.pack(fill="x")
        self.btn_start = ttk.Button(top, text="Start camera", command=self.start); self.btn_start.pack(side="left")
        self.btn_stop = ttk.Button(top, text="Stop camera", command=self.stop, state="disabled"); self.btn_stop.pack(side="left", padx=4)
        ttk.Separator(top, orient="vertical").pack(side="left", fill="y", padx=8)
        self.mode = tk.StringVar(value="alphabet")
        for m in MODES:
            ttk.Radiobutton(top, text=MODE_TEXT[m], value=m, variable=self.mode, command=self._mode).pack(side="left", padx=4)
        ttk.Button(top, text="Show automaton diagram", command=self._open_diagram).pack(side="right")

        body = ttk.Frame(self, padding=6); body.pack(fill="both", expand=True)
        left = ttk.Frame(body); left.pack(side="left", fill="both")
        # Fixed-size container (pixels). A Label with an image would otherwise read width/height as pixels
        # and collapse to a thumbnail.
        vw, vh = self.settings["camera"]["width"], self.settings["camera"]["height"]
        box = tk.Frame(left, width=vw, height=vh, bg="#222")
        box.pack()
        box.pack_propagate(False)
        self._video_size = (vw, vh)
        self.video = tk.Label(box, bg="#222", fg="#ddd", text="Camera is off", compound="center")
        self.video.pack(fill="both", expand=True)
        st = ttk.LabelFrame(left, text="Status", padding=6); st.pack(fill="x", pady=6)
        self.ind = {}
        for i, name in enumerate(("Camera", "Hand detector", "Static model (A-Z)", "Dynamic model (signs)")):
            dot = tk.Label(st, text="●", fg=GREY); dot.grid(row=i // 2, column=(i % 2) * 2, sticky="w")
            ttk.Label(st, text=name).grid(row=i // 2, column=(i % 2) * 2 + 1, sticky="w", padx=(2, 18))
            self.ind[name] = dot
        self.msg = tk.Text(left, height=7, state="disabled", wrap="word", font=("Consolas", 9)); self.msg.pack(fill="x")

        right = ttk.Frame(body); right.pack(side="left", fill="both", expand=True, padx=(10, 0))
        cur = ttk.LabelFrame(right, text="Recognition", padding=6); cur.pack(fill="x")
        self.v_label = tk.StringVar(value="-"); self.v_commit = tk.StringVar(value="-"); self.v_syms = tk.StringVar(value="")
        ttk.Label(cur, text="Current frame:").grid(row=0, column=0, sticky="w")
        ttk.Label(cur, textvariable=self.v_label, font=("Segoe UI", 14, "bold")).grid(row=0, column=1, sticky="w", padx=8)
        ttk.Label(cur, text="Last recognised symbol:").grid(row=1, column=0, sticky="w")
        ttk.Label(cur, textvariable=self.v_commit, font=("Segoe UI", 18, "bold"), foreground="#1a5fb4").grid(row=1, column=1, sticky="w", padx=8)
        ttk.Label(cur, text="Input symbols to the automata:").grid(row=2, column=0, sticky="w")
        ttk.Label(cur, textvariable=self.v_syms, wraplength=480).grid(row=2, column=1, sticky="w", padx=8)
        am = ttk.LabelFrame(right, text="Automata – current states", padding=6); am.pack(fill="x", pady=6)
        self.v_auto = tk.StringVar()
        ttk.Label(am, textvariable=self.v_auto, font=("Consolas", 10), justify="left").pack(anchor="w")

        nb = ttk.Notebook(right); nb.pack(fill="both", expand=True)
        self.v = {k: tk.StringVar() for k in ("f_text", "f_word", "v_gloss", "v_text", "p_buf", "p_gloss", "p_eng")}
        f = ttk.Frame(nb, padding=8); nb.add(f, text="Fingerspelling")
        self._row(f, "English text (spelled):", "f_text", big=True); self._row(f, "Current word:", "f_word")
        bf = ttk.Frame(f); bf.pack(anchor="w", pady=6)
        for txt, cmd in (("Add space", self.pipeline.add_space), ("Finish word", self.pipeline.finish_word), ("Backspace", self.pipeline.backspace)):
            ttk.Button(bf, text=txt, command=cmd).pack(side="left", padx=3)
        ttk.Label(f, text="J and Z: start moving right after forming I / D (pinky or index traces the letter).",
                  foreground="#555").pack(anchor="w")
        f = ttk.Frame(nb, padding=8); nb.add(f, text="Vocabulary")
        self._row(f, "ASL gloss (signs seen):", "v_gloss"); self._row(f, "Word-by-word English (NOT grammatical):", "v_text", big=True)
        f = ttk.Frame(nb, padding=8); nb.add(f, text="Phrases")
        self._row(f, "Phrase buffer (gloss):", "p_buf"); self._row(f, "Completed gloss:", "p_gloss"); self._row(f, "English translation:", "p_eng", big=True)
        ttk.Label(f, text="Limited predefined patterns only - not unrestricted ASL grammar translation.", foreground="#b03030").pack(anchor="w", pady=4)
        f = ttk.Frame(nb, padding=8); nb.add(f, text="History")
        self.hist = tk.Listbox(f, font=("Consolas", 10)); self.hist.pack(fill="both", expand=True)

        bot = ttk.Frame(self, padding=6); bot.pack(fill="x")
        ttk.Button(bot, text="Finish sentence", command=self.pipeline.finish_sentence).pack(side="left")
        ttk.Button(bot, text="Reset automata", command=self.pipeline.reset_all).pack(side="left", padx=4)
        ttk.Button(bot, text="Clear history", command=self.pipeline.clear_history).pack(side="left")
        self.status = tk.StringVar(value="Ready. Press 'Start camera'.")
        ttk.Label(bot, textvariable=self.status, foreground="#555").pack(side="right")
        self._set_model_indicators()

    def _row(self, parent, label, key, big=False):
        ttk.Label(parent, text=label).pack(anchor="w")
        ttk.Label(parent, textvariable=self.v[key], font=("Segoe UI", 16 if big else 11, "bold" if big else "normal"),
                  wraplength=520, justify="left").pack(anchor="w", pady=(0, 8))

    def _set_model_indicators(self) -> None:
        self.ind["Static model (A-Z)"].config(fg=GREEN if self.static_model else RED)
        self.ind["Dynamic model (signs)"].config(fg=GREEN if self.dynamic_model else RED)

    # ------------------------------------------------------------- actions
    def _mode(self) -> None:
        self.pipeline.set_mode(self.mode.get())
        if self.mode.get() != "alphabet" and not self.dynamic_model:
            self.status.set("Dynamic model not trained yet - see docs/DATA_COLLECTION_GUIDE.md")
        elif self.mode.get() == "alphabet" and not self.static_model:
            self.status.set("Static model not trained yet - only J/Z stroke analysis works.")

    def start(self) -> None:
        if self.worker and self.worker.is_alive():
            return
        while not self.q.empty():
            self.q.get_nowait()
        self.worker = ProcessingWorker(self.pipeline, self.q, self.settings)
        self.worker.start()
        self.btn_start.config(state="disabled"); self.btn_stop.config(state="normal")
        self.status.set("Starting camera...")

    def stop(self) -> None:
        if self.worker:
            self.worker.stop()
        self.btn_stop.config(state="disabled")

    def _close(self) -> None:
        self.stop()
        self.after(200, self.destroy)

    # ---------------------------------------------------------------- loop
    def _poll(self) -> None:
        try:
            while True:
                item = self.q.get_nowait()
                kind = item[0]
                if kind == "frame":
                    self._show(item[1], item[2])
                elif kind == "status":
                    self.ind["Camera"].config(fg=GREEN if item[1] else GREY)
                    self.ind["Hand detector"].config(fg=GREEN if item[1] else GREY)
                    if item[1]:
                        self.status.set(f"Camera running (detector backend: {item[2]})")
                elif kind == "error":
                    self.ind["Camera"].config(fg=RED)
                    self.status.set(item[1]); messagebox.showerror("Problem", item[1])
                elif kind == "stopped":
                    self.btn_start.config(state="normal"); self.btn_stop.config(state="disabled")
                    self.video.config(image="", text="Camera is off"); self.photo = None
        except queue.Empty:
            pass
        self.after(30, self._poll)

    def _show(self, bgr, s) -> None:
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(rgb)
        if img.size != self._video_size:
            img = img.resize(self._video_size)
        self.photo = ImageTk.PhotoImage(img)
        self.video.config(image=self.photo, text="")
        lab = s["label"] or "-"
        self.v_label.set(f"{lab}  ({s['confidence']:.2f})" if s["label"] and s["confidence"] else lab)
        self.v_commit.set(s["last_commit"] or "-")
        self.v_syms.set(" ".join(s["symbols"][-14:]))
        self.v_auto.set("\n".join(f"{k}: {v}" for k, v in s["automata"].items()))
        text = s["finger_text"] + ("" if not s["finger_status"] else "")
        self.v["f_text"].set(text or "-")
        self.v["f_word"].set(f"{s['finger_word'] or '-'}   [{s['finger_status']}]" if s["finger_word"] else "-")
        self.v["v_gloss"].set(s["vocab_gloss"] or "-"); self.v["v_text"].set(s["vocab_text"] or "-")
        self.v["p_buf"].set(f"{s['phrase_buffer'] or '-'}   candidates: {s['phrase_candidates']}")
        self.v["p_gloss"].set(s["phrase_gloss"] or "-"); self.v["p_eng"].set(s["phrase_english"] or "-")
        self.hist.delete(0, "end")
        for h in s["history"][-50:]:
            self.hist.insert("end", f"{h['time']} [{h['mode']}] {h['gloss']}  =>  {h['english']}")
        self.msg.config(state="normal"); self.msg.delete("1.0", "end")
        self.msg.insert("end", "\n".join(s["messages"][-6:])); self.msg.config(state="disabled")
        self._refresh_diagram()

    # ------------------------------------------------------------- diagram
    def _open_diagram(self) -> None:
        if not graphviz_available():
            messagebox.showinfo("Graphviz missing", "Install Graphviz (https://graphviz.org/download/) and add 'dot' to PATH to view diagrams.\n"
                                "You can still generate static diagrams with: python -m diagrams.generate")
            return
        if self.diagram_win and self.diagram_win.winfo_exists():
            self.diagram_win.lift(); return
        w = self.diagram_win = tk.Toplevel(self); w.title("Active automaton (current state highlighted)"); w.geometry("1000x600")
        self.diag_name = tk.StringVar(value=self.pipeline.automaton_names()[0])
        cb = ttk.Combobox(w, textvariable=self.diag_name, values=self.pipeline.automaton_names(), state="readonly")
        cb.pack(fill="x"); cb.bind("<<ComboboxSelected>>", lambda _e: self._refresh_diagram(True))
        self.diag_label = tk.Label(w); self.diag_label.pack(fill="both", expand=True)
        self._diagram_key = None
        self._refresh_diagram(True)

    def _refresh_diagram(self, force: bool = False) -> None:
        if not (self.diagram_win and self.diagram_win.winfo_exists()):
            return
        obj, hl = self.pipeline.automaton(self.diag_name.get())
        key = (self.diag_name.get(), tuple(hl))
        if key == self._diagram_key and not force:
            return
        self._diagram_key = key
        dot = obj.to_dot(hl)

        def work():
            try:
                data = dot_to_bytes(dot, "png", 90)
            except Exception as exc:  # noqa: BLE001
                self.after(0, lambda: self.diag_label.config(text=f"Cannot render: {exc}", image=""))
                return
            self.after(0, lambda: self._set_diagram(data))
        threading.Thread(target=work, daemon=True).start()

    def _set_diagram(self, data: bytes) -> None:
        import io
        if not (self.diagram_win and self.diagram_win.winfo_exists()):
            return
        img = Image.open(io.BytesIO(data))
        img.thumbnail((980, 540))
        self._diag_photo = ImageTk.PhotoImage(img)
        self.diag_label.config(image=self._diag_photo, text="")


def run() -> None:
    App().mainloop()