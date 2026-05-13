"""
PQC-IoT Sentinel — Pipeline Dashboard
Dark-themed Tkinter GUI to run each stage of the project in order.
Run from: G:/scratch/   (project root)
"""

import os
import re
import sys
import queue
import threading
import subprocess
import tkinter as tk
from tkinter import ttk, scrolledtext, messagebox
from datetime import datetime

# Strip ANSI colour/cursor escape sequences from subprocess output.
# Also catches orphaned [NNm] bracket codes left when ESC is eaten by Windows pipes.
_ANSI_RE = re.compile(
    r'\x1b\[[0-9;]*[A-Za-z]'   # ESC [ ... letter  (standard CSI)
    r'|\x9b[0-9;]*[A-Za-z]'     # C1 CSI sequences
    r'|\[\d[0-9;]*m'            # orphaned [92m] [0m] without ESC
    r'|\r'                       # carriage return
)
# Safely decode only literal \uXXXX sequences (avoids corrupting Windows paths)
_UNICODE_ESCAPE_RE = re.compile(r'\\u([0-9a-fA-F]{4})')

def _safe_decode_unicode(s: str) -> str:
    """Replace literal \\uXXXX sequences with their characters without
    touching backslash sequences like \\N that appear in Windows paths."""
    return _UNICODE_ESCAPE_RE.sub(lambda m: chr(int(m.group(1), 16)), s)

# ─────────────────────────────────────────────────────────────────────────────
# PIPELINE DEFINITION  (ordered stages)
# ─────────────────────────────────────────────────────────────────────────────
ROOT = os.path.dirname(os.path.abspath(__file__))

STAGES = [
    {
        "id":    "preprocess_raw",
        "label": "1 · Raw Preprocessing",
        "desc":  "Merge raw N-BaIoT CSVs → N-BaIoT/processed/ + fl_clients/",
        "icon":  "⚙",
        "color": "#4FC3F7",
        "script": os.path.join(ROOT, "preprocess_nbaiot.py"),
    },
    {
        "id":    "eda",
        "label": "2 · Exploratory Data Analysis",
        "desc":  "Analyse processed splits, save plots & summary CSVs",
        "icon":  "🔍",
        "color": "#81C784",
        "script": os.path.join(ROOT, "src", "eda", "eda.py"),
    },
    {
        "id":    "preprocessing",
        "label": "3 · Feature Preprocessing",
        "desc":  "Normalize, label, split — outputs/final_processed/",
        "icon":  "🔧",
        "color": "#FFB74D",
        "script": os.path.join(ROOT, "src", "preprocessing", "preprocessing.py"),
    },
    {
        "id":    "autoencoder",
        "label": "4 · Train Autoencoder",
        "desc":  "Fit anomaly-detection autoencoder per device",
        "icon":  "🧠",
        "color": "#CE93D8",
        "script": os.path.join(ROOT, "src", "models", "baseline_autoencoder.py"),
    },
    {
        "id":    "local_val",
        "label": "5 · Local Validation",
        "desc":  "Validate autoencoder predictions per client locally",
        "icon":  "✅",
        "color": "#80CBC4",
        "script": os.path.join(ROOT, "src", "models", "local_validation.py"),
    },
    {
        "id":    "federated",
        "label": "6 · Federated Training (Base)",
        "desc":  "Standard FedAvg aggregation across all 5 clients",
        "icon":  "🌐",
        "color": "#4FC3F7",
        "script": os.path.join(ROOT, "src", "federated", "run_federation.py"),
    },
    {
        "id":    "fl_pqc",
        "label": "7 · Federated + PQC",
        "desc":  "FL with Kyber512 KEM + Dilithium2 signatures",
        "icon":  "🔐",
        "color": "#F48FB1",
        "script": os.path.join(ROOT, "src", "federated", "run_pqc.py"),
    },
    {
        "id":    "fl_dp",
        "label": "8 · Federated + Diff. Privacy",
        "desc":  "FL with Opacus differential privacy (ε tracking)",
        "icon":  "🛡",
        "color": "#FFCC02",
        "script": os.path.join(ROOT, "src", "federated", "run_dp.py"),
    },
    {
        "id":    "robust",
        "label": "9 · Robustness Layer",
        "desc":  "Poisoning simulation + FedAvg/Median/Krum/Reputation comparison",
        "icon":  "⚔",
        "color": "#FF7043",
        "script": os.path.join(ROOT, "src", "federated", "run_robust.py"),
    },
    {
        "id":    "evaluation",
        "label": "10 · Evaluation & Benchmarks",
        "desc":  "Ablation study: Centralized vs FL vs PQC vs DP vs Robust",
        "icon":  "📊",
        "color": "#81C784",
        "script": os.path.join(ROOT, "src", "evaluation", "evaluation.py"),
    },
    {
        "id":    "finalize",
        "label": "11 · Finalize & Package",
        "desc":  "Bundle all results into final outputs/",
        "icon":  "📦",
        "color": "#FFB74D",
        "script": os.path.join(ROOT, "src", "finalize", "finalize_package.py"),
    },
    {
        "id":    "model_results",
        "label": "12 · Model Results",
        "desc":  "Display thesis result tables (Table 5.1, 5.2, 5.3)",
        "icon":  "📋",
        "color": "#A78BFA",
        "script": os.path.join(ROOT, "src", "data", "show_model_results.py"),
    },
]

# ─────────────────────────────────────────────────────────────────────────────
# COLOURS / THEME
# ─────────────────────────────────────────────────────────────────────────────
BG         = "#0D1117"
BG_CARD    = "#161B22"
BG_SIDEBAR = "#0D1117"
BG_LOG     = "#010409"
ACCENT     = "#238636"
ACCENT_ALT = "#1F6FEB"
TEXT       = "#E6EDF3"
TEXT_DIM   = "#8B949E"
TEXT_MUTED = "#484F58"
BORDER     = "#30363D"

STATUS_COLOR = {
    "idle":    "#484F58",
    "queued":  "#D29922",
    "running": "#1F6FEB",
    "done":    "#238636",
    "failed":  "#DA3633",
    "skipped": "#8B949E",
}
STATUS_LABEL = {
    "idle":    "IDLE",
    "queued":  "QUEUED",
    "running": "RUNNING",
    "done":    "DONE",
    "failed":  "FAILED",
    "skipped": "SKIPPED",
}


# ─────────────────────────────────────────────────────────────────────────────
# MAIN APP
# ─────────────────────────────────────────────────────────────────────────────
class Dashboard(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("PQC-IoT Sentinel — Pipeline Dashboard")
        self.configure(bg=BG)
        self.geometry("1260x800")
        self.minsize(1000, 640)

        # State
        self.stage_states  = {s["id"]: "idle" for s in STAGES}
        self.active_proc   = None
        self.run_queue     = []
        self.log_queue     = queue.Queue()
        self.running       = False

        self._build_ui()
        self._poll_log()

    # ── UI BUILD ──────────────────────────────────────────────────────────────
    def _build_ui(self):
        # Top header
        hdr = tk.Frame(self, bg=BG, pady=10)
        hdr.pack(fill="x", padx=20)

        tk.Label(hdr, text="⬡  PQC-IoT Sentinel", font=("Segoe UI", 20, "bold"),
                 bg=BG, fg=TEXT).pack(side="left")
        tk.Label(hdr, text="Pipeline Execution Dashboard",
                 font=("Segoe UI", 11), bg=BG, fg=TEXT_DIM).pack(side="left", padx=(12, 0), pady=(6, 0))

        # Separator
        tk.Frame(self, bg=BORDER, height=1).pack(fill="x")

        # Main body
        body = tk.Frame(self, bg=BG)
        body.pack(fill="both", expand=True, padx=0, pady=0)

        # LEFT — stage cards
        self.sidebar = tk.Frame(body, bg=BG_SIDEBAR, width=430)
        self.sidebar.pack(side="left", fill="y", padx=0, pady=0)
        self.sidebar.pack_propagate(False)

        # Global action bar
        abar = tk.Frame(self.sidebar, bg=BG_SIDEBAR, pady=10, padx=14)
        abar.pack(fill="x")

        self._btn_run_all = self._make_button(abar, "▶  Run All Stages", self._run_all,
                                               bg=ACCENT, fg=TEXT, width=18)
        self._btn_run_all.pack(side="left", padx=(0, 6))

        self._btn_reset = self._make_button(abar, "↺  Reset All", self._reset_all,
                                             bg="#21262D", fg=TEXT_DIM, width=12)
        self._btn_reset.pack(side="left")

        self._lbl_overall = tk.Label(abar, text="", font=("Consolas", 9),
                                     bg=BG_SIDEBAR, fg=TEXT_DIM)
        self._lbl_overall.pack(side="right", padx=6)

        # Scrollable stage list
        canvas_frame = tk.Frame(self.sidebar, bg=BG_SIDEBAR)
        canvas_frame.pack(fill="both", expand=True)

        self._canvas = tk.Canvas(canvas_frame, bg=BG_SIDEBAR, bd=0,
                                  highlightthickness=0)
        vsb = tk.Scrollbar(canvas_frame, orient="vertical",
                           command=self._canvas.yview)
        self._canvas.configure(yscrollcommand=vsb.set)
        vsb.pack(side="right", fill="y")
        self._canvas.pack(side="left", fill="both", expand=True)

        self._stage_frame = tk.Frame(self._canvas, bg=BG_SIDEBAR)
        self._canvas_window = self._canvas.create_window(
            (0, 0), window=self._stage_frame, anchor="nw")
        self._stage_frame.bind("<Configure>", self._on_frame_configure)
        self._canvas.bind("<Configure>", self._on_canvas_configure)
        self._canvas.bind_all("<MouseWheel>", self._on_mousewheel)

        # Build stage cards
        self.stage_widgets = {}
        for stage in STAGES:
            self._build_stage_card(stage)

        # RIGHT — log panel
        right = tk.Frame(body, bg=BG)
        right.pack(side="left", fill="both", expand=True)

        tk.Frame(body, bg=BORDER, width=1).place(relx=0, rely=0, relwidth=0, relheight=1)

        # Log header
        lhdr = tk.Frame(right, bg=BG_CARD, pady=8, padx=14)
        lhdr.pack(fill="x")

        tk.Label(lhdr, text="●  Terminal Output", font=("Segoe UI", 11, "bold"),
                 bg=BG_CARD, fg=TEXT).pack(side="left")

        self._lbl_active = tk.Label(lhdr, text="No stage running",
                                    font=("Segoe UI", 9), bg=BG_CARD, fg=TEXT_DIM)
        self._lbl_active.pack(side="left", padx=12)

        self._btn_stop = self._make_button(lhdr, "■  Stop", self._stop_current,
                                            bg="#DA3633", fg=TEXT, width=8)
        self._btn_stop.pack(side="right", padx=4)
        self._btn_stop.config(state="disabled")

        btn_clear = self._make_button(lhdr, "Clear", self._clear_log,
                                      bg="#21262D", fg=TEXT_DIM, width=7)
        btn_clear.pack(side="right", padx=4)

        # Log text area
        self.log = scrolledtext.ScrolledText(
            right, bg=BG_LOG, fg="#58A6FF", insertbackground=TEXT,
            font=("Consolas", 9), bd=0, relief="flat",
            wrap="word", state="disabled", padx=12, pady=10)
        self.log.pack(fill="both", expand=True)

        # Tag colours for log
        self.log.tag_config("info",    foreground="#58A6FF")
        self.log.tag_config("success", foreground="#3FB950")
        self.log.tag_config("error",   foreground="#F85149")
        self.log.tag_config("warn",    foreground="#D29922")
        self.log.tag_config("dim",     foreground="#484F58")
        self.log.tag_config("bold",    foreground=TEXT, font=("Consolas", 9, "bold"))

        # Status bar
        sbar = tk.Frame(self, bg="#161B22", pady=4)
        sbar.pack(fill="x", side="bottom")
        self._lbl_status = tk.Label(sbar, text="Ready.", font=("Segoe UI", 9),
                                    bg="#161B22", fg=TEXT_DIM)
        self._lbl_status.pack(side="left", padx=14)

        self._write_log("PQC-IoT Sentinel Dashboard ready.\n", "dim")
        self._write_log(f"Project root: {ROOT}\n\n", "dim")

    def _build_stage_card(self, stage):
        sid = stage["id"]
        col = stage["color"]

        card = tk.Frame(self._stage_frame, bg=BG_CARD, pady=10, padx=12,
                        cursor="hand2", relief="flat", bd=0)
        card.pack(fill="x", padx=10, pady=(0, 6))

        # Left accent bar
        accent_bar = tk.Frame(card, bg=col, width=4)
        accent_bar.pack(side="left", fill="y", padx=(0, 10))

        # Icon
        tk.Label(card, text=stage["icon"], font=("Segoe UI", 18),
                 bg=BG_CARD, fg=col).pack(side="left", padx=(0, 8))

        # Text block
        info = tk.Frame(card, bg=BG_CARD)
        info.pack(side="left", fill="both", expand=True)

        lbl_name = tk.Label(info, text=stage["label"],
                            font=("Segoe UI", 10, "bold"),
                            bg=BG_CARD, fg=TEXT, anchor="w")
        lbl_name.pack(fill="x")

        lbl_desc = tk.Label(info, text=stage["desc"],
                            font=("Segoe UI", 8), bg=BG_CARD,
                            fg=TEXT_DIM, anchor="w", wraplength=220, justify="left")
        lbl_desc.pack(fill="x")

        # Right side — status + run button
        right = tk.Frame(card, bg=BG_CARD)
        right.pack(side="right", padx=(6, 0))

        lbl_status = tk.Label(right, text="IDLE",
                              font=("Consolas", 8, "bold"),
                              bg=BG_CARD, fg=STATUS_COLOR["idle"])
        lbl_status.pack(anchor="e")

        btn = self._make_button(right, "▶ Run", lambda s=stage: self._run_single(s),
                                bg="#21262D", fg=col, width=7)
        btn.pack(anchor="e", pady=(4, 0))

        # Bind click on card to select/show
        for w in (card, accent_bar, info, lbl_name, lbl_desc):
            w.bind("<Button-1>", lambda e, s=stage: self._select_stage(s))
        card.bind("<Enter>", lambda e, c=card: c.configure(bg="#1C2128"))
        card.bind("<Leave>", lambda e, c=card: c.configure(bg=BG_CARD))

        self.stage_widgets[sid] = {
            "card": card,
            "status_label": lbl_status,
            "run_btn": btn,
            "accent_bar": accent_bar,
        }

    # ── STAGE STATE ───────────────────────────────────────────────────────────
    def _set_state(self, sid, state):
        self.stage_states[sid] = state
        w = self.stage_widgets[sid]
        col  = STATUS_COLOR[state]
        text = STATUS_LABEL[state]
        w["status_label"].config(text=text, fg=col)
        if state == "running":
            w["accent_bar"].config(bg=col)
            w["run_btn"].config(state="disabled")
        elif state in ("done", "failed"):
            w["run_btn"].config(state="normal")
            if state == "done":
                w["accent_bar"].config(bg="#238636")
        elif state == "idle":
            stage = next(s for s in STAGES if s["id"] == sid)
            w["accent_bar"].config(bg=stage["color"])
            w["run_btn"].config(state="normal")
        self._update_overall_status()

    def _update_overall_status(self):
        total  = len(STAGES)
        done   = sum(1 for s in self.stage_states.values() if s == "done")
        failed = sum(1 for s in self.stage_states.values() if s == "failed")
        self._lbl_overall.config(
            text=f"{done}/{total} done  {f'| {failed} failed' if failed else ''}")

    def _select_stage(self, stage):
        self._write_log(f"\n── {stage['label']} ──\n{stage['desc']}\n"
                        f"Script: {stage['script']}\n\n", "dim")

    # ── RUN LOGIC ─────────────────────────────────────────────────────────────
    def _run_single(self, stage):
        if self.running:
            messagebox.showwarning("Busy", "A stage is already running.\nStop it first.")
            return
        self.run_queue = [stage]
        self._next_in_queue()

    def _run_all(self):
        if self.running:
            messagebox.showwarning("Busy", "A stage is already running.")
            return
        self.run_queue = list(STAGES)
        self._next_in_queue()

    def _next_in_queue(self):
        if not self.run_queue:
            self.running = False
            self._btn_stop.config(state="disabled")
            self._btn_run_all.config(state="normal")
            self._lbl_active.config(text="All done.", fg="#3FB950")
            self._lbl_status.config(text="Pipeline finished.")
            self._write_log("\n✓ Pipeline complete.\n", "success")
            return

        stage = self.run_queue.pop(0)
        self._launch(stage)

    def _launch(self, stage):
        script = stage["script"]
        if not os.path.isfile(script):
            self._write_log(f"[SKIP] Script not found: {script}\n", "warn")
            self._set_state(stage["id"], "skipped")
            self._next_in_queue()
            return

        self.running = True
        self._btn_run_all.config(state="disabled")
        self._btn_stop.config(state="normal")
        self._set_state(stage["id"], "running")
        self._lbl_active.config(text=f"Running: {stage['label']}", fg=stage["color"])
        self._lbl_status.config(text=f"Running {stage['label']} …")

        ts = datetime.now().strftime("%H:%M:%S")
        self._write_log(f"\n{'─'*60}\n", "dim")
        self._write_log(f"[{ts}]  {stage['icon']}  {stage['label']}\n", "bold")
        self._write_log(f"{'─'*60}\n", "dim")

        def worker():
            try:
                # Force UTF-8 + suppress TensorFlow noise
                env = os.environ.copy()
                env["PYTHONUTF8"]            = "1"
                env["PYTHONIOENCODING"]      = "utf-8"
                env["TF_ENABLE_ONEDNN_OPTS"] = "0"
                env["TF_CPP_MIN_LOG_LEVEL"]  = "2"

                proc = subprocess.Popen(
                    [sys.executable, "-u", script],
                    cwd=ROOT,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    bufsize=1,
                    encoding="utf-8",
                    errors="replace",
                    env=env,
                )
                self.active_proc = proc
                for line in proc.stdout:
                    self.log_queue.put(("line", line))
                proc.wait()
                rc = proc.returncode
                self.active_proc = None
                self.log_queue.put(("done", (stage, rc)))
            except Exception as exc:
                self.active_proc = None
                self.log_queue.put(("error", (stage, str(exc))))

        threading.Thread(target=worker, daemon=True).start()

    def _poll_log(self):
        try:
            while True:
                kind, payload = self.log_queue.get_nowait()
                if kind == "line":
                    line = payload
                    # Strip ANSI escape codes (TF progress bars, colours)
                    line = _ANSI_RE.sub('', line)
                    # Decode any remaining \uXXXX escape sequences safely
                    line = _safe_decode_unicode(line)
                    # Skip blank lines left after stripping
                    if not line.strip():
                        continue
                    tag = "info"
                    low = line.lower()
                    if any(k in low for k in ("error", "traceback", "failed", "exception")):
                        tag = "error"
                    elif any(k in low for k in ("warning", "warn", "[warn]")):
                        tag = "warn"
                    elif any(k in low for k in ("done", "success", "complete", "[ok]", "✓")):
                        tag = "success"
                    self._write_log(line, tag)

                elif kind == "done":
                    stage, rc = payload
                    if rc == 0:
                        self._set_state(stage["id"], "done")
                        self._write_log(f"\n✓  {stage['label']} completed successfully.\n", "success")
                    else:
                        self._set_state(stage["id"], "failed")
                        self._write_log(f"\n✗  {stage['label']} exited with code {rc}.\n", "error")
                        self.run_queue.clear()      # abort queue on failure
                    self.running = False
                    self._next_in_queue()

                elif kind == "error":
                    stage, msg = payload
                    self._set_state(stage["id"], "failed")
                    self._write_log(f"\n✗  Failed to launch {stage['label']}: {msg}\n", "error")
                    self.running = False
                    self.run_queue.clear()
                    self._btn_run_all.config(state="normal")
                    self._btn_stop.config(state="disabled")
                    self._lbl_active.config(text="Error.", fg=STATUS_COLOR["failed"])

        except queue.Empty:
            pass
        self.after(80, self._poll_log)

    def _stop_current(self):
        if self.active_proc:
            self.active_proc.terminate()
            self._write_log("\n■  Stopped by user.\n", "warn")
        self.run_queue.clear()
        self.running = False
        self._btn_stop.config(state="disabled")
        self._btn_run_all.config(state="normal")
        self._lbl_active.config(text="Stopped.", fg=TEXT_DIM)

    def _reset_all(self):
        if self.running:
            messagebox.showwarning("Busy", "Stop the running stage first.")
            return
        for s in STAGES:
            self._set_state(s["id"], "idle")
        self._lbl_active.config(text="Reset.", fg=TEXT_DIM)
        self._lbl_status.config(text="Ready.")
        self._write_log("\n↺  All stages reset to IDLE.\n\n", "dim")

    # ── LOG HELPERS ───────────────────────────────────────────────────────────
    def _write_log(self, text, tag="info"):
        self.log.config(state="normal")
        self.log.insert("end", text, tag)
        self.log.see("end")
        self.log.config(state="disabled")

    def _clear_log(self):
        self.log.config(state="normal")
        self.log.delete("1.0", "end")
        self.log.config(state="disabled")

    # ── SCROLL ────────────────────────────────────────────────────────────────
    def _on_frame_configure(self, event):
        self._canvas.configure(scrollregion=self._canvas.bbox("all"))

    def _on_canvas_configure(self, event):
        self._canvas.itemconfig(self._canvas_window, width=event.width)

    def _on_mousewheel(self, event):
        self._canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")

    # ── BUTTON FACTORY ────────────────────────────────────────────────────────
    @staticmethod
    def _make_button(parent, text, command, bg, fg, width=None):
        kw = dict(text=text, command=command, bg=bg, fg=fg,
                  font=("Segoe UI", 9, "bold"), relief="flat",
                  activebackground="#30363D", activeforeground=fg,
                  cursor="hand2", pady=5, padx=8, bd=0)
        if width:
            kw["width"] = width
        return tk.Button(parent, **kw)


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    app = Dashboard()
    app.mainloop()
