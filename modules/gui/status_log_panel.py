"""
Status and Log Panel Component
------------------------------
Procedural component for the bottom status bar:
- Progress bar
- Status message & VRAM indicator
- Thread-safe log queue and scrolling log console
"""

import queue
import tkinter as tk
from tkinter import ttk

from modules.audio_utils import get_vram_status


def create_status_log_panel(parent, notebook=None):
    """
    Creates the shared status and log console panel.
    When parent is a ttk.PanedWindow, mounts as a full-height right sidebar pane.
    Returns a dictionary of controls and helper functions:
      - frame: ttk.LabelFrame container
      - prog_var: ttk.Progressbar
      - status_lbl: ttk.Label
      - vram_lbl: ttk.Label
      - log_txt: tk.Text
      - log: thread-safe logging function
      - process_logs: function to pump log messages to UI
    """
    side_frame = ttk.LabelFrame(parent, text=" System Status & Log ", padding=4, width=320)
    if isinstance(parent, ttk.PanedWindow):
        parent.add(side_frame, weight=1)
    elif notebook is not None:
        side_frame.pack(before=notebook, side="bottom", fill="x", padx=10, pady=(2, 4))
    else:
        side_frame.pack(side="right", fill="y", padx=6, pady=4)

    prog_var = ttk.Progressbar(side_frame, mode="determinate")
    prog_var.pack(fill="x", padx=3, pady=(1, 3))

    vram_lbl = ttk.Label(side_frame, text=get_vram_status(), font=('Segoe UI', 8, 'italic'))
    vram_lbl.pack(anchor="w", padx=3)

    status_lbl = ttk.Label(side_frame, text="Ready.", font=('Segoe UI', 8), wraplength=290, justify="left")
    status_lbl.pack(fill="x", padx=3, pady=(1, 3))

    log_box = ttk.Frame(side_frame)
    log_box.pack(fill="both", expand=True, padx=2, pady=(2, 1))

    log_txt = tk.Text(log_box, width=38, bg="#1e1e1e", fg="#d4d4d4", font=("Consolas", 8), wrap="word")
    log_scroll = ttk.Scrollbar(log_box, orient="vertical", command=log_txt.yview)
    log_txt.configure(yscrollcommand=log_scroll.set)
    log_txt.pack(side="left", fill="both", expand=True)
    log_scroll.pack(side="right", fill="y")

    log_queue = queue.Queue()

    def log(msg):
        log_queue.put(msg)

    def process_logs():
        while not log_queue.empty():
            msg = log_queue.get_nowait()
            log_txt.insert(tk.END, msg + "\n")
            log_txt.see(tk.END)
            status_lbl.config(text=msg)
            vram_lbl.config(text=get_vram_status())
        parent.after(120, process_logs)

    return {
        "frame": side_frame,
        "prog_var": prog_var,
        "status_lbl": status_lbl,
        "vram_lbl": vram_lbl,
        "log_txt": log_txt,
        "log": log,
        "process_logs": process_logs
    }
