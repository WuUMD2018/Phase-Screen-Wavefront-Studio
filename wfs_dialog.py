"""Threaded Tk experiment dialog for two receiver wavefront sensors."""
from dataclasses import asdict
import json
import math
from pathlib import Path
from queue import Empty, SimpleQueue
from threading import Event, Thread
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure

from wfs_core import (Hardware, auto_design, compare_sensors, export_comparison,
                      suggested_magnification)


SENSOR_NAMES = {"plenoptic": "Plenoptic", "shack_hartmann": "Shack–Hartmann"}
FIELDS = (
    ("objective_diameter_mm", "Objective / pupil diameter (mm)", 1.2, float),
    ("objective_focal_mm", "Plenoptic objective focal length (mm)", 80, float),
    ("mla_pitch_um", "Shared MLA pitch (µm)", 150, float),
    ("mla_focal_mm", "Shared MLA focal length (mm)", 5, float),
    ("pixel_um", "Camera pixel pitch (µm)", 5, float),
    ("camera_pixels", "Camera samples per side (even, 64–384)", 256, int),
    ("pupil_resolution", "Pupil samples per side (even, 32–128)", 96, int),
)


def _number(value, digits=5):
    if value is None:
        return "—"
    try:
        return f"{float(value):.{digits}g}"
    except (ValueError, TypeError):
        return str(value)


def _json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "__dataclass_fields__"):
        return asdict(value)
    return str(value)


class SensorDialog:
    """One frozen receiver realization; no worker accesses Tk variables."""

    def __init__(self, parent, receiver):
        self.receiver = receiver
        self.comparison = None
        self.design = None
        self.busy = False
        self.alive = True
        self.closing = False
        self.events = SimpleQueue()
        self.cancel_event = Event()
        self.window = tk.Toplevel(parent)
        self.window.title("Sample receiver · Wavefront sensor laboratory")
        width = min(1390, self.window.winfo_screenwidth() - 60)
        height = min(900, self.window.winfo_screenheight() - 100)
        self.window.geometry(f"{max(1020, width)}x{max(700, height)}")
        self.window.minsize(1020, 700)
        self.window.protocol("WM_DELETE_WINDOW", self.close)
        self.sensor = tk.StringVar(value="plenoptic")
        self.status = tk.StringVar(value="Choose hardware, fit the receiver beam, then compare both sensors.")
        self.geometry_text = tk.StringVar()
        self.max_value = tk.StringVar(value="1")
        self.percent = tk.DoubleVar(value=25)
        self.max_nfev = tk.StringVar(value="75")
        self.entries = {}
        self.editable = []
        self._layout()
        self._fit(initial=True)
        self.max_value.trace_add("write", self._geometry_changed)
        self.percent.trace_add("write", self._geometry_changed)
        self.window.after(75, self._poll)

    def _layout(self):
        header = tk.Frame(self.window, bg="#122236", padx=18, pady=12)
        header.pack(fill="x")
        tk.Label(header, text="Receiver wavefront sensing", bg="#122236", fg="white",
                 font=("Segoe UI", 17, "bold")).pack(anchor="w")
        source = f"{self.receiver.label}  ·  {self.receiver.wavelength_m * 1e9:g} nm"
        tk.Label(header, text=source, bg="#122236", fg="#c9daed",
                 font=("Segoe UI", 10)).pack(anchor="w")

        body = ttk.Panedwindow(self.window, orient="horizontal")
        body.pack(fill="both", expand=True, padx=10, pady=10)
        left = ttk.Frame(body, width=342)
        right = ttk.Frame(body)
        body.add(left, weight=0)
        body.add(right, weight=1)
        scroll_canvas = tk.Canvas(left, width=342, highlightthickness=0, bg="#f1f5f9")
        scrollbar = ttk.Scrollbar(left, orient="vertical", command=scroll_canvas.yview)
        scroll_canvas.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side="right", fill="y")
        scroll_canvas.pack(side="left", fill="both", expand=True)
        controls = ttk.Frame(scroll_canvas, padding=10)
        embedded = scroll_canvas.create_window((0, 0), window=controls, anchor="nw")
        controls.bind("<Configure>", lambda _e: scroll_canvas.configure(scrollregion=scroll_canvas.bbox("all")))
        scroll_canvas.bind("<Configure>", lambda e: scroll_canvas.itemconfigure(embedded, width=e.width))
        def scroll_controls(event):
            widget = self.window.winfo_containing(event.x_root, event.y_root)
            while widget is not None and widget is not left:
                widget = getattr(widget, "master", None)
            if widget is left:
                direction = (-1 if event.num == 4 else 1) if event.num in (4, 5) else (-1 if event.delta > 0 else 1)
                scroll_canvas.yview_scroll(direction * 3, "units")
                return "break"
        for sequence in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
            self.window.bind(sequence, scroll_controls, add=True)

        def heading(text):
            ttk.Label(controls, text=text, font=("Segoe UI", 11, "bold")).pack(anchor="w", pady=(9, 5))

        heading("1 · Sensor")
        for key, label in SENSOR_NAMES.items():
            radio = ttk.Radiobutton(controls, text=label, variable=self.sensor, value=key,
                                    command=self._render)
            radio.pack(anchor="w", pady=2)
            # Sensor selection stays available after and during computations for viewing.

        heading("2 · Shared hardware")
        for key, label, default, parser in FIELDS:
            ttk.Label(controls, text=label).pack(anchor="w", pady=(5, 1))
            variable = tk.StringVar(value=str(default))
            entry = ttk.Entry(controls, textvariable=variable)
            entry.pack(fill="x")
            self.entries[key] = (variable, parser)
            self.editable.append(entry)
        ttk.Label(controls, text="Shack–Hartmann places this MLA directly in the pupil.\n"
                  "Plenoptic uses the objective → MLA → camera layout.",
                  wraplength=295, foreground="#52677a").pack(anchor="w", pady=(7, 3))

        heading("3 · Receiver telescope")
        ttk.Label(controls, text="Maximum magnification M (sensor / receiver)").pack(anchor="w")
        maximum = ttk.Entry(controls, textvariable=self.max_value)
        maximum.pack(fill="x", pady=3)
        self.editable.append(maximum)
        self.scale = ttk.Scale(controls, from_=1, to=100, variable=self.percent)
        self.scale.pack(fill="x", pady=3)
        self.editable.append(self.scale)
        ttk.Label(controls, textvariable=self.geometry_text, wraplength=290,
                  foreground="#234fc4").pack(anchor="w")
        self.fit_button = ttk.Button(controls, text="Fit beam to shared window", command=self._fit)
        self.fit_button.pack(fill="x", pady=(7, 2))
        self.editable.append(self.fit_button)

        heading("4 · Reconstruction")
        ttk.Label(controls, text="Maximum optimizer evaluations").pack(anchor="w")
        evaluations = ttk.Entry(controls, textvariable=self.max_nfev)
        evaluations.pack(fill="x", pady=3)
        self.editable.append(evaluations)
        ttk.Label(controls, text="Central wavelength only · calibrated pupil amplitude\n"
                  "20 nonpiston Zernike modes · piston removed\n"
                  "Ground-truth phase is used only for scoring.",
                  wraplength=295, foreground="#52677a").pack(anchor="w", pady=(6, 8))

        self.sample_button = ttk.Button(controls, text="Sample selected sensor", command=lambda: self._start("single"))
        self.compare_button = ttk.Button(controls, text="Compare both sensors", style="Primary.TButton",
                                         command=lambda: self._start("both"))
        self.design_button = ttk.Button(controls, text="Automated design", command=lambda: self._start("design"))
        for button in (self.sample_button, self.compare_button, self.design_button):
            button.pack(fill="x", pady=3)
            self.editable.append(button)
        ttk.Label(controls, text="Design ranks a bounded hardware / magnification search.\n"
                  "Inspect the tested candidates and sampling warnings.",
                  wraplength=295, foreground="#52677a").pack(anchor="w", pady=(4, 7))

        self.metrics = ttk.Treeview(right, columns=("rms", "wrapped", "opd", "coverage"),
                                   show="tree headings", height=3, selectmode="browse")
        for key, label, width in (("#0", "Sensor", 130), ("rms", "RMS (rad)", 110),
                                   ("wrapped", "Wrapped RMS (rad)", 140), ("opd", "OPD RMS (nm)", 120),
                                   ("coverage", "Coverage", 95)):
            self.metrics.heading(key, text=label)
            self.metrics.column(key, width=width, minwidth=70, stretch=True)
        self.metrics.pack(fill="x", pady=(0, 7))
        self.metrics.bind("<<TreeviewSelect>>", self._select_metric)
        ttk.Label(right, text="RMS: native receiver grid · piston only. Phase maps: sampled sensor grid.",
                  foreground="#52677a").pack(anchor="w", pady=(0, 5))

        self.notebook = ttk.Notebook(right)
        self.notebook.pack(fill="both", expand=True)
        plot_tab, diagnostics_tab, design_tab = (ttk.Frame(self.notebook) for _ in range(3))
        self.notebook.add(plot_tab, text="Detector and phase")
        self.notebook.add(diagnostics_tab, text="Diagnostics / assumptions")
        self.notebook.add(design_tab, text="Automated design candidates")
        self.figure = Figure(figsize=(9.2, 7.0), dpi=95, constrained_layout=True)
        self.axes = self.figure.subplots(2, 2)
        self.canvas = FigureCanvasTkAgg(self.figure, master=plot_tab)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        toolbar = NavigationToolbar2Tk(self.canvas, plot_tab, pack_toolbar=False)
        toolbar.update()
        # Fixed controls must reserve their space before the expanding canvas.
        toolbar.pack(side="bottom", fill="x", before=self.canvas.get_tk_widget())
        self.diagnostics = self._text_panel(diagnostics_tab)
        self.design_table = ttk.Treeview(design_tab, columns=("score", "mag", "status"),
                                        show="tree headings", height=6)
        for key, label, width in (("#0", "Candidate", 90), ("score", "Score", 110),
                                   ("mag", "Magnification", 120), ("status", "Status", 230)):
            self.design_table.heading(key, text=label)
            self.design_table.column(key, width=width, stretch=True)
        self.design_table.pack(fill="x", padx=5, pady=5)
        self.design_text = self._text_panel(design_tab)
        self._set_text(self.diagnostics,
            "Run either sensor or compare both to inspect detector images and phase errors.\n\n"
            "Both sensors receive one frozen complex field at the central wavelength. "
            "The receiver telescope performs ideal geometric magnification. The pupil "
            "amplitude is a calibration prior; reconstruction never receives the truth phase.\n\n"
            "Only piston is removed in phase comparisons. Wrapped residuals and unwrapped "
            "phase RMS measure different quantities; a missing unwrapped RMS means it "
            "could not be evaluated reliably. Inspect power transmission, coverage, "
            "image fit, rank and numerical sampling before accepting a design.")
        self._set_text(self.design_text, "Automated design results will appear here. The search returns the best tested configuration.")
        self._render()

        footer = ttk.Frame(self.window, padding=(12, 0, 12, 10))
        # Packing after an expanding body can leave this outside a short window.
        footer.pack(side="bottom", fill="x", before=body)
        self.progress_bar = ttk.Progressbar(footer, mode="indeterminate")
        self.progress_bar.pack(fill="x", pady=(0, 5))
        status_label = ttk.Label(footer, textvariable=self.status, wraplength=850)
        status_label.pack(side="left", fill="x", expand=True)
        self.cancel_button = ttk.Button(footer, text="Cancel", command=self._cancel, state="disabled")
        self.cancel_button.pack(side="right", padx=(4, 0), before=status_label)
        self.export_button = ttk.Button(footer, text="Export comparison…", command=self._export, state="disabled")
        self.export_button.pack(side="right", before=status_label)
        footer.bind("<Configure>", lambda event: status_label.configure(wraplength=max(
            200, event.width-self.cancel_button.winfo_reqwidth()-self.export_button.winfo_reqwidth()-48)))

    @staticmethod
    def _text_panel(parent):
        frame = ttk.Frame(parent)
        frame.pack(fill="both", expand=True)
        text = tk.Text(frame, wrap="word", font=("Consolas", 10), bg="#f8fafc",
                       fg="#17293c", relief="flat", padx=12, pady=10)
        scrollbar = ttk.Scrollbar(frame, command=text.yview)
        text.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side="right", fill="y")
        text.pack(side="left", fill="both", expand=True)
        return text

    @staticmethod
    def _set_text(widget, text):
        widget.configure(state="normal")
        widget.delete("1.0", "end")
        widget.insert("1.0", text)
        widget.configure(state="disabled")

    def _hardware(self):
        values = {}
        for key, (variable, parser) in self.entries.items():
            try:
                values[key] = parser(variable.get().strip())
            except (ValueError, OverflowError):
                raise ValueError(f"Enter a valid {'integer' if parser is int else 'number'} for {key.replace('_', ' ')}.") from None
        return Hardware(**values)

    def _magnification(self):
        maximum = float(self.max_value.get())
        percentage = float(self.percent.get())
        if not math.isfinite(maximum) or maximum <= 0:
            raise ValueError("Maximum magnification must be positive and finite.")
        if not math.isfinite(percentage) or not 1 <= percentage <= 100:
            raise ValueError("The magnification slider must be between 1 and 100 percent.")
        return maximum * percentage / 100

    def _geometry_changed(self, *_args):
        try:
            self.geometry_text.set(f"M = {self._magnification():.6g}  ({self.percent.get():.1f}% of maximum)\n"
                                   "The same geometric scale is applied to both sensors.")
        except (ValueError, tk.TclError):
            self.geometry_text.set("Enter a positive maximum magnification.")

    def _fit(self, initial=False):
        try:
            magnification = suggested_magnification(self.receiver, self._hardware())
            try:
                maximum = float(self.max_value.get())
            except ValueError:
                maximum = 0
            if initial or not math.isfinite(maximum) or maximum < magnification or maximum > 100 * magnification:
                maximum = 4 * magnification
                self.max_value.set(f"{maximum:.9g}")
            self.percent.set(min(100, max(1, 100 * magnification / maximum)))
            self._geometry_changed()
            if not initial:
                self.status.set("Receiver beam fitted to the common observable window. Compare both to evaluate errors.")
        except (ValueError, OverflowError) as exc:
            if initial:
                self._geometry_changed()
                self.status.set(f"Adjust hardware before fitting: {exc}")
            else:
                messagebox.showwarning("Check telescope settings", str(exc), parent=self.window)

    def _set_busy(self, busy):
        self.busy = busy
        for widget in self.editable:
            widget.state(["disabled"] if busy else ["!disabled"])
        self.cancel_button.state(["!disabled"] if busy else ["disabled"])
        self.export_button.state(["!disabled"] if self.comparison is not None and not busy else ["disabled"])
        if busy:
            self.progress_bar.start(12)
        else:
            self.progress_bar.stop()

    def _start(self, action):
        if self.busy:
            return
        try:
            hardware = self._hardware()
            magnification = self._magnification()
            maximum = float(self.max_value.get())
            max_nfev = int(self.max_nfev.get())
            if max_nfev < 1 or max_nfev > 100:
                raise ValueError("Optimizer evaluations must be an integer from 1 to 100.")
        except (ValueError, OverflowError) as exc:
            messagebox.showwarning("Check sensor settings", str(exc), parent=self.window)
            return
        sensors = (self.sensor.get(),) if action == "single" else tuple(SENSOR_NAMES)
        self.cancel_event = Event()
        self._set_busy(True)
        self.status.set("Searching sensor hardware and telescope scales…" if action == "design" else "Sampling receiver and reconstructing phase…")
        # These local values are captured on the UI thread; the worker accesses no Tk objects.
        receiver, cancel_event = self.receiver, self.cancel_event
        def work():
            try:
                progress = lambda message: self.events.put(("progress", str(message)))
                if action == "design":
                    result = auto_design(receiver, hardware, maximum, max_nfev=max_nfev,
                                         progress=progress, cancel=cancel_event.is_set)
                    self.events.put(("design", result))
                else:
                    result = compare_sensors(receiver, hardware, magnification, max_nfev=max_nfev,
                                             sensor_types=sensors, progress=progress,
                                             cancel=cancel_event.is_set)
                    self.events.put(("comparison", result))
            except Exception as exc:
                if not cancel_event.is_set() and getattr(exc, "candidates", None) is not None:
                    self.events.put(("design_rejected", {"error": str(exc), "candidates": exc.candidates}))
                else:
                    self.events.put(("cancelled" if cancel_event.is_set() else "error", str(exc)))
        Thread(target=work, name="wavefront-sensor-worker", daemon=False).start()

    def _cancel(self):
        self.cancel_event.set()
        self.cancel_button.state(["disabled"])
        self.status.set("Cancelling after the current numerical operation…")

    def _poll(self):
        if not self.alive:
            return
        latest_progress = None
        while True:
            try:
                kind, value = self.events.get_nowait()
            except Empty:
                break
            if kind == "progress":
                latest_progress = value
                continue
            latest_progress = None
            self._set_busy(False)
            if kind == "comparison":
                self.comparison = value
                self.design = None
                self._clear_design()
                self._show_results()
            elif kind == "design":
                self.design = value
                self.comparison = value.best
                self._apply_hardware(value.best.hardware, value.best.magnification)
                self._show_design(value)
                self._show_results()
            elif kind == "exported":
                self.status.set(f"Saved comparison: {value}")
            elif kind == "cancelled":
                self.status.set("Operation cancelled. Any previous completed result is retained.")
            elif kind == "design_rejected":
                self.design = None
                self._populate_candidates(value["candidates"])
                self._set_text(self.design_text, "NO FEASIBLE CANDIDATE\n\n" + value["error"] + "\n\n"
                               + json.dumps(value["candidates"], indent=2, default=_json_default))
                self.notebook.select(2)
                self.status.set("No feasible design found. Current settings and previous results are retained; inspect candidate diagnostics.")
            elif kind == "error":
                self.status.set("Operation did not finish. Adjust settings or inspect the error.")
                if not self.closing:
                    messagebox.showerror("Wavefront sensor", value, parent=self.window)
        if latest_progress is not None and not self.cancel_event.is_set():
            self.status.set(latest_progress)
        if self.closing and not self.busy:
            self._destroy()
            return
        self.window.after(75, self._poll)

    def _apply_hardware(self, hardware, magnification):
        for key, value in asdict(hardware).items():
            if key in self.entries:
                self.entries[key][0].set(str(value))
        maximum = float(self.max_value.get())
        if magnification > maximum or magnification < maximum / 100:
            maximum = 4 * magnification
            self.max_value.set(f"{maximum:.9g}")
        self.percent.set(100 * magnification / maximum)

    def _clear_design(self):
        self.design_table.delete(*self.design_table.get_children())
        self._set_text(self.design_text, "This is a manually configured comparison. Run Automated design to compare candidates.")

    def _show_design(self, design):
        self._populate_candidates(design.candidates)
        self._set_text(self.design_text, "BEST TESTED CONFIGURATION APPLIED TO CONTROLS\n\n"
                       "The objective and candidate diagnostics below describe this bounded search.\n\n"
                       + json.dumps({"chosen_hardware": asdict(design.best.hardware),
                                     "chosen_magnification": design.best.magnification,
                                     "candidates": design.candidates}, indent=2, default=_json_default))

    def _populate_candidates(self, candidates):
        self.design_table.delete(*self.design_table.get_children())
        for index, candidate in enumerate(candidates, 1):
            score = candidate.get("score", candidate.get("score_rad"))
            status = candidate.get("status", "eligible" if candidate.get("eligible", False) else candidate.get("error", "tested"))
            self.design_table.insert("", "end", text=str(index), values=(
                _number(score), _number(candidate.get("magnification")), str(status)))

    def _show_results(self):
        result = self.comparison
        self.metrics.delete(*self.metrics.get_children())
        for key, sample in result.results.items():
            metric = sample.metrics
            coverage = metric.get("coverage")
            self.metrics.insert("", "end", iid=key, text=SENSOR_NAMES.get(key, key), values=(
                _number(metric.get("rms_rad")), _number(metric.get("wrapped_rms_rad")),
                _number(metric.get("opd_rms_nm")), f"{100 * coverage:.1f}%" if coverage is not None else "—"))
        if self.sensor.get() not in result.results:
            self.sensor.set(next(iter(result.results)))
        self.metrics.selection_set(self.sensor.get())
        report = {
            "source": self.receiver.label,
            "wavelength_nm": self.receiver.wavelength_m * 1e9,
            "hardware": asdict(result.hardware),
            "magnification": result.magnification,
            "comparison_warnings": result.warnings,
            "comparison_metadata": result.metadata,
            "sensors": {key: {"metrics": sample.metrics, "warnings": sample.warnings,
                               "diagnostics": sample.diagnostics}
                        for key, sample in result.results.items()},
        }
        self._set_text(self.diagnostics, "MODEL AND EVALUATION\n"
                       "Central-wavelength coherent receiver field; calibrated pupil-amplitude prior.\n"
                       "Reconstruction uses detector data and a 20-mode phase basis. Only piston is removed.\n"
                       "RMS is evaluated on the native receiver grid, including resampling losses.\n"
                       "Displayed phase maps use the sampled sensor grid.\n"
                       "Use sampling diagnostics and power coverage alongside RMS.\n\n"
                       + json.dumps(report, indent=2, default=_json_default))
        self.export_button.state(["!disabled"])
        self.status.set("Automated design complete; best tested configuration applied. Inspect candidates and diagnostics."
                        if self.design else "Sampling complete. Select either sensor to inspect its camera and phase reconstruction.")
        self._render()

    def _select_metric(self, _event):
        selected = self.metrics.selection()
        if selected:
            self.sensor.set(selected[0])
            self._render()

    def _render(self):
        self.figure.clear()
        self.axes = self.figure.subplots(2, 2)
        if self.comparison is None or self.sensor.get() not in self.comparison.results:
            for axis, title in zip(self.axes.flat, ("Camera intensity", "Ground-truth phase", "Reconstructed phase", "Phase residual")):
                axis.set_title(title, fontsize=11)
                axis.text(.5, .5, "Sample a sensor to view results", ha="center", va="center", transform=axis.transAxes,
                          color="#52677a", fontsize=10)
                axis.set_axis_off()
            self.canvas.draw_idle()
            return
        comparison = self.comparison
        sample = comparison.results[self.sensor.get()]
        axis_mm = np.asarray(comparison.axis_m) * 1e3
        camera_mm = np.asarray(sample.camera_axis_m) * 1e3
        extent = self._extent(axis_mm)
        camera_extent = self._extent(camera_mm)
        mask = np.asarray(comparison.mask, dtype=bool)
        truth = np.where(mask, comparison.truth_phase, np.nan)
        residual = np.where(mask, sample.residual_phase, np.nan)
        reconstructed = truth + residual  # Apply only the measured piston alignment.
        wrapped = comparison.metadata.get("display_phase") == "wrapped"
        if wrapped:
            reconstructed = np.angle(np.exp(1j * reconstructed))
        # Phase plots use the same limits for direct visual comparison.
        finite = np.r_[truth[np.isfinite(truth)], reconstructed[np.isfinite(reconstructed)]]
        bound = max(float(np.max(np.abs(finite))) if finite.size else 1, 1e-5)
        residual_bound = max(float(np.nanmax(np.abs(residual))) if np.isfinite(residual).any() else 1, 1e-5)
        image = self.axes[0, 0].imshow(sample.image, origin="lower", extent=camera_extent, cmap="inferno")
        self.axes[0, 0].set_title(f"{SENSOR_NAMES[self.sensor.get()]} · camera intensity", fontsize=10)
        self.figure.colorbar(image, ax=self.axes[0, 0], shrink=.8, label="Normalized intensity")
        for axis, phase, title, limit in (
            (self.axes[0, 1], truth, "Ground-truth phase" + (" (wrapped)" if wrapped else ""), bound),
            (self.axes[1, 0], reconstructed, "Reconstruction · piston aligned" + (" (wrapped)" if wrapped else ""), bound),
            (self.axes[1, 1], residual, "Wrapped residual" if wrapped else "Piston-aligned phase residual", residual_bound),
        ):
            image = axis.imshow(phase, origin="lower", extent=extent, cmap="RdBu_r", vmin=-limit, vmax=limit)
            axis.set_title(title, fontsize=10)
            self.figure.colorbar(image, ax=axis, shrink=.8, label="rad")
        for axis in self.axes.flat:
            axis.set_xlabel("x (mm)", fontsize=9)
            axis.set_ylabel("y (mm)", fontsize=9)
            axis.tick_params(labelsize=8)
        self.canvas.draw_idle()

    @staticmethod
    def _extent(axis):
        step = float(axis[1] - axis[0]) if len(axis) > 1 else 1
        return [float(axis[0] - step/2), float(axis[-1] + step/2)] * 2

    def _export(self):
        if self.comparison is None or self.busy:
            return
        destination = filedialog.asksaveasfilename(parent=self.window, title="Export sensor comparison",
                                                  initialfile="wavefront_sensor_comparison.zip",
                                                  defaultextension=".zip", filetypes=[("ZIP archive", "*.zip")])
        if not destination:
            return
        self._set_busy(True)
        self.cancel_button.state(["disabled"])
        self.status.set("Exporting numerical arrays, metrics and comparison plots…")
        comparison = self.comparison
        def work():
            try:
                export_comparison(comparison, Path(destination))
                self.events.put(("exported", destination))
            except Exception as exc:
                self.events.put(("error", str(exc)))
        Thread(target=work, name="wavefront-export-worker", daemon=False).start()

    def close(self):
        if not self.alive:
            return
        if self.busy:
            self.closing = True
            self._cancel()
            return
        self._destroy()

    def _destroy(self):
        self.alive = False
        self.figure.clear()
        self.window.destroy()
