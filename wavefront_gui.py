"""Phase-screen Studio with receiver wavefront-sensor experiments.

Run ``python wavefront_gui.py``.  The original propagation GUI is retained;
sensor experiments always capture one completed coherent realization.
"""
import multiprocessing
import tkinter as tk
from tkinter import messagebox, ttk

from gui import WavefrontStudio


class SensorWavefrontStudio(WavefrontStudio):
    def __init__(self, root):
        self.sensor_dialogs = []
        super().__init__(root)
        root.title("Phase-Screen Wavefront Studio · Plenoptic / Shack–Hartmann")

    def _layout(self, defaults):
        super()._layout(defaults)
        self.sensor_button = ttk.Button(
            self.download_data.master, text="Sample with wavefront sensor…",
            command=self._open_sensor, style="Primary.TButton")
        self.sensor_button.grid(row=3, column=0, columnspan=3, sticky="ew", pady=(8, 0))

    def _update_controls(self):
        super()._update_controls()
        self.sensor_button.state(["!disabled"] if self.result is not None and not self.busy
                                 else ["disabled"])

    def _open_sensor(self):
        if self.result is None or self.busy:
            return
        from wfs_core import load_receiver
        from wfs_dialog import SensorDialog
        index = self.frame_index if self.frame_index is not None else 0
        try:
            receiver = load_receiver(self.result.work_dir, index)
        except (OSError, ValueError, KeyError) as exc:
            messagebox.showerror("Cannot sample receiver", str(exc), parent=self.root)
            return
        dialog = SensorDialog(self.root, receiver)
        self.sensor_dialogs = [item for item in self.sensor_dialogs if item.alive]
        self.sensor_dialogs.append(dialog)

    def _close(self):
        # Let numerical workers acknowledge cancellation before destroying Tk.
        running = False
        for dialog in self.sensor_dialogs:
            if dialog.alive:
                dialog.close()
                running = running or dialog.busy
        if running:
            self.root.after(100, self._close)
            return
        super()._close()


def main():
    multiprocessing.freeze_support()
    root = tk.Tk()
    SensorWavefrontStudio(root)
    root.mainloop()


if __name__ == "__main__":
    main()
