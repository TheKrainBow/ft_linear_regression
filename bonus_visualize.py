from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

try:
    import tkinter as tk
    from tkinter import messagebox, ttk
except ModuleNotFoundError as exc:  # pragma: no cover - environment guard
    raise SystemExit(
        "This visualizer requires tkinter. Please install the Tk GUI toolkit for your Python interpreter."
    ) from exc

from regression import (
    compute_metrics,
    estimated_price,
    gradient_descent,
    normalize_dataset,
    read_dataset,
    rescale_thetas,
)

DATA_PATH = Path("data.csv")
MAX_ITERATIONS = 20_000
CANVAS_WIDTH = 800
CANVAS_HEIGHT = 500
CANVAS_PADDING = 50
DEFAULT_SPEED = 10.0  # iterations per second


class RegressionVisualizer:
    def __init__(self, master: tk.Tk) -> None:
        self.master = master
        master.title("Linear Regression Visualizer")

        self.learning_rate = tk.DoubleVar(value=0.1)
        self.iteration_var = tk.IntVar(value=0)
        self.max_iteration = MAX_ITERATIONS
        self.speed_var = tk.DoubleVar(value=DEFAULT_SPEED)
        self.playing = False
        self.play_job: Optional[str] = None

        self.data: List[Tuple[float, float]] = []
        self.normalized_data: List[Tuple[float, float]] = []
        self.session_points: List[Tuple[float, float]] = []
        self.training_data: List[Tuple[float, float]] = []
        self.max_mileage: float = 1.0
        self.max_price: float = 1.0
        self.min_mileage: float = 0.0
        self.max_price_actual: float = 1.0
        self.min_price: float = 0.0

        self.iteration_cache: Dict[int, Tuple[float, float]] = {}
        self.metric_cache: Dict[int, float] = {}
        self.last_speed_time: Optional[float] = None
        self.last_speed_iter: Optional[int] = None
        self.latest_actual_speed: float = 0.0

        self._build_ui(master)
        self._load_data()
        self._reset_training()
        self._update_display()

    # ------------------------------------------------------------------
    # UI construction
    def _build_ui(self, master: tk.Tk) -> None:
        self.canvas = tk.Canvas(
            master,
            width=CANVAS_WIDTH,
            height=CANVAS_HEIGHT,
            bg="white",
            highlightthickness=1,
            highlightbackground="grey",
        )
        self.canvas.pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        self.canvas.bind("<Button-1>", self._on_canvas_click)
        self.canvas.bind("<Motion>", self._on_canvas_motion)
        self.canvas.bind("<Leave>", self._on_canvas_leave)

        info_frame = ttk.Frame(master, padding=(10, 5))
        info_frame.pack(side=tk.TOP, fill=tk.X)

        self.theta_label = ttk.Label(info_frame, text="θ₀: ---, θ₁: ---")
        self.theta_label.pack(side=tk.LEFT, padx=5)

        self.error_label = ttk.Label(info_frame, text="MAE: ---, MAPE: ---, Δ: ---")
        self.error_label.pack(side=tk.LEFT, padx=5)

        controls = ttk.Frame(master, padding=(10, 5))
        controls.pack(side=tk.TOP, fill=tk.X)

        # Iteration controls
        iter_controls = ttk.Frame(controls)
        iter_controls.pack(side=tk.LEFT, padx=5)

        ttk.Label(iter_controls, text="Iteration:").pack(side=tk.LEFT)
        self.iter_entry = ttk.Entry(iter_controls, width=7, textvariable=self.iteration_var)
        self.iter_entry.pack(side=tk.LEFT, padx=2)
        ttk.Button(iter_controls, text="Go", command=self._goto_iteration).pack(side=tk.LEFT, padx=2)
        ttk.Button(iter_controls, text="Prev", command=self._prev_iteration).pack(side=tk.LEFT, padx=2)
        ttk.Button(iter_controls, text="Next", command=self._next_iteration).pack(side=tk.LEFT, padx=2)
        self.play_button = ttk.Button(iter_controls, text="Play", command=self._toggle_play)
        self.play_button.pack(side=tk.LEFT, padx=2)

        # Learning rate controls
        lr_controls = ttk.Frame(controls)
        lr_controls.pack(side=tk.LEFT, padx=15)

        ttk.Label(lr_controls, text="Learning rate:").pack(side=tk.LEFT)
        self.lr_entry = ttk.Entry(lr_controls, width=10, textvariable=self.learning_rate)
        self.lr_entry.pack(side=tk.LEFT, padx=2)
        ttk.Button(lr_controls, text="Apply", command=self._apply_learning_rate).pack(
            side=tk.LEFT, padx=2
        )

        speed_controls = ttk.Frame(controls)
        speed_controls.pack(side=tk.LEFT, padx=15)

        ttk.Label(speed_controls, text="Speed (iter/s):").pack(side=tk.LEFT)
        self.speed_entry = ttk.Entry(speed_controls, width=6, textvariable=self.speed_var)
        self.speed_entry.pack(side=tk.LEFT, padx=2)
        ttk.Button(speed_controls, text="Apply", command=self._apply_speed).pack(
            side=tk.LEFT, padx=2
        )

        ttk.Button(controls, text="Reset", command=self._reset_training).pack(side=tk.RIGHT)

        footer = ttk.Frame(master, padding=(10, 2))
        footer.pack(side=tk.BOTTOM, fill=tk.X)
        self.speed_status_label = ttk.Label(footer, text="Actual speed: -- iter/s")
        self.speed_status_label.pack(side=tk.LEFT)
        self.cursor_label = ttk.Label(footer, text="Cursor: mileage --, price --")
        self.cursor_label.pack(side=tk.LEFT, padx=15)
        self.status_label = ttk.Label(footer, text="")
        self.status_label.pack(side=tk.LEFT, padx=15)

    # ------------------------------------------------------------------
    # Data handling
    def _load_data(self) -> None:
        try:
            self.data = read_dataset(DATA_PATH)
        except (FileNotFoundError, ValueError) as exc:
            messagebox.showerror("Error", f"Failed to read dataset: {exc}")
            self.data = []

    def _reset_training(self) -> None:
        if not self.data:
            return
        combined_data = self.data + self.session_points
        try:
            normalized, max_mileage, max_price = normalize_dataset(combined_data)
        except ValueError as exc:
            messagebox.showerror("Error", f"Cannot normalize dataset: {exc}")
            return

        self.training_data = combined_data
        self.normalized_data = normalized
        self.max_mileage = max_mileage
        self.max_price_actual = max_price
        self.min_mileage = min(m for m, _ in combined_data)
        self.min_price = min(p for _, p in combined_data)
        self.max_price = max(p for _, p in combined_data)

        self.iteration_cache = {0: (0.0, 0.0)}
        self.metric_cache = {}
        self.last_speed_time = None
        self.last_speed_iter = None
        self.latest_actual_speed = 0.0
        self.metric_cache[0] = self._compute_mae_for_theta(0)
        self.iteration_var.set(0)
        self._stop_play()
        self._update_display()
        self.status_label.config(text="Training reset")

    # ------------------------------------------------------------------
    # Iteration management and caching
    def _compute_until(self, target: int) -> None:
        if target < 0:
            target = 0
        if target > self.max_iteration:
            target = self.max_iteration

        current_max = max(self.iteration_cache.keys())
        theta0, theta1 = self.iteration_cache[current_max]

        while current_max < target:
            theta0, theta1 = gradient_descent(
                self.normalized_data,
                self.learning_rate.get(),
                1,
                initial_theta=(theta0, theta1),
            )
            current_max += 1
            self.iteration_cache[current_max] = (theta0, theta1)

    def _get_theta(self, iteration: int) -> Tuple[float, float]:
        iteration = max(0, min(iteration, self.max_iteration))
        self._compute_until(iteration)
        theta0_norm, theta1_norm = self.iteration_cache[iteration]
        return rescale_thetas(theta0_norm, theta1_norm, self.max_mileage, self.max_price_actual)

    def _compute_mae_for_theta(self, iteration: int) -> float:
        iteration = max(0, min(iteration, self.max_iteration))
        self._compute_until(iteration)
        if iteration not in self.metric_cache:
            theta0, theta1 = self._get_theta(iteration)
            mae, _, _, _ = compute_metrics(self.training_data, theta0, theta1)
            self.metric_cache[iteration] = mae
        return self.metric_cache[iteration]

    # ------------------------------------------------------------------
    # UI callbacks
    def _goto_iteration(self) -> None:
        try:
            value = int(self.iter_entry.get())
        except ValueError:
            messagebox.showerror("Invalid input", "Iteration must be an integer")
            return
        value = max(0, min(value, self.max_iteration))
        self.iteration_var.set(value)
        self._update_display()

    def _prev_iteration(self) -> None:
        self._stop_play()
        current = self.iteration_var.get()
        if current > 0:
            self.iteration_var.set(current - 1)
            self._update_display()

    def _next_iteration(self) -> None:
        self._stop_play()
        current = self.iteration_var.get()
        if current < self.max_iteration:
            self.iteration_var.set(current + 1)
            self._update_display()

    def _toggle_play(self) -> None:
        if self.playing:
            self._stop_play()
        else:
            self.playing = True
            self.play_button.config(text="Pause")
            self._schedule_play()

    def _stop_play(self) -> None:
        if self.playing:
            self.playing = False
            self.play_button.config(text="Play")
        if self.play_job is not None:
            self.master.after_cancel(self.play_job)
            self.play_job = None
        self.last_speed_time = None
        self.last_speed_iter = None

    def _schedule_play(self) -> None:
        if not self.playing:
            return
        current = self.iteration_var.get()
        if current >= self.max_iteration:
            self._stop_play()
            return
        self.iteration_var.set(current + 1)
        self._update_display()
        interval = self._compute_interval_ms()
        self.play_job = self.master.after(interval, self._schedule_play)

    def _apply_learning_rate(self) -> None:
        try:
            value = float(self.lr_entry.get())
        except ValueError:
            messagebox.showerror("Invalid input", "Learning rate must be numeric")
            return
        if value <= 0:
            messagebox.showerror("Invalid input", "Learning rate must be positive")
            return
        self.learning_rate.set(value)
        self._reset_training()
        self.status_label.config(text=f"Learning rate set to {value}")

    def _apply_speed(self) -> None:
        try:
            value = float(self.speed_entry.get())
        except ValueError:
            messagebox.showerror("Invalid input", "Speed must be numeric")
            return
        if value <= 0:
            messagebox.showerror("Invalid input", "Speed must be positive")
            return
        self.speed_var.set(value)
        self.status_label.config(text=f"Playback speed set to {value} iter/s")
        if self.playing:
            # Restart the timer with the new interval
            self.last_speed_time = None
            self.last_speed_iter = None
            self._stop_play()
            self._toggle_play()

    def _compute_interval_ms(self) -> int:
        speed = self.speed_var.get()
        if speed <= 0:
            speed = DEFAULT_SPEED
            self.speed_var.set(speed)
        interval = int(round(1000.0 / speed))
        return max(10, interval)

    def _on_canvas_click(self, event: tk.Event) -> None:
        if not self.data:
            return

        mileage, price = self._event_to_data(event.x, event.y)

        mileage = round(mileage, 2)
        price = round(price, 2)

        self.session_points.append((mileage, price))
        self.status_label.config(
            text=f"Added data point (mileage={mileage}, price={price}) for this session."
        )
        self._reset_training()

    def _on_canvas_motion(self, event: tk.Event) -> None:
        if not self.data:
            return

        mileage, price = self._event_to_data(event.x, event.y)
        self.cursor_label.config(text=f"Cursor: mileage {mileage:.2f}, price {price:.2f}")

    def _on_canvas_leave(self, _event: tk.Event) -> None:
        self.cursor_label.config(text="Cursor: mileage --, price --")

    def _event_to_data(self, x: float, y: float) -> Tuple[float, float]:
        usable_width = CANVAS_WIDTH - 2 * CANVAS_PADDING
        usable_height = CANVAS_HEIGHT - 2 * CANVAS_PADDING

        x_ratio = (x - CANVAS_PADDING) / usable_width
        y_ratio = (CANVAS_HEIGHT - CANVAS_PADDING - y) / usable_height
        x_ratio = max(0.0, min(1.0, x_ratio))
        y_ratio = max(0.0, min(1.0, y_ratio))

        mileage = self.min_mileage + x_ratio * (self.max_mileage - self.min_mileage)
        price = self.min_price + y_ratio * (self.max_price - self.min_price)
        return mileage, price

    # ------------------------------------------------------------------
    # Rendering
    def _update_display(self) -> None:
        if not self.data:
            return

        iteration = self.iteration_var.get()
        iteration = max(0, min(iteration, self.max_iteration))
        self.iteration_var.set(iteration)

        theta0, theta1 = self._get_theta(iteration)
        mae = self._compute_mae_for_theta(iteration)
        _, _, _, mape = compute_metrics(self.training_data, theta0, theta1)
        prev_mae = self._compute_mae_for_theta(iteration - 1) if iteration > 0 else None
        improvement = (prev_mae - mae) if prev_mae is not None else None

        self.theta_label.config(
            text=f"θ₀: {theta0:.3f}, θ₁: {theta1:.5f} (iteration {iteration})"
        )
        if improvement is None:
            self.error_label.config(text=f"MAE: {mae:.2f}, MAPE: {mape:.2f}%, Δ: n/a")
        else:
            self.error_label.config(
                text=f"MAE: {mae:.2f}, MAPE: {mape:.2f}%, Δ: {improvement:+.2f}"
            )

        if self.playing:
            now = time.time()
            if self.last_speed_time is not None and self.last_speed_iter is not None:
                delta_time = now - self.last_speed_time
                delta_iter = iteration - self.last_speed_iter
                if delta_time > 0 and delta_iter >= 0:
                    self.latest_actual_speed = delta_iter / delta_time
            self.last_speed_time = now
            self.last_speed_iter = iteration
        else:
            self.latest_actual_speed = 0.0
            self.last_speed_time = None
            self.last_speed_iter = None

        status_suffix = " (paused)" if not self.playing else ""
        self.speed_status_label.config(
            text=f"Actual speed: {self.latest_actual_speed:.2f} iter/s{status_suffix}"
        )

        self._draw_canvas(theta0, theta1)

    def _draw_canvas(self, theta0: float, theta1: float) -> None:
        self.canvas.delete("all")

        min_mileage = self.min_mileage
        max_mileage = self.max_mileage
        min_price = self.min_price
        max_price = self.max_price

        usable_width = CANVAS_WIDTH - 2 * CANVAS_PADDING
        usable_height = CANVAS_HEIGHT - 2 * CANVAS_PADDING

        # Axes
        self.canvas.create_rectangle(
            CANVAS_PADDING,
            CANVAS_PADDING,
            CANVAS_WIDTH - CANVAS_PADDING,
            CANVAS_HEIGHT - CANVAS_PADDING,
            outline="#888",
        )
        self.canvas.create_text(
            CANVAS_WIDTH / 2,
            CANVAS_HEIGHT - CANVAS_PADDING / 2,
            text="Mileage",
        )
        self.canvas.create_text(
            CANVAS_PADDING / 2,
            CANVAS_HEIGHT / 2,
            text="Price",
            angle=90,
        )

        def to_canvas(mileage: float, price: float) -> Tuple[float, float]:
            if max_mileage == min_mileage:
                x_ratio = 0.5
            else:
                x_ratio = (mileage - min_mileage) / (max_mileage - min_mileage)
            if max_price == min_price:
                y_ratio = 0.5
            else:
                y_ratio = (price - min_price) / (max_price - min_price)
            x = CANVAS_PADDING + x_ratio * usable_width
            y = CANVAS_HEIGHT - CANVAS_PADDING - y_ratio * usable_height
            return x, y

        for mileage, price in self.data + self.session_points:
            x, y = to_canvas(mileage, price)
            self.canvas.create_oval(x - 3, y - 3, x + 3, y + 3, fill="#1f77b4", outline="")

        x0, y0 = to_canvas(min_mileage, estimated_price(min_mileage, theta0, theta1))
        x1, y1 = to_canvas(max_mileage, estimated_price(max_mileage, theta0, theta1))
        self.canvas.create_line(x0, y0, x1, y1, fill="#ff7f0e", width=2)

    # ------------------------------------------------------------------


def main() -> int:
    root = tk.Tk()
    app = RegressionVisualizer(root)
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
