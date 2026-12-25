import argparse
from contextlib import contextmanager
import importlib
import json
import time
from pathlib import Path
import cv2
import numpy as np
import torch

from gridCoordinates import Grid
from locomotorCounter import LocomotorCounter, SingleMarkpointCounter

WINDOW_NAME = "Real-Time Locomotor Counter"

TRACK_COLORS = [
    (255, 0, 0),      # Blue
    (0, 255, 0),      # Green
    (0, 0, 255),      # Red
    (255, 255, 0),    # Cyan
    (255, 0, 255),    # Magenta
]


@contextmanager
def _cpu_map_location(enabled: bool):
    if not enabled:
        yield
        return

    orig_torch_load = torch.load

    def _safe_torch_load(*args, **kwargs):
        if kwargs.get("map_location") is None:
            kwargs["map_location"] = torch.device("cpu")
        return orig_torch_load(*args, **kwargs)

    torch.load = _safe_torch_load
    try:
        yield
    finally:
        torch.load = orig_torch_load


def load_config(config_path: str = "data.json") -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_config(config_path: str, config: dict) -> None:
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)


def resolve_video_source(config: dict, source_override: str | None):
    if source_override is not None:
        return 0 if source_override.isdigit() else source_override
    path_prefix = config.get("PATH", "")
    video = config.get("VIDEO", "")
    return f"{path_prefix}{video}"


def calibrate_arena_bounds(frame: np.ndarray) -> list[int]:
    pts: list[tuple[int, int]] = []
    win = "Calibrate Arena (click TL, TR, BR, BL | R=reset, Enter=save, Q=cancel)"
    clone = frame.copy()

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(pts) < 4:
            pts.append((x, y))

    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(win, on_mouse)

    while True:
        disp = clone.copy()
        for i, (px, py) in enumerate(pts):
            cv2.circle(disp, (px, py), 6, (0, 255, 255), -1)
            cv2.putText(
                disp, f"P{i + 1}", (px + 8, py - 6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2
            )
        if len(pts) >= 2:
            for i in range(len(pts)):
                nxt = pts[(i + 1) % len(pts)]
                if i < len(pts) - 1 or len(pts) == 4:
                    cv2.line(disp, pts[i], nxt, (0, 255, 0), 2)

        cv2.imshow(win, disp)
        key = cv2.waitKey(20) & 0xFF
        if key == ord("r"):
            pts.clear()
        elif key in (13, 10) and len(pts) == 4:
            break
        elif key == ord("q"):
            pts.clear()
            break

    cv2.destroyWindow(win)
    if len(pts) != 4:
        raise RuntimeError("Arena calibration cancelled.")

    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    return [min(xs), min(ys), max(xs), max(ys)]


def build_grid(config: dict, cap: cv2.VideoCapture, arena_override: list[int] | None) -> Grid:
    bounds = arena_override or config.get("ARENA_BOUNDS")
    if bounds and len(bounds) == 4:
        x_min, y_min, x_max, y_max = [int(v) for v in bounds]
    else:
        # Fallback to full frame until you calibrate fixed arena coordinates
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        x_min, y_min, x_max, y_max = 0, 0, w, h

    rows = int(config["GRID_ROW"])
    cols = int(config["GRID_COLUMN"])
    return Grid(x_min, x_max, y_min, y_max, rows, cols)


def create_counter(config: dict, track_id):
    mode = config.get("COUNTING_MODE", "single")
    confirm_frames = int(config.get("CONFIRM_FRAMES", 2))

    if mode == "single":
        return SingleMarkpointCounter(
            track_id=track_id,
            body_part=config.get("MARKPOINT", "torso"),
            confirm_frames=confirm_frames,
        )
    if mode == "multi":
        return LocomotorCounter(
            track_id=track_id,
            body_score=config["BODY_PARTS"],
            threshold=float(config.get("THRESHOLD", 2.1)),
            confirm_frames=confirm_frames,
        )
    raise ValueError(f"Unknown COUNTING_MODE: {mode}")


class SleapRealtimeAdapter:
    """
    Wraps sleap-nn inference with GPU-first auto-detection and CPU fallback.
    Returns:
      [(track_id, {part_name: (x, y) or None}), ...]
    """

    def __init__(self, config: dict, body_parts: list[str], device_override: str | None = None):
        self.body_parts = body_parts
        requested = (device_override or config.get("DEVICE") or "auto").strip().lower()
        self.requested_device = requested
        self.export_dir = config.get("EXPORT_DIR")
        self.runtime = config.get("RUNTIME", "onnx")
        self.model_paths = config.get("MODEL_PATHS", [])
        self.device = "cpu"
        self.predictor = self._init_predictor()

    def _build_predictor(self, device: str):
        from sleap_nn.inference import Predictor

        use_cpu_map = device == "cpu" or not torch.cuda.is_available()
        with _cpu_map_location(use_cpu_map):
            if self.export_dir:
                return Predictor.from_export_dir(self.export_dir, runtime=self.runtime)
            if not self.model_paths:
                raise ValueError("Set EXPORT_DIR or MODEL_PATHS in data.json (or pass --dry-run).")
            return Predictor.from_model_paths(self.model_paths, device=device, batch_size=1)

    def _init_predictor(self):
        try:
            getattr(importlib.import_module("sleap_nn.inference"), "Predictor")
        except (ImportError, AttributeError) as exc:
            raise RuntimeError(
                "sleap-nn is not available in this Python environment. "
                "Run inside your SLEAP 1.6.x environment or use --dry-run."
            ) from exc

        # 1. Try GPU first unless the user explicitly forced CPU
        if self.requested_device != "cpu":
            gpu_candidate = (
                "cuda:0" if self.requested_device in ("auto", "cuda", "gpu") else self.requested_device
            )
            if torch.cuda.is_available():
                try:
                    predictor = self._build_predictor(gpu_candidate)
                    self.device = gpu_candidate
                    print(f"[SLEAP] Using GPU: {self.device} ({torch.cuda.get_device_name(0)})")
                    return predictor
                except Exception as exc:
                    print(f"[SLEAP] GPU init failed ({exc}); falling back to CPU.")
            else:
                print("[SLEAP] No CUDA GPU detected; falling back to CPU.")

        # 2. CPU fallback
        predictor = self._build_predictor("cpu")
        self.device = "cpu"
        print("[SLEAP] Using CPU.")
        return predictor

    def predict_frame(self, frame_bgr: np.ndarray):
        # Convert BGR -> RGB for sleap-nn; adjust if your model expects grayscale
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        labels = self.predictor.predict(frame_rgb[np.newaxis, ...])

        instances = []
        if not labels or not labels[0].instances:
            return instances

        for idx, inst in enumerate(labels[0].instances):
            track_id = inst.track.name if getattr(inst, "track", None) else f"track_{idx}"
            coords = {part: None for part in self.body_parts}
            for point in inst.points:
                part = point["name"]
                if part in coords:
                    x, y = point["xy"]
                    if np.isfinite(x) and np.isfinite(y):
                        coords[part] = (float(x), float(y))
            instances.append((track_id, coords))
        return instances


def _resolve_grid_dim(grid: Grid, candidates: tuple[str, ...]) -> int | None:
    for attr in candidates:
        if hasattr(grid, attr):
            val = getattr(grid, attr)
            if isinstance(val, (int, float)):
                return int(val)
    return None


def draw_grid_overlay(
    frame: np.ndarray,
    grid: Grid,
    rows: int | None = None,
    cols: int | None = None,
    color=(0, 0, 255),
    thickness: int = 2,
):
    x1 = int(getattr(grid, "x_min", getattr(grid, "x1", 0)))
    x2 = int(getattr(grid, "x_max", getattr(grid, "x2", frame.shape[1])))
    y1 = int(getattr(grid, "y_min", getattr(grid, "y1", 0)))
    y2 = int(getattr(grid, "y_max", getattr(grid, "y2", frame.shape[0])))

    if rows is None:
        rows = _resolve_grid_dim(grid, ("rows", "row", "num_rows", "grid_row"))
    if cols is None:
        cols = _resolve_grid_dim(grid, ("cols", "col", "columns", "column", "num_cols", "grid_col"))

    if rows is None or cols is None:
        raise AttributeError(
            f"Could not determine grid dimensions from Grid attributes: {vars(grid)}"
        )

    cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
    for r in range(1, rows):
        y = y1 + (r * (y2 - y1)) // rows
        cv2.line(frame, (x1, y), (x2, y), color, thickness, cv2.LINE_AA)
    for c in range(1, cols):
        x = x1 + (c * (x2 - x1)) // cols
        cv2.line(frame, (x, y1), (x, y2), color, thickness, cv2.LINE_AA)


def coords_to_body_grids(coords: dict, grid: Grid) -> dict:
    return {
        part: grid.calculate_grid_coordinates(pt[0], pt[1]) if pt is not None else None
        for part, pt in coords.items()
    }


def _fit_frame_to_window(frame: np.ndarray, window_name: str) -> np.ndarray:
    """Letterbox the frame to the current window size so resizing never stretches the arena."""
    try:
        _, _, win_w, win_h = cv2.getWindowImageRect(window_name)
    except cv2.error:
        return frame

    if win_w <= 1 or win_h <= 1:
        return frame

    src_h, src_w = frame.shape[:2]
    scale = min(win_w / src_w, win_h / src_h)
    new_w = max(1, int(round(src_w * scale)))
    new_h = max(1, int(round(src_h * scale)))

    resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    if new_w == win_w and new_h == win_h:
        return resized

    canvas = np.zeros((win_h, win_w, 3), dtype=frame.dtype)
    pad_x = (win_w - new_w) // 2
    pad_y = (win_h - new_h) // 2
    canvas[pad_y:pad_y + new_h, pad_x:pad_x + new_w] = resized
    return canvas


def main():
    parser = argparse.ArgumentParser(description="Real-time SLEAP locomotor step counter")
    parser.add_argument("--config", default="data.json")
    parser.add_argument("--source", default=None, help="Camera index (0) or video path")
    parser.add_argument("--device", default=None, help="e.g. auto, cuda:0, or cpu")
    parser.add_argument("--arena", nargs=4, type=int, metavar=("X1", "Y1", "X2", "Y2"))
    parser.add_argument("--calibrate", action="store_true", help="Click 4 arena corners and save to config")
    parser.add_argument("--window-size", nargs=2, type=int, metavar=("W", "H"), help="Initial display window size")
    parser.add_argument("--scale", type=float, default=None, help="Initial window scale relative to frame (e.g. 0.75)")
    parser.add_argument("--save-csv", default="realtime_step_log.csv")
    parser.add_argument("--dry-run", action="store_true", help="Test loop/grid/CSV without SLEAP model")
    args = parser.parse_args()

    config = load_config(args.config)
    body_parts = config.get("BODY_PART_NAMES") or list(config["BODY_PARTS"].keys())
    source = resolve_video_source(config, args.source)
    grid_rows = int(config["GRID_ROW"])
    grid_cols = int(config["GRID_COLUMN"])

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video source: {source}")

    arena_override = args.arena
    first_frame = None
    if args.calibrate:
        ret, first_frame = cap.read()
        if not ret:
            cap.release()
            raise RuntimeError("Could not read initial frame for arena calibration.")
        arena_override = calibrate_arena_bounds(first_frame)
        config["ARENA_BOUNDS"] = arena_override
        save_config(args.config, config)

    grid = build_grid(config, cap, arena_override)
    adapter = None if args.dry_run else SleapRealtimeAdapter(config, body_parts, args.device)

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    window_initialized = False
    if args.window_size:
        win_w, win_h = max(160, args.window_size[0]), max(120, args.window_size[1])
        cv2.resizeWindow(WINDOW_NAME, win_w, win_h)
        window_initialized = True

    counters = {}
    track_colors = {}
    csv_rows = []
    frame_idx = 0
    prev_time = time.perf_counter()

    try:
        while True:
            if first_frame is not None:
                ret, frame = True, first_frame
                first_frame = None
            else:
                ret, frame = cap.read()
            if not ret:
                break

            if not window_initialized and args.scale is not None and args.scale > 0:
                src_h, src_w = frame.shape[:2]
                cv2.resizeWindow(WINDOW_NAME, max(160, int(src_w * args.scale)), max(120, int(src_h * args.scale)))
                window_initialized = True

            draw_grid_overlay(frame, grid, rows=grid_rows, cols=grid_cols)

            instances = [] if adapter is None else adapter.predict_frame(frame)

            for track_id, coords in instances:
                if track_id not in counters:
                    counters[track_id] = create_counter(config, track_id)
                    track_colors[track_id] = TRACK_COLORS[len(track_colors) % len(TRACK_COLORS)]

                body_grids = coords_to_body_grids(coords, grid)
                prev_steps = counters[track_id].step_count
                steps = counters[track_id].update(frame_idx, body_grids)
                color = track_colors[track_id]

                for part, pt in coords.items():
                    if pt is not None:
                        px, py = int(pt[0]), int(pt[1])
                        cv2.circle(frame, (px, py), 5, color, -1)
                        cv2.putText(
                            frame, part, (px + 5, py - 5),
                            cv2.FONT_HERSHEY_COMPLEX, 0.5, color, 1
                        )

                if steps != prev_steps or frame_idx % 30 == 0:
                    torso_pt = coords.get("torso")
                    csv_rows.append({
                        "frame_idx": frame_idx,
                        "track_id": track_id,
                        "steps": steps,
                        "torso_present": torso_pt is not None,
                        "torso_grid": body_grids.get("torso"),
                    })

            now = time.perf_counter()
            fps = 1.0 / max(now - prev_time, 1e-6)
            prev_time = now

            y_text = 35
            for track_id, counter in counters.items():
                cv2.putText(
                    frame, f"{track_id}: {counter.step_count}", (25, y_text),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, track_colors[track_id], 2, cv2.LINE_AA
                )
                y_text += 30

            cv2.putText(
                frame, f"FPS: {fps:.1f} | Frame: {frame_idx}", (25, y_text),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA
            )

            display_frame = _fit_frame_to_window(frame, WINDOW_NAME)
            cv2.imshow(WINDOW_NAME, display_frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
            frame_idx += 1
    finally:
        cap.release()
        cv2.destroyAllWindows()

        if csv_rows:
            import pandas as pd
            Path(args.save_csv).parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(csv_rows).to_csv(args.save_csv, index=False)

        with open("realtimeTrackLog.txt", "w", encoding="utf-8") as f:
            for track_id, counter in counters.items():
                f.write(f"===== {track_id} =====\n")
                f.write(counter.get_log())
                f.write("\n\n")


if __name__ == "__main__":
    main()