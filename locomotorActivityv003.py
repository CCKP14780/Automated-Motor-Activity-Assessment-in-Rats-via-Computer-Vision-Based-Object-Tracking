import argparse
import json
import re
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from gridCoordinates import Grid
from locomotorCounter import LocomotorCounter, SingleMarkpointCounter

# Essential to add in new local
'''
activate .venv
uv pip install "sleap[nn]"
uv run sleap-label
'''

WINDOW_NAME = "Video Playback"

# Color map to be display as track colors for each rat
TRACK_COLORS = [
    (255, 0, 0),      # Blue
    (0, 255, 0),      # Green
    (0, 0, 255),      # Red
    (255, 255, 0),    # Cyan
    (255, 0, 255),    # Magenta
]


def load_config(config_path="data.json"):
    with open(config_path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_config(config_path, config):
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)


def calibrate_arena_bounds(frame):
    pts = []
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
                disp,
                f"P{i + 1}",
                (px + 8, py - 6),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 255),
                2,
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


def compute_arena_rect(config, data, body_coords, arena_override=None, padding=10):
    bounds = arena_override or config.get("ARENA_BOUNDS")
    if bounds and len(bounds) == 4:
        x_min, y_min, x_max, y_max = [int(v) for v in bounds]
        return x_min, y_min, max(1, x_max - x_min), max(1, y_max - y_min)

    arena_ref = config.get("ARENA_REFERENCE", "torso")
    x_min_data = data[body_coords[arena_ref]["x"]].min()
    x_max_data = data[body_coords[arena_ref]["x"]].max()
    y_min_data = data[body_coords[arena_ref]["y"]].min()
    y_max_data = data[body_coords[arena_ref]["y"]].max()

    left_extension = 0.1 * (x_max_data - x_min_data)
    x_ar = int((x_min_data - padding) - left_extension)
    y_ar = int(y_min_data - padding)
    w_ar = int((x_max_data - x_min_data) + (2 * padding) + left_extension)
    h_ar = int((y_max_data - y_min_data) + (2 * padding))
    return x_ar, y_ar, max(1, w_ar), max(1, h_ar)


def _fit_frame_to_window(frame, window_name):
    """Letterbox the frame to the current window size without stretching the arena."""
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

    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    resized = cv2.resize(frame, (new_w, new_h), interpolation=interp)
    if new_w == win_w and new_h == win_h:
        return resized

    canvas = np.zeros((win_h, win_w, 3), dtype=frame.dtype)
    pad_x = (win_w - new_w) // 2
    pad_y = (win_h - new_h) // 2
    canvas[pad_y : pad_y + new_h, pad_x : pad_x + new_w] = resized
    return canvas


def get_latest_version(path_prefix, output_name):
    folder_path = Path("Result")
    highest_version = -1

    if folder_path.exists():
        for file in folder_path.glob(f"{output_name}_v*.mp4"):
            if file.is_file():
                version_match = re.search(rf"{output_name}_v(\d+)", file.name)
                if version_match:
                    ver_num = int(version_match.group(1))
                    highest_version = max(highest_version, ver_num)

    new_version_number = highest_version + 1
    return f"{path_prefix}{output_name}_v{new_version_number:03d}.mp4"


def extract_body_grids(row, body_parts, body_coords, grid):
    """
    Convert one CSV row (one rat in one frame) into:
    {
        "head": (row,col) or None,
        "torso": (row,col) or None,
        "tail_base": (row,col) or None
    }
    """
    body_grids = {}
    for part in body_parts:
        x = row[body_coords[part]["x"]]
        y = row[body_coords[part]["y"]]
        if pd.notna(x) and pd.notna(y):
            body_grids[part] = grid.calculate_grid_coordinates(x, y)
        else:
            body_grids[part] = None
    return body_grids


def create_counter(config, track_id):
    counting_mode = config.get("COUNTING_MODE", "single")
    confirm_frames = config.get("CONFIRM_FRAMES", 3)
    body_score = config.get("BODY_PARTS")

    if counting_mode == "single":
        return SingleMarkpointCounter(
            track_id=track_id,
            body_part=config.get("MARKPOINT", "torso"),
            confirm_frames=confirm_frames,
        )
    if counting_mode == "multi":
        return LocomotorCounter(
            track_id=track_id,
            body_score=body_score,
            threshold=config.get("THRESHOLD", 2.1),
            confirm_frames=confirm_frames,
        )
    raise ValueError(f"Unknown COUNTING_MODE: {counting_mode}")


def display_frame_with_grid_overlay(
    config_path="data.json",
    save_video=False,
    start_frame=0,
    end_frame=None,
    calibrate=False,
    arena_override=None,
    window_size=None,
    scale=None,
):
    config = load_config(config_path)

    path_prefix = config.get("PATH", "")
    video_path = f"{path_prefix}{config.get('VIDEO')}"
    input_csv = f"{path_prefix}{config.get('INPUT_CSV')}"
    body_score = config.get("BODY_PARTS")
    body_parts = list(body_score.keys())
    counting_mode = config.get("COUNTING_MODE", "single")
    markpoint = config.get("MARKPOINT", "torso")
    rows = config.get("GRID_ROW")
    cols = config.get("GRID_COLUMN")
    output_name = config.get("OUTPUT")
    threshold = config.get("THRESHOLD", 2.1)
    confirm_frames = config.get("CONFIRM_FRAMES", 3)

    data = pd.read_csv(input_csv)
    body_coords = {
        part: {"x": f"{part}.x", "y": f"{part}.y"}
        for part in body_parts
    }

    print(f"COUNTING MODE : {counting_mode}")
    if counting_mode == "single":
        print(f"MARKPOINT     : {markpoint}")
    elif counting_mode == "multi":
        print(f"THRESHOLD     : {threshold}")
        print(f"BODY_PARTS    : {body_score}")
    print(f"CONFIRM_FRAMES: {confirm_frames}")

    cap = cv2.VideoCapture(video_path)
    out = None
    output_path = get_latest_version(path_prefix, output_name)

    if not cap.isOpened():
        print("Video Not Found")
        return

    if end_frame is None:
        end_frame = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    active_arena_override = arena_override
    first_frame = None
    if calibrate:
        ret, first_frame = cap.read()
        if not ret:
            print("Could not read initial frame for arena calibration.")
            cap.release()
            return
        active_arena_override = calibrate_arena_bounds(first_frame)
        config["ARENA_BOUNDS"] = active_arena_override
        save_config(config_path, config)

    x_ar, y_ar, w_ar, h_ar = compute_arena_rect(
        config, data, body_coords, arena_override=active_arena_override
    )
    grid = Grid(x_ar, x_ar + w_ar, y_ar, y_ar + h_ar, rows, cols)

    if save_video:
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    color_grid = (0, 0, 255)
    thickness = 2

    track_ids = sorted(data["track"].dropna().unique())
    counters = {track_id: create_counter(config, track_id) for track_id in track_ids}
    track_color_map = {
        track_id: TRACK_COLORS[i % len(TRACK_COLORS)]
        for i, track_id in enumerate(track_ids)
    }

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    window_initialized = False
    if window_size:
        win_w, win_h = max(160, window_size[0]), max(120, window_size[1])
        cv2.resizeWindow(WINDOW_NAME, win_w, win_h)
        window_initialized = True

    try:
        while True:
            if first_frame is not None:
                frame_idx = start_frame
                ret, frame = True, first_frame
                first_frame = None
            else:
                frame_idx = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
                if frame_idx >= end_frame:
                    print(f"Video ended at frame {end_frame}")
                    break
                ret, frame = cap.read()
                if not ret:
                    print("End of Video")
                    break

            if not window_initialized and scale is not None and scale > 0:
                src_h, src_w = frame.shape[:2]
                cv2.resizeWindow(
                    WINDOW_NAME,
                    max(160, int(src_w * scale)),
                    max(120, int(src_h * scale)),
                )
                window_initialized = True

            # draw arena + grid
            cv2.rectangle(frame, (x_ar, y_ar), (x_ar + w_ar, y_ar + h_ar), color_grid, 2)

            for row_i in range(1, rows):
                row_start = (x_ar, y_ar + (row_i * h_ar) // rows)
                row_end = (x_ar + w_ar, y_ar + (row_i * h_ar) // rows)
                cv2.line(frame, row_start, row_end, color_grid, thickness, cv2.LINE_AA)

            for col_i in range(1, cols):
                col_start = (x_ar + (col_i * w_ar) // cols, y_ar)
                col_end = (x_ar + (col_i * w_ar) // cols, y_ar + h_ar)
                cv2.line(frame, col_start, col_end, color_grid, thickness, cv2.LINE_AA)

            display_score = {
                track_id: f"{track_id}: {counter.step_count}"
                for track_id, counter in counters.items()
            }

            frame_data = data[data["frame_idx"] == frame_idx]

            for _, row in frame_data.iterrows():
                track_id = row["track"]
                if track_id not in counters:
                    continue

                body_grids = extract_body_grids(row, body_parts, body_coords, grid)
                counters[track_id].update(frame_idx, body_grids)

                color = track_color_map[track_id]
                for part in body_parts:
                    x = row[body_coords[part]["x"]]
                    y = row[body_coords[part]["y"]]
                    if pd.notna(x) and pd.notna(y):
                        cv2.circle(frame, (int(x), int(y)), 5, color, -1)
                        cv2.putText(
                            frame,
                            part,
                            (int(x) + 5, int(y) - 5),
                            cv2.FONT_HERSHEY_COMPLEX,
                            0.5,
                            color,
                            1,
                        )

                display_score[track_id] = f"{track_id}: {counters[track_id].step_count}"

            for i, (track_id, score) in enumerate(display_score.items()):
                cv2.putText(
                    frame,
                    score,
                    (30, 40 + i * 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    track_color_map[track_id],
                    2,
                    cv2.LINE_AA,
                )

            if save_video and out is not None:
                out.write(frame)

            display_frame = _fit_frame_to_window(frame, WINDOW_NAME)
            cv2.imshow(WINDOW_NAME, display_frame)

            if cv2.waitKey(25) & 0xFF == ord("q"):
                if save_video and out is not None:
                    out.release()
                    if Path(output_path).exists():
                        Path(output_path).unlink()
                break
    finally:
        cap.release()
        if out is not None:
            out.release()
        cv2.destroyAllWindows()

    with open("testTrackLog.txt", "w", encoding="utf-8") as f:
        for track_id, counter in counters.items():
            f.write(f"===== {track_id} =====\n")
            f.write(counter.get_log())
            f.write("\n\n")

    print("\nFINAL STEP COUNTS")
    for track_id, counter in counters.items():
        print(f"{track_id}: {counter.step_count}")


def main():
    parser = argparse.ArgumentParser(description="Offline CSV locomotor replay with grid overlay")
    parser.add_argument("--config", default="data.json")
    parser.add_argument("--calibrate", action="store_true", help="Click 4 arena corners and save to config")
    parser.add_argument("--arena", nargs=4, type=int, metavar=("X1", "Y1", "X2", "Y2"))
    parser.add_argument("--window-size", nargs=2, type=int, metavar=("W", "H"))
    parser.add_argument("--scale", type=float, default=None)
    parser.add_argument("--save-video", action="store_true")
    parser.add_argument("--start-frame", type=int, default=None)
    parser.add_argument("--end-frame", type=int, default=None)
    args = parser.parse_args()

    config = load_config(args.config)
    start_frame = config.get("START_FRAME", 0) if args.start_frame is None else args.start_frame
    end_frame = config.get("END_FRAME", None) if args.end_frame is None else args.end_frame

    display_frame_with_grid_overlay(
        config_path=args.config,
        save_video=args.save_video,
        start_frame=start_frame,
        end_frame=end_frame,
        calibrate=args.calibrate,
        arena_override=args.arena,
        window_size=args.window_size,
        scale=args.scale,
    )


if __name__ == "__main__":
    main()