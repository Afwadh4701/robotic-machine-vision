"""Replay the red-cup part of the MATLAB experiment on a CPU, without training a CNN."""

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

CLIP = Path(__file__).resolve().parents[1] / "Robot.mp4"


def sample(clip, n=120):
    """Read once, selecting the nearest frames between the two 0.2 s margins."""
    cap = cv2.VideoCapture(str(clip))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not cap.isOpened() or fps <= 0 or total < 0.4 * fps + n:
            raise ValueError(f"Cannot sample {n} frames from {clip}")
        indices = np.rint(np.linspace(0.2 * fps, total - 0.2 * fps, n)).astype(int)
        pos = 0
        for i in range(int(indices[-1]) + 1):
            success, frame = cap.read()
            if not success:
                raise OSError(f"Cannot decode frame {i}")
            if i == indices[pos]:
                yield (
                    i / fps,
                    cv2.resize(
                        frame, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA
                    ),
                )
                pos += 1
    finally:
        cap.release()


def locate(bgr):
    """Return a one-based centroid in the quarter-resolution image, as in MATLAB."""
    height, width = bgr.shape[:2]
    hsv = cv2.cvtColor(bgr.astype(np.float32) / 255.0, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    y, x = np.ogrid[1 : height + 1, 1 : width + 1]
    # The hand and warm table can also have reddish hues. Reject the
    # low-saturation cloth and orange hues observed in this recording.
    mask = ((h < 6) | (h > 338.4)) & (s > 0.50) & (v > 0.16)
    mask &= (
        (x > 0.23 * width)
        & (x < 0.90 * width)
        & (y > 0.22 * height)
        & (y < 0.82 * height)
    )
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype("uint8"))
    retain = stats[:, cv2.CC_STAT_AREA] >= 35
    retain[0] = False
    disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    mask = cv2.morphologyEx(retain[labels].astype("uint8"), cv2.MORPH_CLOSE, disk)
    _, _, stats, centres = cv2.connectedComponentsWithStats(mask)
    best, score = np.full(2, np.nan), -np.inf
    for (_, _, w, h, area), point in zip(stats[1:], centres[1:]):
        if not (
            25 < area < 0.08 * height * width and w > 4 and h > 6 and 0.2 < w / h < 3.5
        ):
            continue
        point = point + 1
        offset = point - np.array([0.55 * width, 0.48 * height])
        value = area - 0.002 * offset @ offset
        if value > score:
            best, score = point, value
    return best


def smooth(observations):
    """Constant-velocity Kalman filter. Predict through gaps only after the first fix."""
    A = np.eye(4)
    A[:2, 2:] = np.eye(2)
    H = np.eye(2, 4)
    P = 50 * np.eye(4)
    Q = 0.8 * np.eye(4)
    R = 20 * np.eye(2)
    state = None
    output = np.full_like(observations, np.nan, dtype=float)
    for i, z in enumerate(observations):
        valid = np.isfinite(z).all()
        if state is None:
            if not valid:
                continue
            state = np.r_[z, 0.0, 0.0]
        state = A @ state
        P = A @ P @ A.T + Q
        if valid:
            gain = np.linalg.solve(H @ P @ H.T + R, H @ P).T
            state += gain @ (z - H @ state)
            P = (np.eye(4) - gain @ H) @ P
        output[i] = state[:2]
    return output


def jitter(points):
    """Mean magnitude of the second position difference, omitting missing rows."""
    valid = points[np.isfinite(points).all(axis=1)]
    if len(valid) < 3:
        return float("nan")
    return float(np.linalg.norm(np.diff(valid, n=2, axis=0), axis=1).mean())


def replay(clip):
    t, raw = zip(*((t, locate(im)) for t, im in sample(clip)))
    raw = np.array(raw)
    return np.array(t), raw, smooth(raw)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--clip", type=Path, default=CLIP)
    cli.add_argument("--out", type=Path, default=Path("runs/cup.csv"))
    args = cli.parse_args()
    t, raw, filtered = replay(args.clip)
    a, b = jitter(raw), jitter(filtered)
    if not np.isfinite(a):
        raise ValueError(
            "Fewer than three valid observations. Check the video and colour range."
        )
    print(f"Samples: {len(t)}, missed detections: {np.isnan(raw[:, 0]).sum()}")
    print(f"Jitter (px): raw {a:.4f}, filtered {b:.4f}")
    if a > 0:
        print(f"Reduction: {100 * (1 - b / a):.1f}%")
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with args.out.open("x", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["seconds", "raw_x", "raw_y", "filtered_x", "filtered_y"])
        w.writerows(np.column_stack([t, raw, filtered]))
    print(f"Coordinates: {args.out}")


if __name__ == "__main__":
    main()
