"""Create two rectified views with known disparities, without the course images."""

from pathlib import Path
import argparse
import cv2
import numpy as np


def generate(folder):
    # A textured wall at 5 m and two nearer, front-facing panels at 2 m and 1 m.
    width, height = 640, 360
    f, baseline = 400.0, 100.0  # pixels, millimetres
    rng = np.random.default_rng(42)

    def texture(h, w):
        tiles = rng.integers(10, 245, (h // 4, w // 4, 3), dtype=np.uint8)
        return cv2.resize(tiles, (w, h), interpolation=cv2.INTER_LINEAR)

    bg = texture(height, width + 8)
    left, right = bg[:, :width].copy(), bg[:, 8:].copy()
    offsets = np.full((height, width), 8)
    for x, y, w, h, d in [(166, 56, 148, 172, 20), (402, 124, 152, 164, 40)]:
        plane = texture(h, w)
        left[y : y + h, x : x + w] = plane
        right[y : y + h, x - d : x + w - d] = plane
        offsets[y : y + h, x : x + w] = d
    # A match is retained only if the same 15x15 patch is visible in both cameras.
    a, b = [], []
    for y in range(18, height - 8, 19):
        for x in range(52, width - 8, 23):
            u = x - offsets[y, x]
            if np.array_equal(
                left[y - 7 : y + 8, x - 7 : x + 8], right[y - 7 : y + 8, u - 7 : u + 8]
            ):
                a.append((x, y))
                b.append((u, y))
    K = np.array([[f, 0, width / 2], [0, f, height / 2], [0, 0, 1.0]])
    folder.mkdir(parents=True, exist_ok=False)
    for name, image in [("im1.png", left), ("im2.png", right)]:
        if not cv2.imwrite(str(folder / name), image):
            raise OSError(folder / name)
    np.savez(
        folder / "intrinsics.npz",
        K1=K,
        K2=K,
        R1=np.eye(3),
        R2=np.eye(3),
        t1=np.zeros((3, 1)),
        t2=np.array([[-baseline], [0.0], [0.0]]),
    )
    np.savez(
        folder / "some_corresp.npz", pts1=np.array(a, float), pts2=np.array(b, float)
    )
    print(f"{len(a)} visible pairs saved to {folder}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=Path("data/stereo"))
    generate(cli.parse_args().out)
