"""Sparse and dense stereo reconstruction for a horizontal baseline in mm."""

import argparse
from pathlib import Path
import numpy as np
import cv2
import matplotlib.pyplot as plt


def run(folder, out):
    for name in ["im1.png", "im2.png", "intrinsics.npz", "some_corresp.npz"]:
        if not (folder / name).is_file():
            raise FileNotFoundError(folder / name)
    # image read as bgr by default converted to rgb to get the correct colour
    im1 = cv2.cvtColor(cv2.imread(str(folder / "im1.png")), cv2.COLOR_BGR2RGB)
    im2 = cv2.cvtColor(cv2.imread(str(folder / "im2.png")), cv2.COLOR_BGR2RGB)

    # load the intrinsic matrix, rotation, translation matrix for the cameras
    data = np.load(folder / "intrinsics.npz", allow_pickle=False)
    K1, K2 = data["K1"], data["K2"]
    R1, R2 = data["R1"], data["R2"]
    t1, t2 = data["t1"], data["t2"]

    corresp = np.load(
        folder / "some_corresp.npz", allow_pickle=False
    )  # load precomputed correspondence
    pts1 = corresp["pts1"]
    pts2 = corresp["pts2"]

    if im1.shape != im2.shape or pts1.shape != pts2.shape or len(pts1) < 8:
        raise ValueError("Use equal-size images and at least eight point pairs.")
    print(im1.shape, pts1.shape)
    out.mkdir(parents=True, exist_ok=False)

    # Eight Point Algorithm

    def eight_point_F(p1, p2, shape):
        M = max(shape[:2])  # normalisation scale factor

        # points normalised by dividing by M
        p1n = p1 / M
        p2n = p2 / M

        x1, y1 = p1n[:, 0], p1n[:, 1]
        x2, y2 = p2n[:, 0], p2n[:, 1]

        # builds constraint matrix
        A = np.column_stack(
            [x2 * x1, x2 * y1, x2, y2 * x1, y2 * y1, y2, x1, y1, np.ones(len(p1))]
        )

        # computes with SVD, v transpose only kept
        _, _, Vt = np.linalg.svd(A, full_matrices=len(p1) == 8)
        F = Vt[-1].reshape(3, 3)

        # rank 2 constraint enforced
        U, S, Vt2 = np.linalg.svd(F)
        S[-1] = 0
        F = U @ np.diag(S) @ Vt2

        # unnormalize F
        T = np.diag([1 / M, 1 / M, 1.0])
        F = T.T @ F @ T
        # A rectified pair can have F[2,2] = 0.
        F = F / (F[2, 2] if abs(F[2, 2]) > 1e-10 else np.linalg.norm(F))

        return F

    F = eight_point_F(pts1, pts2, im1.shape)
    print(F)

    # to visualise epipolar geometry
    n_pts = 8
    idx = np.linspace(0, len(pts1) - 1, n_pts, dtype=int)
    h, w = im2.shape[:2]
    colors = plt.cm.Set1(np.linspace(0, 1, n_pts))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    ax1.imshow(im1)
    ax2.imshow(im2)

    for i, k in enumerate(idx):
        pt = pts1[k]
        ax1.plot(
            pt[0], pt[1], "o", color=colors[i], markersize=7
        )  # to plot reference point in image 1

        l = F @ np.array([pt[0], pt[1], 1.0])
        a, b_l, c = l
        x_pts = np.array([0, w - 1])
        y_pts = -(a * x_pts + c) / (b_l + 1e-10)
        ax2.plot(x_pts, y_pts, color=colors[i], lw=1.5)

    ax1.set_title("Image 1 - points")
    ax2.set_title("Image 2 - epipolar lines")
    ax1.axis("off")
    ax2.axis("off")
    plt.suptitle("Part 1.1 - Epipolar Lines")
    plt.tight_layout()
    plt.savefig(out / "epipolar.png", dpi=150)
    plt.close()

    # Epipolar Correspondences

    def find_match(img1_g, img2_g, pt, F, win=15):
        half = win // 2
        h, w = img2_g.shape

        r, c = int(round(pt[1])), int(round(pt[0]))

        # skips if patch goes out of the boundary
        if (
            r - half < 0
            or r + half >= img1_g.shape[0]
            or c - half < 0
            or c + half >= img1_g.shape[1]
        ):
            return None

        patch = img1_g[r - half : r + half + 1, c - half : c + half + 1].astype(
            np.float64
        )

        l = F @ np.array([pt[0], pt[1], 1.0])
        a, b_l, c_l = l

        best = np.inf
        match = None

        for cx in range(half, w - half):
            cy = int(round(-(a * cx + c_l) / (b_l + 1e-10)))
            if cy - half < 0 or cy + half >= h:
                continue
            win_patch = img2_g[
                cy - half : cy + half + 1, cx - half : cx + half + 1
            ].astype(np.float64)
            ssd = np.sum((patch - win_patch) ** 2)
            if ssd < best:
                best = ssd
                match = (cx, cy)

        return match

    # grayscale image used for ssd matching
    im1_g = cv2.cvtColor(im1, cv2.COLOR_RGB2GRAY)
    im2_g = cv2.cvtColor(im2, cv2.COLOR_RGB2GRAY)

    sample_idx = np.linspace(0, len(pts1) - 1, 5, dtype=int)
    ref_pts = pts1[sample_idx]

    print("  x1       y1    ->    x2       y2")
    matched = []
    for pt in ref_pts:
        m = find_match(im1_g, im2_g, pt, F)
        matched.append(m)
        if m:
            print(f"{pt[0]:.1f}  {pt[1]:.1f}  ->  {m[0]:.1f}  {m[1]:.1f}")
        else:
            print(f"{pt[0]:.1f}  {pt[1]:.1f}  ->  skipped")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    ax1.imshow(im1)
    ax2.imshow(im2)

    colors = plt.cm.tab10(np.linspace(0, 1, 5))
    for i, (pt, m) in enumerate(zip(ref_pts, matched)):
        ax1.plot(pt[0], pt[1], "o", color=colors[i], markersize=9)
        if m is not None:
            ax2.plot(m[0], m[1], "s", color=colors[i], markersize=9)

    ax1.set_title("Image 1")
    ax2.set_title("Image 2 - matched")
    ax1.axis("off")
    ax2.axis("off")
    plt.suptitle("Part 1.2 - SSD Correspondences")
    plt.tight_layout()
    plt.savefig(out / "ssd_matches.png", dpi=150)
    plt.close()

    # Essential Matrix

    # essential matrix computed from fundamental matrix by using calibrated camera instrinsics
    E = K2.T @ F @ K1
    print("Essential Matrix:")
    print(E)

    # singular values should be [s, s, 0]
    _, sv, _ = np.linalg.svd(E)
    print("singular values:", sv)

    # Triangulation

    # builds projection matrix
    def proj_matrix(K, R, t):
        return K @ np.hstack([R, t])

    def triangulate(p1, p2, P1, P2):
        A = np.array(
            [
                p1[1] * P1[2, :] - P1[1, :],
                P1[0, :] - p1[0] * P1[2, :],
                p2[1] * P2[2, :] - P2[1, :],
                P2[0, :] - p2[0] * P2[2, :],
            ]
        )
        _, _, Vt = np.linalg.svd(A)
        X = Vt[-1]
        return X[:3] / X[3]  # 4d to 3d by dividing the last component

    # projection matrices for the cameras
    P1 = proj_matrix(K1, R1, t1)
    P2 = proj_matrix(K2, R2, t2)

    pts3d = np.array([triangulate(p1, p2, P1, P2) for p1, p2 in zip(pts1, pts2)])

    # compute reprojection error
    def reproj_err(pts_3d, pts_2d, P):
        errs = []
        for X, p in zip(pts_3d, pts_2d):
            Xh = np.append(X, 1.0)
            proj = P @ Xh
            proj /= proj[2]
            errs.append(np.linalg.norm(proj[:2] - p))
        return np.mean(errs)

    e1 = reproj_err(pts3d, pts1, P1)
    e2 = reproj_err(pts3d, pts2, P2)
    print("reprojection error cam1:", round(e1, 4))
    print("reprojection error cam2:", round(e2, 4))
    print("mean:", round((e1 + e2) / 2, 4))

    # chirality - all points should be in front of camera (Z > 0)
    print("points with Z > 0:", np.sum(pts3d[:, 2] > 0), "/", len(pts3d))

    # Sparse 3D Point Cloud

    # removes outliers to avoid bad reconstruction
    z = pts3d[:, 2]
    mask = (z > np.percentile(z, 2)) & (z < np.percentile(z, 98))
    pc = pts3d[mask]

    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_subplot(111, projection="3d")
    sc = ax.scatter(pc[:, 0], pc[:, 2], -pc[:, 1], c=pc[:, 2], cmap="viridis", s=1)
    plt.colorbar(sc, ax=ax, label="depth (mm)", shrink=0.5)
    ax.set_xlabel("X")
    ax.set_ylabel("Z")
    ax.set_zlabel("Y")
    ax.set_title("Part 1.5 - 3D Point Cloud")
    plt.tight_layout()
    plt.savefig(out / "pointcloud.png", dpi=150)
    plt.close()
    print("points plotted:", len(pc))

    # Image Rectification

    h_img, w_img = im1.shape[:2]
    # computation of relative pose of camera 1 with camera 2
    R_rel = R2 @ R1.T
    t_rel = t2 - R_rel @ t1

    R1r, R2r, P1r, P2r, Q, _, _ = cv2.stereoRectify(
        K1,
        None,
        K2,
        None,
        (w_img, h_img),
        R_rel,
        t_rel,
        flags=cv2.CALIB_ZERO_DISPARITY,
        alpha=0,  # crops black borders
    )

    map1x, map1y = cv2.initUndistortRectifyMap(
        K1, None, R1r, P1r, (w_img, h_img), cv2.CV_32FC1
    )
    map2x, map2y = cv2.initUndistortRectifyMap(
        K2, None, R2r, P2r, (w_img, h_img), cv2.CV_32FC1
    )

    # remapped to get rectified image
    im1_bgr = cv2.cvtColor(im1, cv2.COLOR_RGB2BGR)
    im2_bgr = cv2.cvtColor(im2, cv2.COLOR_RGB2BGR)
    rect1 = cv2.remap(im1_bgr, map1x, map1y, cv2.INTER_LINEAR)
    rect2 = cv2.remap(im2_bgr, map2x, map2y, cv2.INTER_LINEAR)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    ax1.imshow(cv2.cvtColor(rect1, cv2.COLOR_BGR2RGB))
    ax2.imshow(cv2.cvtColor(rect2, cv2.COLOR_BGR2RGB))

    for y in range(100, h_img, 100):
        ax1.axhline(y, color="lime", lw=0.8)
        ax2.axhline(y, color="lime", lw=0.8)

    ax1.set_title("Rectified left")
    ax2.set_title("Rectified right")
    ax1.axis("off")
    ax2.axis("off")
    plt.suptitle("Part 2.1 - Rectification")
    plt.tight_layout()
    plt.savefig(out / "rectified.png", dpi=150)
    plt.close()

    # Disparity Map

    rect1_g = cv2.cvtColor(rect1, cv2.COLOR_BGR2GRAY)
    rect2_g = cv2.cvtColor(rect2, cv2.COLOR_BGR2GRAY)

    bsize = 5  # block size
    sgbm = cv2.StereoSGBM_create(
        minDisparity=0,
        numDisparities=160,  # disparity search range
        blockSize=bsize,
        P1=8 * 3 * bsize**2,
        P2=32 * 3 * bsize**2,
        disp12MaxDiff=1,
        uniquenessRatio=10,
        speckleWindowSize=100,
        speckleRange=32,
        preFilterCap=63,
        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
    )

    disp = sgbm.compute(rect1_g, rect2_g).astype(np.float32) / 16.0
    dispM = np.where(disp <= 0, np.nan, disp)

    plt.figure(figsize=(10, 5))
    plt.imshow(dispM, cmap="plasma")
    plt.colorbar(label="disparity (px)")
    plt.title("Part 2.2 - Disparity Map (SGBM)")
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(out / "disparity.png", dpi=150)
    plt.close()

    print("min disp:", round(np.nanmin(dispM), 2))
    print("max disp:", round(np.nanmax(dispM), 2))

    # Depth Map

    b = float(np.linalg.norm(t_rel))
    f = P1r[0, 0]
    print("baseline:", round(b, 2), "mm")
    print("focal length:", round(f, 2), "px")

    # converts pixel disparity to physical depth
    with np.errstate(divide="ignore", invalid="ignore"):
        depthM = np.where(dispM > 0, (b * f) / dispM, np.nan)

    if not np.isfinite(depthM).any():
        raise ValueError(
            "No valid positive disparities. Check the input order and baseline."
        )
    d_low = np.nanpercentile(depthM, 2)
    d_high = np.nanpercentile(depthM, 98)
    depth_vis = np.clip(depthM, d_low, d_high)

    plt.figure(figsize=(10, 5))
    plt.imshow(depth_vis, cmap="magma_r")
    plt.colorbar(label="depth (mm)")
    plt.title("Part 2.3 - Depth Map")
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(out / "depthmap.png", dpi=150)
    plt.close()

    print("depth range:", round(d_low, 1), "-", round(d_high, 1), "mm")
    return (e1 + e2) / 2


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=Path("data/stereo"))
    cli.add_argument(
        "--out",
        type=Path,
        default=Path("runs/stereo"),
        help="New directory for six diagnostic plots.",
    )
    args = cli.parse_args()
    run(args.data, args.out)
