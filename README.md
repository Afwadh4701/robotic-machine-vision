# Machine vision for robotics

**[Watch the cup and compare the tracks](https://afwadh4701.github.io/#project/machine-vision)**

**Afwadh Vezhapilly Basheer** · Heriot-Watt University Dubai · B31MV

I filmed a red cup moving across a table to test how well a camera could follow it. A crease in the fabric sometimes looked like part of the cup to the colour detector. Tightening the colour range helped reject those reflections. A Kalman filter then smoothed the remaining motion.

[Watch the 18-second recording](Robot.mp4) · [Python experiments](python) · [MATLAB experiments](matlab)

![The cup moves from left to right. In the Python replay the Kalman filter reduces jitter from 0.590 to 0.414 pixels but briefly overshoots the final position.](trajectory.png)

The filtered track briefly overshoots the cup when it stops. A smoother path can still have a larger position error at a turn. This recording has no ground-truth trajectory, so the chart measures smoothness only.

## Check what the filter changes

The [tracker](python/track.py) samples 120 frames. I compare each change in displacement with the previous one, then average the magnitude of those differences. In the Python replay, that value falls from 0.5901 to 0.4141 pixels. Look near the end of the recording to see why smoothing and position accuracy are different questions.

For reconstruction, the [synthetic example](python/make_example.py) provides a geometry check with known depths. The 3,439 measured matches in the coursework result came from a different pair of views. The synthetic example cannot reproduce that score.

## Run two offline demos

From the repository root, use Python 3.11 or 3.12 in a fresh virtual environment. The first command installs the dependencies. Neither demo needs model weights or a GPU.

```bash
python -m pip install -r requirements.txt
python python/track.py
python python/plot_track.py
python python/make_example.py
python python/reconstruct.py
python -m unittest discover -s python -v
```

The tracker writes coordinates and a figure under `runs/`. The synthetic stereo example generates a pair of views and six plots under `runs/stereo/` after reconstruction. Each command protects existing outputs. Use a new `--out` path to repeat an experiment.

## What the experiments showed

| Experiment | Result | Interpretation |
| --- | --- | --- |
| [Stereo reconstruction](python/reconstruct.py) | **0.17 px** mean reprojection error over **3,439** supplied matches | I triangulated points from two calibrated views. This checks image-plane consistency. Depth becomes less reliable at small disparities. |
| [Pet breed recognition](python/pet_breeds.py) | **89.78%** test accuracy with DenseNet-121 across **37 breeds** | The augmentation run scored 85.42%. The ORB visual vocabulary with gradient boosting scored 7.33% on the same test split. |
| [Cup tracking](matlab/Task4_cnn_kalman_tracking.m) | **51.0%** less jitter in the original MATLAB run | The separate Python replay above uses a narrower colour mask and measured a 29.8% reduction. Both comparisons are within one run. |
| [Camera calibration](matlab/Task1_camera_model_calibration.m) | **37.70 px** mean phone calibration error | This was a separate calibration experiment. I would collect more checkerboard views before using it to position a robot. |

## Explore the work

- [Image fundamentals](matlab/image_basics.m) covers colour spaces, geometric transformations, smoothing, Canny edges and histogram equalisation.
- [Classification and stereo](python/README.md) describes the training split, model settings, geometry and reproduction steps.
- [The tabletop experiment](matlab/README.md) covers camera projection, Harris features, visual words, 3D imaging, CNN classification and tracking. The recording, 14 source photos and 204 crops are included.

The results above come from my coursework. For this portfolio I retained the core algorithms and added a portable tracker, a synthetic stereo example and offline tests. I reran the original stereo data through the Python pipeline. The MATLAB results and full pet training scores are from the original reports. The portfolio revisions have not been rerun in MATLAB or through a full DenseNet training cycle.
