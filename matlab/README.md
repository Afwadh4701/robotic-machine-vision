# MATLAB experiments

I recorded a tabletop scene with a red cup, a blue speaker and a bottle. The [video](../Robot.mp4) is the common input to four experiments. The two datasets for the feature and CNN comparisons come from this same scene.

## Setup

Use MATLAB with Image Processing Toolbox, Computer Vision Toolbox and Deep Learning Toolbox. Add [RVC3-MATLAB](https://github.com/petercorke/RVC3-MATLAB) for the CentralCamera demonstration. The image fundamentals exercise also uses the local MATLAB sample `peppers.png`.

From the repository root, save open work first. The original scripts clear the workspace and close figures. Run one experiment at a time.

```matlab
cd matlab
prepare_inputs
image_basics
Task1_camera_model_calibration
Task2_features_bovw
Task3_3d_imaging
Task4_cnn_kalman_tracking
```

[prepare_inputs.m](prepare_inputs.m) extracts [tabletop-inputs.zip](tabletop-inputs.zip) into three folders. It checks for 11 checkerboard views, three lighting views, 120 red cup crops and 84 blue object crops. It leaves existing input folders intact. The public examples use my photos and recording with personal camera metadata removed.

## Image fundamentals

[image_basics.m](image_basics.m) compares RGB, grayscale and HSV, then tests a binary threshold, translation, rotation, mean and Gaussian filters, Canny thresholds, intensity ranges and histogram equalisation. It defaults to a supplied cup photograph. If you have the original local input, place it beside the script as `Zoro.jpeg`. The MATLAB peppers image stays local.

## Tabletop experiments

| Script | Method | What to inspect |
| --- | --- | --- |
| [Camera and calibration](Task1_camera_model_calibration.m) | Project cube corners, introduce lens distortion and correct it iteratively. Calibrate from a checkerboard with 34 mm squares. | Compare the focal-length sweep to the separate phone calibration. The reported 37.70 px average phone error limits metric use. |
| [Feature matching and recognition](Task2_features_bovw.m) | Harris corners, SIFT-like descriptors, nearest-neighbour matching and a 50-word visual vocabulary. | Compare descriptor histograms with and without spatial coordinates on one shared split. The portfolio version fits the vocabulary only on training crops. |
| [3D imaging](Task3_3d_imaging.m) | Shift a frame by 12 pixels, use three lighting views, then reconstruct sparse points from frames 10 and 70. | The 0.840 m median depth comes from a synthetic baseline and assumed focal length. The lighting directions are approximate. The two-view reconstruction has no absolute scale. |
| [CNN and tracking](Task4_cnn_kalman_tracking.m) | Train a small CNN on 64 × 64 crops. Separately, track the cup using colour detection and a constant-velocity Kalman filter. | Compare the raw and filtered coordinates. Smoothing can delay the response to a change in direction. |

The original CNN achieved 100% on the held-out crops. Nearby frames share the same background, colours and objects, so the score does not establish performance on new scenes. A stronger experiment would hold out entire recordings with new lighting and backgrounds.

The feature experiment originally learned its vocabulary before the split and resampled the split for each variant. I changed both steps in this portfolio copy. The original accuracy should not be treated as a result for the revised code.
