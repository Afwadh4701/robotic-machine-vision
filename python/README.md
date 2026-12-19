# Python experiments

Run these commands from the repository root after installing the [base requirements](../requirements.txt).

## Track a red cup

```bash
python python/track.py
python python/plot_track.py
```

The [tracker](track.py) samples 120 frames from [the recording](../Robot.mp4). Each frame is 320 × 180 after resizing. HSV thresholding finds saturated red regions. Connected components, shape constraints and a preference for the centre of the scene select a candidate. Coordinates start at one, with y increasing downwards.

The filter state is horizontal and vertical position plus velocity. The first valid detection starts the filter. Missing observations use prediction alone. The MATLAB and Python implementations use process covariance 0.8 I, observation covariance 20 I and initial covariance 50 I.

Jitter is the mean length of the second differences of consecutive valid positions. It changes with sampling rate, image scale and real acceleration. The Python replay narrows the red hue range and raises the saturation threshold from 0.28 to 0.50 because the tablecloth and the hand sometimes entered the mask. OpenCV also resamples frames differently from MATLAB.

| Run | Raw jitter | Filtered jitter | Reduction |
| --- | ---: | ---: | ---: |
| Original MATLAB report | 5.2452 px | 2.5711 px | 51.0% |
| Python replay on the same clip | 0.5901 px | 0.4141 px | 29.8% |

The CNN classifies object crops in a separate experiment. The tracker uses colour measurements. Neither jitter value measures real-world positioning accuracy.

## Reconstruct a stereo pair

```bash
python python/make_example.py
python python/reconstruct.py
```

The [example generator](make_example.py) creates a textured wall and two panels at known depths. A 400 px focal length and 100 mm baseline give disparities of 8, 20 and 40 px at 5, 2 and 1 m. The example uses exact point correspondences. Its near-zero reprojection error is a geometry check.

The [reconstruction pipeline](reconstruct.py) estimates a rank-two fundamental matrix using the eight-point algorithm. It searches along epipolar lines with 15 × 15 patches and triangulates the supplied matches. OpenCV rectification and semi-global block matching produce dense disparity. Depth is focal length times baseline divided by disparity.

The original course stereo pair is separate from this public example. With an authorised copy, place `im1.png`, `im2.png`, `some_corresp.npz` and `intrinsics.npz` under `data/original` and run the following command.

```bash
python python/reconstruct.py --data data/original --out runs/original
```

Use horizontal stereo cameras with millimetre translations. The calibration archive contains K1, K2, R1, R2 as 3 × 3 matrices and t1, t2 as 3 × 1 vectors. The correspondence archive contains pts1 and pts2 as matching N × 2 arrays. In the original data all 3,439 points had positive depth, with mean reprojection error of 0.17 px. The plot excludes the outer 2% of depths at either end for readability.

## Classify Oxford-IIIT Pet breeds

The [training script](pet_breeds.py) uses [Oxford-IIIT Pet](https://www.robots.ox.ac.uk/~vgg/data/pets/) and pretrained DenseNet-121 weights. Install a compatible PyTorch and torchvision pair for your hardware. Allow network access for the first dataset and weights download. Full training can be slow on CPU.

```bash
python -m pip install -r python/requirements.txt
python python/pet_breeds.py --download --out runs/pets
```

An 80/20 split within each breed separates training and validation. The official 3,669-image test split stays separate. ORB features form visual vocabularies of 100, 300 and 500 words. Validation F1 selected 100. Two 15-epoch DenseNet runs compare training with and without augmentation.

| Original test run | Accuracy | Weighted F1 |
| --- | ---: | ---: |
| Visual words and gradient boosting | 7.33% | 0.0735 |
| DenseNet-121 | 89.78% | 0.8977 |
| DenseNet-121 with augmentation | 85.42% | 0.8527 |

The augmentation run combined flips, rotation and random crops. The comparison cannot isolate which transform caused the decrease. The portfolio script moves notebook installation steps into a requirements file, uses a main guard and writes plots and checkpoints to a new directory.

## Tests

`python -m unittest discover -s python -v` checks the histogram, colour detector, prediction across missing samples, recorded motion, bundled crops and synthetic stereo reconstruction. It runs offline without importing PyTorch.
