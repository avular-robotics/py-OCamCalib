<p align="center">
  <img src="./docs/logo.png" alt="Typer">
</p>

Py-OCamCalib is a pure Python/Numpy implementation of <a href="https://rpg.ifi.uzh.ch/people_scaramuzza.html">Scaramuzzas</a> 
<a href="https://sites.google.com/site/scarabotix/ocamcalib-omnidirectional-camera-calibration-toolbox-for-matlab">OcamCalib</a> Toolbox.

📚 This work is based on: \
Scaramuzza, D., Martinelli, A. and Siegwart, R., (2006). <a href="https://rpg.ifi.uzh.ch/docs/ICVS06_scaramuzza.pdf">"A Flexible Technique for Accurate Omnidirectional Camera Calibration and Structure from Motion", Proceedings of IEEE International Conference of Vision Systems (ICVS'06), New York, January 5-7, 2006. </a>\
Urban, S.; Leitloff, J.; Hinz, S. (2015): <a href="https://www.ipf.kit.edu/downloads/Preprint_ImprovedWideAngleFisheyeAndOmnidirectionalCameraCalibration.pdf">Improved Wide-Angle, Fisheye and Omnidirectional Camera Calibration. ISPRS Journal of Photogrammetry and Remote Sensing 108, 72-79.</a>

The key features are:

* **Easy to use**: It's easy to use for the final users. Two lines in the terminal.
* **Chessboard corners detection**: Automatic chessboard corners detection and optional manual correction to prevent miss detection.
* **Calibration parameters**: Calibration parameters are saved in .json file to better portability.
* **Camera model**: Once calibration is done, the camera class is ready to use. Load the calibration file and use all the predefined mapping 
 functions (world to pixel, pixel to world, undistorted, equirectangular projection, ...) in your project.

## Installation

```commandline
git clone https://github.com/jakarto3d/py-OCamCalib.git
cd py-OCamCalib

# for conda user 
conda env create --file environment.yml
conda activate py-OCamCalib

# for virtualenv user 
python3 -m venv env
source env/bin/activate
pip install -r requirements.txt
```

`requirements.txt` installs the package with the command-line tool and OpenCV with GUI support
(needed for `--check`). Python 3.10 to 3.12.

### As a library

Installable from a git tag; choose the OpenCV variant with an extra (`headless` for servers and
containers, `gui` for the interactive corner check), they install the same `cv2` module:

```commandline
pip install "pyocamcalib[headless] @ git+https://github.com/avular-robotics/py-OCamCalib.git@v0.2.0"
```

NumPy, SciPy and OpenCV are pinned (`pyproject.toml`). The extra `cli` adds what the
command-line tool needs (typer, tqdm, loguru, matplotlib); the library imports none of them.

## Library API

Headless: no windows, no prompts, no logging setup, and no files written except by
`CalibrationResult.save(folder)`.

```python
import cv2 as cv
from pyocamcalib import calibrate, calibrate_images, detect_corners

# Corners on one in-memory image (BGR or grey). Same detection as the command-line tool:
# shrink to 520 px high, adaptive-threshold sweep, findChessboardCornersSB, cornerSubPix.
detection = detect_corners(cv.imread("frame.png"), (8, 6))     # inner corners per row, per column
if detection is not None:
    detection.image_points      # Nx2, in the order calibrate() expects
    detection.setting           # the threshold setting that found the board

# Live use: try the setting that worked last, and only that one on frames that need a cheap look.
detect_corners(frame, (8, 6), first_try=detection.setting, full_sweep=False)

# Calibrate from in-memory detections.
result = calibrate([d.image_points for d in detections], (8, 6), sensor_size=(1600, 1300),
                   square_size=30.0, order=4, distortion_center=None)
result.taylor_coefficient       # [a0, 0, a2, ..., aN]
result.distortion_center        # (x, y)
result.stretch_matrix           # [[c, d], [e, 1]]
result.inverse_poly             # for Camera.world2cam_fast
result.rms, result.rms_per_image, result.valid
result.save("out_folder")       # writes out_folder/calibration.json only

# Or both from image files or arrays.
result, detections = calibrate_images(paths, (8, 6), square_size=30.0)
```

| Option | Meaning |
|---|---|
| `detect_corners(..., first_try=ThresholdSetting(block, bias))` | Tried before the sweep |
| `detect_corners(..., full_sweep=False)` | Only `first_try` (or the first setting of the sweep) |
| `detect_corners(..., subpix_window=5 \| "adaptive")` | `cornerSubPix` window; `"adaptive"` uses half the smallest corner distance (at least 5) |
| `calibrate(..., order=N)` | Polynomial order of the Taylor model (default 4) |
| `calibrate(..., distortion_center=(x, y))` | Keep the distortion centre fixed instead of estimating it |

`CalibrationError` is raised when fewer than three images are usable.

`rms` and `rms_per_image` are root-mean-square reprojection errors in pixels. The saved JSON
also keeps the original keys `rms_overall`, `rms_mean_list` and `rms_std_list`, which are *mean*
errors (and their standard deviation).

### Changes in v0.2.0 (avular-robotics fork)

- Library API above; `CalibrationEngine.detect_corners` uses the same `detect_corners`.
- `detect_corners` resets OpenCV's random generator for every image:
  `findChessboardCornersSB` is randomised, so before this a result depended on the images
  processed before it in the same process. On `test_images/fish_1` the same 12 of 15 images are
  found with the same corners; in one of them the symmetric board is now found in the other
  orientation (the same corners in reverse order).
- Fixed `Camera.world2cam` and `world2cam_fast`: they computed y from the already stretched x,
  so they were not the inverse of `cam2world` and the bundle adjustment fitted that slightly
  wrong model. On `fish_1` the result moves by less than 0.5 px in the centre and 0.01 px in
  error.
- The linear estimate solves in ρ / max ρ, so polynomial orders above 4 work (the pseudo-inverse
  dropped the high powers before). A failed linear estimate (no usable image) raises a clear
  error instead of continuing with `nan`.
- Options for the polynomial order and a fixed distortion centre; per-image RMS in the result.
- `world2cam` finds the roots of all points in one batched eigenvalue call instead of
  `np.roots` per point: the same companion matrices and routine, so the same results, and the
  bundle adjustment runs about 9× faster (24 fisheye images: 112 s → 12 s on an M-series Mac).
- `pyproject.toml` with pinned NumPy/SciPy/OpenCV, tests in `tests/` (run `pytest`), CI.

## Example
./test_images contains images of chessboard pattern taken from three differences fisheye lens.
You can use it to test the project.

### Use case 1 : Automatic detection and no check 
```commandline
python calibration_script.py ./../../test_images/fish_1 8 6  --camera-name fisheye_1
```

### Use case 2 : Automatic detection and check 
```commandline
python calibration_script.py ./../../test_images/fish_1 8 6  --camera-name fisheye_1 --check
```
⚠️**Manual corners verification is not verify intuitive !**

*Instructions*:

Once the opencv windows is opened, you can enter in two different mode : SELECTION MODE and DRAW MODE.
 
 **SELECTION MODE**: Press 's' to enter the mode. Selection mode allows you to select points that have not been detected
 accurately. After pressing 's' you can surround such point with bounding box by pressing left mouse, drawing
 bounding boxes **AND** confirm by pressing enter. Once you select all your points, you have to quit selection mode by
 pressing 'esc'. Selected points should appear RED. 

 **DRAW MODE**: Press 'd' each time you want draw the new point and click to drop off your modified points. New point 
 have to be drawn in same order then selected points.

 When work is done, press 'z' to quit. A windows with your modified pattern should appear.

### Use case 3 : Load corners from file  
```commandline
python calibration_script.py ./../../test_images/fish_1 8 6  --camera-name fisheye_1 --corners-path ./../checkpoints/corners_detection/detections_fisheye_1_09092022_053310.pickle
```

## Some notes about the implementation and the camera model (WIP)

## Fisheye camera model
The Computer Vision Toolbox calibration algorithm uses the fisheye camera model proposed by Scaramuzza. 
The model uses an omnidirectional camera model. The process treats the imaging system as a compact system. 
In order to relate a 3-D world point on to a 2-D image, you must obtain the camera extrinsic and intrinsic parameters. 
World points are transformed to camera coordinates using the extrinsics parameters. 
The camera coordinates are mapped into the image plane using the intrinsics parameters.

### Extrinsics parameters
The extrinsic parameters consist of a rotation, R, and a translation, t. The origin of the camera's coordinate system
is at its optical center (the point of intersection of the lens' optical axis with the camera's sensing plane) and 
its x- and y-axis define the image plane. 
<p float="left">
  <img src="./docs/extrinsics_formula.png" width="300" />
  <img src="./docs/extrinsics_schema.png" width="231" />
</p>

### Intrinsics parameters
Intrinsics parameters allow to map world point [Xc, Yc, Zc] from the camera's coordinate system to the image plane in
pixel coordinates.  
There are several canonical fisheye projections to model this projection (stereographic, equidistant, equisolid, ...).
However, it's unlikely that the camera you wish to calibrate fit exactly with these projections. These cameras use a 
complex series of lenses that can't fit accurately to a mathematical model du to physical manufacturing. 
Hence, Scaramuzza's model propose to fit a polynomial to find the accurate function $f(\rho) = \theta$.
<p>
  <img src="./docs/canonical_fisheye_projection.png" width=700" class="center">
</p>

The following equation maps an image point into its corresponding 3-D vector.
<p>
  <img src="./docs/image_to_3d_vector.png" width=600" class="center">
</p>

The intrinsic parameters also account for stretching and distortion. The stretch matrix compensates for the sensor-to-lens
misalignment, and the distortion vector adjusts the (0,0) location of the image plane.
<p>
  <img src="./docs/stretch_matrix.png" width=400" class="center" title="https://www.mathworks.com/help/vision/ug/fisheye-calibration-basics.html">
</p>

The following equation relates the real distorted coordinates (u'',v'') to the ideal distorted coordinates (u,v).
<p>
  <img src="./docs/stretch_matrix_equation.png" width=400" class="center" title="https://www.mathworks.com/help/vision/ug/fisheye-calibration-basics.html">
</p>

### The inverse polynomial function
The direct polynomial is used to map a point from the image plane into its corresponding 3-D vector. However, you might 
need to the inverse projection to map a 3-D vector in the camera's coordinate into it's corresponding point in the image
plane. On way is to find is to find the solution of the following system of equations :  
<p>
  <img src="./docs/cam2world_system.png" width=500" class="center">
</p>
One need to find the roots of (1), take the minimum of the real one, inject in $\lambda$ and get the couple $(u, v)$.<br/>

One other way, which is much faster, is to fit a polynomial function (which is the so-called inverse polynomial) using 
some samples from the previous method. This mean to get ${(\rho_i, \theta_i)}_{i \in [1, N]}$ using previous method and 
fit a polynom $P$ such that $\forall i \in [1, N], P(\theta_i) = \rho_i $. The degree of $P$ is determined in the following 
way: fix the maximal error $\alpha$ desired and  increase the degree of $P$ until $\sum \frac{|P(\theta_i) - \rho_i|}{N} < \alpha$. <br/>
The number of sample $N$ is not so important, $N\approx100$ give accurate results. However, one should take care to sample 
the incident angle $\theta$ uniformly in $[0, \pi]$ (not until $\pi$ because fitting function may raise poorly 
conditioned warning but almost, $0.9\pi$ give accurate results). Even if the camera cannot have a field of view of 360 degrees,
inverse polynomial should stay consistent (which mean rho have to always increase with theta) for the entire field of view.
Here is an example of strange behavior for $\theta$ sampled between $[0, 0.6\pi]$:
<p>
  <img src="./docs/inverse_poly_bad_fitting.png" width=600" class="center">
</p>

Here is the same for $\theta$ sampled between $[0, 0.9\pi]$, now result is consistent:
<p>
  <img src="./docs/inverse_poly_good_fitting.png" width=600" class="center">
</p>

### Image projection conversion

This section describe the process where the initial fisheye image is projection-transformed into a Rectilinear image. <br/>
This process is often referred as "image distortion correction" but this appellation poorly makes sense and can be really confusing. In the literature, perpective 
(aka rectilinear) projection is generally considered to be the Reference, and so the convention is to talk about "unwanted distortion"
and "correction" each time projection differ from this ideal (i.e. a straight line must be straight).  <br/>
However, if you take a fisheye camera that perfectly follow an ideal equidistant projection, why should we talk about
"distortion" or "correction" ? In this case, we should talk about distortion the equidistant projection model that we use for our camera doesn't exactly fit with our camera, 
so we may want to correct or distort our model to fit exactly with it.
And then, for a project, we may need to CONVERT image from this camera to Rectilinear image. <br/>
That why I prefer to talk about Image projection CONVERSION than "UNDISTORTION" to refer to the process of fisheye-rectilinear transformation.<br/>
<a href="http://michel.thoby.free.fr/Fisheye_history_short/Projections/Fisheye_projection-models.html">Here is an interesting article on the subject.

<p float="left">
  <img src="./docs/original_fisheye.png" width="400" />
  <img src="./docs/conversion_perspective_projection.png" width="317" />
</p>

```commandline
python projection_conversion_script.py ../../../test_images/fish_1/Fisheye1_1.jpg ../checkpoints/calibration/calibration_fisheye_1_18052022_154907.json 80 700 700
```


