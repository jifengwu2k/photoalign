photoalign: align a sequence of raster images.

This module replicates the core feature of Adobe Photoshop's Photomerge:
given a set of raster images, `photoalign` returns the same set of images
brought into alignment, together with a numerical confidence for the
alignment. Unlike Photomerge, alignment is not limited to panoramas: any set
of frames that should share one geometric frame can be aligned, for example
the frames of a video that are composited into a single still image.

`photoalign` *aligns only*. The aligned frames come back as separate images on
a common canvas; they are never merged, blended, or composited into one image.
Whether and how to merge them is up to the caller.

## Background

Classic image stitching rests on a well-understood pipeline:

1. **Feature detection** — scale-invariant descriptors (SIFT) mark distinctive
   points in each frame.
2. **Feature matching** — descriptor nearest-neighbor matching with Lowe's
   ratio test filters out ambiguous matches.
3. **Geometric model estimation** — RANSAC robustly fits a transform (a 3x3
   homography for projective layouts, a partial affine for Collage) while
   rejecting outlier matches.
4. **Warping** — each frame is warped into the reference frame's coordinate
   system and placed on a shared canvas. `photoalign` stops here: blending
   overlapping pixels into one merged output is the caller's job.

Confidence follows the standard metrics from this literature: the **RANSAC
inlier ratio** per frame pair (the fraction of matches consistent with the
fitted model; below ~30% usually indicates poor overlap or excessive false
matches), averaged over all consecutive pairs. For the translation-only
REPOSITION layout, the **phase-correlation response** (a value in [0, 1]
normalized by Parseval's theorem) plays the same role.

The `Layout` enum mirrors Photoshop's Photomerge layout options:

| Layout | Geometric model |
| --- | --- |
| `PERSPECTIVE` | full 3x3 homographies (projective warps) |
| `CYLINDRICAL` | frames projected onto a cylinder, then homographies |
| `SPHERICAL` | frames projected onto a sphere, then homographies |
| `COLLAGE` | similarity transforms (rotation, scale, translation); frames keep their rectangular shape |
| `REPOSITION` | pure translation estimated by phase correlation |

Images are OpenCV-style HW grayscale, HWC BGR, or HWC BGRX 8888 ndarrays:
`uint8` arrays of shape `(H, W)`, `(H, W, 3)`, or `(H, W, 4)` whose first
three channels are BGR and whose optional last channel is a spare alpha
channel — the canonical interchange representation between GUI code, classic
CV algorithms, and deep learning models.

## Installation

```sh
pip install photoalign
```

## Usage

Read a bunch of photographs and align them. `cv2.imread` with
`cv2.IMREAD_COLOR` returns HWC BGR 8888 ndarrays, which `photoalign` accepts
directly:

```python
import cv2

from photoalign import Layout, photoalign

# Mocked: any bunch of photographs on disk.
paths = ['weir-cascade-1.jpg', 'weir-cascade-2.jpg', 'weir-cascade-3.jpg']
frames = [cv2.imread(path, cv2.IMREAD_COLOR) for path in paths]
result = photoalign(frames, Layout.CYLINDRICAL)
print(result.confidence)
```

The following self-contained script draws a textured scene, derives related
frames from it, and checks that `photoalign` aligns them with high
confidence:

```python
import cv2
import numpy

from photoalign import AlignmentResult, Layout, photoalign


def make_scene():
    rng = numpy.random.RandomState(42)
    scene = numpy.full((360, 480, 3), 255, dtype=numpy.uint8)
    for _ in range(30):
        x, y = rng.randint(20, 460), rng.randint(20, 340)
        w, h = rng.randint(20, 80), rng.randint(20, 60)
        color = tuple(int(c) for c in rng.randint(0, 200, 3))
        cv2.rectangle(scene, (x, y), (x + w, y + h), color, -1)
    for _ in range(12):
        cv2.circle(scene, (int(rng.randint(20, 460)), int(rng.randint(20, 340))),
                   int(rng.randint(5, 25)), (0, 0, 0), 2)
    cv2.putText(scene, 'PHOTOALIGN', (60, 200), cv2.FONT_HERSHEY_SIMPLEX,
                1.2, (0, 0, 0), 3)
    noise = rng.randint(-12, 12, scene.shape, dtype=numpy.int16)
    return numpy.clip(scene.astype(numpy.int16) + noise, 0, 255).astype(numpy.uint8)


scene = make_scene()
height, width = scene.shape[:2]

frame0 = scene
matrix = cv2.getRotationMatrix2D((width / 2.0, height / 2.0), 4.0, 1.05)
matrix[0, 2] += 40
matrix[1, 2] += 15
frame1 = cv2.warpAffine(scene, matrix, (width, height),
                        borderMode=cv2.BORDER_REFLECT)
frame2 = cv2.resize(scene, (240, 180))

for layout in (Layout.PERSPECTIVE, Layout.CYLINDRICAL,
               Layout.SPHERICAL, Layout.COLLAGE):
    result = photoalign([frame0, frame1, frame2], layout)
    assert isinstance(result, AlignmentResult)
    assert result.layout is layout
    assert len(result.images) == 3
    assert all(image.shape[2] == 3 and image.dtype == numpy.uint8
               for image in result.images)
    assert result.confidence > 0.5
    print('%-12s confidence=%.3f shapes=%s'
          % (layout.name, result.confidence, [image.shape for image in result.images]))

# The REPOSITION layout composites near-identical frames, such as video
# stills, by pure translation with phase correlation:
shifted = numpy.roll(numpy.roll(frame0, 25, axis=1), 12, axis=0)
result = photoalign([frame0, shifted], Layout.REPOSITION)
assert result.confidence > 0.9
print('REPOSITION   confidence=%.3f' % result.confidence)
```

Typical output:

```
PERSPECTIVE  confidence=0.746 shapes=[(385, 519, 3), (385, 519, 3), (385, 519, 3)]
CYLINDRICAL  confidence=0.800 shapes=[(425, 670, 3), (425, 670, 3), (425, 670, 3)]
SPHERICAL    confidence=0.558 shapes=[(457, 633, 3), (457, 633, 3), (457, 633, 3)]
COLLAGE      confidence=0.746 shapes=[(385, 518, 3), (385, 518, 3), (385, 518, 3)]
REPOSITION   confidence=1.000
```

Frames can also come from anywhere in your pipeline — for example, decoded
video frames composited into a single still:

```python
capture = cv2.VideoCapture('weir-cascade-video.mp4')
frames = []
index = 0
while len(frames) < 3:
    ok, frame = capture.read()
    if not ok:
        break
    if index % 30 == 0:
        frames.append(frame)
    index += 1
capture.release()
result = photoalign(frames, Layout.PERSPECTIVE)
```

## Contributing

Contributions are welcome! Please submit pull requests or open issues on the GitHub repository.

## License

This project is licensed under the [MIT License](LICENSE).