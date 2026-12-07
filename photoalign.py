# Copyright (c) 2026 Jifeng Wu
# Licensed under the MIT License. See LICENSE file in the project root for full license information.

"""Align a sequence of raster images.

This module replicates the core feature of Adobe Photoshop's Photomerge:
given a set of raster images, return the same set of images brought into
alignment, together with a numerical confidence for the alignment. Unlike
Photomerge, alignment is not limited to panoramas: any set of frames that
should share one geometric frame can be aligned, for example the frames of a
video that are composited into a single still image.

Alignment only: the aligned frames are returned as separate images on a
common canvas. They are never merged, blended, or composited into one image;
doing that is left to the caller.

Images are OpenCV-style HW grayscale, HWC BGR, or HWC BGRX 8888 ndarrays:
uint8 arrays of shape (H, W), (H, W, 3), or (H, W, 4) whose first three
channels are BGR and whose optional last channel is a spare alpha channel.
This is the canonical interchange representation between GUI code, classic
CV algorithms, and deep learning models.
"""

import sys

import cv2
import enum
import numpy

if sys.version_info[0] >= 3:
    from typing import Any, List


class Layout(enum.Enum):

    """The Photomerge layout modes.

    Each mode is a different geometric model for how the frames relate to
    each other, mirroring the layout options of Adobe Photoshop's Photomerge:

    - ``PERSPECTIVE``: frames are related by full projective transforms
      (3x3 homographies), like the Perspective layout.
    - ``CYLINDRICAL``: frames are first projected onto a cylinder around the
      optical axis and then aligned; reduces the bow-tie distortion of wide
      panoramas.
    - ``SPHERICAL``: frames are first projected onto a sphere around the
      optical axis and then aligned; for very wide, near-360-degree scenes.
    - ``COLLAGE``: frames are related by similarity transforms (rotation,
      uniform scale, translation) but are never projectively warped, so each
      frame keeps its rectangular shape.
    - ``REPOSITION``: frames are related by pure translation only, estimated
      by phase correlation; ideal for compositing near-identical frames such
      as video stills.
    """

    PERSPECTIVE = 1
    CYLINDRICAL = 2
    SPHERICAL = 3
    COLLAGE = 4
    REPOSITION = 5


class AlignmentResult(object):

    """The immutable outcome of one photoalign call.

    Attributes:
        images: the aligned frames, as HW grayscale, HWC BGR, or HWC BGRX
            8888 uint8 ndarrays, in the same order as the input frames.
        layout: the ``Layout`` the alignment was computed with.
        confidence: a float in [0, 1] measuring the confidence of the
            alignment. For feature-based layouts it is the mean RANSAC inlier
            ratio over all frame pairs; for the translation-only layout it is
            the mean phase-correlation response.
    """

    __slots__ = ('images', 'layout', 'confidence')

    def __new__(cls, images, layout, confidence):
        # type: (type, List[Any], Layout, float) -> AlignmentResult
        self = object.__new__(cls)
        self.images = tuple(images)
        self.layout = layout
        self.confidence = float(confidence)
        return self


def photoalign(images, layout=Layout.PERSPECTIVE):
    # type: (List[Any], Layout) -> AlignmentResult
    """Align a sequence of HW grayscale, HWC BGR, or HWC BGRX 8888 uint8
    ndarrays.

    The frames are aligned only: they are returned as separate images placed
    on a common canvas, never merged or composited into a single image.

    Args:
        images: the frames to align, in acquisition order. The first frame
            becomes the geometric reference.
        layout: the ``Layout`` describing the geometric model used to relate
            the frames.

    Returns:
        An ``AlignmentResult`` whose ``images`` are the aligned frames and
        whose ``confidence`` measures how well the frames agree.

    Raises:
        ValueError: if the input is not a nonempty sequence of HW grayscale,
            HWC BGR, or HWC BGRX 8888 uint8 ndarrays, or if two frames cannot
            be related by the geometric model of the chosen layout (for
            example, too few feature matches).
    """
    frames = check_frames(images)
    if len(frames) == 1:
        return AlignmentResult(frames, layout, 1.0)
    if layout is Layout.REPOSITION:
        return merge_by_translation(frames, layout)
    if layout is Layout.COLLAGE:
        return merge_by_similarity(frames, layout)
    focal = surface_focal(frames)
    projected = [project_to_surface(frame, layout, focal) for frame in frames]
    return merge_by_homography(projected, layout)


def surface_focal(frames):
    # type: (List[Any]) -> float
    """Return the focal length shared by all surface projections.

    The longer side of the largest frame is used, so that every frame of a
    sequence is projected onto the same surface geometry.
    """
    return float(max(max(frame.shape[0], frame.shape[1]) for frame in frames))


def check_frames(images):
    # type: (List[Any]) -> List[Any]
    """Return ``images`` as a list, verifying the frame representation.

    Every element must be a uint8 numpy ndarray of shape (H, W), (H, W, 3),
    or (H, W, 4).
    """
    frames = list(images)
    if not frames:
        raise ValueError('photoalign requires at least one image')
    for index, frame in enumerate(frames):
        if not isinstance(frame, numpy.ndarray):
            raise ValueError('image %d is not a numpy ndarray' % index)
        if frame.dtype != numpy.uint8:
            raise ValueError(
                'image %d must be an HW grayscale, HWC BGR, or HWC BGRX '
                '8888 uint8 ndarray, got ndim=%d shape=%s dtype=%s'
                % (index, frame.ndim, frame.shape, frame.dtype))
        if frame.ndim == 2:
            continue
        if frame.ndim != 3 or frame.shape[2] not in (3, 4):
            raise ValueError(
                'image %d must be an HW grayscale, HWC BGR, or HWC BGRX '
                '8888 uint8 ndarray, got ndim=%d shape=%s dtype=%s'
                % (index, frame.ndim, frame.shape, frame.dtype))
    return frames


def create_feature_detector():
    # type: () -> Any
    """Create an OpenCV SIFT feature detector."""
    if sys.version_info[0] >= 3:
        return cv2.SIFT_create()
    return cv2.SIFT()


def to_grayscale(frame):
    # type: (Any) -> Any
    """Return the uint8 grayscale view of a frame.

    HW grayscale frames are returned as-is (contiguous); HWC frames are
    converted from their first three BGR channels.
    """
    if frame.ndim == 2:
        return numpy.ascontiguousarray(frame)
    bgr = numpy.ascontiguousarray(frame[:, :, :3])
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)


def to_grayscale_float(frame):
    # type: (Any) -> Any
    """Return the contiguous float32 grayscale view of a frame."""
    return to_grayscale(frame).astype(numpy.float32)


def match_pair(gray_a, gray_b):
    # type: (Any, Any) -> List[Any]
    """Match SIFT features between two grayscale images.

    Uses a brute-force matcher with Lowe's ratio test (0.75). Returns a list
    of ``(keypoint_a, keypoint_b)`` pairs, which may be empty when the two
    images share no distinctive content.
    """
    detector = create_feature_detector()
    kp_a, des_a = detector.detectAndCompute(gray_a, None)
    kp_b, des_b = detector.detectAndCompute(gray_b, None)
    if des_a is None or des_b is None:
        return []
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    matches = []
    for pair in matcher.knnMatch(des_a, des_b, k=2):
        if len(pair) < 2:
            continue
        first, second = pair
        if first.distance < 0.75 * second.distance:
            matches.append((kp_a[first.queryIdx], kp_b[first.trainIdx]))
    return matches


def project_to_surface(frame, layout, focal):
    # type: (Any, Layout, float) -> Any
    """Project a frame onto the surface implied by ``layout``.

    ``PERSPECTIVE`` frames are returned unchanged; ``CYLINDRICAL`` and
    ``SPHERICAL`` frames are remapped onto the corresponding surface around
    the optical axis, using the sequence-wide focal length.
    """
    if layout is Layout.CYLINDRICAL:
        return cylindrical_warp(frame, focal)
    if layout is Layout.SPHERICAL:
        return spherical_warp(frame, focal)
    return frame


def cylindrical_warp(frame, focal):
    # type: (Any, float) -> Any
    """Remap a frame onto a cylinder around its optical axis."""
    height, width = frame.shape[:2]
    grid_u, grid_v = surface_grid(width, height)
    theta = grid_u / focal
    map_x = (focal * numpy.tan(theta)).astype(numpy.float32)
    map_y = grid_v.astype(numpy.float32)
    return cv2.remap(
        frame, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)


def spherical_warp(frame, focal):
    # type: (Any, float) -> Any
    """Remap a frame onto a sphere around its optical axis."""
    height, width = frame.shape[:2]
    grid_u, grid_v = surface_grid(width, height)
    theta = grid_u / focal
    phi = grid_v / focal
    map_x = (focal * numpy.tan(theta)).astype(numpy.float32)
    map_y = (focal * numpy.tan(phi) / numpy.cos(theta)).astype(numpy.float32)
    return cv2.remap(
        frame, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)


def surface_grid(width, height):
    # type: (int, int) -> Any
    """Return (grid_u, grid_v): pixel offsets from the optical axis."""
    xs = numpy.arange(width, dtype=numpy.float64) - width / 2.0
    ys = numpy.arange(height, dtype=numpy.float64) - height / 2.0
    return numpy.meshgrid(xs, ys)


def canvas_for(frames, transforms):
    # type: (List[Any], List[Any]) -> Any
    """Compute the canvas that holds all frames under their transforms.

    Returns ``(offset, canvas_width, canvas_height)`` where ``offset`` is a
    3x3 translation matrix that shifts every transformed frame so that all
    transformed corners fall inside a canvas of the returned size.
    """
    corners = []
    for index, frame in enumerate(frames):
        height, width = frame.shape[:2]
        quad = numpy.float32(
            [[0.0, 0.0], [float(width), 0.0],
             [float(width), float(height)], [0.0, float(height)]]).reshape(4, 1, 2)
        corners.append(cv2.perspectiveTransform(quad, transforms[index]).reshape(4, 2))
    all_corners = numpy.concatenate(corners, axis=0)
    left = float(numpy.floor(all_corners[:, 0].min()))
    top = float(numpy.floor(all_corners[:, 1].min()))
    right = float(numpy.ceil(all_corners[:, 0].max()))
    bottom = float(numpy.ceil(all_corners[:, 1].max()))
    offset = numpy.eye(3, dtype=numpy.float64)
    offset[0, 2] = -left
    offset[1, 2] = -top
    canvas_width = int(round(right - left))
    canvas_height = int(round(bottom - top))
    return offset, canvas_width, canvas_height


def mean_of(ratios):
    # type: (List[float]) -> float
    """Return the arithmetic mean of per-pair alignment ratios."""
    return float(sum(ratios)) / float(len(ratios))


def merge_by_homography(projected, layout):
    # type: (List[Any], Layout) -> AlignmentResult
    """Align frames with chained RANSAC homographies into one canvas.

    Consecutive frames are matched, related by a RANSAC homography, and the
    pairwise homographies are chained so that every frame lands in the
    coordinate frame of the first frame. Confidence is the mean inlier ratio
    over all consecutive pairs.
    """
    greys = [to_grayscale(frame) for frame in projected]
    homographies = []
    ratios = []
    for index in range(len(greys) - 1):
        matches = match_pair(greys[index], greys[index + 1])
        if len(matches) < 4:
            raise ValueError(
                'cannot align image %d and image %d with layout %s: only '
                '%d feature matches found'
                % (index, index + 1, layout.name, len(matches)))
        src = numpy.float32([[pair[1].pt[0], pair[1].pt[1]] for pair in matches])
        dst = numpy.float32([[pair[0].pt[0], pair[0].pt[1]] for pair in matches])
        matrix, mask = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
        if matrix is None:
            raise ValueError(
                'RANSAC failed to find a homography between image %d and '
                'image %d' % (index, index + 1))
        ratios.append(int(numpy.sum(mask)) / float(len(matches)))
        homographies.append(matrix)
    transforms = chain_homographies(homographies)
    offset, canvas_width, canvas_height = canvas_for(projected, transforms)
    warped = [
        cv2.warpPerspective(
            projected[index], numpy.dot(offset, transforms[index]),
            (canvas_width, canvas_height))
        for index in range(len(projected))]
    return AlignmentResult(warped, layout, mean_of(ratios))


def chain_homographies(homographies):
    # type: (List[Any]) -> List[Any]
    """Chain pairwise homographies into transforms-to-reference matrices.

    ``homographies[i]`` maps image ``i + 1`` onto image ``i``; the returned
    list ``transforms[i]`` maps image ``i`` onto image ``0``.
    """
    transforms = [numpy.eye(3, dtype=numpy.float64)]
    current = transforms[0]
    for matrix in homographies:
        current = numpy.dot(current, matrix)
        transforms.append(current)
    return transforms


def merge_by_similarity(frames, layout):
    # type: (List[Any], Layout) -> AlignmentResult
    """Align frames with similarity transforms without projective warping.

    Consecutive frames are matched and related by a RANSAC-estimated partial
    affine (rotation, uniform scale, translation) transform, which is chained
    into transforms-to-reference matrices. Frames keep their rectangular
    shape. Confidence is the mean inlier ratio over all consecutive pairs.
    """
    greys = [to_grayscale(frame) for frame in frames]
    full_matrices = []
    ratios = []
    for index in range(len(greys) - 1):
        matches = match_pair(greys[index], greys[index + 1])
        if len(matches) < 2:
            raise ValueError(
                'cannot align image %d and image %d with layout %s: only '
                '%d feature matches found'
                % (index, index + 1, layout.name, len(matches)))
        src = numpy.float32([[pair[1].pt[0], pair[1].pt[1]] for pair in matches])
        dst = numpy.float32([[pair[0].pt[0], pair[0].pt[1]] for pair in matches])
        matrix, mask = cv2.estimateAffinePartial2D(
            src, dst, method=cv2.RANSAC, ransacReprojThreshold=5.0)
        if matrix is None:
            raise ValueError(
                'RANSAC failed to find a similarity transform between image '
                '%d and image %d' % (index, index + 1))
        ratios.append(int(numpy.sum(mask)) / float(len(matches)))
        full = numpy.eye(3, dtype=numpy.float64)
        full[:2, :3] = matrix
        full_matrices.append(full)
    transforms = chain_homographies(full_matrices)
    offset, canvas_width, canvas_height = canvas_for(frames, transforms)
    warped = [
        cv2.warpAffine(
            frames[index], numpy.dot(offset, transforms[index])[:2, :3],
            (canvas_width, canvas_height))
        for index in range(len(frames))]
    return AlignmentResult(warped, layout, mean_of(ratios))


def merge_by_translation(frames, layout):
    # type: (List[Any], Layout) -> AlignmentResult
    """Align frames by pure translation with phase correlation.

    Every frame is compared against the first frame with
    ``cv2.phaseCorrelate``, which estimates the integer-pixel shift between
    them and a response value in [0, 1]. Frames are placed on a canvas at
    their estimated shifts. Confidence is the mean phase-correlation
    response.
    """
    greys = [to_grayscale_float(frame) for frame in frames]
    max_height = max(frame.shape[0] for frame in greys)
    max_width = max(frame.shape[1] for frame in greys)
    padded = []
    for grey in greys:
        canvas = numpy.zeros((max_height, max_width), dtype=numpy.float32)
        canvas[:grey.shape[0], :grey.shape[1]] = grey
        padded.append(canvas)
    reference = padded[0]
    shifts = [(0.0, 0.0)]
    responses = [1.0]
    for index in range(1, len(greys)):
        shift, response = cv2.phaseCorrelate(reference, padded[index])
        shifts.append((float(shift[0]), float(shift[1])))
        responses.append(float(response))
    placed = []
    for index, frame in enumerate(frames):
        height, width = frame.shape[:2]
        dx, dy = shifts[index]
        placed.append((dx, dy, dx + width, dy + height))
    left = min(item[0] for item in placed)
    top = min(item[1] for item in placed)
    right = max(item[2] for item in placed)
    bottom = max(item[3] for item in placed)
    canvas_width = int(round(right - left))
    canvas_height = int(round(bottom - top))
    warped = []
    for index, frame in enumerate(frames):
        dx, dy = shifts[index]
        matrix = numpy.float32([[1.0, 0.0, dx - left], [0.0, 1.0, dy - top]])
        warped.append(cv2.warpAffine(
            frame, matrix, (canvas_width, canvas_height)))
    return AlignmentResult(warped, layout, mean_of(responses))