"""Regions drawn as rotated boxes or bands at keyframes of a movie and tracked across its other frames.

A region holds one box per frame. A box can carry a band, which is a line with a width placed in the box's own axes,
so the band moves and turns with the box. A region with a band covers the band, and one without covers the box.
Boxes pinned by hand are keyframes, and the boxes at the other frames are filled either by linear interpolation
between keyframes or by tracking with the `track-box` command, which matches the image inside the region from one
frame to the next. Boxes are in pixels, and the voxel sizes stored with the region turn them into micrometers. Frames
are counted from 1.
"""

from collections.abc import Callable
from dataclasses import dataclass, field, replace
import json
import math
from pathlib import Path
import subprocess
from typing import Any

import numpy as np

from image_match import within_band
from useful_functions import stem_without_ome


def _wrap_angle_deg(angle_deg: float) -> float:
    """Wrap an angle in degrees into the interval from negative 180 to positive 180."""
    # Shift by multiples of 360 degrees until the angle sits near zero.
    wrapped = (angle_deg + 180.0) % 360.0 - 180.0
    return 180.0 if wrapped == -180.0 else wrapped


@dataclass(frozen=True)
class RegionShape:
    """Center, size, and clockwise rotation of a rectangular region in image pixel coordinates.

    `cx` and `cy` give the box center in pixels starting at 0 at the top left pixel center.
    `width` and `height` give the box side lengths in pixels, where larger values cover a wider tissue area
    and values less than or equal to 0 raise `ValueError`.
    `angle_deg` gives the clockwise turn of the box in degrees, where positive values turn the local x axis
    toward the downward y axis and `0.0` keeps an upright rectangle.
    `band` gives the points of a line in the box's own axes, in pixels from the center along the box's width and
    along its height, so the line moves and turns with the box. With at least two points, the region is the band
    around this line instead of the box. An empty tuple makes the region the box itself.
    `band_width` gives the width of the band in pixels. A larger value covers more tissue on both sides of the line.
    It must be positive when `band` holds points and is ignored when `band` is empty.
    """

    cx: float
    cy: float
    width: float
    height: float
    angle_deg: float = 0.0
    band: tuple[tuple[float, float], ...] = ()
    band_width: float = 0.0

    def __post_init__(self) -> None:
        # Reject zero or negative side lengths immediately when constructing a box.
        if self.width <= 0 or self.height <= 0:
            raise ValueError(f"Box width and height must be positive, got ({self.width}, {self.height})")
        # A band needs a line of at least two points and a positive width.
        if self.band and (len(self.band) < 2 or self.band_width <= 0):
            raise ValueError(f"A band needs at least two points and a positive width, got {len(self.band)} points "
                             f"and width {self.band_width}")

    @classmethod
    def from_xywh(cls, x: float, y: float, width: float, height: float, angle_deg: float = 0.0) -> "RegionShape":
        """Build a `RegionShape` from top left corner `(x, y)` and dimensions `(width, height)` in pixels."""
        # Place the center halfway across width and height from the top left corner.
        return cls(cx=x + width / 2.0, cy=y + height / 2.0, width=width, height=height, angle_deg=angle_deg)

    def to_xywh(self) -> tuple[float, float, float, float]:
        """Return `(x, y, width, height)` in pixels of the unrotated box sharing this center and size."""
        # Subtract half the width and height from the center coordinates.
        return (self.cx - self.width / 2.0, self.cy - self.height / 2.0, self.width, self.height)

    def corners_px(self) -> np.ndarray:
        """Return the four `(x, y)` corners in pixels ordered clockwise from top left."""
        # Rotate the four local half extents around the box center.
        hw, hh = self.width / 2.0, self.height / 2.0
        rad = math.radians(self.angle_deg)
        co, si = math.cos(rad), math.sin(rad)
        local = np.array([[-hw, -hh], [hw, -hh], [hw, hh], [-hw, hh]], dtype=np.float64)
        x = self.cx + local[:, 0] * co - local[:, 1] * si
        y = self.cy + local[:, 0] * si + local[:, 1] * co
        return np.column_stack([x, y])

    def corners_um(self, voxel_x_um: float, voxel_y_um: float) -> np.ndarray:
        """Return the four `(x, y)` corners in calibrated micrometers."""
        # Scale pixel corner coordinates along x and y by the physical pixel spacing.
        corners = self.corners_px()
        corners[:, 0] *= voxel_x_um
        corners[:, 1] *= voxel_y_um
        return corners

    def band_px(self) -> np.ndarray:
        """Return the `(x, y)` points of the band line in image pixels, one row per point."""
        # Turn the points with the box and add the box center, as `corners_px` does with the corners.
        rad = math.radians(self.angle_deg)
        co, si = math.cos(rad), math.sin(rad)
        local = np.array(self.band, dtype=np.float64).reshape(-1, 2)
        x = self.cx + local[:, 0] * co - local[:, 1] * si
        y = self.cy + local[:, 0] * si + local[:, 1] * co
        return np.column_stack([x, y])

    def contains(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Return a boolean array that is true where the image pixel positions `(x, y)` lie inside the region.

        The region is the band when `band` holds points and the box otherwise. `x` and `y` are arrays of the same
        shape.
        """
        # Inside a band means within half the band width of its line.
        if self.band:
            return within_band([tuple(p) for p in self.band_px()], self.band_width, x, y)
        # Inside a box means the offset from the center, turned into the box axes, is at most half of each side.
        rad = math.radians(self.angle_deg)
        co, si = math.cos(rad), math.sin(rad)
        dx, dy = x - self.cx, y - self.cy
        local_x = dx * co + dy * si
        local_y = -dx * si + dy * co
        return (np.abs(local_x) <= self.width / 2.0) & (np.abs(local_y) <= self.height / 2.0)


def blend_shapes(shape_a: RegionShape, shape_b: RegionShape, fraction: float) -> RegionShape:
    """Linearly interpolate center, size, shortest angle path, band points and band width between `shape_a` and
    `shape_b`.

    `fraction` gives the weight on `shape_b`. `0.0` returns `shape_a`, `1.0` returns `shape_b`, and values in
    between blend smoothly across the interval. The two bands must have the same number of points, and two
    shapes without a band give a shape without a band.
    """
    # Unwrap the angular difference onto [-180, 180] so interpolation takes the shorter turn.
    delta_angle = _wrap_angle_deg(shape_b.angle_deg - shape_a.angle_deg)
    return RegionShape(
        cx=shape_a.cx + fraction * (shape_b.cx - shape_a.cx),
        cy=shape_a.cy + fraction * (shape_b.cy - shape_a.cy),
        width=shape_a.width + fraction * (shape_b.width - shape_a.width),
        height=shape_a.height + fraction * (shape_b.height - shape_a.height),
        angle_deg=_wrap_angle_deg(shape_a.angle_deg + fraction * delta_angle),
        band=blend_band(shape_a.band, shape_b.band, fraction),
        band_width=shape_a.band_width + fraction * (shape_b.band_width - shape_a.band_width),
    )


def blend_band(
    band_a: tuple[tuple[float, float], ...], band_b: tuple[tuple[float, float], ...], fraction: float
) -> tuple[tuple[float, float], ...]:
    """Move each point of `band_a` toward the matching point of `band_b` by `fraction` of the way.

    `0.0` returns `band_a` and `1.0` returns `band_b`. Bands with different numbers of points raise `ValueError`,
    because their points cannot be matched one to one.
    """
    # Points are matched by their order along the line.
    if len(band_a) != len(band_b):
        raise ValueError(f"Cannot blend bands with {len(band_a)} and {len(band_b)} points")
    return tuple(
        (ax + fraction * (bx - ax), ay + fraction * (by - ay)) for (ax, ay), (bx, by) in zip(band_a, band_b)
    )


@dataclass
class Region:
    """Named region tracked across a frame span `[start_frame, end_frame]` of one movie.

    Frames are counted from 1. Multiple `Region` files can be saved for one movie under distinct `name`
    labels.
    """

    name: str
    movie: str
    voxel_x_um: float
    voxel_y_um: float
    start_frame: int
    end_frame: int
    keyframes: dict[int, RegionShape] = field(default_factory=dict)
    frames: dict[int, RegionShape] = field(default_factory=dict)
    costs: dict[int, float] = field(default_factory=dict)
    blur_sigma: float = 0.0
    maximum_angle: float = 0.0

    def __post_init__(self) -> None:
        # Check valid frame bounds and positive physical pixel spacing.
        if self.start_frame < 1 or self.end_frame < self.start_frame:
            raise ValueError(f"Invalid frame span {self.start_frame}..{self.end_frame}")
        if self.voxel_x_um <= 0 or self.voxel_y_um <= 0:
            raise ValueError(f"Voxel sizes must be positive, got ({self.voxel_x_um}, {self.voxel_y_um})")

    def set_keyframe(self, frame: int, shape: RegionShape) -> None:
        """Pin `shape` as a manual keyframe at 1 starting `frame` and expand the span if needed."""
        # Update the active span when a keyframe is placed outside the current start or end frame.
        if frame < 1:
            raise ValueError(f"frame must be at least 1, got {frame}")
        # Every keyframe of a region has the same number of band points, so the bands can be blended between them.
        # A box without a band counts as 0 points.
        for other_frame, other in self.keyframes.items():
            if other_frame != frame and len(other.band) != len(shape.band):
                raise ValueError(
                    f"The band at frame {frame} has {len(shape.band)} points, but the keyframe at frame "
                    f"{other_frame} has {len(other.band)}. Every keyframe needs the same number of points."
                )
        self.start_frame = min(self.start_frame, frame)
        self.end_frame = max(self.end_frame, frame)
        self.keyframes[frame] = shape
        self.frames[frame] = shape
        self.costs[frame] = 0.0

    def remove_keyframe(self, frame: int) -> None:
        """Unpin the manual keyframe at `frame` while leaving resolved frame boxes intact."""
        # Drop the keyframe entry if one exists at that frame.
        self.keyframes.pop(frame, None)

    def interpolate_keyframes(self) -> None:
        """Fill `self.frames` across `[start_frame, end_frame]` by linear interpolation between keyframes."""
        # Require at least one pinned keyframe to anchor the interpolation.
        pinned_frames = sorted(f for f in self.keyframes if self.start_frame <= f <= self.end_frame)
        if not pinned_frames:
            raise ValueError("Cannot interpolate without at least one keyframe inside [start_frame, end_frame]")

        new_frames: dict[int, RegionShape] = {}
        new_costs: dict[int, float] = {}

        # Clamp frames before the earliest keyframe and after the latest keyframe to the nearest keyframe shape.
        first_keyframe, last_keyframe = pinned_frames[0], pinned_frames[-1]
        for f in range(self.start_frame, first_keyframe):
            new_frames[f] = self.keyframes[first_keyframe]
            new_costs[f] = 0.0
        for f in range(last_keyframe, self.end_frame + 1):
            new_frames[f] = self.keyframes[last_keyframe]
            new_costs[f] = 0.0

        # Interpolate smoothly across each pair of neighbouring keyframes.
        for keyframe_a, keyframe_b in zip(pinned_frames[:-1], pinned_frames[1:]):
            shape_a, shape_b = self.keyframes[keyframe_a], self.keyframes[keyframe_b]
            span = float(keyframe_b - keyframe_a)
            for f in range(keyframe_a, keyframe_b + 1):
                new_frames[f] = blend_shapes(shape_a, shape_b, (f - keyframe_a) / span)
                new_costs[f] = 0.0

        self.frames = new_frames
        self.costs = new_costs

    def save(self, path: Path) -> None:
        """Write this `Region` to `path` as JSON with both pixel shapes and micrometer corners."""
        # Serialize keyframes and resolved per frame shapes in deterministic frame order.
        path.parent.mkdir(parents=True, exist_ok=True)

        def shape_dict(shape: RegionShape, cost: float | None = None) -> dict[str, object]:
            entry: dict[str, object] = {
                "cx_px": shape.cx,
                "cy_px": shape.cy,
                "width_px": shape.width,
                "height_px": shape.height,
                "angle_deg": shape.angle_deg,
                "corners_um": shape.corners_um(self.voxel_x_um, self.voxel_y_um).tolist(),
            }
            # A band is saved by its points in the box axes and its width, both in pixels.
            if shape.band:
                entry["band_px"] = [list(p) for p in shape.band]
                entry["band_width_px"] = shape.band_width
            if cost is not None:
                entry["mismatch_cost"] = cost if math.isfinite(cost) else None
            return entry

        payload = {
            "name": self.name,
            "movie": self.movie,
            "voxel_x_um": self.voxel_x_um,
            "voxel_y_um": self.voxel_y_um,
            "start_frame": self.start_frame,
            "end_frame": self.end_frame,
            "blur_sigma": self.blur_sigma,
            "maximum_angle": self.maximum_angle,
            "keyframes": {str(f): shape_dict(self.keyframes[f]) for f in sorted(self.keyframes)},
            "frames": {
                str(f): shape_dict(self.frames[f], self.costs.get(f, 0.0)) for f in sorted(self.frames)
            },
        }
        path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "Region":
        """Load a saved `Region` JSON file from `path`."""
        # Parse JSON fields back into typed RegionShape dictionaries keyed by integer frame.
        data = json.loads(path.read_text(encoding="utf-8"))

        # A shape saved without a band, such as any shape saved before bands existed, loads as a box.
        def parse_shape(item: dict[str, Any]) -> RegionShape:
            return RegionShape(
                cx=float(item["cx_px"]),
                cy=float(item["cy_px"]),
                width=float(item["width_px"]),
                height=float(item["height_px"]),
                angle_deg=float(item.get("angle_deg", 0.0)),
                band=tuple((float(x), float(y)) for x, y in item.get("band_px", [])),
                band_width=float(item.get("band_width_px", 0.0)),
            )

        keyframes = {int(k): parse_shape(v) for k, v in data["keyframes"].items()}
        frames = {int(k): parse_shape(v) for k, v in data["frames"].items()}
        costs = {
            int(k): (float(v["mismatch_cost"]) if v.get("mismatch_cost") is not None else math.nan)
            for k, v in data["frames"].items()
        }
        return cls(
            name=str(data["name"]),
            movie=str(data["movie"]),
            voxel_x_um=float(data["voxel_x_um"]),
            voxel_y_um=float(data["voxel_y_um"]),
            start_frame=int(data["start_frame"]),
            end_frame=int(data["end_frame"]),
            keyframes=keyframes,
            frames=frames,
            costs=costs,
            blur_sigma=float(data.get("blur_sigma", 0.0)),
            maximum_angle=float(data.get("maximum_angle", 0.0)),
        )


def region_path(movie_path: Path, name: str, position: int, positions: int) -> Path:
    """Return the file of the region `name` drawn on `movie_path` at `position`, counted from 0.

    Regions are saved in the folder `<movie name>_regions` next to the movie. A movie with several `positions` adds
    `_P<position>` to the region name, as DriftCorrect names its other files of one position.
    """
    suffix = f"_P{position}" if positions > 1 else ""
    return movie_path.parent / f"{stem_without_ome(movie_path)}_regions" / f"{name}{suffix}.json"


def region_names(movie_path: Path, positions: int) -> list[str]:
    """Return the names of the regions saved for `movie_path`, in alphabetical order.

    In a movie with several `positions`, a name counts once however many positions it was drawn on.
    """
    names = set()
    for path in region_path(movie_path, "", 0, positions).parent.glob("*.json"):
        stem = path.stem
        # The name is the stem without its `_P<position>` ending.
        if positions > 1:
            stem, _, position = stem.rpartition("_P")
            if not stem or not position.isdigit():
                continue
        names.add(stem)
    return sorted(names)


def load_movie_regions(movie_path: Path, name: str, positions: int, frames: int) -> list[Region]:
    """Load the region `name` of each of the `positions` of `movie_path`, one per position in order.

    Each region must have a shape at every frame from 1 to `frames`. A missing file or frame raises `ValueError`
    that names it, so a run that needs the region stops before it starts.
    """
    regions = []
    for position in range(positions):
        path = region_path(movie_path, name, position, positions)
        if not path.is_file():
            raise ValueError(f"The region {name} has no file {path}. Draw it first.")
        region = Region.load(path)
        missing = [frame for frame in range(1, frames + 1) if frame not in region.frames]
        if missing:
            raise ValueError(f"The region in {path} has no shape at frames {missing[0]}..{missing[-1]}. Track or "
                             "interpolate it over the whole movie.")
        regions.append(region)
    return regions


class RegionTracker:
    """Track a `Region` from its keyframes with the `track-box` command of DriftCorrect.

    It tracks backward from the first keyframe, forward between neighbouring keyframes, and forward after the last
    keyframe. Between two keyframes, the box that tracking reaches at the later keyframe is compared with the box
    pinned there, and the difference is spread linearly over the frames in between, so the boxes agree with both.
    `track-box` reads the movie itself. DriftCorrect has two versions of it that take the same arguments and print the
    same lines. On a Mac, `dc track-box` runs the Swift version. On other systems, `track_box.py` runs the Python
    version on a CUDA GPU when there is one.
    `movie_path` is the movie or projection file that the boxes are drawn on.
    `command` is the program and the arguments that start `track-box`, such as `[dc, "track-box"]` or
    `[python, track_box.py]`, and the movie and the settings are added after them.
    `blur_sigma` sets the Gaussian blur width in pixels before matching. A larger value averages out
    individual nuclei to track the outer tissue outline, and `0.0` tracks raw nuclear texture.
    `maximum_angle` sets the largest turn in degrees tested between adjacent frames. A larger value tracks
    steeper rotations at higher compute cost, and `0.0` restricts matching to pure translation.
    `channel` is the 0 starting channel of the file that is matched, and a nuclear channel works best.
    `position` is the 0 starting position of the file that is matched, for files that hold several.
    """

    def __init__(
        self,
        movie_path: Path,
        command: list[str] | None = None,
        blur_sigma: float = 12.0,
        maximum_angle: float = 10.0,
        channel: int = 0,
        position: int = 0,
        source: object | None = None,
        backend: object | None = None,
        frame_cache: dict[int, object] | None = None,
    ) -> None:
        # Reject negative matching settings before any run starts.
        if blur_sigma < 0:
            raise ValueError(f"blur_sigma cannot be negative, got {blur_sigma}")
        if maximum_angle < 0:
            raise ValueError(f"maximum_angle cannot be negative, got {maximum_angle}")
        self.movie_path = movie_path
        self.command = command
        self.blur_sigma = float(blur_sigma)
        self.maximum_angle = float(maximum_angle)
        self.channel = channel
        self.position = position
        self.source = source
        self.backend = backend
        self.frame_cache = frame_cache

    def _track_run(
        self,
        frame_order: list[int],
        start_shape: RegionShape,
        tick: Callable[[], None],
        shapes: dict[int, RegionShape],
        costs: dict[int, float],
    ) -> None:
        """Run `track-box` along `frame_order` from `start_shape` and write each box into `shapes` and `costs`.

        When `self.command` is `None`, tracking runs in-process through `track_box.track_box`, reusing
        `self.source`, `self.backend`, and `self.frame_cache` so repeated runs skip process startup and
        frame reloading. Otherwise `self.command` is launched as a subprocess and prints one JSON line per
        frame. `tick` is called once for every frame after the first.
        """
        if self.command is None:
            from backend import get_backend
            from track_box import RotatedBox, TrackBoxError, track_box as run_track_box
            from useful_functions import FrameSource

            start_box = RotatedBox(
                start_shape.cx, start_shape.cy, start_shape.width, start_shape.height, start_shape.angle_deg
            )
            band = list(start_shape.band) if start_shape.band else None
            backend = self.backend if self.backend is not None else get_backend(prefer_gpu=True)
            owned_source = self.source is None
            source = FrameSource(self.movie_path) if owned_source else self.source

            def emit(frame: int, found: RotatedBox, cost: float) -> None:
                shapes[frame] = replace(
                    start_shape,
                    cx=float(found.cx),
                    cy=float(found.cy),
                    width=float(found.width),
                    height=float(found.height),
                    angle_deg=float(found.angle),
                )
                costs[frame] = float(cost)
                if frame != frame_order[0]:
                    tick()

            try:
                run_track_box(
                    source,
                    frame_order,
                    start_box,
                    self.channel,
                    self.position,
                    self.maximum_angle,
                    self.blur_sigma,
                    backend,
                    emit,
                    band=band,
                    band_width=start_shape.band_width,
                    frame_cache=self.frame_cache,
                )
            except TrackBoxError as error:
                raise ValueError(f"track-box stopped: {error}") from error
            finally:
                if owned_source:
                    source.close()
            return

        # Pass the frames and the starting box in the units track-box expects, which are the same pixels RegionShape uses.
        box = (start_shape.cx, start_shape.cy, start_shape.width, start_shape.height, start_shape.angle_deg)
        command = [
            *self.command, str(self.movie_path),
            "--frames", ",".join(str(f) for f in frame_order),
            # The values are joined to their option with "=", so a list that starts with a minus sign is not read
            # as another option.
            "--box=" + ",".join(f"{v:.6f}" for v in box),
            "--max-angle", str(self.maximum_angle),
            "--sigma", str(self.blur_sigma),
            "--channel", str(self.channel),
            "--position", str(self.position),
        ]
        # A band makes track-box match the band instead of the whole box.
        if start_shape.band:
            command += [
                "--band=" + ",".join(f"{v:.6f}" for point in start_shape.band for v in point),
                "--band-width", str(start_shape.band_width),
            ]

        # Read each box as its line arrives, and count every frame after the first as one finished step. The band
        # keeps its points in the box axes, so it rides along with the box unchanged.
        with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) as process:
            assert process.stdout is not None and process.stderr is not None
            for line in process.stdout:
                item = json.loads(line)
                frame = int(item["frame"])
                shapes[frame] = replace(
                    start_shape,
                    cx=float(item["cx"]),
                    cy=float(item["cy"]),
                    width=float(item["width"]),
                    height=float(item["height"]),
                    angle_deg=float(item["angle_deg"]),
                )
                costs[frame] = float(item["cost"])
                if frame != frame_order[0]:
                    tick()
            message = process.stderr.read().strip()

        # A failed match or a bad argument ends track-box with an error message, which is passed on.
        if process.returncode != 0:
            raise ValueError(f"track-box stopped: {message}")

    def track(
        self,
        region: Region,
        on_progress: Callable[[int, int], None] | None = None,
    ) -> Region:
        """Track `region` across `[region.start_frame, region.end_frame]` and update `region.frames` and `region.costs`.

        `on_progress` receives `(completed_steps, total_steps)` after each frame comparison when given, and
        `None` disables progress callbacks.

        Each shape is written to `region.frames` as soon as it is found. When a frame fails to match, the shapes found
        before it stay in `region` and the `ValueError` names the failing frame.
        """
        # Collect pinned keyframes falling inside the active frame span.
        pinned_frames = sorted(f for f in region.keyframes if region.start_frame <= f <= region.end_frame)
        if not pinned_frames:
            raise ValueError("Region needs at least one keyframe inside [start_frame, end_frame] to track")

        total_steps = max(1, region.end_frame - region.start_frame)
        done_steps = [0]

        def tick() -> None:
            done_steps[0] += 1
            if on_progress is not None:
                on_progress(min(done_steps[0], total_steps), total_steps)

        # Clear earlier results and record the matching settings so a partial run is saved with the settings
        # that produced it.
        region.frames = {}
        region.costs = {}
        region.blur_sigma = self.blur_sigma
        region.maximum_angle = self.maximum_angle

        # Propagate backward from the earliest keyframe when start_frame precedes it.
        first_keyframe = pinned_frames[0]
        if region.start_frame < first_keyframe:
            backward_order = list(range(first_keyframe, region.start_frame - 1, -1))
            self._track_run(
                backward_order, region.keyframes[first_keyframe], tick, region.frames, region.costs
            )

        # Propagate across each bracketed keyframe pair and distribute any endpoint drift linearly.
        # The raw matched shapes are written first and then replaced by the corrected shapes once the
        # segment reaches the next keyframe.
        for keyframe_a, keyframe_b in zip(pinned_frames[:-1], pinned_frames[1:]):
            forward_order = list(range(keyframe_a, keyframe_b + 1))
            self._track_run(
                forward_order, region.keyframes[keyframe_a], tick, region.frames, region.costs
            )
            end_raw = region.frames[keyframe_b]
            target = region.keyframes[keyframe_b]
            err_cx = target.cx - end_raw.cx
            err_cy = target.cy - end_raw.cy
            err_w = target.width - end_raw.width
            err_h = target.height - end_raw.height
            err_ang = _wrap_angle_deg(target.angle_deg - end_raw.angle_deg)
            span = float(keyframe_b - keyframe_a)

            for f in forward_order:
                fraction = (f - keyframe_a) / span
                raw_shape = region.frames[f]
                region.frames[f] = RegionShape(
                    cx=raw_shape.cx + fraction * err_cx,
                    cy=raw_shape.cy + fraction * err_cy,
                    width=raw_shape.width + fraction * err_w,
                    height=raw_shape.height + fraction * err_h,
                    angle_deg=_wrap_angle_deg(raw_shape.angle_deg + fraction * err_ang),
                    # The band moves from the opening keyframe's band toward the closing keyframe's band in the
                    # box axes, as the box size does.
                    band=blend_band(raw_shape.band, target.band, fraction),
                    band_width=raw_shape.band_width + fraction * (target.band_width - raw_shape.band_width),
                )
            # The closing keyframe is pinned by hand, so its mismatch cost is 0 like the opening keyframe.
            region.costs[keyframe_b] = 0.0

        # Propagate freely forward from the last keyframe to end_frame.
        last_keyframe = pinned_frames[-1]
        if last_keyframe <= region.end_frame:
            tail_order = list(range(last_keyframe, region.end_frame + 1))
            self._track_run(
                tail_order, region.keyframes[last_keyframe], tick, region.frames, region.costs
            )

        return region

