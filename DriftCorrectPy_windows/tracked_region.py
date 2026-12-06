"""Regions drawn as rotated boxes at keyframes of a movie and tracked across its other frames.

A region holds one box per frame. Boxes pinned by hand are keyframes, and the boxes at the other frames are filled
either by linear interpolation between keyframes or by tracking with the `track-box` command, which matches the
image inside the box from one frame to the next. Boxes are in pixels, and the voxel sizes stored with the region turn
them into micrometers. Frames are counted from 1.
"""

from collections.abc import Callable
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import subprocess

import numpy as np

import image_match


def _wrap_angle_deg(angle_deg: float) -> float:
    """Wrap an angle in degrees into the interval from negative 180 to positive 180."""
    # Shift by multiples of 360 degrees until the angle sits near zero.
    wrapped = (angle_deg + 180.0) % 360.0 - 180.0
    return 180.0 if wrapped == -180.0 else wrapped


@dataclass(frozen=True)
class BoxPose:
    """Center, size, and clockwise rotation of a rectangular region in image pixel coordinates.

    `cx` and `cy` give the box center in pixels starting at 0 at the top left pixel center.
    `width` and `height` give the box side lengths in pixels, where larger values cover a wider tissue area
    and values less than or equal to 0 raise `ValueError`.
    `angle_deg` gives the clockwise turn of the box in degrees, where positive values turn the local x axis
    toward the downward y axis and `0.0` keeps an upright rectangle.
    """

    cx: float
    cy: float
    width: float
    height: float
    angle_deg: float = 0.0

    def __post_init__(self) -> None:
        # Reject zero or negative side lengths immediately when constructing a box.
        if self.width <= 0 or self.height <= 0:
            raise ValueError(f"Box width and height must be positive, got ({self.width}, {self.height})")

    @classmethod
    def from_xywh(cls, x: float, y: float, width: float, height: float, angle_deg: float = 0.0) -> "BoxPose":
        """Build a `BoxPose` from top left corner `(x, y)` and dimensions `(width, height)` in pixels."""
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

    def mask(self, image_height: int, image_width: int) -> np.ndarray:
        """Return a boolean `(image_height, image_width)` mask of pixels lying inside this box."""
        # Project pixel offsets onto the rotated box axes and compare against half side lengths.
        yy, xx = np.mgrid[0:image_height, 0:image_width]
        dx = xx - self.cx
        dy = yy - self.cy
        rad = math.radians(self.angle_deg)
        co, si = math.cos(rad), math.sin(rad)
        local_x = dx * co + dy * si
        local_y = -dx * si + dy * co
        return (np.abs(local_x) <= self.width / 2.0) & (np.abs(local_y) <= self.height / 2.0)

    def moved_by_match_step(self, step_curr_to_prev: np.ndarray) -> "BoxPose":
        """Advance this pose by inverting the `image_match` rigid matrix that maps current onto previous."""
        # Invert the step matrix to map the box center and orientation from the earlier frame to the later one.
        forward = np.linalg.inv(step_curr_to_prev)
        nx, ny = image_match.apply(forward, self.cx, self.cy)
        new_angle = _wrap_angle_deg(self.angle_deg + image_match.angle_of(forward))
        return BoxPose(cx=float(nx), cy=float(ny), width=self.width, height=self.height, angle_deg=new_angle)


def interpolate_poses(pose_a: BoxPose, pose_b: BoxPose, fraction: float) -> BoxPose:
    """Linearly interpolate center, size, and shortest angle path between `pose_a` and `pose_b`.

    `fraction` gives the weight on `pose_b`. `0.0` returns `pose_a`, `1.0` returns `pose_b`, and values in
    between blend smoothly across the interval.
    """
    # Unwrap the angular difference onto [-180, 180] so interpolation takes the shorter turn.
    delta_angle = _wrap_angle_deg(pose_b.angle_deg - pose_a.angle_deg)
    return BoxPose(
        cx=pose_a.cx + fraction * (pose_b.cx - pose_a.cx),
        cy=pose_a.cy + fraction * (pose_b.cy - pose_a.cy),
        width=pose_a.width + fraction * (pose_b.width - pose_a.width),
        height=pose_a.height + fraction * (pose_b.height - pose_a.height),
        angle_deg=_wrap_angle_deg(pose_a.angle_deg + fraction * delta_angle),
    )


@dataclass
class TrackedRoi:
    """Named region tracked across a frame span `[start_frame, end_frame]` of one movie part.

    Frames are counted from 1. Multiple `TrackedRoi` files can be saved for one movie part under distinct `name`
    labels.
    """

    name: str
    part_id: str
    voxel_x_um: float
    voxel_y_um: float
    start_frame: int
    end_frame: int
    keyframes: dict[int, BoxPose] = field(default_factory=dict)
    frames: dict[int, BoxPose] = field(default_factory=dict)
    costs: dict[int, float] = field(default_factory=dict)
    silhouette_sigma: float = 0.0
    maximum_angle: float = 0.0

    def __post_init__(self) -> None:
        # Check valid frame bounds and positive physical pixel spacing.
        if self.start_frame < 1 or self.end_frame < self.start_frame:
            raise ValueError(f"Invalid frame span {self.start_frame}..{self.end_frame}")
        if self.voxel_x_um <= 0 or self.voxel_y_um <= 0:
            raise ValueError(f"Voxel sizes must be positive, got ({self.voxel_x_um}, {self.voxel_y_um})")

    def set_keyframe(self, part_frame: int, pose: BoxPose) -> None:
        """Pin `pose` as a manual keyframe at 1 starting `part_frame` and expand the span if needed."""
        # Update the active span when a keyframe is placed outside the current start or end frame.
        if part_frame < 1:
            raise ValueError(f"part_frame must be at least 1, got {part_frame}")
        self.start_frame = min(self.start_frame, part_frame)
        self.end_frame = max(self.end_frame, part_frame)
        self.keyframes[part_frame] = pose
        self.frames[part_frame] = pose
        self.costs[part_frame] = 0.0

    def remove_keyframe(self, part_frame: int) -> None:
        """Unpin the manual keyframe at `part_frame` while leaving resolved frame boxes intact."""
        # Drop the keyframe entry if one exists at that frame.
        self.keyframes.pop(part_frame, None)

    def interpolate_keyframes(self) -> None:
        """Fill `self.frames` across `[start_frame, end_frame]` by linear interpolation between keyframes."""
        # Require at least one pinned keyframe to anchor the interpolation.
        active_kfs = sorted(f for f in self.keyframes if self.start_frame <= f <= self.end_frame)
        if not active_kfs:
            raise ValueError("Cannot interpolate without at least one keyframe inside [start_frame, end_frame]")

        new_frames: dict[int, BoxPose] = {}
        new_costs: dict[int, float] = {}

        # Clamp frames before the earliest keyframe and after the latest keyframe to the nearest keyframe pose.
        first_kf, last_kf = active_kfs[0], active_kfs[-1]
        for f in range(self.start_frame, first_kf):
            new_frames[f] = self.keyframes[first_kf]
            new_costs[f] = 0.0
        for f in range(last_kf, self.end_frame + 1):
            new_frames[f] = self.keyframes[last_kf]
            new_costs[f] = 0.0

        # Interpolate smoothly across each pair of neighbouring keyframes.
        for kf_a, kf_b in zip(active_kfs[:-1], active_kfs[1:]):
            pose_a, pose_b = self.keyframes[kf_a], self.keyframes[kf_b]
            span = float(kf_b - kf_a)
            for f in range(kf_a, kf_b + 1):
                new_frames[f] = interpolate_poses(pose_a, pose_b, (f - kf_a) / span)
                new_costs[f] = 0.0

        self.frames = new_frames
        self.costs = new_costs

    def save(self, path: Path) -> None:
        """Write this `TrackedRoi` to `path` as JSON with both pixel poses and micrometer corners."""
        # Serialize keyframes and resolved per frame poses in deterministic frame order.
        path.parent.mkdir(parents=True, exist_ok=True)

        def pose_dict(pose: BoxPose, cost: float | None = None) -> dict[str, object]:
            entry: dict[str, object] = {
                "cx_px": pose.cx,
                "cy_px": pose.cy,
                "width_px": pose.width,
                "height_px": pose.height,
                "angle_deg": pose.angle_deg,
                "corners_um": pose.corners_um(self.voxel_x_um, self.voxel_y_um).tolist(),
            }
            if cost is not None:
                entry["mismatch_cost"] = cost if math.isfinite(cost) else None
            return entry

        payload = {
            "name": self.name,
            "part_id": self.part_id,
            "voxel_x_um": self.voxel_x_um,
            "voxel_y_um": self.voxel_y_um,
            "start_frame": self.start_frame,
            "end_frame": self.end_frame,
            "silhouette_sigma": self.silhouette_sigma,
            "maximum_angle": self.maximum_angle,
            "keyframes": {str(f): pose_dict(self.keyframes[f]) for f in sorted(self.keyframes)},
            "frames": {
                str(f): pose_dict(self.frames[f], self.costs.get(f, 0.0)) for f in sorted(self.frames)
            },
        }
        path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "TrackedRoi":
        """Load a saved `TrackedRoi` JSON file from `path`."""
        # Parse JSON fields back into typed BoxPose dictionaries keyed by integer part_frame.
        data = json.loads(path.read_text(encoding="utf-8"))

        def parse_pose(item: dict[str, float]) -> BoxPose:
            return BoxPose(
                cx=float(item["cx_px"]),
                cy=float(item["cy_px"]),
                width=float(item["width_px"]),
                height=float(item["height_px"]),
                angle_deg=float(item.get("angle_deg", 0.0)),
            )

        keyframes = {int(k): parse_pose(v) for k, v in data["keyframes"].items()}
        frames = {int(k): parse_pose(v) for k, v in data["frames"].items()}
        costs = {
            int(k): (float(v["mismatch_cost"]) if v.get("mismatch_cost") is not None else math.nan)
            for k, v in data["frames"].items()
        }
        return cls(
            name=str(data["name"]),
            part_id=str(data["part_id"]),
            voxel_x_um=float(data["voxel_x_um"]),
            voxel_y_um=float(data["voxel_y_um"]),
            start_frame=int(data["start_frame"]),
            end_frame=int(data["end_frame"]),
            keyframes=keyframes,
            frames=frames,
            costs=costs,
            silhouette_sigma=float(data.get("silhouette_sigma", 0.0)),
            maximum_angle=float(data.get("maximum_angle", 0.0)),
        )


class TrackBoxRoiTracker:
    """Track a `TrackedRoi` from its keyframes with the `track-box` command of DriftCorrect.

    It tracks backward from the first keyframe, forward between neighbouring keyframes, and forward after the last
    keyframe. Between two keyframes, the box that tracking reaches at the later keyframe is compared with the box
    pinned there, and the difference is spread linearly over the frames in between, so the boxes agree with both.
    `track-box` reads the movie itself. DriftCorrect has two versions of it that take the same arguments and print the
    same lines. On a Mac, `dc track-box` runs the Swift version. On other systems, `track_box.py` runs the Python
    version on a CUDA GPU when there is one.
    `movie_path` is the movie or projection file that the boxes are drawn on.
    `command` is the program and the arguments that start `track-box`, such as `[dc, "track-box"]` or
    `[python, track_box.py]`, and the movie and the settings are added after them.
    `silhouette_sigma` sets the Gaussian blur width in pixels before matching. A larger value averages out
    individual nuclei to track the outer tissue outline, and `0.0` tracks raw nuclear texture.
    `maximum_angle` sets the largest turn in degrees tested between adjacent frames. A larger value tracks
    steeper rotations at higher compute cost, and `0.0` restricts matching to pure translation.
    `channel` is the 0 starting channel of the file that is matched, and a nuclear channel works best.
    """

    def __init__(
        self,
        movie_path: Path,
        command: list[str],
        silhouette_sigma: float = 12.0,
        maximum_angle: float = 10.0,
        channel: int = 0,
    ) -> None:
        # Reject negative matching settings before any run starts.
        if silhouette_sigma < 0:
            raise ValueError(f"silhouette_sigma cannot be negative, got {silhouette_sigma}")
        if maximum_angle < 0:
            raise ValueError(f"maximum_angle cannot be negative, got {maximum_angle}")
        self.movie_path = movie_path
        self.command = command
        self.silhouette_sigma = float(silhouette_sigma)
        self.maximum_angle = float(maximum_angle)
        self.channel = channel

    def _propagate_segment(
        self,
        frames_seq: list[int],
        start_pose: BoxPose,
        tick: Callable[[], None],
        poses: dict[int, BoxPose],
        costs: dict[int, float],
    ) -> None:
        """Run `track-box` along `frames_seq` from `start_pose` and write each box into `poses` and `costs`.

        `track-box` prints one JSON line per frame as soon as the box there is found, so the boxes before a frame that
        fails to match remain in both dictionaries when the error is raised. `tick` is called once for every frame
        after the first.
        """
        # Pass the frames and the starting box in the units track-box expects, which are the same pixels BoxPose uses.
        box = (start_pose.cx, start_pose.cy, start_pose.width, start_pose.height, start_pose.angle_deg)
        command = [
            *self.command, str(self.movie_path),
            "--frames", ",".join(str(f) for f in frames_seq),
            "--box", ",".join(f"{v:.6f}" for v in box),
            "--max-angle", str(self.maximum_angle),
            "--sigma", str(self.silhouette_sigma),
            "--channel", str(self.channel),
        ]

        # Read each box as its line arrives, and count every frame after the first as one finished step.
        with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) as process:
            assert process.stdout is not None and process.stderr is not None
            for line in process.stdout:
                item = json.loads(line)
                frame = int(item["frame"])
                poses[frame] = BoxPose(
                    cx=float(item["cx"]),
                    cy=float(item["cy"]),
                    width=float(item["width"]),
                    height=float(item["height"]),
                    angle_deg=float(item["angle_deg"]),
                )
                costs[frame] = float(item["cost"])
                if frame != frames_seq[0]:
                    tick()
            message = process.stderr.read().strip()

        # A failed match or a bad argument ends track-box with an error message, which is passed on.
        if process.returncode != 0:
            raise ValueError(f"track-box stopped: {message}")

    def track(
        self,
        roi: TrackedRoi,
        on_progress: Callable[[int, int], None] | None = None,
    ) -> TrackedRoi:
        """Track `roi` across `[roi.start_frame, roi.end_frame]` and update `roi.frames` and `roi.costs`.

        `on_progress` receives `(completed_steps, total_steps)` after each frame comparison when given, and
        `None` disables progress callbacks.

        Each pose is written to `roi.frames` as soon as it is found. When a frame fails to match, the poses found
        before it stay in `roi` and the `ValueError` names the failing frame.
        """
        # Collect pinned keyframes falling inside the active frame span.
        active_kfs = sorted(f for f in roi.keyframes if roi.start_frame <= f <= roi.end_frame)
        if not active_kfs:
            raise ValueError("TrackedRoi needs at least one keyframe inside [start_frame, end_frame] to track")

        total_steps = max(1, roi.end_frame - roi.start_frame)
        done_steps = [0]

        def tick() -> None:
            done_steps[0] += 1
            if on_progress is not None:
                on_progress(min(done_steps[0], total_steps), total_steps)

        # Clear earlier results and record the matching settings so a partial run is saved with the settings
        # that produced it.
        roi.frames = {}
        roi.costs = {}
        roi.silhouette_sigma = self.silhouette_sigma
        roi.maximum_angle = self.maximum_angle

        # Propagate backward from the earliest keyframe when start_frame precedes it.
        first_kf = active_kfs[0]
        if roi.start_frame < first_kf:
            backward_seq = list(range(first_kf, roi.start_frame - 1, -1))
            self._propagate_segment(
                backward_seq, roi.keyframes[first_kf], tick, roi.frames, roi.costs
            )

        # Propagate across each bracketed keyframe pair and distribute any endpoint drift linearly.
        # The raw matched poses are written first and then replaced by the corrected poses once the
        # segment reaches the next keyframe.
        for kf_a, kf_b in zip(active_kfs[:-1], active_kfs[1:]):
            forward_seq = list(range(kf_a, kf_b + 1))
            self._propagate_segment(
                forward_seq, roi.keyframes[kf_a], tick, roi.frames, roi.costs
            )
            end_raw = roi.frames[kf_b]
            target = roi.keyframes[kf_b]
            err_cx = target.cx - end_raw.cx
            err_cy = target.cy - end_raw.cy
            err_w = target.width - end_raw.width
            err_h = target.height - end_raw.height
            err_ang = _wrap_angle_deg(target.angle_deg - end_raw.angle_deg)
            span = float(kf_b - kf_a)

            for f in forward_seq:
                frac = (f - kf_a) / span
                raw_p = roi.frames[f]
                roi.frames[f] = BoxPose(
                    cx=raw_p.cx + frac * err_cx,
                    cy=raw_p.cy + frac * err_cy,
                    width=raw_p.width + frac * err_w,
                    height=raw_p.height + frac * err_h,
                    angle_deg=_wrap_angle_deg(raw_p.angle_deg + frac * err_ang),
                )
            # The closing keyframe is pinned by hand, so its mismatch cost is 0 like the opening keyframe.
            roi.costs[kf_b] = 0.0

        # Propagate freely forward from the last keyframe to end_frame.
        last_kf = active_kfs[-1]
        if last_kf <= roi.end_frame:
            tail_seq = list(range(last_kf, roi.end_frame + 1))
            self._propagate_segment(
                tail_seq, roi.keyframes[last_kf], tick, roi.frames, roi.costs
            )

        return roi

