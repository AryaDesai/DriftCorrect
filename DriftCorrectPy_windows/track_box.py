"""track_box.py carries a rotated box along a list of timepoints by image matching.

It is the Python version of `dc track-box` of the Mac version and follows TrackBox in DC.swift. Both take the same
arguments and print the same lines. Each timepoint is projected over z on one channel, blurred when asked, and
matched with the timepoint before it inside the current box, as image_match.py describes. With --band, the matching
uses a band of --band-width pixels around a line instead of the whole box. The line is given in the box's own axes,
so it moves and turns with the box. The box is then carried to
the later timepoint and keeps its size. One JSON line is printed for each timepoint as soon as its box is found, so a
reader sees the progress and keeps the boxes found before a failure.

The GPU is used automatically when CUDA is available, and --cpu forces NumPy and SciPy.

Usage:
    python track_box.py P0_concat.ome.tif --frames 5,6,7,8 --box 120,80,60,40,0
    python track_box.py P0_concat.ome.tif --frames 5,4,3 --box 120,80,60,40,15 --channel 1 --sigma 0
    python track_box.py P0_concat.ome.tif --frames 1,2,3 --box 120,80,60,40,0 --band -25,0,0,10,25,0 --band-width 12
"""

import argparse
from collections.abc import Callable
from dataclasses import dataclass
import json
import math
import sys

import numpy as np

from backend import get_backend
import image_match
from useful_functions import FrameSource


class TrackBoxError(Exception):
    """Raised when a timepoint has no valid match, so the box cannot be carried past it."""


@dataclass(frozen=True)
class RotatedBox:
    """A rotated box in pixels. The centre is counted from the centre of the top left pixel, and a positive angle
    turns the box clockwise on screen, as image_match.py does."""

    cx: float
    cy: float
    width: float
    height: float
    angle: float

    def mask(self, width: int, height: int) -> np.ndarray:
        """Return a boolean `(height, width)` image that is true at the pixels inside the box."""
        # Turn each pixel's offset from the centre into the box's own axes and compare it with the half sides.
        r = math.radians(self.angle)
        co, si = math.cos(r), math.sin(r)
        y, x = np.mgrid[0:height, 0:width]
        dx, dy = x - self.cx, y - self.cy
        along, across = dx * co + dy * si, -dx * si + dy * co
        return (np.abs(along) <= self.width / 2) & (np.abs(across) <= self.height / 2)

    def band_mask(self, points: list[tuple[float, float]], band_width: float, width: int, height: int) -> np.ndarray:
        """Return a boolean `(height, width)` image that is true at the pixels within half of `band_width` of a line
        through `points`. Each point is given in the box's own axes, in pixels from the centre along the box's width
        and along its height, so the line moves and turns with the box."""
        # Place the points in the image by turning them with the box and adding the centre.
        r = math.radians(self.angle)
        co, si = math.cos(r), math.sin(r)
        placed = [(self.cx + x * co - y * si, self.cy + x * si + y * co) for x, y in points]
        reach = band_width / 2
        inside = np.zeros((height, width), dtype=bool)
        # Mark each pixel within half the band width of a segment, as image_match.within_band measures it.
        for (ax, ay), (bx, by) in zip(placed, placed[1:]):
            # Only the pixels around the segment can be inside its part of the band.
            x0, x1 = max(0, math.floor(min(ax, bx) - reach)), min(width - 1, math.ceil(max(ax, bx) + reach))
            y0, y1 = max(0, math.floor(min(ay, by) - reach)), min(height - 1, math.ceil(max(ay, by) + reach))
            if x0 > x1 or y0 > y1:
                continue
            y, x = np.mgrid[y0:y1 + 1, x0:x1 + 1]
            inside[y0:y1 + 1, x0:x1 + 1] |= image_match.within_band([(ax, ay), (bx, by)], band_width, x, y)
        return inside

    def moved(self, step: np.ndarray) -> "RotatedBox":
        """Return the box carried to the later timepoint by `step`, the transform that `image_match.match` returns,
        which moves the later timepoint onto the earlier one. The box keeps its size."""
        # Invert the step so it moves the earlier timepoint onto the later one, and move the centre with it.
        forward = np.linalg.inv(step)
        cx, cy = image_match.apply(forward, self.cx, self.cy)
        # Keep the angle between -180 and 180 degrees, with 180 standing for both ends.
        turned = (self.angle + image_match.angle_of(forward) + 180) % 360 - 180
        return RotatedBox(float(cx), float(cy), self.width, self.height, 180.0 if turned == -180 else turned)


def track_box(source: FrameSource, order: list[int], box: RotatedBox, channel: int, position: int,
              maximum_angle: float, sigma: float, backend: object, emit: Callable[[int, "RotatedBox", float], None],
              band: list[tuple[float, float]] | None = None, band_width: float = 0.0,
              frame_cache: dict[int, image_match.Frame] | None = None) -> None:
    """Carry `box` from the first timepoint of `order` along the rest and call `emit(t, box, cost)` for each one.

    `order` holds the timepoints to visit, counted from 1, and `box` is the box at the first of them.
    `channel` is the channel that is matched, counted from 0.
    `position` is the position of the file that is matched, counted from 0, for files that hold several.
    `maximum_angle` is the largest turn between two neighbouring timepoints that the matching looks for, in
    degrees. A larger value follows steeper turns and takes longer, and 0 only shifts.
    `sigma` is the width in pixels of the Gaussian blur applied to each projection before matching. A larger value
    hides single nuclei so the box follows the outline of the tissue, and 0 makes the box follow the nuclei.
    `backend` is a backend of backend.py, which projects and blurs on the GPU when it is the CUDA backend.
    `band` is a line of at least two points in the box's own axes, in pixels. With it, the matching uses the pixels
    within half of `band_width` of the line instead of the whole box. A larger `band_width` covers more tissue on
    both sides of the line. `None` matches the whole box and ignores `band_width`.
    `frame_cache` maps 1-based timepoints to already prepared frames so repeated runs reuse them without re-reading
    or re-blurring the movie. `None` disables caching.
    The first timepoint is emitted with a cost of 0. A timepoint with no valid match raises `TrackBoxError` after
    the boxes before it have been emitted.
    """
    xp, nd = image_match.modules(backend.is_gpu)

    # Project one timepoint over z, blur it into an outline when asked, and prepare it for matching. The blur adds
    # a small floor so that dark pixels outside the tissue still count as data.
    def prepared(t: int) -> image_match.Frame:
        if frame_cache is not None and t in frame_cache:
            return frame_cache[t]
        image = backend.max_project(source.read_frame(t - 1, position), channel)
        if sigma > 0:
            image = backend.gaussian(image, sigma) + np.float32(1e-3)
        frame = image_match.prepare(image, xp=xp)
        if frame_cache is not None:
            frame_cache[t] = frame
        return frame

    # Match each timepoint with the one before it inside the current box, or inside the band when one is given,
    # then carry the box along.
    current = box
    emit(order[0], current, 0.0)
    previous = prepared(order[0])
    for t in order[1:]:
        following = prepared(t)
        region = (current.mask(previous.width, previous.height) if band is None
                  else current.band_mask(band, band_width, previous.width, previous.height))
        step, cost = image_match.match(previous, following, region, maximum_angle, xp, nd)
        if not math.isfinite(cost):
            raise TrackBoxError(f"No valid match at timepoint {t}. Pin a keyframe at this timepoint.")
        current = current.moved(step)
        emit(t, current, float(cost))
        previous = following


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Carry a rotated box along a list of timepoints by image matching. Prints one JSON line per timepoint.")
    parser.add_argument("movie", help="A TIFF or ND2 movie. The maximum over z of the chosen channel is matched.")
    parser.add_argument("--frames", required=True,
                        help="The timepoints to visit in order, counted from 1 and separated by commas, such as 5,4,3 "
                             "or 1,2,3. The box is given at the first one.")
    parser.add_argument("--box", required=True,
                        help="The box at the first timepoint as centre x, centre y, width, height and clockwise angle "
                             "in degrees, in pixels counted from the centre of the top left pixel.")
    parser.add_argument("--channel", type=int, default=0,
                        help="The channel to match, as an index that starts at 0 (default: 0).")
    parser.add_argument("--position", type=int, default=0,
                        help="The position to match in a file that holds several, as an index that starts at 0 "
                             "(default: 0).")
    parser.add_argument("--max-angle", "--max_angle", dest="max_angle", type=float, default=10.0,
                        help="The largest turn between two neighbouring timepoints that the matching looks for, in "
                             "degrees (default: 10). A larger value follows steeper turns and takes longer. With 0 the "
                             "matching only shifts.")
    parser.add_argument("--sigma", type=float, default=12.0,
                        help="The width in pixels of the Gaussian blur applied to each projection before matching "
                             "(default: 12). A larger value hides single nuclei so the box follows the outline of the "
                             "tissue. With 0 the box follows the nuclei.")
    parser.add_argument("--band",
                        help="A line that the matching follows instead of the whole box, as x, y pairs separated by "
                             "commas, such as -50,0,0,20,50,0. Each point is in pixels from the box centre along the "
                             "box's width and along its height, so the line moves and turns with the box.")
    parser.add_argument("--band-width", "--band_width", dest="band_width", type=float, default=150.0,
                        help="The width in pixels of the band around the --band line that the matching uses "
                             "(default: 150). A larger value covers more tissue on both sides of the line.")
    parser.add_argument("--cpu", action="store_true", help="Use NumPy/SciPy even when CUDA is available.")
    args = parser.parse_args()

    # Read the timepoints and the starting box, and check them as the Mac version does.
    try:
        order = [int(v) for v in args.frames.split(",")]
    except ValueError:
        parser.error("--frames must be whole numbers separated by commas")
    try:
        b = [float(v) for v in args.box.split(",")]
    except ValueError:
        parser.error("--box must be cx,cy,width,height,angle with a positive width and height")
    if len(b) != 5 or b[2] <= 0 or b[3] <= 0:
        parser.error("--box must be cx,cy,width,height,angle with a positive width and height")
    if args.max_angle < 0 or args.sigma < 0:
        parser.error("--max-angle and --sigma must be 0 or more")
    # Read the band line as x, y pairs. Without --band the whole box is matched.
    line = None
    if args.band is not None:
        try:
            v = [float(x) for x in args.band.split(",")]
        except ValueError:
            parser.error("--band must be at least two x, y pairs separated by commas")
        if len(v) < 4 or len(v) % 2:
            parser.error("--band must be at least two x, y pairs separated by commas")
        line = list(zip(v[0::2], v[1::2]))
        if args.band_width <= 0:
            parser.error("--band-width must be positive")
    source = FrameSource(args.movie)
    try:
        if not all(1 <= t <= source.T for t in order):
            parser.error(f"Every timepoint in --frames must be between 1 and {source.T}")
        if not 0 <= args.position < source.P:
            parser.error(f"--position must be between 0 and {source.P - 1}")
        if not 0 <= args.channel < source.C:
            parser.error(f"--channel must be between 0 and {source.C - 1}")

        # Print each box as one JSON line with the same keys and precision as the Mac version.
        def emit(t: int, box: RotatedBox, cost: float) -> None:
            values = {"cx": box.cx, "cy": box.cy, "width": box.width, "height": box.height,
                      "angle_deg": box.angle, "cost": cost}
            print(json.dumps({"frame": t, **{k: float(f"{v:.6f}") for k, v in values.items()}}), flush=True)

        track_box(source, order, RotatedBox(*b), args.channel, args.position, args.max_angle, args.sigma,
                  get_backend(prefer_gpu=not args.cpu), emit, line, args.band_width)
    except TrackBoxError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    finally:
        source.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
