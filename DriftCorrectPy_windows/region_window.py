"""region_window.py draws a region on a movie, pins it at keyframes and tracks it across the other frames.

The window opens a TIFF or ND2 movie and shows the maximum projection over z of each frame. A dropdown, or C, chooses
one channel or all channels together, each in the color its file stores. Frames are numbered from 1. Reading frames
runs on one worker thread, so the window stays responsive. In a file with several positions, a dropdown chooses the
position, and each position has its own regions.

A region is a box or a band, which is a line of points with a width. A dropdown chooses the shape. Clicks place a
band's points, and a double click or Return finishes it. Drawing, moving, resizing or turning the box, or moving a
band, one of its points or its width, at a frame pins a keyframe there. Every keyframe of a band has the same number
of points. The region at the other frames comes from one of two methods. By default, every keyframe change tracks
the region over the whole movie with `RegionTracker`, which runs DriftCorrect's `track-box` command with the blur
width set in the bottom bar. On a Mac that is the compiled `dc` tool, and on other systems it is `track_box.py`. Each
later keyframe corrects the tracked regions, which are shifted gradually between neighbouring keyframes so they
agree with both. With `--interpolate`, every keyframe change instead interpolates the regions linearly between
neighbouring keyframes and holds the first and last keyframe regions before and after them. A pinned region is drawn
solid yellow, a region at any other frame dashed cyan, a band as a see-through strip of the same colors, and the
slider marks every keyframe with a short yellow tick.

Every change is saved at once to `<movie name>_regions/<region name>.json` next to the movie, with `_P<position>`
before `.json` in a file with several positions. A dropdown lists the regions saved for the movie and makes new ones.
The voxel size comes from the movie. A movie without one gets a pixel size field in the bar, which starts at 1 µm.
Press H for the list of keys.

Usage:
    python region_window.py [movie] --channel CHANNEL [--name NAME] [--interpolate] [--dc DC]
"""

from concurrent.futures import ThreadPoolExecutor
import copy
from dataclasses import replace
import math
from pathlib import Path
import argparse
import sys

import numpy as np
from PyQt6.QtCore import QPointF, Qt, pyqtSignal
from PyQt6.QtGui import (
    QCloseEvent, QColor, QImage, QKeySequence, QMouseEvent, QPainter, QPainterPath, QPaintEvent, QPen, QPixmap,
    QPolygonF, QResizeEvent, QShortcut, QWheelEvent,
)
from PyQt6.QtWidgets import (
    QApplication, QComboBox, QDoubleSpinBox, QFileDialog, QGraphicsPathItem, QGraphicsPixmapItem, QGraphicsPolygonItem,
    QGraphicsScene, QGraphicsView, QHBoxLayout, QInputDialog, QLabel, QMessageBox, QPushButton, QSlider, QStyle,
    QStyleFactory, QStyleOptionSlider, QVBoxLayout, QWidget,
)

from backend import get_backend
from common_gui import Relay, line_edit
from export_gui import MOVIE_FILTER
from find_threshold import ProjectionSource
from useful_functions import FrameSource, auto_contrast, stem_without_ome
from tracked_region import RegionShape, RegionTracker, Region, _wrap_angle_deg, region_names, region_path


# Name of the region a movie starts with when it has no saved regions and no name is given.
DEFAULT_REGION_NAME = "region"

# Pixel size in µm used for a movie that does not store one, until another is typed into the bar.
DEFAULT_PIXEL_SIZE_UM = 1.0

# The command that tracks the region. On a Mac it is the dc tool of the Mac version, built with
# `swift build -c release --product dc` in DriftCorrect_mac. On other systems None runs track_box.py
# in-process on the tracking thread with cached GPU frames, avoiding repeated process startup and file reads.
HERE = Path(__file__).resolve().parent
if sys.platform == "darwin":
    TRACK_BOX_COMMAND: list[str] | None = [str(HERE.parent / "DriftCorrect_mac" / ".build" / "release" / "dc"), "track-box"]
else:
    TRACK_BOX_COMMAND = None

# Pixels a box moves for one press of Shift + arrow, and for Ctrl+Shift + arrow.
NUDGE_PX = 1.0
NUDGE_FAST_PX = 10.0

# Degrees a box turns for one press of [ or ].
TURN_DEG = 1.0

# Pixels added to or removed from each side of a box, or of a band's width, for one press of = or -.
GROW_PX = 5.0

# Width in pixels of a newly drawn band. A larger value covers more tissue on both sides of the band's line. A band
# drawn at a frame that already has a band takes that band's width instead.
BAND_WIDTH_PX = 150.0

# Width in pixels of the Gaussian blur applied to each projection before tracking, when the window opens. A larger
# value hides single nuclei so the region follows the outline of the tissue, and 0 makes it follow the nuclei. The
# field in the bottom bar changes it, and a region saved after tracking reopens with the blur it was tracked with.
BLUR_SIGMA_PX = 12.0

# Distance in screen pixels from a box corner, or from a band point, within which a drag resizes the box or moves
# that point instead of moving the whole region.
HANDLE_SCREEN_PX = 10.0

# Percentile of the projection's pixel values that is shown at full brightness. Brighter pixels are clipped.
# A larger value clips fewer pixels and shows the image with lower contrast, and 100 shows the brightest pixel
# at full brightness.
CONTRAST_PERCENTILE = 99.8


class KeyframeSlider(QSlider):
    """Horizontal slider that draws a short tick below the groove at each marked value."""

    def __init__(self) -> None:
        super().__init__(Qt.Orientation.Horizontal)
        self._marks: list[int] = []

    def set_marks(self, values: list[int]) -> None:
        """Mark `values` with ticks. An empty list removes every tick."""
        self._marks = sorted(values)
        self.update()

    def paintEvent(self, event: QPaintEvent | None) -> None:
        # Draw the normal slider first, then a tick where the handle center sits at each marked value.
        super().paintEvent(event)
        if not self._marks:
            return
        option = QStyleOptionSlider()
        self.initStyleOption(option)
        style = self.style()
        assert style is not None
        groove = style.subControlRect(QStyle.ComplexControl.CC_Slider, option, QStyle.SubControl.SC_SliderGroove, self)
        handle = style.subControlRect(QStyle.ComplexControl.CC_Slider, option, QStyle.SubControl.SC_SliderHandle, self)
        span = groove.width() - handle.width()
        painter = QPainter(self)
        painter.setPen(QPen(QColor("yellow"), 2))
        for value in self._marks:
            offset = QStyle.sliderPositionFromValue(self.minimum(), self.maximum(), value, span)
            x = groove.left() + handle.width() // 2 + offset
            painter.drawLine(x, self.height() - 5, x, self.height() - 1)
        painter.end()


class ImageView(QGraphicsView):
    """Shows one color image fitted to the view with one editable region drawn over it, a rotated box or a band.

    For a box, a drag on empty image draws a new upright box, a drag inside the box moves it, and a drag near a
    corner resizes it while the opposite corner stays fixed. For a band, clicks on empty image place the points of a
    new band's line and a double click or `finish_band` ends it. A drag near a point moves that point, and a drag
    inside the band moves the whole band. The finished region is sent through `shape_edited`. The scroll wheel sends
    whole frame steps through `frame_steps`, positive toward later frames.
    """

    shape_edited = pyqtSignal(object, arguments=["shape"])
    frame_steps = pyqtSignal(int, arguments=["steps"])

    def __init__(self) -> None:
        super().__init__()
        # Put the pixmap at the scene origin so one scene unit is one image pixel. RegionShape counts from the center
        # of the top left pixel, so the box outline sits half a pixel further in.
        self._scene = QGraphicsScene(self)
        self._pixmap_item = QGraphicsPixmapItem()
        self._box_item = QGraphicsPolygonItem()
        self._box_item.setPos(0.5, 0.5)
        self._box_item.setVisible(False)
        # A band is drawn as a see-through strip as wide as the band, with its line on top.
        self._band_item = QGraphicsPathItem()
        self._line_item = QGraphicsPathItem()
        for item in (self._band_item, self._line_item):
            item.setPos(0.5, 0.5)
            item.setVisible(False)
        self._scene.addItem(self._pixmap_item)
        for item in (self._box_item, self._band_item, self._line_item):
            self._scene.addItem(item)
        self.setScene(self._scene)

        # Draw on black without scroll bars, and never take keyboard focus so the frame keys reach the slider.
        # Mouse tracking lets the cursor change shape over the box before any button is pressed.
        self.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setBackgroundBrush(Qt.GlobalColor.black)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        viewport = self.viewport()
        assert viewport is not None
        viewport.setMouseTracking(True)

        # The region shown at the current frame, and the state of a drag while a mouse button is held.
        # `_drag_mode` is "draw", "move", "resize" or "point" during a drag and empty otherwise.
        # `_kind` is "box" or "band" and says which shape a drag on empty image starts.
        # `_draft` holds the points of a band being placed, in image pixels, and is empty otherwise.
        self._shape: RegionShape | None = None
        self._pinned = False
        self._kind = "box"
        self._draft: list[np.ndarray] = []
        self._drag_mode = ""
        self._drag_start = np.zeros(2)
        self._drag_shape: RegionShape | None = None
        self._fixed_corner = np.zeros(2)
        self._point_index = -1
        self._wheel_delta = 0

    def set_image(self, rgb: np.ndarray) -> None:
        """Show a `(Y, X, 3)` uint8 red, green and blue image and fit it to the view."""
        # QImage only borrows the array memory, so copy it into an image that Qt owns.
        rgb = np.ascontiguousarray(rgb)
        height, width, _ = rgb.shape
        image = QImage(rgb.tobytes(), width, height, 3 * width, QImage.Format.Format_RGB888).copy()
        self._pixmap_item.setPixmap(QPixmap.fromImage(image))
        self._scene.setSceneRect(self._pixmap_item.boundingRect())
        self._fit()

    def set_shape(self, shape: RegionShape | None, pinned: bool) -> None:
        """Show `shape` solid when `pinned` is true and dashed otherwise. `None` hides the region. A band being
        placed stays on screen until it is finished or cancelled."""
        self._shape = shape
        self._pinned = pinned
        if not self._draft:
            self._draw_shape(shape, pinned)

    def set_kind(self, kind: str) -> None:
        """Make a drag on empty image start a new "box" or a new "band", and drop a band being placed."""
        self._kind = kind
        self.cancel_band()

    def finish_band(self) -> None:
        """End the band being placed and send it through `shape_edited`. A band needs at least two points, and one
        with fewer is dropped."""
        points = np.array(self._draft)
        self._draft = []
        if len(points) < 2:
            self._draw_shape(self._shape, self._pinned)
            return
        # The band keeps the width of the band shown at this frame, or takes the width of a new band.
        width = self._shape.band_width if self._shape is not None and self._shape.band else BAND_WIDTH_PX
        # The upright box around the points, grown by the band width, carries the band. Its center is where the
        # band turns and what tracking moves, and the points are stored relative to it.
        low, high = points.min(axis=0), points.max(axis=0)
        center = (low + high) / 2.0
        size = high - low + width
        local = points - center
        self.shape_edited.emit(RegionShape(
            cx=float(center[0]), cy=float(center[1]), width=float(size[0]), height=float(size[1]),
            band=tuple((float(x), float(y)) for x, y in local), band_width=width,
        ))

    def cancel_band(self) -> None:
        """Drop the band being placed and show the region of the current frame again."""
        self._draft = []
        self._draw_shape(self._shape, self._pinned)

    def _pen(self, pinned: bool) -> QPen:
        # Draw a pinned region solid yellow and any other region dashed cyan, with a line that keeps its screen width
        # at any zoom.
        pen = QPen(QColor("yellow") if pinned else QColor("cyan"))
        pen.setCosmetic(True)
        pen.setWidthF(2.0 if pinned else 1.5)
        if not pinned:
            pen.setStyle(Qt.PenStyle.DashLine)
        return pen

    def _draw_shape(self, shape: RegionShape | None, pinned: bool) -> None:
        # Hide everything when there is no region, draw the band when the region has one, and the box otherwise.
        self._box_item.setVisible(False)
        self._band_item.setVisible(False)
        self._line_item.setVisible(False)
        if shape is None:
            return
        if shape.band:
            self._draw_band(shape.band_px(), shape.band_width, pinned)
            return
        # Outline the four corners of the box.
        self._box_item.setPen(self._pen(pinned))
        self._box_item.setPolygon(QPolygonF([QPointF(float(x), float(y)) for x, y in shape.corners_px()]))
        self._box_item.setVisible(True)

    def _draw_band(self, points: np.ndarray, width: float, pinned: bool) -> None:
        # Stroke the line once with a pen as wide as the band, in image pixels, with round ends and corners. That
        # strip covers exactly the pixels within half the band width of the line, which are the band's pixels.
        path = QPainterPath(QPointF(float(points[0][0]), float(points[0][1])))
        for x, y in points[1:]:
            path.lineTo(QPointF(float(x), float(y)))
        strip = QColor("yellow") if pinned else QColor("cyan")
        strip.setAlpha(60)
        pen = QPen(strip)
        pen.setWidthF(width)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        self._band_item.setPen(pen)
        self._band_item.setPath(path)
        self._line_item.setPen(self._pen(pinned))
        self._line_item.setPath(path)
        self._band_item.setVisible(True)
        self._line_item.setVisible(True)

    def _draw_draft(self, mouse: np.ndarray) -> None:
        # Show the band being placed as pinned, through its points and on to the mouse, with the width it will get.
        width = self._shape.band_width if self._shape is not None and self._shape.band else BAND_WIDTH_PX
        self._box_item.setVisible(False)
        self._draw_band(np.array([*self._draft, mouse]), width, pinned=True)

    def _pixel_at(self, event: QMouseEvent) -> np.ndarray:
        # Convert the mouse position to RegionShape pixel coordinates counted from the top left pixel center.
        point = self.mapToScene(event.position().toPoint())
        return np.array([point.x() - 0.5, point.y() - 0.5])

    def _hit(self, point: np.ndarray) -> str:
        # Decide what a drag starting at `point` does. A corner or band point within the handle distance wins over
        # the inside.
        if self._shape is None:
            return "draw"
        if self._shape.band:
            points = self._shape.band_px()
            distances = np.linalg.norm(points - point, axis=1)
            self._point_index = int(np.argmin(distances))
            if distances[self._point_index] <= HANDLE_SCREEN_PX / self.transform().m11():
                return "point"
            return "move" if bool(self._shape.contains(np.array(point[0]), np.array(point[1]))) else "draw"
        corners = self._shape.corners_px()
        distances = np.linalg.norm(corners - point, axis=1)
        nearest = int(np.argmin(distances))
        if distances[nearest] <= HANDLE_SCREEN_PX / self.transform().m11():
            self._fixed_corner = corners[(nearest + 2) % 4]
            return "resize"
        # Rotate the offset from the center into the box axes and compare it with the half sides.
        rad = math.radians(self._shape.angle_deg)
        dx, dy = point[0] - self._shape.cx, point[1] - self._shape.cy
        local_x = dx * math.cos(rad) + dy * math.sin(rad)
        local_y = -dx * math.sin(rad) + dy * math.cos(rad)
        if abs(local_x) <= self._shape.width / 2.0 and abs(local_y) <= self._shape.height / 2.0:
            return "move"
        return "draw"

    def mousePressEvent(self, event: QMouseEvent | None) -> None:
        # Start a drag with the left button once an image is shown.
        if event is None or event.button() != Qt.MouseButton.LeftButton or self._pixmap_item.pixmap().isNull():
            return
        self._drag_start = self._pixel_at(event)
        # While a band is being placed, every click adds a point.
        if self._draft:
            self._draft.append(self._drag_start)
            self._draw_draft(self._drag_start)
            return
        self._drag_mode = self._hit(self._drag_start)
        # In band mode, a click on empty image starts a new band at that point instead of a drag.
        if self._kind == "band" and self._drag_mode == "draw":
            self._drag_mode = ""
            self._draft = [self._drag_start]
            self._draw_draft(self._drag_start)
            return
        self._drag_shape = self._shape

    def mouseDoubleClickEvent(self, event: QMouseEvent | None) -> None:
        # A double click ends a band being placed. Its first click already added the last point.
        if event is not None and event.button() == Qt.MouseButton.LeftButton and self._draft:
            self.finish_band()

    def mouseMoveEvent(self, event: QMouseEvent | None) -> None:
        if event is None:
            return
        point = self._pixel_at(event)

        # While a band is being placed, its last segment follows the mouse.
        if self._draft:
            self._draw_draft(point)
            return

        # Without a drag, only show what a drag starting here would do.
        if not self._drag_mode:
            cursors = {
                "draw": Qt.CursorShape.CrossCursor,
                "move": Qt.CursorShape.SizeAllCursor,
                "resize": Qt.CursorShape.SizeFDiagCursor,
                "point": Qt.CursorShape.PointingHandCursor,
            }
            viewport = self.viewport()
            assert viewport is not None
            viewport.setCursor(cursors[self._hit(point)])
            return

        # A new box spans the rectangle between the press point and the mouse, once it is at least 1 px wide.
        if self._drag_mode == "draw":
            low = np.minimum(self._drag_start, point)
            size = np.abs(point - self._drag_start)
            self._drag_shape = None
            if size[0] >= 1.0 and size[1] >= 1.0:
                self._drag_shape = RegionShape.from_xywh(float(low[0]), float(low[1]), float(size[0]), float(size[1]))

        # A moved box keeps its size and angle and follows the mouse offset since the press.
        elif self._drag_mode == "move" and self._shape is not None:
            offset = point - self._drag_start
            self._drag_shape = replace(self._shape, cx=self._shape.cx + float(offset[0]), cy=self._shape.cy + float(offset[1]))

        # A resized box keeps its angle and the corner opposite the dragged one. The mouse offset from that corner
        # is measured along the box axes to give the new sides, which are at least 1 px long.
        elif self._drag_mode == "resize" and self._shape is not None:
            rad = math.radians(self._shape.angle_deg)
            axis_x = np.array([math.cos(rad), math.sin(rad)])
            axis_y = np.array([-math.sin(rad), math.cos(rad)])
            offset = point - self._fixed_corner
            along_x, along_y = float(offset @ axis_x), float(offset @ axis_y)
            width, height = max(abs(along_x), 1.0), max(abs(along_y), 1.0)
            center = (
                self._fixed_corner
                + math.copysign(width / 2.0, along_x) * axis_x
                + math.copysign(height / 2.0, along_y) * axis_y
            )
            self._drag_shape = replace(self._shape, cx=float(center[0]), cy=float(center[1]), width=width, height=height)

        # A dragged band point follows the mouse. Its offset from the box center is turned into the box axes, where
        # the band's points are stored, and the box itself stays where it is.
        elif self._drag_mode == "point" and self._shape is not None:
            rad = math.radians(self._shape.angle_deg)
            dx, dy = float(point[0]) - self._shape.cx, float(point[1]) - self._shape.cy
            band = list(self._shape.band)
            band[self._point_index] = (dx * math.cos(rad) + dy * math.sin(rad), -dx * math.sin(rad) + dy * math.cos(rad))
            self._drag_shape = replace(self._shape, band=tuple(band))

        # Preview the dragged region as pinned, since releasing the button pins it.
        self._draw_shape(self._drag_shape if self._drag_shape is not None else self._shape, self._drag_shape is not None)

    def mouseReleaseEvent(self, event: QMouseEvent | None) -> None:
        # Send the finished box when the drag changed it, otherwise put back the box that was shown.
        if event is None or event.button() != Qt.MouseButton.LeftButton or not self._drag_mode:
            return
        self._drag_mode = ""
        if self._drag_shape is not None and self._drag_shape != self._shape:
            self.shape_edited.emit(self._drag_shape)
        else:
            self._draw_shape(self._shape, self._pinned)

    def wheelEvent(self, event: QWheelEvent | None) -> None:
        # Collect wheel movement and send one frame step per notch of 120 units. Scrolling down goes forward.
        if event is None:
            return
        self._wheel_delta += event.angleDelta().y()
        steps = int(self._wheel_delta / 120)
        if steps:
            self._wheel_delta -= steps * 120
            self.frame_steps.emit(-steps)

    def resizeEvent(self, event: QResizeEvent | None) -> None:
        # Refit the image whenever the window changes size.
        super().resizeEvent(event)
        self._fit()

    def _fit(self) -> None:
        # Scale the whole image into the view while keeping its aspect ratio.
        if not self._pixmap_item.pixmap().isNull():
            self.fitInView(self._pixmap_item, Qt.AspectRatioMode.KeepAspectRatio)


def _native(sequence: str) -> str:
    """Return a key sequence written the way this system labels its keys, such as ⌘J on a Mac."""
    return QKeySequence(sequence).toString(QKeySequence.SequenceFormat.NativeText)


class RegionWindow(QWidget):
    """Main window that opens a movie, steps through its frames and edits one of its regions."""

    def __init__(
        self, movie_path: Path | None, channel: int, name: str | None = None, method: str = "track",
        track_command: list[str] | None = TRACK_BOX_COMMAND,
    ) -> None:
        """Build the window and open `movie_path` when given.

        `movie_path` set to `None` starts with an empty view until a movie is opened with Ctrl+O.
        `channel` is the 0 starting channel that tracking matches. The window does not choose it, so whatever opens
        the window passes the channel it works with, such as the channel that alignment matches.
        `name` is the region shown first. `None` shows the first region saved for the movie, or a new region named
        `DEFAULT_REGION_NAME` when there is none.
        `method` chooses how frames between keyframes get their region after every keyframe change. "track" runs
        `RegionTracker` over the whole movie, which takes about 0.1 s per frame on a Mac. "interpolate" fills them
        linearly, which is instant.
        `track_command` is the program and the arguments that start `track-box`, as `RegionTracker` takes them.
        """
        super().__init__()
        self.setWindowTitle("Regions")
        self.resize(900, 800)

        # Frame reads go to one worker thread. The relay carries each result back to the GUI thread.
        # `_request` counts frame requests so that a result arriving after a newer request is dropped.
        if method not in ("interpolate", "track"):
            raise ValueError(f"method must be 'interpolate' or 'track', got {method!r}")
        self._method = method
        self._backend = get_backend(prefer_gpu=True)
        self._source: ProjectionSource | None = None
        self._request = 0
        self._pool = ThreadPoolExecutor(max_workers=1)
        self._relay = Relay(self)
        self._relay.done.connect(self._on_result)

        # Tracking runs on its own thread so frames can still be read and shown while it runs. `_tracking` is true
        # while a run is in progress, and `_movie_path` is the open file that track-box reads. When tracking runs
        # in-process (`_track_command is None`), `_track_source` and `_track_cache` stay open on that thread so
        # repeated keyframe edits reuse already blurred frames without reopening the movie.
        self._track_pool = ThreadPoolExecutor(max_workers=1)
        self._tracking = False
        self._track_again = False
        self._movie_path: Path | None = None
        self._track_source: FrameSource | None = None
        self._track_source_path: Path | None = None
        self._track_cache: dict[int, object] = {}
        self._track_cache_key: tuple[Path, int, int, float] | None = None

        # The open movie, its name without the extension, the position shown and its pixel size in µm along x and y.
        # `_region_name` names the region being edited, and `_region` is made when its first shape is drawn.
        # `_track_channel` is the channel that tracking matches.
        self._movie_name = ""
        self._position = 0
        # `_pixel_from_file` is false for a movie that does not store its voxel size.
        self._pixel_um = (DEFAULT_PIXEL_SIZE_UM, DEFAULT_PIXEL_SIZE_UM)
        self._pixel_from_file = True
        self._region_name = name
        self._region: Region | None = None
        self._track_channel = channel
        self._track_command = track_command

        # The image fills the window. Below it sit the open button, the frame slider, the frame number and the
        # button that shows the keys.
        self._view = ImageView()
        self._view.shape_edited.connect(self._pin)
        self._view.frame_steps.connect(lambda steps: self._slider.setValue(self._slider.value() + steps))
        self._open_button = QPushButton("Open")
        self._open_button.setToolTip(f"Open a movie ({_native('Ctrl+O')})")
        self._open_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._open_button.clicked.connect(self._browse)
        self._slider = KeyframeSlider()
        self._slider.setPageStep(10)
        self._slider.setEnabled(False)
        self._slider.valueChanged.connect(self._request_frame)
        self._frame_label = QLabel("")
        self._frame_label.setMinimumWidth(70)
        self._frame_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        # The dropdown lists each channel of the open file and then all channels together.
        self._channel_box = QComboBox()
        self._channel_box.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._channel_box.setToolTip("Channel (C)")
        self._channel_box.currentIndexChanged.connect(lambda _: self._request_frame(self._slider.value()))
        # The region dropdown lists the regions saved for the movie and its last entry makes a new one. The position
        # dropdown shows only for a file with several positions.
        self._name_box = QComboBox()
        self._name_box.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._name_box.setToolTip("Region")
        self._name_box.activated.connect(self._name_chosen)
        self._position_box = QComboBox()
        self._position_box.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._position_box.setToolTip("Position")
        self._position_box.currentIndexChanged.connect(self._position_changed)
        self._position_box.hide()
        # The pixel size field shows only for a movie that does not store its voxel size. It takes one size in µm
        # for both x and y, as the pixel size field of the Export window does.
        self._pixel_label = QLabel("Pixel size (µm)")
        self._pixel_edit = line_edit("not stored")
        self._pixel_edit.setFixedWidth(60)
        self._pixel_edit.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self._pixel_edit.editingFinished.connect(self._pixel_size_changed)
        for widget in (self._pixel_label, self._pixel_edit):
            widget.hide()
        # The shape dropdown says whether the region is a box or a band. A region keeps one shape, so changing it
        # starts the region over.
        self._kind_box = QComboBox()
        self._kind_box.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._kind_box.setToolTip("Region shape")
        self._kind_box.addItems(["Box", "Band"])
        self._kind_box.currentIndexChanged.connect(self._kind_changed)
        # The blur field sets the blur width that tracking uses. Its arrows and typing do not reach the frame keys,
        # and focus goes back to the slider once an edit is finished.
        self._blur_box = QDoubleSpinBox()
        self._blur_box.setRange(0.0, 100.0)
        self._blur_box.setDecimals(1)
        self._blur_box.setSuffix(" px")
        self._blur_box.setValue(BLUR_SIGMA_PX)
        self._blur_box.setKeyboardTracking(False)
        self._blur_box.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self._blur_box.setToolTip("Blur before tracking. Larger follows the tissue outline, 0 follows the nuclei.")
        self._blur_box.setEnabled(method == "track")
        self._blur_box.valueChanged.connect(lambda _: self._track())
        self._blur_box.editingFinished.connect(self._slider.setFocus)
        self._help_button = QPushButton("?")
        self._help_button.setFixedWidth(28)
        self._help_button.setToolTip("Keys (H)")
        self._help_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._help_button.clicked.connect(self._toggle_help)

        bar = QHBoxLayout()
        bar.addWidget(self._open_button)
        bar.addWidget(self._slider, stretch=1)
        bar.addWidget(self._frame_label)
        bar.addWidget(self._channel_box)
        bar.addWidget(self._position_box)
        bar.addWidget(self._name_box)
        bar.addWidget(self._kind_box)
        bar.addWidget(self._pixel_label)
        bar.addWidget(self._pixel_edit)
        bar.addWidget(QLabel("Blur"))
        bar.addWidget(self._blur_box)
        bar.addWidget(self._help_button)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.addWidget(self._view, stretch=1)
        layout.addLayout(bar)

        # The slider handles the arrow, page and home keys itself. Shortcuts cover everything else and take
        # precedence over the slider, so Shift + arrow moves the box instead of the frame.
        shortcuts = [
            ("Shift+Left", lambda: self._nudge(dx=-NUDGE_PX)),
            ("Shift+Right", lambda: self._nudge(dx=NUDGE_PX)),
            ("Shift+Up", lambda: self._nudge(dy=-NUDGE_PX)),
            ("Shift+Down", lambda: self._nudge(dy=NUDGE_PX)),
            ("Ctrl+Shift+Left", lambda: self._nudge(dx=-NUDGE_FAST_PX)),
            ("Ctrl+Shift+Right", lambda: self._nudge(dx=NUDGE_FAST_PX)),
            ("Ctrl+Shift+Up", lambda: self._nudge(dy=-NUDGE_FAST_PX)),
            ("Ctrl+Shift+Down", lambda: self._nudge(dy=NUDGE_FAST_PX)),
            ("[", lambda: self._nudge(turn=-TURN_DEG)),
            ("]", lambda: self._nudge(turn=TURN_DEG)),
            ("-", lambda: self._nudge(grow=-GROW_PX)),
            ("=", lambda: self._nudge(grow=GROW_PX)),
            ("Delete", self._unpin),
            ("Backspace", self._unpin),
            ("Ctrl+J", lambda: self._jump_keyframe(1)),
            ("Ctrl+K", lambda: self._jump_keyframe(-1)),
            ("Ctrl+O", self._browse),
            ("Ctrl+W", self.close),
            ("C", self._next_channel),
            ("H", self._toggle_help),
            ("Return", self._view.finish_band),
            ("Enter", self._view.finish_band),
            ("Escape", self._view.cancel_band),
        ]
        for sequence, action in shortcuts:
            QShortcut(QKeySequence(sequence), self, action)

        # The key list floats over the top left of the image and is hidden until H or ? is pressed.
        rows = [
            ("Scroll, ← →", "frame"),
            ("PgUp PgDn", "10 frames"),
            ("Home End", "first, last frame"),
            ("Drag", "draw, move, resize box"),
            ("Click", "place band point"),
            ("Double click, Return", "finish band"),
            ("Esc", "cancel band"),
            ("Drag", "move band or band point"),
            ("⇧ arrows", f"move region {NUDGE_PX:g} px"),
            (_native("Ctrl+Shift") + " arrows", f"move region {NUDGE_FAST_PX:g} px"),
            ("[ ]", f"turn region {TURN_DEG:g}°"),
            ("− =", "shrink, grow box or band width"),
            ("Delete", "unpin keyframe"),
            (f"{_native('Ctrl+K')} {_native('Ctrl+J')}", "previous, next keyframe"),
            ("C", "next channel"),
            (_native("Ctrl+O"), "open movie"),
            ("H", "hide keys"),
        ]
        table = "".join(f"<tr><td><b>{keys}</b>&nbsp;&nbsp;</td><td>{action}</td></tr>" for keys, action in rows)
        self._help = QLabel(f"<table>{table}</table>", self._view)
        self._help.setStyleSheet("background: rgba(0, 0, 0, 190); color: white; padding: 8px; border-radius: 6px;")
        self._help.adjustSize()
        self._help.move(10, 10)
        self._help.hide()

        if movie_path is not None:
            self._open(movie_path)

    def _region_path(self) -> Path:
        """Return the file of the region being edited at the position shown."""
        assert self._movie_path is not None and self._source is not None and self._region_name is not None
        return region_path(self._movie_path, self._region_name, self._position, self._source.P)

    def _saved_names(self) -> list[str]:
        """Return the names of the regions saved for the open movie, in alphabetical order."""
        assert self._movie_path is not None and self._source is not None
        return region_names(self._movie_path, self._source.P)

    def _save(self) -> None:
        """Write the region to its file next to the movie, or show why the file could not be written.

        It runs after every change to the region, so the file always matches what the window shows.
        """
        # Nothing is written before the first shape is drawn.
        if self._region is None:
            return
        path = self._region_path()
        try:
            self._region.save(path)
        except OSError as error:
            QMessageBox.critical(self, "Cannot save region", f"{path}\n\n{error}")

    def _toggle_help(self) -> None:
        """Show or hide the key list."""
        self._help.setVisible(not self._help.isVisible())

    def _browse(self) -> None:
        """Ask for a movie and open it."""
        # Start in the folder of the open movie, and offer ND2 and TIFF files first.
        start = str(self._movie_path.parent) if self._movie_path is not None else ""
        path, _ = QFileDialog.getOpenFileName(self, "Open movie", start, MOVIE_FILTER)
        if path:
            self._open(Path(path))

    def _open(self, path: Path) -> None:
        """Open `path` on the worker thread, because reading the header from the share can take seconds."""
        self._request += 1
        self._pool.submit(self._open_work, path)

    def _open_work(self, path: Path) -> None:
        """Worker thread. Open the movie and send it, or the error."""
        try:
            source = ProjectionSource(str(path), self._backend)
        except Exception as error:
            self._relay.done.emit(("open_error", path, error))
            return
        self._relay.done.emit(("opened", path, (source,)))

    def _request_frame(self, frame: int) -> None:
        """Ask the worker thread for the projection at 1 starting `frame`."""
        # Number the newest request so the worker can skip older ones still waiting in the queue.
        if self._source is None:
            return
        self._request += 1
        self._frame_label.setText(f"{frame} / {self._source.T}")
        self._pool.submit(self._frame_work, self._request, self._source, frame, self._position, self._shown_channels())

    def _shown_channels(self) -> list[int]:
        """Return the channels the dropdown selects. The last entry selects every channel."""
        if self._source is None:
            return []
        index = self._channel_box.currentIndex()
        return list(range(self._source.C)) if index in (-1, self._source.C) else [index]

    def _next_channel(self) -> None:
        """Select the next entry of the channel dropdown, going round to the first after the last."""
        if self._channel_box.count():
            self._channel_box.setCurrentIndex((self._channel_box.currentIndex() + 1) % self._channel_box.count())

    def _frame_work(self, request: int, source: ProjectionSource, frame: int, position: int, channels: list[int]) -> None:
        """Worker thread. Turn one frame into an 8 bit color image and start reading the next frame ahead.

        Each channel in `channels` takes the color table its file stores, the same one Fiji or NIS Elements would
        use to show it, and the channels add up where they overlap.
        """
        # Skip this request when the slider has already moved on, which keeps dragging smooth.
        if request != self._request:
            return
        try:
            projection = source.get(frame - 1, position)
            # Scale each channel to 256 levels clipped at the contrast percentile, look each level up in the
            # channel's color table, and add the colors, keeping each at most 255.
            total = np.zeros((*projection.shape[1:], 3), dtype=np.uint16)
            for channel in channels:
                levels = auto_contrast(projection[channel], CONTRAST_PERCENTILE)
                total += source.source.displays[channel].lut[levels]
            rgb = np.minimum(total, 255).astype(np.uint8)
        except Exception as error:
            self._relay.done.emit(("frame_error", request, (frame, error)))
            return
        if frame < source.T:
            source.prefetch(frame, position)
        self._relay.done.emit(("frame", request, (frame, rgb)))

    def _on_result(self, message: tuple[str, object, object]) -> None:
        """GUI thread. Show a result from the worker thread, or the error the worker sent instead."""
        kind, key, value = message

        # A newly opened movie replaces the old one and its region. The old file is closed on the worker after
        # its queued reads.
        if kind == "opened" and isinstance(key, Path) and isinstance(value, tuple):
            (source,) = value
            if self._source is not None:
                self._pool.submit(self._source.close)
            self._source = source
            self._movie_path = key
            self._movie_name = stem_without_ome(key)
            self._position = 0
            self.setWindowTitle(self._movie_name)
            # Take the pixel size from the movie. A movie without one starts at the default size, says so, and
            # shows the pixel size field so another size can be typed in.
            voxel = source.source.vox
            self._pixel_from_file = voxel.x is not None and voxel.y is not None
            self._pixel_um = (float(voxel.x), float(voxel.y)) if self._pixel_from_file else (
                DEFAULT_PIXEL_SIZE_UM, DEFAULT_PIXEL_SIZE_UM)
            self._pixel_edit.setText("" if self._pixel_from_file else f"{DEFAULT_PIXEL_SIZE_UM:g}")
            for widget in (self._pixel_label, self._pixel_edit):
                widget.setVisible(not self._pixel_from_file)
            if not self._pixel_from_file:
                QMessageBox.warning(
                    self, "No voxel metadata found",
                    f"{key.name} does not store its voxel size. Type its pixel size into the bar. Until then, "
                    f"regions use the size a saved region was drawn with, or {DEFAULT_PIXEL_SIZE_UM:g} µm.",
                )
            self._slider.blockSignals(True)
            self._slider.setRange(1, source.T)
            self._slider.setValue(1)
            self._slider.blockSignals(False)
            self._slider.setEnabled(True)
            # Fill the dropdowns without redrawing for each entry, and start with all channels and the first
            # position shown.
            self._channel_box.blockSignals(True)
            self._channel_box.clear()
            self._channel_box.addItems([*source.channel_names, "All"])
            self._channel_box.setCurrentIndex(source.C)
            self._channel_box.blockSignals(False)
            self._position_box.blockSignals(True)
            self._position_box.clear()
            self._position_box.addItems([f"P{p}" for p in range(source.P)])
            self._position_box.blockSignals(False)
            self._position_box.setVisible(source.P > 1)
            # Edit the region named when the window opened, else the first saved one, else a new default region.
            if self._region_name is None:
                saved = self._saved_names()
                self._region_name = saved[0] if saved else DEFAULT_REGION_NAME
            self._load_region()
            self._slider.setFocus()
            self._request_frame(1)
            return
        if kind == "open_error":
            QMessageBox.critical(self, "Cannot open movie", f"{key}\n\n{value}")
            return

        # Tracking progress replaces the frame number until the run ends.
        if kind == "track_progress" and isinstance(value, tuple):
            done, total = value
            self._frame_label.setText(f"track {done} / {total}")
            return

        # A finished or stopped run hands over its regions. Keyframes pinned during the run stay as they are.
        # The regions are dropped when another movie, position or region was opened in the meantime.
        if kind in ("tracked", "track_error") and isinstance(value, tuple):
            self._tracking = False
            tracked, error, path = value
            if self._region is not None and self._source is not None and path == self._region_path():
                self._region.frames = tracked.frames
                self._region.costs = tracked.costs
                self._region.blur_sigma = tracked.blur_sigma
                self._region.maximum_angle = tracked.maximum_angle
                self._save()
                self._frame_label.setText(f"{self._slider.value()} / {self._source.T}")
                self._show_shape()
            if error is not None:
                QMessageBox.critical(self, "Tracking stopped", str(error))
            # Keyframes that changed during the run need one more run.
            if self._track_again:
                self._track_again = False
                self._track()
            return

        # Frame results from an older request are dropped because a newer frame is on its way. The box is drawn
        # together with its image so the two always belong to the same frame.
        if key != self._request or not isinstance(value, tuple):
            return
        if kind == "frame":
            _, rgb = value
            self._view.set_image(rgb)
            self._show_shape()
        elif kind == "frame_error":
            frame, error = value
            QMessageBox.critical(self, "Cannot read frame", f"Frame {frame}\n\n{error}")

    def _shape_here(self) -> RegionShape | None:
        """Return the pinned region at the current frame, else the tracked region there, else `None`."""
        if self._region is None:
            return None
        frame = self._slider.value()
        return self._region.keyframes.get(frame, self._region.frames.get(frame))

    def _show_shape(self) -> None:
        """Draw the region of the current frame and the keyframe ticks on the slider."""
        if self._region is None:
            self._view.set_shape(None, pinned=False)
            return
        self._view.set_shape(self._shape_here(), pinned=self._slider.value() in self._region.keyframes)
        self._slider.set_marks(list(self._region.keyframes))

    def _pin(self, shape: RegionShape) -> None:
        """Pin `shape` as the keyframe at the current frame, making the region first if there is none yet."""
        if self._source is None or self._region_name is None:
            return
        frame = self._slider.value()
        # The region spans the whole movie from the start, so tracking always covers every frame.
        if self._region is None:
            self._region = Region(
                name=self._region_name,
                movie=self._movie_name,
                voxel_x_um=self._pixel_um[0],
                voxel_y_um=self._pixel_um[1],
                start_frame=1,
                end_frame=self._source.T,
            )
        # A band with a different number of points than the other keyframes is refused, and the region stays as it
        # was.
        try:
            self._region.set_keyframe(frame, shape)
        except ValueError as error:
            QMessageBox.warning(self, "Band not pinned", str(error))
            self._show_shape()
            return
        self._keyframes_changed()

    def _nudge(self, dx: float = 0.0, dy: float = 0.0, turn: float = 0.0, grow: float = 0.0) -> None:
        """Change the region at the current frame and pin the result there.

        `dx` and `dy` move the center in pixels, `turn` adds degrees clockwise, and `grow` adds pixels to each
        side, so the width and height change by twice `grow` and never fall below 1 px. For a band, `grow` changes
        the band width the same way and the box stays the same size. Nothing happens when the current frame has no
        region.
        """
        shape = self._shape_here()
        if shape is None:
            return
        moved = replace(shape, cx=shape.cx + dx, cy=shape.cy + dy, angle_deg=_wrap_angle_deg(shape.angle_deg + turn))
        if shape.band:
            self._pin(replace(moved, band_width=max(shape.band_width + 2.0 * grow, 1.0)))
        else:
            self._pin(replace(moved, width=max(shape.width + 2.0 * grow, 1.0), height=max(shape.height + 2.0 * grow, 1.0)))

    def _kind_changed(self, index: int) -> None:
        """Make new regions boxes when `index` is 0 and bands when it is 1.

        A region that already has keyframes of the other shape is started over after the user agrees, which
        removes its keyframes and its saved file. When the user declines, the dropdown goes back.
        """
        kind = "band" if index == 1 else "box"
        if self._region is not None and self._region.keyframes:
            region_kind = "band" if any(k.band for k in self._region.keyframes.values()) else "box"
            if region_kind != kind:
                answer = QMessageBox.question(
                    self, "Start the region over?",
                    f"The {self._region.name} region is a {region_kind}. Changing it to a {kind} removes its keyframes "
                    "and its saved file.",
                )
                if answer != QMessageBox.StandardButton.Yes:
                    self._kind_box.blockSignals(True)
                    self._kind_box.setCurrentIndex(0 if region_kind == "box" else 1)
                    self._kind_box.blockSignals(False)
                    return
                self._region_path().unlink(missing_ok=True)
                self._region = None
                self._slider.set_marks([])
        self._view.set_kind(kind)
        self._show_shape()

    def _load_region(self) -> None:
        """Load the region being edited at the position shown from its file, or start it empty, and show it."""
        assert self._source is not None
        self._view.cancel_band()
        path = self._region_path()
        region = Region.load(path) if path.is_file() else None
        self._region = region
        if region is not None:
            # A region saved with a shorter span is widened to the whole movie.
            region.start_frame, region.end_frame = 1, self._source.T
            # Refill the widened span from the keyframes when interpolating.
            if self._method == "interpolate" and region.keyframes:
                region.interpolate_keyframes()
            # Show the region's shape, and the blur it was tracked with when it has tracked frames.
            self._kind_box.blockSignals(True)
            self._kind_box.setCurrentIndex(1 if any(k.band for k in region.keyframes.values()) else 0)
            self._kind_box.blockSignals(False)
            if self._method == "track" and region.frames:
                self._blur_box.blockSignals(True)
                self._blur_box.setValue(region.blur_sigma)
                self._blur_box.blockSignals(False)
            # A movie without a stored pixel size shows the size the region was saved with.
            if not self._pixel_from_file:
                self._pixel_um = (region.voxel_x_um, region.voxel_y_um)
                self._pixel_edit.setText(f"{region.voxel_x_um:g}")
        self._view.set_kind("band" if self._kind_box.currentIndex() == 1 else "box")
        self._fill_names()
        self._slider.set_marks([])
        self._show_shape()

    def _fill_names(self) -> None:
        """List the saved regions and the region being edited in the region dropdown, then the entry for a new
        region, and select the region being edited."""
        assert self._region_name is not None
        names = sorted(set(self._saved_names()) | {self._region_name})
        self._name_box.blockSignals(True)
        self._name_box.clear()
        self._name_box.addItems([*names, "New region…"])
        self._name_box.setCurrentIndex(names.index(self._region_name))
        self._name_box.blockSignals(False)

    def _name_chosen(self, index: int) -> None:
        """Edit the region chosen in the dropdown. The last entry asks for the name of a new region."""
        if self._source is None:
            return
        if index == self._name_box.count() - 1:
            name, accepted = QInputDialog.getText(self, "New region", "Name of the new region:")
            name = name.strip()
            # A name becomes part of a file name, so it cannot be empty or hold a folder separator.
            if not accepted or not name or "/" in name or "\\" in name:
                self._fill_names()
                return
        else:
            name = self._name_box.itemText(index)
        self._region_name = name
        self._load_region()

    def _position_changed(self, index: int) -> None:
        """Show position `index` of the movie and edit the region of that position."""
        if self._source is None or index < 0:
            return
        self._position = index
        self._load_region()
        self._request_frame(self._slider.value())

    def _pixel_size_changed(self) -> None:
        """Use the pixel size typed into the bar for the region, and save it."""
        text = self._pixel_edit.text().strip()
        # Accept only a plain positive number, such as 0.22 or 5, as the Export window does.
        if not text.replace(".", "", 1).isdigit() or not float(text) > 0:
            QMessageBox.warning(self, "Invalid pixel size", "Type a positive number of µm.")
            self._pixel_edit.setText(f"{self._pixel_um[0]:g}")
            return
        self._pixel_um = (float(text), float(text))
        if self._region is not None:
            self._region.voxel_x_um, self._region.voxel_y_um = self._pixel_um
            self._save()
        self._slider.setFocus()

    def _unpin(self) -> None:
        """Remove the keyframe at the current frame. With tracking, the tracked box at that frame stays."""
        if self._region is None or self._slider.value() not in self._region.keyframes:
            return
        self._region.remove_keyframe(self._slider.value())
        self._keyframes_changed()

    def _keyframes_changed(self) -> None:
        """Refill the boxes between keyframes, then save and redraw.

        Both methods need at least one keyframe, so removing the last one leaves the region without boxes.
        Tracking runs on its own thread, so its boxes appear when the run finishes.
        """
        if self._region is None:
            return
        if not self._region.keyframes:
            self._region.frames, self._region.costs = {}, {}
        elif self._method == "interpolate":
            self._region.interpolate_keyframes()
        else:
            self._track()
        self._save()
        self._show_shape()

    def _jump_keyframe(self, direction: int) -> None:
        """Move to the nearest keyframe after the current frame when `direction` is 1, or before it when -1."""
        if self._region is None:
            return
        frame = self._slider.value()
        later = [k for k in self._region.keyframes if (k - frame) * direction > 0]
        if later:
            self._slider.setValue(min(later, key=lambda k: abs(k - frame)))

    def _track(self) -> None:
        """Track a copy of the region over the whole movie on the tracking thread.

        A change during a run is remembered and tracked again once the run finishes. Nothing runs without a
        keyframe.
        """
        if self._method != "track" or self._region is None or self._source is None or self._movie_path is None:
            return
        if not self._region.keyframes:
            return
        if self._tracking:
            self._track_again = True
            return
        # The tracker uses the blur in the bar, its default rotation bound, and the channel the window was given,
        # at the position shown.
        blur_sigma = self._blur_box.value()
        self._tracking = True
        self._track_pool.submit(
            self._track_work,
            self._movie_path,
            blur_sigma,
            self._track_channel,
            self._position,
            copy.deepcopy(self._region),
            self._region_path(),
        )

    def _track_work(
        self,
        movie_path: Path,
        blur_sigma: float,
        channel: int,
        position: int,
        region: Region,
        path: Path,
    ) -> None:
        """Tracking thread. Track `region` and send it with the error that stopped the run, if one did, and with
        `path`, the file it belongs to.

        When matching fails at a frame, the tracker keeps the boxes found before it, so those are sent too.
        """
        def progress(done: int, total: int) -> None:
            self._relay.done.emit(("track_progress", None, (done, total)))

        try:
            source: FrameSource | None = None
            frame_cache: dict[int, object] | None = None
            if self._track_command is None:
                # Reuse one FrameSource and one cache of prepared frames across keyframe edits for the same movie,
                # channel, position, and blur sigma.
                if self._track_source is None or self._track_source_path != movie_path:
                    if self._track_source is not None:
                        self._track_source.close()
                    self._track_source = FrameSource(movie_path)
                    self._track_source_path = movie_path
                cache_key = (movie_path, channel, position, float(blur_sigma))
                if self._track_cache_key != cache_key:
                    self._track_cache.clear()
                    self._track_cache_key = cache_key
                source = self._track_source
                frame_cache = self._track_cache

            tracker = RegionTracker(
                movie_path,
                self._track_command,
                blur_sigma=blur_sigma,
                channel=channel,
                position=position,
                source=source,
                backend=self._backend if self._track_command is None else None,
                frame_cache=frame_cache,
            )
            tracker.track(region, on_progress=progress)
        except Exception as error:
            self._relay.done.emit(("track_error", None, (region, error, path)))
            return
        self._relay.done.emit(("tracked", None, (region, None, path)))

    def closeEvent(self, event: QCloseEvent | None) -> None:
        # Drop queued reads, wait for a running read or tracking run to finish, then close the movie files.
        self._pool.shutdown(wait=True, cancel_futures=True)
        self._track_pool.shutdown(wait=True, cancel_futures=True)
        if self._track_source is not None:
            self._track_source.close()
            self._track_source = None
        if self._source is not None:
            self._source.close()
        super().closeEvent(event)


def main() -> None:
    """Start the window, opening the movie given on the command line when there is one."""
    parser = argparse.ArgumentParser(description="Draw a region on a movie, pin it at keyframes and track it.")
    parser.add_argument("movie", nargs="?", type=Path, help="The TIFF or ND2 movie to open.")
    parser.add_argument("--channel", type=int, required=True,
                        help="The channel that tracking matches, as an index that starts at 0.")
    parser.add_argument("--name", help="The region to edit first. Without it, the first region saved for the movie, "
                                       f"or a new region named {DEFAULT_REGION_NAME}.")
    parser.add_argument("--interpolate", action="store_true",
                        help="Interpolate regions between keyframes instead of tracking them.")
    parser.add_argument("--dc", type=Path,
                        help="The dc tool of the Mac version, which tracks about 20 times faster than track_box.py. "
                             "The Mac app passes the dc tool it carries. Without it, a Mac uses the dc tool built in "
                             "DriftCorrect_mac, and other systems use track_box.py.")
    args = parser.parse_args()
    track_command = [str(args.dc), "track-box"] if args.dc is not None else TRACK_BOX_COMMAND
    app = QApplication(sys.argv)
    # Use the native Windows 11 style on Windows when available, and turn on dark mode so the yellow keyframe
    # ticks on the frame slider stay clearly visible.
    if sys.platform == "win32" and "windows11" in QStyleFactory.keys():
        app.setStyle("windows11")
    hints = app.styleHints()
    if hints is not None:
        hints.setColorScheme(Qt.ColorScheme.Dark)
    window = RegionWindow(args.movie, args.channel, args.name, method="interpolate" if args.interpolate else "track",
                          track_command=track_command)
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
