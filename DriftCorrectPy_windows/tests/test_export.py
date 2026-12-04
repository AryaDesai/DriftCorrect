"""Tests of the Export tool on the synthetic embryo of test_alignment.py."""

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import roifile
import tifffile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import export_movies
import ffmpeg_runtime
from test_alignment import SLICES, SIZE, write_movie
from useful_functions import FrameSource, auto_contrast, concatenate_tifs, time_step


class RecordedMovie:
    """A movie writer that keeps the frames in memory."""

    made = []

    def __init__(self, path, width, height, fps=2, codec="hevc", quality=65):
        self.path, self.width, self.height, self.frames, self.closed = Path(path), width, height, [], False
        RecordedMovie.made.append(self)

    def append(self, frame):
        self.frames.append(frame.copy())

    def close(self):
        self.closed = True

    def cancel(self):
        pass


def export(monkeypatch, *argv):
    RecordedMovie.made = []
    monkeypatch.setattr(export_movies, "MovieWriter", RecordedMovie)
    export_movies.export(export_movies.parse_args([*map(str, argv), "--cpu"]))
    return RecordedMovie.made


def test_export_shows_slice_and_compares_side_by_side(tmp_path, monkeypatch):
    still_dir, moved_dir = tmp_path / "still", tmp_path / "moved"
    still_dir.mkdir()
    moved_dir.mkdir()
    still = write_movie(still_dir, [0, 0, 0, 0], [(0, 0)] * 4).parent / "P0_concat.ome.tif"
    moved = write_movie(moved_dir, [0, 1, 2], [(0, 0)] * 3).parent / "P0_concat.ome.tif"

    # A movie of one slice with the brightness of each frame matches the slice scaled on its own.
    made = export(monkeypatch, moved, "--slice", 7, "--contrast", "frame")
    assert [m.path.name for m in made] == ["P0_concat_nuc_z7.mp4"]
    source = FrameSource(moved)
    # A channel without a colour is gray. Each of red, green and blue then holds the gray level.
    for t in range(3):
        gray = auto_contrast(source.read_frame(t)[0, 6].astype(np.float32))
        assert np.array_equal(made[0].frames[t], np.repeat(gray[..., None], 3, axis=2))
    source.close()

    # With the brightness of the whole movie, a scene that does not change gives the same frame every time.
    made = export(monkeypatch, still)
    assert len(made[0].frames) == 4 and made[0].closed
    assert all(np.array_equal(f, made[0].frames[0]) for f in made[0].frames)

    # The second movie sits to the right, and the export stops after the shorter movie. Timepoint 0 of both movies
    # is the same stack, so with the brightness of each frame the two halves of the first frame are equal.
    made = export(monkeypatch, still, "--compare", moved, "--contrast", "frame")
    side = made[0]
    assert (side.width, side.height, len(side.frames)) == (2 * SIZE, SIZE, 3)
    assert np.array_equal(side.frames[0][:, :SIZE], side.frames[0][:, SIZE:])

    # A slice outside the stack is refused.
    with pytest.raises(ValueError):
        export(monkeypatch, still, "--slice", SLICES + 1)


@pytest.mark.parametrize("codec, name", [("hevc", "hevc"), ("h264", "h264")])
def test_movie_writer_codecs(tmp_path, codec, name):
    path = tmp_path / f"{codec}.mp4"
    writer = ffmpeg_runtime.MovieWriter(path, 257, 191, 2, codec, 40)
    for t in range(6):
        writer.append(((np.arange(257 * 191) + 13 * t) % 256).astype(np.uint8).reshape(191, 257))
    writer.close()
    probe = subprocess.run([ffmpeg_runtime.imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-i", str(path)],
                           capture_output=True, text=True)
    assert f"Video: {name}" in probe.stderr


def test_export_colours_composite_and_overlays(tmp_path, monkeypatch):
    # A Fiji stack of two channels, shown in magenta and green with saved display ranges, and with a white filled
    # square overlay on every frame and channel and a text overlay on channel 2 only.
    data = np.zeros((2, 2, 40, 60), np.uint16)
    data[:, 0, :, :30] = 1000
    data[:, 1, 20:, :] = 500
    magenta = np.stack([np.arange(256), np.zeros(256), np.arange(256)]).astype(np.uint8)
    green = np.stack([np.zeros(256), np.arange(256), np.zeros(256)]).astype(np.uint8)
    square = roifile.ImagejRoi(roitype=roifile.ROI_TYPE.RECT, left=50, top=2, right=58, bottom=10,
                               fill_color=b"\xff\xff\xff\xff")
    text = roifile.ImagejRoi(roitype=roifile.ROI_TYPE.RECT, subtype=roifile.ROI_SUBTYPE.TEXT, left=2, top=2,
                             right=30, bottom=16, text="x", text_size=12, stroke_color=b"\xff\xff\xff\xff")
    text.c_position = 2
    path = tmp_path / "fiji.tif"
    tifffile.imwrite(path, data, imagej=True, metadata={
        "axes": "TCYX", "mode": "composite", "Ranges": (0, 1000, 0, 1000), "LUTs": [magenta, green],
        "Overlays": [square.tobytes(), text.tobytes()]})

    # The composite adds magenta at full colour on the left half and green at half colour on the bottom half. Where
    # both lie, the colours add up.
    made = export(monkeypatch, path, "--composite")
    assert [m.path.name for m in made] == ["fiji_composite_ch0_ch1_max.mp4"]
    frame = made[0].frames[0].astype(int)
    assert list(frame[5, 10]) == [255, 0, 255]
    assert list(frame[30, 40]) == [0, 127, 0]
    assert list(frame[30, 10]) == [255, 127, 255]
    # The composite shows the overlays of channel 1. The square belongs to every channel and is drawn. The white text
    # belongs to channel 2 and is left out.
    assert list(frame[6, 54]) == [255, 255, 255]
    assert not (frame[2:16, 2:30] == 255).all(axis=2).any()

    # The movie of channel 2 shows both overlays.
    made = export(monkeypatch, path, "--channel", 1)
    frame = made[0].frames[0]
    assert (frame[2:16, 2:30] == 255).all(axis=2).any()
    assert list(frame[6, 54]) == [255, 255, 255]


def test_black_borders_are_left_out(tmp_path, monkeypatch):
    """The movie leaves out the rows and columns that are 0 in every timepoint. The overlays that Fiji saved stay on
    the image they belong to."""
    data = np.zeros((2, 1, 40, 60), np.uint16)
    data[0, 0, 5:31, 10:50] = 100
    data[1, 0, 8:35, 12:53] = 100
    # A red square at columns 20 to 24 and rows 10 to 14 of the whole image.
    square = roifile.ImagejRoi(roitype=roifile.ROI_TYPE.RECT, left=20, top=10, right=25, bottom=15,
                               fill_color=b"\xff\xff\x00\x00")
    path = tmp_path / "borders.tif"
    tifffile.imwrite(path, data, imagej=True, metadata={"axes": "TCYX", "Overlays": [square.tobytes()]})
    made = export(monkeypatch, path)
    # Rows 5 to 34 and columns 10 to 52 hold image in some timepoint.
    assert (made[0].width, made[0].height) == (43, 30)
    frame = made[0].frames[0]
    assert frame.shape == (30, 43, 3)
    # The square moved with the image, to rows 5 to 9 and columns 10 to 14 of the movie.
    assert list(frame[7, 12]) == [255, 0, 0]
    assert list(frame[3, 12]) != [255, 0, 0]


def test_flattened_rgb_tiff_is_read_as_red_green_blue(tmp_path):
    # A colour stack of three timepoints with random pixels, like a stack that Fiji flattened.
    rgb = np.random.default_rng(0).integers(0, 256, (3, 20, 30, 3), dtype=np.uint8)
    path = tmp_path / "flat.tif"
    tifffile.imwrite(path, rgb, imagej=True, metadata={"axes": "TYXS"})
    # The stack reads as a red, a green and a blue channel, each shown in its own colour, with the pixels unchanged.
    source = FrameSource(path)
    assert source.is_rgb and source.C == 3 and source.channel_names[:3] == ["red", "green", "blue"]
    assert np.array_equal(source.read_frame(2)[:, 0], np.moveaxis(rgb[2], -1, 0))
    assert [d.end_colour for d in source.displays] == [(255, 0, 0), (0, 255, 0), (0, 0, 255)]
    source.close()


def test_convert_keeps_size_and_frame_count(tmp_path):
    # Make an AVI of 6 frames at 3 frames per second with FFmpeg's test pattern.
    ffmpeg = ffmpeg_runtime.imageio_ffmpeg.get_ffmpeg_exe()
    avi = tmp_path / "movie.avi"
    subprocess.run([ffmpeg, "-v", "error", "-f", "lavfi", "-i", "testsrc=size=96x64:rate=3:duration=2", "-c:v",
                    "mjpeg", str(avi)], check=True)
    # The MP4 sits next to the AVI and keeps the size and every frame.
    out = export_movies.convert(export_movies.parse_args([str(avi), "--convert", "--codec", "h264"]))
    assert out == tmp_path / "movie.mp4"
    probe = subprocess.run([ffmpeg, "-hide_banner", "-i", str(out), "-f", "null", "-"], capture_output=True, text=True)
    assert "Video: h264" in probe.stderr and "96x64" in probe.stderr and "frame=    6" in probe.stderr


def test_calibration_is_read_in_micrometres_and_seconds(tmp_path):
    """The pixel size, the distance between slices and the time between frames come out in micrometres and seconds,
    whatever units the file names, and a file without a unit leaves them unknown."""
    data = np.zeros((2, 3, 1, 32, 40), np.uint16)
    # Fiji stores 4 pixels per micron, slices 1.5 microns apart and half a minute between frames.
    fiji = tmp_path / "fiji.tif"
    tifffile.imwrite(fiji, data, imagej=True, resolution=(4.0, 4.0),
                     metadata={"axes": "TZCYX", "unit": "micron", "spacing": 1.5, "finterval": 0.5, "tunit": "min"})
    source = FrameSource(fiji)
    assert (source.vox.x, source.vox.y, source.vox.z, source.period_s) == (0.25, 0.25, 1.5, 30.0)
    source.close()
    # OME stores 250 nm pixels, 30000 ms between frames and the time of each timepoint in minutes.
    ome = tmp_path / "ome.ome.tif"
    tifffile.imwrite(ome, np.moveaxis(data, 1, 2), ome=True, metadata={
        "axes": "TCZYX", "PhysicalSizeX": 250, "PhysicalSizeXUnit": "nm", "TimeIncrement": 30000,
        "TimeIncrementUnit": "ms", "Plane": {"DeltaT": [0, 0, 0, 0.5, 0.5, 0.5], "DeltaTUnit": ["min"] * 6}})
    source = FrameSource(ome)
    assert (source.vox.x, source.period_s, source.times()) == (0.25, 30.0, [0.0, 30.0])
    source.close()
    # A Fiji file without a unit is not calibrated.
    plain = tmp_path / "plain.tif"
    tifffile.imwrite(plain, data, imagej=True, metadata={"axes": "TZCYX"})
    source = FrameSource(plain)
    assert (source.vox.x, source.vox.z, source.period_s) == (None, None, None)
    source.close()


def test_time_step_is_measured_from_the_frame_times(tmp_path):
    """A file that stores 0 between frames gets the median gap between its frame times. Joined files keep their frame
    times, and each later file starts one measured step after the file before it."""
    data = np.zeros((3, 1, 2, 8, 8), np.uint16)
    paths = []
    for name, times in (("a.ome.tif", [0.0, 47.0, 95.0]), ("b.ome.tif", [0.5, 47.5, 94.5])):
        # Each timepoint holds 1 channel and 2 slices, so every time is written for 2 planes.
        path = tmp_path / name
        tifffile.imwrite(path, data, ome=True, metadata={
            "axes": "TCZYX", "TimeIncrement": 0.0, "Plane": {"DeltaT": [t for t in times for _ in range(2)]}})
        paths.append(path)
    source = FrameSource(paths[0])
    assert (source.period_s, time_step(source.period_s, source.times())) == (0.0, 47.5)
    source.close()
    # The second file starts 47.5 s after the last timepoint of the first, which is at 95 s.
    joined = tmp_path / "joined.ome.tif"
    concatenate_tifs(paths, joined)
    source = FrameSource(joined)
    assert source.times() == [0.0, 47.0, 95.0, 142.5, 189.5, 236.5]
    assert time_step(source.period_s, source.times()) == 47.0
    source.close()
    # A stored time between frames above 0 is used as it is.
    assert time_step(95.0, [0.0, 47.0]) == 95.0


def test_time_and_scale_bar(tmp_path, monkeypatch):
    """The time stamp sits at the top left and the scale bar at the bottom right, both white. A file without a time
    step needs one typed in."""
    data = np.zeros((3, 1, 1, 400, 400), np.uint16)
    path = tmp_path / "dark.tif"
    tifffile.imwrite(path, data, imagej=True, resolution=(2.0, 2.0), metadata={"axes": "TZCYX", "unit": "micron"})
    with pytest.raises(ValueError, match="no time between frames"):
        export(monkeypatch, path, "--scale-bar", "50")
    (movie,) = export(monkeypatch, path, "--scale-bar", "50", "--frame-interval", "95")
    frame = movie.frames[2]
    # The text is 12 pixels tall at this size, with a gap of 12 pixels to the edges. The bar of 50 µm is 100 pixels
    # long and 3 pixels thick, and ends 12 pixels from the right and the bottom.
    assert frame[10:30, 12:60].max() == 255
    assert (frame[385:388, 290:388] == 255).all()
    assert frame[200, 200].max() == 0


def test_colours_are_chosen_when_the_file_stores_none(tmp_path):
    """A file without colours gets them from its wavelengths, then from its channel names, then in Fiji's order. A
    transmitted light channel stays gray. The wavelengths are written into the OME-TIFFs that DriftCorrect makes and
    read back from them."""
    from imagej_metadata import guessed_displays
    from useful_functions import save_ome_tiff

    colours = [d.end_colour for d in guessed_displays(["GFP", "RFP", "Cy5", "TD"])]
    assert colours == [(0, 255, 0), (255, 0, 0), (255, 0, 255), (255, 255, 255)]
    # The excitation decides before the name, and channels with neither take Fiji's order.
    colours = [d.end_colour for d in guessed_displays(["GFP", "a", "b"], [405.0, None, None])]
    assert colours == [(0, 0, 255), (255, 0, 0), (0, 255, 0)]
    # One channel without anything to decide stays gray.
    assert guessed_displays(["ch0"])[0].end_colour == (255, 255, 255)

    path = tmp_path / "light.ome.tif"
    save_ome_tiff(path, np.zeros((1, 2, 1, 8, 8), np.uint16), ["GFP", "TD"], SimpleNamespace(x=0.2, y=0.2, z=1.0),
                  None, excitations=[488.0, None], emissions=[499.0, None])
    source = FrameSource(path)
    assert (source.excitations, source.emissions) == ([488.0, None], [499.0, None])
    assert [d.end_colour for d in source.displays] == [(0, 255, 0), (255, 255, 255)]
    source.close()
