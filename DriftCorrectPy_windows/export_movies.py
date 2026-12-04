"""export_movies.py writes MP4 movies of an OME-TIFF or ND2 file next to the file, one for each channel or one
composite of several channels. It also converts other movies, such as an AVI from Fiji, to MP4.

Each frame is the maximum projection along z or one slice. Each channel is shown in the colour and the display range
that the file stores, from Fiji or from the microscope. A channel without a stored range is shown with the brightest
0.5% of its pixels at full colour. The overlays that Fiji saved, such as scale bars and time stamps, are drawn on the
frames. With --compare, a second file is shown to the right of the first one.

Usage:
    python export_movies.py P0_concat_xy_z.ome.tif
    python export_movies.py P0_concat_xy_z.ome.tif --channel mCherry --slice 9 --compare P0_concat.ome.tif --codec h264
    python export_movies.py P0_concat_xy_z.ome.tif --composite
    python export_movies.py P0_concat_xy_z.ome.tif --composite --composite-channels GFP,RFP
    python export_movies.py P0_concat_xy_z.ome.tif --scale-bar 20 --frame-interval 95
    python export_movies.py movie.avi --convert --codec h264 --quality 80
"""

import argparse
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import roifile

from backend import get_backend
from centroid_align_xy import resolve_channel
from ffmpeg_runtime import CODECS, DEFAULT_QUALITY, MovieWriter, convert_movie
from imagej_metadata import Overlay
from overlay_painter import draw_overlays
from image_match import reached_box
from useful_functions import (FrameSource, content_box, log, measured_step, ordered_map, pipeline_width, progress,
                              stem_without_ome, time_step)

# The share of the pixels that is shown as white is 100 minus this percentile. This is the same rule that the movies of
# the alignment use.
PERCENTILE = 99.5
# The brightness of the whole movie comes from this many timepoints, spread evenly over the movie. Reading every
# timepoint for it would read the whole movie twice.
CONTRAST_SAMPLES = 20


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Write MP4 movies of an OME-TIFF or ND2 file, one for each channel "
                                                 "or one composite of several channels, or convert another movie to MP4.")
    parser.add_argument("movie", help="An OME-TIFF or ND2 file.")
    parser.add_argument("--channel", help="The channel to export, given as a name or as an index that starts at 0. "
                                          "Without it every channel is exported.")
    parser.add_argument("--composite", action="store_true",
                        help="Write one movie with several channels in their colours, added together as in the "
                             "composite view of Fiji. It cannot be used with --channel.")
    parser.add_argument("--composite-channels",
                        help="The channels of the composite, given as names or as indices that start at 0, separated "
                             "by commas, such as GFP,RFP. Without it the composite shows every channel. The names of "
                             "the chosen channels are added to the name of the movie.")
    parser.add_argument("--convert", action="store_true",
                        help="Convert the movie to an MP4 next to it with --codec and --quality. The movie can be in "
                             "any format that FFmpeg reads, such as an AVI from Fiji. A movie that is already an MP4 "
                             "gets _converted added to its name.")
    parser.add_argument("--slice", type=int, help="Show this slice, counted from 1. Without it the movie shows the "
                                                  "maximum projection along z.")
    parser.add_argument("--fps", type=float, default=2, help="Frames per second (default: 2).")
    parser.add_argument("--contrast", choices=("movie", "frame"), default="movie",
                        help="movie sets the brightness once for the whole movie (default). frame sets it for each "
                             "frame.")
    parser.add_argument("--compare", help="A second OME-TIFF or ND2 file, shown to the right of the first one.")
    parser.add_argument("--scale-bar", type=float,
                        help="Draw the time at the top left and a scale bar of this length in µm at the bottom right "
                             "of every frame. Without it neither is drawn.")
    parser.add_argument("--pixel-size", type=float,
                        help="The size of a pixel in µm for the scale bar. Without it each file's own pixel size is "
                             "used.")
    parser.add_argument("--frame-interval", type=float,
                        help="The time between frames in seconds. The time stamp shows the time in minutes. Without "
                             "it each file's own time step is used.")
    parser.add_argument("--codec", choices=CODECS, default=CODECS[0],
                        help="hevc (default) or h264. H.264 plays in more programs, and its files are larger.")
    parser.add_argument("--quality", type=float, default=DEFAULT_QUALITY,
                        help="The quality from 1 to 100 (default: 65). Higher values give larger files with fewer "
                             "artefacts.")
    parser.add_argument("--cpu", action="store_true", help="Use NumPy even when CUDA is available.")
    args = parser.parse_args(argv)
    if not args.fps > 0:
        parser.error("--fps must be a positive number")
    if not 1 <= args.quality <= 100:
        parser.error("--quality must be between 1 and 100")
    if args.scale_bar is not None and not args.scale_bar > 0:
        parser.error("--scale-bar must be longer than 0 µm")
    for option, value in (("--pixel-size", args.pixel_size), ("--frame-interval", args.frame_interval)):
        if value is not None and not value > 0:
            parser.error(f"{option} must be a positive number")
    if args.composite and args.channel not in (None, ""):
        parser.error("--composite shows several channels and cannot be used with --channel")
    return args


def image(frame, channel, slice_number, backend):
    """Return the image of one channel of a (C, Z, Y, X) frame, which is one slice or the maximum projection."""
    if slice_number is not None:
        return np.asarray(frame[channel, slice_number - 1], dtype=np.float32)
    return backend.max_project(frame, channel)


def levels(img, low, high):
    """Return the image `img` as uint8 levels from 0 to 255, the way the display range of Fiji turns values into levels.

    The value `low` and anything below it become 0, and the value `high` and anything above it become 255. A larger
    `high` shows the image dimmer, and a larger `low` turns more of it black. `high` must be larger than `low`. With
    `low` at 0 and `high` at the brightest 0.5% of the pixels, the result equals that of auto_contrast.
    """
    return np.clip((img - low) / (high - low) * 255, 0, 255).astype(np.uint8)


def white(pixels):
    """Return the value shown at full colour for a channel without a display range. It is the value below which
    PERCENTILE percent of the `pixels` lie. An image with no light at all gets 1, which keeps it black."""
    return float(np.percentile(pixels, PERCENTILE)) or 1.0


def brightness(source, channels, position, slice_number, count, crop, backend):
    """Return the value that is shown at full colour for each channel in `channels` of the file `source`.

    The result is a dictionary from the channel index to the value. The value is the percentile of the pixels of
    CONTRAST_SAMPLES timepoints spread evenly over the first `count` timepoints of embryo `position`. `slice_number`
    picks the slice, and None uses the maximum projection. Only the pixels inside `crop`, as image_box() returns it,
    count. Every fourth pixel is used, which gives the same value to within a gray level and keeps the memory small.
    """
    top, bottom, left, right = crop
    # Pick the timepoints, always including the first and the last.
    n = min(count, CONTRAST_SAMPLES)
    times = [k * (count - 1) // (n - 1) if n > 1 else 0 for k in range(n)]
    values = {c: [] for c in channels}
    for t in times:
        frame = source.read_frame(t, position)
        for c in channels:
            values[c].append(image(frame, c, slice_number, backend)[top:bottom + 1, left:right + 1].ravel()[::4])
    return {c: white(np.concatenate(v)) for c, v in values.items()}


def image_box(source, position, count):
    """Return the smallest box that holds every pixel above 0 of embryo `position` of `source`, in any channel and
    slice and in any of the first `count` timepoints.

    The box is (top, bottom, left, right), the first and last row and the first and last column, with both ends inside
    the box. The timepoints are read in parallel. The result is the whole frame when every pixel is 0.
    """
    boxes = []
    found = ordered_map(lambda t: content_box(source.read_frame(t, position)), count, pipeline_width(source.frame_bytes))
    for t, box in enumerate(found):
        boxes.append(box)
        progress("Finding the black borders", t + 1, count)
    # The boxes do not move, so each one is placed by a transform that leaves it where it is.
    return reached_box(boxes, [np.eye(3)] * len(boxes), (0, 0, 0, 0), source.X, source.Y)


def describe(source, names):
    """Log the pixel size, the stored time between frames and the time between frames measured from the acquisition
    times of `source`, the colour and the display range of each channel under its name in `names`, and the number of
    overlays. A channel without a saved range shows as automatic."""
    size = f"{number(source.vox.x)} µm" if source.vox.x is not None else "not stored"
    step = f"{number(source.period_s)} s" if source.period_s is not None else "not stored"
    measured = measured_step(source.times())
    measured = f"{number(measured)} s" if measured is not None else "no frame times"
    log(f"  Pixel size: {size}, time between frames: {step}, measured: {measured}")
    for name, display in zip(names, source.displays):
        shown = f"{display.range[0]:g} to {display.range[1]:g}" if display.range else "automatic"
        log(f"  Channel {name}: colour {display.end_colour}, range {shown}")
    if source.overlays:
        log(f"  Overlays: {len(source.overlays)}")


def export(args):
    """Write the movies and return their paths. Every setting is checked before the first movie is started, so that a
    wrong setting does not leave some movies written and others missing."""
    backend = get_backend(prefer_gpu=not args.cpu)
    first_path = Path(args.movie)
    sources = []
    try:
        # Open the first movie and report its size and how its channels are shown.
        log(f"Loading {first_path.name} ...")
        a = FrameSource(first_path)
        sources.append(a)
        log(f"  Shape: T={a.T}, P={a.P}, Z={a.Z}, C={a.C}, Y={a.Y}, X={a.X}")
        names_a = list(a.channel_names[:a.C])
        describe(a, names_a)

        # A file without channel names gets ch0, ch1 and so on.
        def name(c):
            return names_a[c] if c < len(names_a) else f"ch{c}"

        # Each movie lists the channels it shows from each file. A composite shows the chosen channels, or every
        # channel when none were chosen. A colour (RGB) file also gives a composite when no channel was chosen, because
        # its red, green and blue together make the picture.
        composite = args.composite or (a.is_rgb and args.channel in (None, ""))
        chosen = args.composite_channels
        if composite and chosen:
            # Find each chosen channel by its index or its name, and keep them in the order of the file.
            found = {resolve_channel(entry.strip(), names_a, a.C, 0, "Composite") for entry in chosen.split(",")}
            channels_a = [sorted(found)]
        elif composite:
            channels_a = [list(range(a.C))]
        elif args.channel is None or args.channel == "":
            channels_a = [[c] for c in range(a.C)]
        else:
            channels_a = [[resolve_channel(args.channel, names_a, a.C, 0, "Export")]]
        b, channels_b = None, []
        if args.compare:
            compare_path = Path(args.compare)
            log(f"Comparing with {compare_path.name}")
            b = FrameSource(compare_path)
            sources.append(b)
            log(f"  Shape: T={b.T}, P={b.P}, Z={b.Z}, C={b.C}, Y={b.Y}, X={b.X}")
            names_b = list(b.channel_names[:b.C])
            describe(b, names_b)

            # The second movie shows the channel with the same name. The channel order can differ between files, and a
            # match by name finds the right channel then. When no name matches, the channel with the same index is
            # used.
            def matching(c):
                if name(c) in names_b:
                    return names_b.index(name(c))
                if c < b.C:
                    return c
                raise ValueError(f"The second movie has no channel {name(c)}. Its channels are {', '.join(names_b)}.")

            if composite and not chosen:
                # A composite of every channel also shows every channel of the second movie.
                channels_b = [list(range(b.C))]
            else:
                channels_b = [[matching(c) for c in channels] for channels in channels_a]
            # A file with one embryo can be compared with every embryo of the first movie. Files with several
            # embryos must hold the same number, and each embryo is then compared with the embryo of the same number.
            if b.P > 1 and b.P != a.P:
                raise ValueError(f"The two movies hold a different number of embryos ({a.P} and {b.P}).")
        # The slice must exist in both movies. A stack that z correction enlarged has more slices than its input.
        if args.slice is not None:
            for path, source in [(first_path, a)] + ([(Path(args.compare), b)] if b else []):
                if not 1 <= args.slice <= source.Z:
                    raise ValueError(f"Slice {args.slice} is outside {path.name}, which has {source.Z} slices.")
        # The two movies can differ in length, for example when z correction dropped timepoints. The export then stops
        # after the shorter movie, because there is nothing to show on the other side.
        # Find the pixel size and the time step of each movie for its time stamp and scale bar. A movie that needs a
        # value its file does not store stops the export here, before any movie is started.
        marks = [find_marks(source, path, args) for source, path in
                 [(a, first_path)] + ([(b, Path(args.compare))] if b else [])]
        T = a.T
        if b is not None and b.T != a.T:
            T = min(a.T, b.T)
            log(f"  The two movies have {a.T} and {b.T} timepoints. The export stops after {T}.")

        # The movies are saved next to the first movie. The name gives the channel, the view and the compared movie.
        # Exports with different settings therefore do not overwrite each other.
        view = f"z{args.slice}" if args.slice is not None else "max"
        versus = f"_vs_{stem_without_ome(Path(args.compare))}" if args.compare else ""
        stem_a = first_path.stem if a.is_nd2 else stem_without_ome(first_path)
        # A composite names every channel it shows, such as composite_GFP_RFP.
        labels = ["_".join((["composite"] if composite else []) + [name(c) for c in channels]).replace(" ", "_")
                  for channels in channels_a]
        written = []
        # Each embryo of an ND2 file gets its own movies.
        for p in range(a.P):
            sides = [(a, channels_a, p)] + ([(b, channels_b, p if b.P > 1 else 0)] if b else [])
            stem = stem_a + (f"_P{p}" if a.P > 1 else "")
            paths = [first_path.parent / f"{stem}_{label}_{view}{versus}.mp4" for label in labels]
            # Leave out the black borders of each movie, which are the rows and columns that are 0 in every channel,
            # slice and timepoint. An alignment adds them when it moves the image. This reads every timepoint once.
            log(f"  Finding the black borders in {T} timepoints ...")
            crops = [image_box(source, q, T) for source, _, q in sides]
            for (source, _, _), (top, bottom, left, right) in zip(sides, crops):
                if (bottom - top + 1, right - left + 1) != (source.Y, source.X):
                    log(f"  Black borders left out: rows {top} to {bottom}, columns {left} to {right}, "
                        f"{right - left + 1} × {bottom - top + 1} px")
            # The two movies sit next to each other. The frame is as wide as both and as tall as the taller one.
            width = sum(right - left + 1 for _, _, left, right in crops)
            height = max(bottom - top + 1 for top, bottom, _, _ in crops)

            # Set the brightness of each channel without a display range from a sample of timepoints spread over the
            # movie. Each side gets its own value, which keeps a dimmer movie from looking darker than the other one.
            # Channels with a display range need no sample.
            whites = None
            if args.contrast == "movie":
                automatic = [sorted({c for movie in channels for c in movie if source.displays[c].range is None})
                             for source, channels, _ in sides]
                if any(automatic):
                    log(f"  Setting the brightness from {min(T, CONTRAST_SAMPLES)} timepoints ...")
                whites = [brightness(source, chosen, q, args.slice, T, crop, backend) if chosen else {}
                          for (source, _, q), chosen, crop in zip(sides, automatic, crops)]

            # Each movie gets the whole image of each file, because Fiji placed its overlays on the whole image. Each
            # channel is turned into levels by its display range, coloured by its colour table, and added to the other
            # channels of the movie, as Fiji's composite view does.
            def frames(t, sides=sides, whites=whites, crops=crops):
                images = [[np.zeros((source.Y, source.X, 3), np.uint16) for source, _, _ in sides]
                          for _ in channels_a]
                for k, ((source, channels, q), (top, bottom, left, right)) in enumerate(zip(sides, crops)):
                    frame = source.read_frame(t, q)
                    for i, movie in enumerate(channels):
                        for c in movie:
                            pixels = image(frame, c, args.slice, backend)
                            display = source.displays[c]
                            # Take the range from the file when it saved one. Otherwise black stays at 0 and full
                            # colour comes from the brightness of the whole movie or of this frame alone. The
                            # brightness leaves out the black borders.
                            if display.range is not None:
                                low, high = display.range
                            else:
                                low, high = 0.0, whites[k][c] if whites else white(pixels[top:bottom + 1, left:right + 1])
                            images[i][k] += display.lut[levels(pixels, low, high)]
                # Colours that add up past full brightness stay at full brightness.
                return [[np.minimum(side, 255).astype(np.uint8) for side in movie] for movie in images]

            # Read the timepoints in parallel and write the frames in order. The overlays are drawn and the sides are
            # joined here, one frame at a time. A failure deletes the partial movies.
            writers = [MovieWriter(path, width, height, args.fps, args.codec, args.quality) for path in paths]
            try:
                frame_bytes = sum(source.frame_bytes for source, _, _ in sides)
                for t, images in enumerate(ordered_map(frames, T, pipeline_width(frame_bytes))):
                    for i, (writer, wholes) in enumerate(zip(writers, images)):
                        writer.append(join_sides(wholes, sides, crops, marks, i, args.slice, t, width, height))
                    progress("Exporting" + (f" (embryo {p})" if a.P > 1 else ""), t + 1, T)
                for writer in writers:
                    writer.close()
            except BaseException:
                for writer in writers:
                    writer.cancel()
                raise
            for path in paths:
                log(f"  Saved {path.name}")
            written += paths
        return written
    finally:
        for source in sources:
            source.close()


def join_sides(wholes, sides, crops, marks, movie, slice_number, t, width, height):
    """Return the frame of `width` by `height` pixels that shows each side of the movie next to the one before it.

    `wholes` holds the whole image of each side as a (height, width, 3) uint8 array. Each side first gets the overlays
    of its file that show on timepoint `t`, counted from 0. Its part inside `crops`, as image_box() returns it, is then
    cut out and gets its time stamp and scale bar in its corners. A shorter side leaves black below it.

    `sides` lists each file with the channels of each movie, and `movie` is the index of this movie. `marks` holds the
    calibration of the time stamp and scale bar of each side, as find_marks() returns it, and None for a side without
    them. An overlay belongs to a channel of the file, and a movie shows the overlays of the first of its channels.
    The red, green and blue channels of a colour file all belong to one channel of the file. `slice_number` picks the
    slice, counted from 1. None stands for the maximum projection, which shows the overlays of slice 1.
    """
    rgb = np.zeros((height, width, 3), np.uint8)
    # Walk through the sides from the left. Each side starts where the one before it ends.
    left = 0
    for whole, (source, channels, _), (top, bottom, first_column, last_column), calibration in zip(
            wholes, sides, crops, marks):
        # Find the channel of the file that the first channel of the movie belongs to, and draw its overlays.
        first = channels[movie][0] // (3 if source.is_rgb else 1)
        draw_overlays(whole, [o for o in source.overlays if o.shows(first + 1, slice_number or 1, t + 1)], 0,
                      source.X, source.Y)
        part = np.ascontiguousarray(whole[top:bottom + 1, first_column:last_column + 1])
        h, w = part.shape[:2]
        if calibration is not None:
            draw_overlays(part, mark_overlays(calibration, t, w, h), 0, w, h)
        rgb[:h, left:left + w] = part
        left += w
    return rgb


def number(value):
    """Return `value` with at most two decimals and without zeros at its end, such as 12, 12.5 or 0.25."""
    return f"{value:.2f}".rstrip("0").rstrip(".")


def find_marks(source, path, args):
    """Return the calibration of the time stamp and scale bar of the file `source` at `path`, or None when
    `args.scale_bar` is not set.

    The result holds the pixel size in micrometres, the time between frames in minutes and the length of the bar in
    micrometres. `args.pixel_size`, in micrometres, and `args.frame_interval`, in seconds, replace the values of the file
    when they are set. A value that neither gives, and a bar wider than the image, raise an error.
    """
    if args.scale_bar is None:
        return None
    size = args.pixel_size if args.pixel_size is not None else source.vox.x
    if size is None:
        raise ValueError(f"{path.name} stores no pixel size. Type in the pixel size for the scale bar.")
    seconds = args.frame_interval if args.frame_interval is not None else time_step(source.period_s, source.times())
    if seconds is None:
        raise ValueError(f"{path.name} stores no time between frames. Type in the time step for the time stamp.")
    if args.scale_bar / size > source.X:
        raise ValueError(f"A scale bar of {number(args.scale_bar)} µm is wider than {path.name}, which is "
                         f"{number(size * source.X)} µm wide.")
    return SimpleNamespace(pixel_size=size, minutes=seconds / 60, bar_length=args.scale_bar)


def mark_overlays(calibration, t, width, height):
    """Return the time stamp and the scale bar of timepoint `t`, counted from 0, as overlays of an image of `width` by
    `height` pixels. `calibration` comes from find_marks().

    The time stamp sits at the top left and gives the minutes since the first frame. The scale bar sits at the bottom
    right with its length written above it. Both are white and in bold. Their size grows with the image. The text is a
    fortieth of the shorter side of the image tall, and at least 12 pixels. The bar is a quarter of the text height
    thick, and at least 2 pixels. The gap to the edges of the image is as large as the text.
    """
    size = max(12, round(min(width, height) / 40))
    thickness = max(2, round(size / 4))
    line = size * 1.25
    white = b"\xff\xff\xff\xff"

    # Make an overlay of the rectangle at (x, y) with the given width and height, in pixels with fractions.
    def box(x, y, w, h):
        roi = roifile.ImagejRoi()
        roi.roitype = roifile.ROI_TYPE.RECT
        # This option tells Fiji and the painter that the box is stored with fractions of a pixel.
        roi.options |= roifile.ROI_OPTIONS.SUB_PIXEL_RESOLUTION
        roi.xd, roi.yd, roi.widthd, roi.heightd = x, y, w, h
        return roi

    # Make a text overlay in white bold sans serif, at the left of its box or at its centre.
    def text(string, x, y, w, centred):
        roi = box(x, y, w, line)
        roi.subtype = roifile.ROI_SUBTYPE.TEXT
        roi.text, roi.text_name, roi.text_size, roi.text_style = string, "SansSerif", size, 1
        roi.text_justification = 1 if centred else 0
        roi.stroke_color = white
        return roi

    # The bar ends one text height from the right and the bottom edges. Its label is centred on the bar, in a box of
    # one line just above it. The time stamp is one line at the top left, one text height from both edges.
    length = calibration.bar_length / calibration.pixel_size
    bar_x, bar_y = width - size - length, height - size - thickness
    bar = box(bar_x, bar_y, length, thickness)
    bar.fill_color = white
    return [Overlay(text(f"{number(t * calibration.minutes)} min", size, size, width - 2 * size, False)),
            Overlay(bar),
            Overlay(text(f"{number(calibration.bar_length)} \u00b5m", bar_x, bar_y - line, length, True))]


def convert(args):
    """Convert the movie `args.movie` to an MP4 next to it with the codec and quality in `args`, and return the path
    of the MP4. The MP4 takes the name of the movie, with _converted added when the movie is already an MP4."""
    source = Path(args.movie)
    name = f"{source.stem}_converted.mp4" if source.suffix.lower() == ".mp4" else f"{source.stem}.mp4"
    destination = source.with_name(name)
    log(f"Converting {source.name} ...")
    convert_movie(source, destination, args.codec, args.quality)
    log(f"  Saved {destination.name}")
    return destination


def main(argv=None):
    args = parse_args(argv)
    start = time.time()
    convert(args) if args.convert else export(args)
    log(f"\nFinished in {time.time() - start:.1f} s")


if __name__ == "__main__":
    sys.exit(main())
