"""This module reads how a file asks for its channels to be shown, and the overlays that Fiji saved with it.

A channel is shown through a colour table and a display range, as in Fiji. The colour table gives the colour of each of
the 256 gray levels. The display range gives the value that is shown as black and the value that is shown at full
colour. Both come from the ImageJ metadata that Fiji writes, from the colour palette of a TIFF, from the channel colours
of an OME-TIFF or from an ND2 file. The overlays are the shapes and text that Fiji draws over an image, such as scale
bars and time stamps. The roifile package decodes them.
"""

import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass

import numpy as np
import roifile

from units import LENGTH_UNITS, scaled


@dataclass
class ChannelDisplay:
    """The colour table and the display range of one channel.

    `lut` is a (256, 3) uint8 array that holds the red, green and blue of each gray level, from 0 for black to 255 for
    full colour. `range` holds the value shown as black and the value shown at full colour, in the units of the pixel
    values. A wider range shows the channel dimmer. None means that the file saved no range, and the export then sets
    the brightness from the pixels.
    """
    lut: np.ndarray
    range: tuple | None = None

    @property
    def end_colour(self):
        """The colour of the brightest level as (red, green, blue). OME stores this colour as the colour of the
        channel."""
        return tuple(int(v) for v in self.lut[255])


def ramp(red, green, blue, value_range=None):
    """Return a display whose colour grows in a straight line from black to the colour (red, green, blue).

    Each of `red`, `green` and `blue` runs from 0 to 255. A larger value gives more of that colour at the top of the
    table, and 0 leaves the colour out. `value_range` is the display range of the channel, and None leaves the range to
    be set from the pixels.
    """
    # Level k of the table holds k / 255 of the full colour, rounded to whole levels.
    levels = np.arange(256, dtype=np.float64)[:, None] / 255
    lut = np.round(levels * np.array([red, green, blue], dtype=np.float64)).astype(np.uint8)
    return ChannelDisplay(lut, value_range)


def gray(value_range=None):
    """Return a display that shows the channel in gray. `value_range` works as in ramp()."""
    return ramp(255, 255, 255, value_range)


# ── Channel colours ──────────────────────────────────────────────────────────

# The colours that the guesses below choose from, as red, green and blue.
RED, GREEN, BLUE = (255, 0, 0), (0, 255, 0), (0, 0, 255)
CYAN, MAGENTA, YELLOW, WHITE = (0, 255, 255), (255, 0, 255), (255, 255, 0), (255, 255, 255)
# The names of transmitted light channels, which show the sample without a dye and stay gray. A name counts when one of
# its words, split at anything that is not a letter, a digit or a hyphen, is one of these.
TRANSMITTED_WORDS = {"td", "bf", "brightfield", "dic", "trans", "transmitted", "phase", "tl", "pmt-t", "dodt"}
# Parts of dye and protein names and the colour that microscopists show them in. The name of a channel is written in
# lower case without spaces and other marks, and the first part found in it decides. Longer parts come before shorter
# ones that they contain, such as cy55 before cy5.
DYE_COLOURS = [
    ("dapi", BLUE), ("hoechst", BLUE), ("bfp", BLUE), ("alexa405", BLUE), ("af405", BLUE),
    ("cfp", CYAN), ("cerulean", CYAN), ("turquoise", CYAN),
    ("yfp", YELLOW), ("venus", YELLOW), ("citrine", YELLOW),
    ("gfp", GREEN), ("fitc", GREEN), ("alexa488", GREEN), ("af488", GREEN), ("neongreen", GREEN), ("cy2", GREEN),
    ("cy55", MAGENTA), ("cy5", MAGENTA), ("cy7", MAGENTA), ("alexa647", MAGENTA), ("af647", MAGENTA),
    ("farred", MAGENTA), ("irfp", MAGENTA),
    ("rfp", RED), ("cherry", RED), ("tomato", RED), ("scarlet", RED), ("tritc", RED), ("cy3", RED),
    ("texasred", RED), ("alexa568", RED), ("alexa594", RED), ("af568", RED), ("af594", RED), ("dsred", RED),
    ("ruby", RED), ("kate", RED),
]
# The colours that Fiji gives channels without a colour, in the order of the channels.
FIJI_ORDER = [RED, GREEN, BLUE, WHITE, CYAN, MAGENTA, YELLOW]


def is_transmitted(name):
    """Return True when the channel `name` holds transmitted light, such as brightfield or DIC."""
    words = re.split(r"[^0-9a-z-]+", str(name).lower())
    return any(word in TRANSMITTED_WORDS for word in words)


def excitation_colour(nm):
    """Return the colour of a channel from the wavelength of the laser or light that excites it, in nanometres. The
    usual laser lines fall in the middle of each band. 405 nm gives blue, 445 nm cyan, 488 nm green, 514 nm yellow,
    561 nm red and 640 nm magenta, which stands for the far red that the eye cannot see."""
    for limit, colour in ((430, BLUE), (470, CYAN), (500, GREEN), (530, YELLOW), (600, RED)):
        if nm < limit:
            return colour
    return MAGENTA


def emission_colour(nm):
    """Return the colour of a channel from the wavelength of the light it gives off, in nanometres. Each band holds the
    light of the usual dyes of that colour, such as 460 nm for DAPI, 510 nm for GFP, 610 nm for mCherry and 670 nm for
    Cy5."""
    for limit, colour in ((470, BLUE), (500, CYAN), (560, GREEN), (580, YELLOW), (650, RED)):
        if nm < limit:
            return colour
    return MAGENTA


def guessed_displays(names, excitations=None, emissions=None):
    """Return a display for each channel of a file that stores no colours, chosen the way a microscopist would.

    `names` holds the channel names. `excitations` and `emissions` hold the wavelengths of each channel in nanometres,
    with None where they are not known, and None for the whole list when the file records none. Each channel takes the
    first colour that one of these gives. A transmitted light channel is gray. A wavelength of excitation, then one of
    emission, then a known dye or protein in the name gives its colour. Any other channel takes the next colour of
    Fiji's order of red, green, blue and gray, counted among the channels that reach this step. A file with only one
    channel stays gray when nothing else decides, as Fiji shows it.
    """
    displays, following = [], 0
    for i, name in enumerate(names):
        excitation = excitations[i] if excitations is not None and i < len(excitations) else None
        emission = emissions[i] if emissions is not None and i < len(emissions) else None
        compact = re.sub(r"[^0-9a-z]", "", str(name).lower())
        dye = next((colour for part, colour in DYE_COLOURS if part in compact), None)
        if is_transmitted(name):
            colour = WHITE
        elif excitation is not None:
            colour = excitation_colour(excitation)
        elif emission is not None:
            colour = emission_colour(emission)
        elif dye is not None:
            colour = dye
        elif len(names) == 1:
            colour = WHITE
        else:
            colour = FIJI_ORDER[following % len(FIJI_ORDER)]
            following += 1
        displays.append(ramp(*colour))
    return displays



def ome_colour_int(rgb):
    """Return the OME Color attribute of a colour (red, green, blue), each from 0 to 255.

    OME packs red, green, blue and alpha into one signed whole number of 32 bits, with red in the highest byte and alpha
    in the lowest. Alpha is always 255, which means fully opaque.
    """
    # Pack the four bytes, then read the number as signed, the way OME stores it.
    red, green, blue = rgb
    value = (red << 24) | (green << 16) | (blue << 8) | 255
    return value - (1 << 32) if value >= 1 << 31 else value


def ome_channels(ome_xml):
    """Return the Channel elements of the first image in the OME-XML text `ome_xml`, in the order of the channels."""
    root = ET.fromstring(ome_xml)
    ns = root.tag.split("}")[0] + "}" if "}" in root.tag else ""
    pixels = root.find(f".//{ns}Pixels")
    return pixels.findall(f"{ns}Channel") if pixels is not None else []


def ome_wavelengths(ome_xml, n_channels):
    """Return the excitation and the emission wavelength of each of the `n_channels` channels of an OME-TIFF, in
    nanometres, from its OME-XML text `ome_xml`.

    Each result is a list with None for a channel without that wavelength, or for one in a unit that is not a length.
    OME uses nanometres when a wavelength names no unit. A result is None when no channel records that wavelength.
    """
    channels = ome_channels(ome_xml)[:n_channels]
    results = []
    for key in ("ExcitationWavelength", "EmissionWavelength"):
        # Turn each wavelength into micrometres in its own unit, then into nanometres.
        values = [scaled(ch.get(key), ch.get(key + "Unit", "nm"), LENGTH_UNITS) for ch in channels]
        values = [v * 1000 if v is not None and v > 0 else None for v in values]
        values += [None] * (n_channels - len(values))
        results.append(values if any(v is not None for v in values) else None)
    return tuple(results)


def ome_displays(ome_xml, n_channels, start):
    """Return a display for each of the `n_channels` channels of an OME-TIFF from its OME-XML text `ome_xml`.

    `start` holds a display for each channel that the file would get without colours of its own. A channel with a
    Color attribute gets a table from black to that colour instead. OME stores no display range, and every range is
    left as it is in `start`.
    """
    # Start with the given displays, then colour each channel that names a colour.
    displays = list(start)
    for i, channel in enumerate(ome_channels(ome_xml)[:n_channels]):
        colour = channel.get("Color")
        if colour is not None:
            # Read the signed number as its four bytes, red first.
            value = int(colour) & 0xFFFFFFFF
            displays[i] = ramp(value >> 24 & 255, value >> 16 & 255, value >> 8 & 255)
    return displays


def imagej_displays(tif, n_channels, start):
    """Return the displays of the `n_channels` channels of an ImageJ TIFF `tif`.

    `start` holds the displays the file has without the settings of Fiji, and each part that Fiji saved replaces the
    matching part of them. The colour tables come from the LUTs of Fiji when there is one for each channel, or else
    from the colour palette of the TIFF. The display ranges come from the Ranges of Fiji, or from min and max for a file
    of one channel. In its grayscale mode Fiji shows every channel in gray and ignores its colour tables, and this
    function does the same.
    """
    meta = tif.imagej_metadata or {}
    displays = list(start)
    # A colour table for each channel. Fiji stores each one as 256 reds, then 256 greens, then 256 blues.
    luts = meta.get("LUTs")
    palette = tif.pages[0].colormap
    if luts is not None and len(luts) == n_channels:
        displays = [ChannelDisplay(np.asarray(lut, dtype=np.uint8).T.copy()) for lut in luts]
    elif palette is not None and palette.shape == (3, 256):
        # A TIFF palette holds levels from 0 to 65535, which are scaled down to the range from 0 to 255. A palette whose
        # levels already lie from 0 to 255 is kept as it is.
        table = palette if palette.max() <= 255 else palette >> 8
        displays = [ChannelDisplay(np.asarray(table, dtype=np.uint8).T.copy()) for _ in range(n_channels)]
    # The grayscale mode of Fiji shows every channel in gray.
    if str(meta.get("mode", "")).lower() == "grayscale":
        displays = [gray() for _ in range(n_channels)]
    # A display range for each channel, stored as pairs of the lowest and highest value.
    ranges = meta.get("Ranges")
    if ranges is not None and len(ranges) == 2 * n_channels:
        pairs = [(float(ranges[2 * i]), float(ranges[2 * i + 1])) for i in range(n_channels)]
    elif n_channels == 1 and "min" in meta and "max" in meta:
        pairs = [(float(meta["min"]), float(meta["max"]))]
    else:
        pairs = [None] * n_channels
    # Keep the range of `start` where Fiji saved none, or where the saved range is empty.
    for display, pair in zip(displays, pairs):
        display.range = pair if pair is not None and pair[1] > pair[0] else display.range
    return displays


def nd2_displays(channels, excitations, emissions):
    """Return a display for each channel in `channels`, the channel metadata of an ND2 file. Each display runs from
    black to the colour that the microscope software gave the channel. A channel that NIS gave no colour, which the
    nd2 package reads as black, gets the colour that its wavelengths in `excitations` and `emissions`, in nanometres,
    or its name suggest."""
    guesses = guessed_displays([c.channel.name for c in channels], excitations, emissions)
    return [ramp(c.channel.color.r, c.channel.color.g, c.channel.color.b)
            if (c.channel.color.r, c.channel.color.g, c.channel.color.b) != (0, 0, 0) else guess
            for c, guess in zip(channels, guesses)]


# ── Overlays ─────────────────────────────────────────────────────────────────


@dataclass
class Overlay:
    """One overlay and the channel, slice and frame it shows on.

    `roi` is the overlay as roifile decodes it. `channel`, `slice` and `frame` count from 1. A value of 0 means that the
    overlay shows on every channel, every slice or every frame.
    """
    roi: roifile.ImagejRoi
    channel: int = 0
    slice: int = 0
    frame: int = 0

    def shows(self, channel, slice_number, frame):
        """Return True when the overlay shows on this channel, slice and frame, each counted from 1."""
        # The overlay shows when each of its positions is 0 or equals the position asked for.
        return all(own == 0 or own == wanted for own, wanted in
                   ((self.channel, channel), (self.slice, slice_number), (self.frame, frame)))


def imagej_overlays(tif, n_channels, n_slices):
    """Return the overlays that Fiji saved with the TIFF `tif`, which has `n_channels` channels and `n_slices` slices.

    An overlay of a hyperstack names its channel, slice and frame. An overlay of a plain stack names its place in the
    stack instead. That place is turned into a channel, a slice and a frame in the order Fiji uses for the images of a
    stack. The channel changes fastest, then the slice, then the frame. An overlay that names neither shows everywhere.
    """
    blobs = (tif.imagej_metadata or {}).get("Overlays")
    if blobs is None:
        return []
    overlays = []
    # A file with one overlay stores its bytes on their own, and a file with several stores a list.
    for blob in [blobs] if isinstance(blobs, bytes) else blobs:
        roi = roifile.ImagejRoi.frombytes(blob)
        if roi.c_position or roi.z_position or roi.t_position:
            overlays.append(Overlay(roi, roi.c_position, roi.z_position, roi.t_position))
        elif roi.position:
            index = roi.position - 1
            overlays.append(Overlay(roi, index % n_channels + 1, index // n_channels % n_slices + 1,
                                    index // (n_channels * n_slices) + 1))
        else:
            overlays.append(Overlay(roi))
    return overlays
