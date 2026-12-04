"""Shared I/O, image processing and helpers for the drift-correction tools.

The results match the Swift app (DriftCorrect for Apple silicon):
- Every threshold YAML setting is used (method, invert, levels, selected
  classes, block size, per-timepoint parameters).
- The Gaussian always follows scipy (reflect edges); the shift mode is a
  choice: "subpixel" (scipy bilinear) or "integer" (whole pixels).
- Concatenated TIFFs keep the stored sample type.
- Multi-level Otsu runs in float64 (multi_otsu.py).

The heavy per-frame work (Z projection, Gaussian, shift) goes through
backend.py, which uses CUDA when available and NumPy/SciPy otherwise.
"""

import json
import os
import sys
import threading
import uuid
import xml.etree.ElementTree as ET
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import tifffile
import yaml
from scipy.ndimage import label

from backend import get_backend
from imagej_metadata import (guessed_displays, imagej_displays, imagej_overlays, nd2_displays, ome_colour_int,
                             ome_displays, ome_wavelengths, ramp)
from units import LENGTH_UNITS, TIME_UNITS, scaled, unit_size
from multi_otsu import MAX_OTSU_LEVELS, MULTIOTSU_NBINS, multiotsu_thresholds_and_classes

# ── General helpers ──────────────────────────────────────────────────────────


def log(msg=""):
    print(msg, flush=True)


def progress(phase, current, total):
    """Machine-readable progress line for the GUIs (they parse lines starting with @progress)."""
    print(f"@progress {current} {total} {phase}", flush=True)


def physical_memory():
    """Total RAM in bytes (Windows, macOS, Linux)."""
    try:
        if sys.platform == "win32":
            import ctypes

            class MemoryStatus(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("sullAvailExtendedVirtual", ctypes.c_ulonglong)]
            status = MemoryStatus()
            status.dwLength = ctypes.sizeof(MemoryStatus)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
            return int(status.ullTotalPhys)
        return int(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"))
    except Exception:
        return 8 << 30


def pipeline_width(frame_bytes):
    """Frames in flight: bounded to about 2 GB and to the CPU count."""
    by_memory = max(1, (2 << 30) // max(1, frame_bytes))
    return max(2, min(os.cpu_count() or 4, 8, by_memory))


def ordered_map(fn, count, width):
    """Yield fn(0), fn(1), ... in order while up to `width` calls run in threads.

    NumPy, SciPy, tifffile and CuPy release the GIL in their heavy parts, so
    disk reads, GPU work and CPU analysis of several frames overlap.
    """
    if count <= 0:
        return
    with ThreadPoolExecutor(max_workers=max(1, width)) as pool:
        pending = deque()
        next_index = 0
        try:
            for i in range(count):
                while next_index < count and next_index < i + width:
                    pending.append(pool.submit(fn, next_index))
                    next_index += 1
                yield pending.popleft().result()
        finally:
            for f in pending:
                f.cancel()


def stem_without_ome(path):
    stem = Path(path).stem
    return stem[:-4] if stem.endswith(".ome") else stem


# ── Threshold parameters (YAML) ──────────────────────────────────────────────


# The point of the embryo mask that stands for the position of the body. The centroid is the mean row and column
# of the mask pixels. The median is their middle row and column, which a small part of the mask that reaches far
# from the body moves less.
MASK_CENTRES = ("centroid", "median")


def normalize_threshold_params(params):
    """Complete a threshold parameter dict with defaults."""
    out = dict(params)
    out["method"] = out.get("method", "percentile")
    out["block_size"] = out.get("block_size", 64)
    out["invert"] = out.get("invert", False)
    out["levels"] = out.get("levels", 3)
    out["selected_levels"] = out.get("selected_levels", None)
    # The centre of the mask is its centroid in files from before the setting existed.
    out["centre"] = out.get("centre", "centroid")
    if out["centre"] not in MASK_CENTRES:
        raise ValueError(f"The centre in the threshold parameters must be centroid or median, and it is {out['centre']}")
    return out


def get_threshold_params_for_timepoint(cfg, t):
    """Parameters for timepoint t: timepoint_parameters[t] when present, else parameters."""
    per_t = cfg.get("timepoint_parameters")
    if per_t is None:
        return normalize_threshold_params(cfg["parameters"])
    if t < 0 or t >= len(per_t):
        raise IndexError(f"timepoint_parameters has {len(per_t)} entries, cannot read T={t}")
    return normalize_threshold_params(per_t[t])


def load_threshold_yaml(path):
    with open(path) as f:
        return yaml.safe_load(f)


# ── ND2 input ────────────────────────────────────────────────────────────────


class ND2Reader:
    """Frames of an ND2 file as (C, Z, Y, X), addressed by axis name.

    Works for any loop order and for files without a P, Z, T or C axis (the
    old code assumed the shape (T, P, Z, C, Y, X)).
    """

    def __init__(self, path):
        import nd2

        self.path = Path(path)
        self._f = nd2.ND2File(path)
        sizes = dict(self._f.sizes)
        if "S" in sizes:
            raise ValueError(f"{self.path.name} is an RGB ND2 file; only monochrome channels are supported.")
        if sizes.get("U", 1) != 1:
            raise ValueError(f"{self.path.name} has a custom loop axis (U), which the pipeline does not support.")
        self.T, self.P, self.Z = sizes.get("T", 1), sizes.get("P", 1), sizes.get("Z", 1)
        self.C, self.Y, self.X = sizes.get("C", 1), sizes["Y"], sizes["X"]
        self._coord_axes = [k for k in sizes if k not in ("C", "Y", "X", "S")]
        self._coord_shape = [sizes[k] for k in self._coord_axes]
        self.dtype = np.dtype(self._f.dtype)
        self.channel_names = [ch.channel.name for ch in self._f.metadata.channels]
        if len(self.channel_names) < self.C:
            self.channel_names += [f"ch{i}" for i in range(len(self.channel_names), self.C)]
        # The wavelength of the light that excites each channel and of the light it gives off, in nanometres, as NIS
        # records them for the dye or the filters. An entry is None for a channel without one, such as transmitted
        # light, and a list is None when no channel has one.
        channels = self._f.metadata.channels
        self.excitations = [c.channel.excitationLambdaNm for c in channels]
        self.emissions = [c.channel.emissionLambdaNm for c in channels]
        self.excitations = self.excitations if any(v is not None for v in self.excitations) else None
        self.emissions = self.emissions if any(v is not None for v in self.emissions) else None
        # Each channel is shown in the colour that the microscope software gave it. A channel without one gets the
        # colour that its wavelengths or its name suggest.
        self.displays = nd2_displays(channels, self.excitations, self.emissions)
        self.displays += guessed_displays(self.channel_names, self.excitations, self.emissions)[len(self.displays):]
        self.vox = self._f.voxel_size()
        self.period_s = next((lp.parameters.periodMs / 1000.0 for lp in self._f.experiment if lp.type == "TimeLoop"), None)
        self._lock = threading.Lock()
        # The time at which the first slice of every timepoint was taken, in seconds from the start of the acquisition,
        # with one list for each position. NIS records the time of every frame.
        self.timepoint_times = [[self._f.frame_metadata(self._seq(t, p, 0)).channels[0].time.relativeTimeMs / 1000
                                 for t in range(self.T)] for p in range(self.P)]

    @property
    def frame_bytes(self):
        return self.C * self.Z * self.Y * self.X * self.dtype.itemsize

    def _seq(self, t, p, z):
        if not self._coord_axes:
            return 0
        coords = {"T": t, "P": p, "Z": z}
        return int(np.ravel_multi_index(tuple(coords.get(a, 0) for a in self._coord_axes), self._coord_shape))

    def read_frame(self, t, p=0):
        out = np.empty((self.C, self.Z, self.Y, self.X), dtype=self.dtype)
        for z in range(self.Z):
            with self._lock:
                plane = np.array(self._f.read_frame(self._seq(t, p, z)), copy=True)
            out[:, z] = plane.reshape(self.C, self.Y, self.X)
        return out

    def close(self):
        self._f.close()


# ── TIFF input ───────────────────────────────────────────────────────────────


def _tif_metadata(tif, n_channels):
    """Return the channel names, the voxel size, the time between frames and the time of each timepoint of a TIFF.

    The voxel size holds x, y and z in micrometres. The time between frames is in seconds. The time of each timepoint
    is a list of seconds from the start of the movie, which DriftCorrect writes when it leaves timepoints out. Every
    value is turned into these units, whatever units the file names. A value that the file does not store, or stores
    in an unknown unit, is None. The metadata comes from the JSON description that tifffile writes, from OME-XML, from
    the description and the resolution tags of Fiji, or from the resolution tags of a plain TIFF, in that order.
    """
    desc = tif.pages[0].description or ""
    names = [f"ch{i}" for i in range(n_channels)]
    vox = SimpleNamespace(x=None, y=None, z=None)
    period, times = None, None
    page = tif.pages[0]

    # Read the pixels in one resolution unit from tag 282 or 283. A missing tag or a zero gives None.
    def resolution(axis):
        tag = page.tags.get(axis.upper() + "Resolution")
        if tag is None:
            return None
        numerator, denominator = tag.value
        return numerator / denominator if numerator > 0 and denominator > 0 else None

    # The JSON description that tifffile writes. Its units are micrometres and seconds unless it names others.
    try:
        meta = json.loads(desc)
    except ValueError:
        meta = None
    if isinstance(meta, dict):
        channel = meta.get("Channel", {})
        if isinstance(channel, dict) and "Name" in channel:
            names = [channel["Name"]] if isinstance(channel["Name"], str) else list(channel["Name"])
        vox = SimpleNamespace(**{axis: scaled(meta.get(f"PhysicalSize{axis.upper()}"),
                                              meta.get(f"PhysicalSize{axis.upper()}Unit", "µm"), LENGTH_UNITS)
                                 for axis in "xyz"})
        return names, vox, scaled(meta.get("TimeIncrement"), meta.get("TimeIncrementUnit", "s"), TIME_UNITS), None

    if tif.ome_metadata:
        # OME-XML. OME uses µm and s when a value names no unit.
        root = ET.fromstring(tif.ome_metadata)
        ns = root.tag.split("}")[0] + "}" if "}" in root.tag else ""
        p = root.find(f".//{ns}Pixels")
        chans = p.findall(f"{ns}Channel")
        if chans:
            names = [ch.get("Name", f"ch{i}") for i, ch in enumerate(chans)]
        vox = SimpleNamespace(**{axis: scaled(p.get(f"PhysicalSize{axis.upper()}"),
                                              p.get(f"PhysicalSize{axis.upper()}Unit", "µm"), LENGTH_UNITS)
                                 for axis in "xyz"})
        period = scaled(p.get("TimeIncrement"), p.get("TimeIncrementUnit", "s"), TIME_UNITS)
        # The time of the first slice of channel 0 is the time of its timepoint. They are kept only when every
        # timepoint has one.
        found = {}
        for plane in p.findall(f"{ns}Plane"):
            if plane.get("TheC", "0") == "0" and plane.get("TheZ", "0") == "0":
                value = scaled(plane.get("DeltaT"), plane.get("DeltaTUnit", "s"), TIME_UNITS)
                if value is not None:
                    found[int(plane.get("TheT", "0"))] = value
        size_t = int(p.get("SizeT", "1"))
        if size_t > 0 and all(t in found for t in range(size_t)):
            times = [found[t] for t in range(size_t)]
    elif tif.is_imagej:
        # Fiji stores the pixels in one unit of length in the resolution tags, and the unit, the distance between
        # slices and the time between frames in its description. y and z can name their own units. A file without a
        # unit is not calibrated, and its sizes stay None. The time unit is seconds when none is named.
        meta = tif.imagej_metadata or {}
        unit = meta.get("unit", "")
        for axis in "xy":
            size, pixels = unit_size(meta.get(f"{axis}unit", unit), LENGTH_UNITS), resolution(axis)
            setattr(vox, axis, size / pixels if size is not None and pixels is not None else None)
        spacing = scaled(meta.get("spacing"), meta.get("zunit", unit), LENGTH_UNITS)
        vox.z = spacing if spacing is not None and spacing > 0 else None
        interval = scaled(meta.get("finterval"), meta.get("tunit", "sec"), TIME_UNITS)
        period = interval if interval is not None and interval > 0 else None
    elif page.tags.get("ResolutionUnit") is not None and page.tags["ResolutionUnit"].value == 3:
        # A plain TIFF gives its pixel size only in pixels per centimetre. A resolution per inch is left out, because
        # programs write it for printing, such as 72 pixels per inch, and it says nothing about the sample.
        for axis in "xy":
            pixels = resolution(axis)
            setattr(vox, axis, 1e4 / pixels if pixels is not None else None)
    return names, vox, period, times


def _stack_shape(tif):
    """(T, C, Z, Y, X) and page strides of series 0, with singleton axes kept, and the number of samples of each
    pixel. A colour (RGB) image has 3 samples, which must follow one another in each pixel, and other images have 1."""
    # Find the axes of the series and count the samples of each pixel. Colours stored in separate planes are refused.
    s = tif.series[0]
    axes = s.get_axes(False) if hasattr(s, "get_axes") else s.axes
    shape = s.get_shape(False) if hasattr(s, "get_shape") else s.shape
    samples = shape[axes.index("S")] if "S" in axes else 1
    if samples > 1 and axes[-1] != "S":
        raise ValueError(f"{Path(tif.filehandle.path).name} stores its colours in separate planes, which is not "
                         "supported. Save it from Fiji as an RGB TIFF.")
    dims = dict(T=1, C=1, Z=1)
    page_axes = []
    for a, n in zip(axes, shape):
        if a in "YXS":
            continue
        key = a if a in "TCZ" else "T"  # other stack axes (Q, I, ...) count as time
        dims[key] *= n
        page_axes.append((key, n))
    # Row-major page order over the non-image axes.
    strides = dict(T=0, C=0, Z=0)
    step = 1
    for key, n in reversed(page_axes):
        if n > 1 and strides[key] == 0:
            strides[key] = step
        step *= n
    Y, X = shape[axes.index("Y")], shape[axes.index("X")]
    return (dims["T"], dims["C"], dims["Z"], Y, X), strides, samples


class TiffStack:
    """A TIFF as (T, C, Z, Y, X), read one timepoint at a time.

    A colour (RGB) TIFF, such as a stack that Fiji flattened, is read as three channels for each channel of the file,
    shown in red, green and blue. `displays` holds the colour table and the display range of each channel, and
    `overlays` holds the overlays Fiji saved with the file.
    """

    def __init__(self, path):
        self.path = Path(path)
        self._tif = tifffile.TiffFile(path)
        file_shape, self._strides, self.samples = _stack_shape(self._tif)
        self.is_rgb = self.samples > 1
        T, file_channels, Z, Y, X = file_shape
        self.shape = (T, file_channels * self.samples, Z, Y, X)
        self.T, self.C, self.Z, self.Y, self.X = self.shape
        self._series = self._tif.series[0]
        self.dtype = np.dtype(self._series.dtype)
        self.channel_names, self.vox, self.period_s, self.time_offsets = _tif_metadata(self._tif, file_channels)
        self.ome_metadata = self._tif.ome_metadata
        # The wavelengths of each channel in nanometres, which only an OME-TIFF records.
        self.excitations, self.emissions = (ome_wavelengths(self.ome_metadata, file_channels) if self.ome_metadata
                                            else (None, None))
        if self.is_rgb:
            # Each channel of the file becomes a red, a green and a blue channel. Colours stored from 0 to 255 are shown as
        # stored, and other colours get their range from the pixels.
            colours = ("red", "green", "blue")[:self.samples]
            names = self.channel_names[:file_channels]
            self.channel_names = [c if file_channels == 1 else f"{n}_{c}" for n in names for c in colours]
            full = (0.0, 255.0) if self.dtype == np.uint8 else None
            self.displays = [ramp(*(255 if k == i else 0 for k in range(3)), full)
                             for _ in range(file_channels) for i in range(self.samples)]
        else:
            # Start from the colours that the wavelengths and the channel names suggest. The channel colours of an
            # OME-TIFF replace them, and the colour tables and display ranges that Fiji saved replace those.
            names = [self.channel_names[c] if c < len(self.channel_names) else f"ch{c}" for c in range(self.C)]
            self.displays = guessed_displays(names, self.excitations, self.emissions)
            if self.ome_metadata:
                self.displays = ome_displays(self.ome_metadata, self.C, self.displays)
            if self._tif.is_imagej:
                self.displays = imagej_displays(self._tif, self.C, self.displays)
        self.overlays = imagej_overlays(self._tif, file_channels, Z) if self._tif.is_imagej else []
        self._lock = threading.Lock()
        self._mapped_planes = None
        if self._tif.is_imagej and len(self._series.pages) < self.T * self.C * self.Z:
            # Large ImageJ stacks can store all planes after a single IFD.
            # Reuse the same plane indices without materializing the whole stack.
            try:
                self._mapped_planes = tifffile.memmap(path, series=0, mode="r").reshape(
                    -1, self.Y, self.X, self.samples)
            except Exception:
                self._tif.close()
                raise

    @property
    def frame_bytes(self):
        return self.C * self.Z * self.Y * self.X * self.dtype.itemsize

    def page_index(self, t, c, z):
        s = self._strides
        return t * s["T"] + c * s["C"] + z * s["Z"]

    def read_pages(self, indices):
        """Return the pages at `indices` as (pages, Y, X), or as (pages, Y, X, samples) for a colour TIFF."""
        with self._lock:
            if self._mapped_planes is None:
                data = self._tif.asarray(key=list(indices), series=0)
            else:
                # Allocate only the requested planes, with the usual native dtype.
                data = np.empty((len(indices), self.Y, self.X, self.samples), dtype=self.dtype)
                for i, index in enumerate(indices):
                    data[i] = self._mapped_planes[index]
        shape = (len(indices), self.Y, self.X) + ((self.samples,) if self.is_rgb else ())
        return data.reshape(shape)

    def read_frame(self, t):
        file_channels = self.C // self.samples
        idx = [self.page_index(t, c, z) for c in range(file_channels) for z in range(self.Z)]
        pages = self.read_pages(idx)
        if not self.is_rgb:
            return pages.reshape(self.C, self.Z, self.Y, self.X)
        # Move the red, green and blue of each pixel into channels that follow each channel of the file.
        pages = pages.reshape(file_channels, self.Z, self.Y, self.X, self.samples)
        return np.ascontiguousarray(pages.transpose(0, 4, 1, 2, 3)).reshape(self.C, self.Z, self.Y, self.X)

    def close(self):
        if self._mapped_planes is not None:
            self._mapped_planes._mmap.close()
            self._mapped_planes = None
        self._tif.close()


class FrameSource:
    """Common (t, p) → (C, Z, Y, X) access for a TIFF stack or an ND2 file."""

    def __init__(self, path):
        path = Path(path)
        self.is_nd2 = path.suffix.lower() == ".nd2"
        if self.is_nd2:
            r = ND2Reader(path)
            self.T, self.P, self.C, self.Z, self.Y, self.X = r.T, r.P, r.C, r.Z, r.Y, r.X
        else:
            r = TiffStack(path)
            self.T, self.C, self.Z, self.Y, self.X = r.shape
            self.P = 1
        self.reader = r
        self.dtype = r.dtype
        self.channel_names, self.vox, self.period_s = r.channel_names, r.vox, r.period_s
        # The time at which the first slice of every timepoint was taken, in seconds, with one list for each position.
        # An ND2 file records it for every frame. An OME-TIFF stores it when DriftCorrect or the microscope wrote it.
        # It is None when the file does not record it. The wavelengths of each channel are in nanometres.
        if self.is_nd2:
            self.timepoint_times = r.timepoint_times
        else:
            self.timepoint_times = [r.time_offsets] if r.time_offsets is not None else None
        self.excitations, self.emissions = r.excitations, r.emissions
        self.frame_bytes = r.frame_bytes
        # Keep how each channel is shown, the overlays that Fiji saved, and whether the channels are the red, green and
        # blue of colour images. An ND2 file has no overlays and no colour images.
        self.displays = r.displays
        self.overlays = [] if self.is_nd2 else r.overlays
        self.is_rgb = not self.is_nd2 and r.is_rgb

    def read_frame(self, t, p=0):
        return self.reader.read_frame(t, p) if self.is_nd2 else self.reader.read_frame(t)

    def times(self, p=0):
        """Return the time at which the first slice of every timepoint of position `p` was taken, in seconds from the
        start of the acquisition, or None when the file does not record it."""
        return None if self.timepoint_times is None else self.timepoint_times[p]

    def close(self):
        self.reader.close()


def measured_step(times):
    """Return the time from the start of one timepoint to the start of the next, in seconds, measured from `times`.

    `times` holds the time of every timepoint in seconds. The step is the median of the gaps between consecutive
    timepoints. A single long pause, such as the one between two joined movies, therefore does not change it. The
    result is None when `times` is None or holds fewer than two times.
    """
    if times is None or len(times) < 2:
        return None
    return float(np.median(np.diff(times)))


def time_step(period_s, times):
    """Return the time between frames in seconds that the time stamp uses when none is typed in.

    It is `period_s`, the stored time increment in seconds, when that is above 0. A file that stores 0 or None gets the
    step measured from `times`, the time of every timepoint in seconds. The result is `period_s`, which may be 0 or
    None, when `times` gives no step either.
    """
    if period_s is not None and period_s > 0:
        return period_s
    measured = measured_step(times)
    return measured if measured is not None else period_s


# ── OME-TIFF output ──────────────────────────────────────────────────────────


def plane_times(times, planes_per_timepoint):
    """Return the OME `Plane` entries that store `times`, the time of every timepoint in seconds, as the `DeltaT` of
    every plane of that timepoint. `planes_per_timepoint` is the number of channels times the number of slices."""
    deltas = [float(t) for t in times for _ in range(planes_per_timepoint)]
    return {"DeltaT": deltas, "DeltaTUnit": ["s"] * len(deltas)}


def ome_metadata(channel_names, vox, period_s, displays=None, excitations=None, emissions=None):
    """Return the OME metadata of a (T, C, Z, Y, X) stack.

    With `displays`, each channel also stores its colour, which is the colour of the brightest level of its table.
    Fiji and the export then show the channel in that colour. None stores no colours. `excitations` and `emissions`
    hold the wavelengths of each channel in nanometres, and a channel whose entry is None, or a list that is None,
    stores no wavelength.
    """
    # Each channel gets its own entry, so that a channel without a wavelength leaves it out while the others store it.
    channels = []
    for i, name in enumerate(channel_names):
        channel = {"Name": name}
        if displays is not None and len(displays) >= len(channel_names):
            channel["Color"] = ome_colour_int(displays[i].end_colour)
        for key, values in (("ExcitationWavelength", excitations), ("EmissionWavelength", emissions)):
            if values is not None and i < len(values) and values[i] is not None:
                channel[key], channel[key + "Unit"] = float(values[i]), "nm"
        channels.append(channel)
    metadata = {"axes": "TCZYX", "Channel": channels}
    # Store each size and the time step with its unit. A value that the input did not store is left out instead of
    # being claimed.
    for key, value, unit in (("PhysicalSizeX", vox.x, "µm"), ("PhysicalSizeY", vox.y, "µm"),
                             ("PhysicalSizeZ", vox.z, "µm"), ("TimeIncrement", period_s, "s")):
        if value is not None:
            metadata[key], metadata[key + "Unit"] = value, unit
    return metadata


def _atomic_imwrite(filepath, data, **kwargs):
    """Write to a temporary file in the same folder, then rename (no partial outputs)."""
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    tmp = filepath.with_name(f".writing-{uuid.uuid4().hex}-{filepath.name}")
    try:
        tifffile.imwrite(tmp, data, photometric="minisblack", **kwargs)
        os.replace(tmp, filepath)
    finally:
        if tmp.exists():
            tmp.unlink()


def save_ome_tiff(filepath, volume, channel_names, vox, period_s, shape=None, dtype=None, metadata=None, bigtiff=None,
                  displays=None, excitations=None, emissions=None):
    """Write a (T, C, Z, Y, X) array, or an iterator of (C, Z, Y, X) frames with shape/dtype. `displays` gives the
    colour of each channel and `excitations` and `emissions` its wavelengths in nanometres, when `metadata` is not
    given. None leaves them out."""
    extra = {}
    if shape is None:
        shape, dtype = volume.shape, volume.dtype
    else:
        extra = {"shape": shape, "dtype": dtype}  # iterator input
    nbytes = int(np.prod(shape)) * np.dtype(dtype).itemsize
    if bigtiff is None:
        bigtiff = nbytes > (1 << 32) - (1 << 25)
    _atomic_imwrite(filepath, volume, bigtiff=bigtiff,
                    metadata=metadata or ome_metadata(channel_names, vox, period_s, displays, excitations, emissions),
                    **extra)


def concatenate_tifs(tif_paths, output_path):
    """Join OME-TIFFs along T, streaming one timepoint at a time.

    The stored sample type is kept (float32 only when inputs differ).
    Metadata is compared by channel names and calibration, not by the raw
    OME-XML (which always differs because of its UUID).
    """
    paths = sorted(tif_paths, key=lambda p: Path(p).name)
    stacks = [TiffStack(p) for p in paths]
    try:
        ref = stacks[0]
        for s in stacks[1:]:
            for axis, (a, b) in enumerate(zip(s.shape[1:], ref.shape[1:]), start=1):
                if a != b:
                    raise ValueError(f"Dimension mismatch on axis {axis}: {Path(paths[0]).name} has {b} "
                                     f"but {s.path.name} has {a}.")
        key = lambda s: (s.channel_names, (s.vox.x, s.vox.y, s.vox.z), s.period_s)  # noqa: E731
        if ref.ome_metadata is not None:
            for s in stacks[1:]:
                if s.ome_metadata is None:
                    log(f"Warning: {s.path.name} has no OME metadata")
                elif key(s) != key(ref):
                    log(f"Warning: OME metadata in {s.path.name} differs from {ref.path.name}")
        total = sum(s.T for s in stacks)
        log(f"Concatenating {len(stacks)} files -> {total} total along axis 0")

        metadata = {"axes": "TCZYX"}
        if ref.ome_metadata is not None:
            root = ET.fromstring(ref.ome_metadata)
            ns = root.tag.split("}")[0] + "}" if "}" in root.tag else ""
            px = root.find(f".//{ns}Pixels")
            if px is not None:
                for attr in ("PhysicalSizeX", "PhysicalSizeY", "PhysicalSizeZ", "TimeIncrement"):
                    if px.get(attr) is not None:
                        metadata[attr] = float(px.get(attr))
                for attr in ("PhysicalSizeXUnit", "PhysicalSizeYUnit", "PhysicalSizeZUnit", "TimeIncrementUnit"):
                    if px.get(attr) is not None:
                        metadata[attr] = px.get(attr)
            channels = root.findall(f".//{ns}Channel")
            names = [ch.get("Name") for ch in channels if ch.get("Name")]
            if names:
                # Keep the name, the colour and the wavelengths of each channel, as the first file stores them. The
                # colours are those the reader chose, which include colours for channels that the file left without.
                colours = ref.displays if len(ref.displays) == len(names) else None
                unknown = SimpleNamespace(x=None, y=None, z=None)
                metadata["Channel"] = ome_metadata(names, unknown, None, colours, ref.excitations,
                                                   ref.emissions)["Channel"]
        # Join the acquisition times along T. The times of each file start at its own beginning. Each later file is
        # therefore moved to start one measured time step after the last timepoint before it. The real pause between
        # two files is not stored. The times are kept only when every file has them.
        lists = [s.time_offsets for s in stacks]
        if all(lists):
            joined = []
            for times in lists:
                # The first file keeps its times. The step is measured from the joined times, or from the new file
                # when only one timepoint came before it.
                start = times[0]
                if joined:
                    step = measured_step(joined if len(joined) > 1 else times)
                    start = joined[-1] + (step if step is not None else 0)
                joined += [t - times[0] + start for t in times]
            metadata["Plane"] = plane_times(joined, ref.C * ref.Z)
        elif any(times is not None for times in lists):
            log("Warning: some files have no acquisition times; they are left out of the joined file")
        dtype = ref.dtype if all(s.dtype == ref.dtype for s in stacks) else np.dtype(np.float32)

        def frames():
            for k, s in enumerate(stacks):
                for t in range(s.T):
                    yield s.read_frame(t).astype(dtype, copy=False)
                progress("Concatenating", k + 1, len(stacks))

        _atomic_imwrite(output_path, frames(), shape=(total, *ref.shape[1:]), dtype=dtype, bigtiff=True,
                        metadata=metadata)
        log(f"Done. Output: {output_path}")
    finally:
        for s in stacks:
            s.close()


# ── Thresholding ─────────────────────────────────────────────────────────────


def cv2_otsu(values_u8):
    """cv2.threshold(u8, 0, 255, THRESH_BINARY + THRESH_OTSU) threshold value (exact port)."""
    h = np.bincount(np.asarray(values_u8, dtype=np.uint8).ravel(), minlength=256)
    scale = 1.0 / h.sum()
    flt_eps = float(np.finfo(np.float32).eps)
    mu = 0.0
    for i in range(256):
        mu += i * float(h[i])
    mu *= scale
    mu1 = q1 = max_sigma = 0.0
    max_val = 0
    for i in range(256):
        p_i = h[i] * scale
        mu1 *= q1
        q1 += p_i
        q2 = 1.0 - q1
        if min(q1, q2) < flt_eps or max(q1, q2) > 1.0 - flt_eps:
            continue
        mu1 = (mu1 + i * p_i) / q1
        mu2 = (mu - q1 * mu1) / q2
        sigma = q1 * q2 * (mu1 - mu2) * (mu1 - mu2)
        if sigma > max_sigma:
            max_sigma, max_val = sigma, i
    return max_val


def otsu_threshold_of(values):
    """Otsu threshold of float32 values after scaling to uint8; None when constant."""
    values = np.asarray(values, dtype=np.float32)
    vmin, vmax = values.min(), values.max()
    if not vmax > vmin:
        return None
    u8 = np.clip((values - vmin) / (vmax - vmin) * 255, 0, 255).astype(np.uint8)
    t = cv2_otsu(u8)
    return np.float32(t / 255.0) * (vmax - vmin) + vmin


def _threshold_percentile(smoothed, percentile):
    return smoothed > np.percentile(smoothed, percentile)


def _threshold_global_otsu(smoothed):
    th = otsu_threshold_of(smoothed)
    if th is None:
        return np.zeros(smoothed.shape, dtype=bool)
    return smoothed > th


def roi_otsu_threshold(smoothed, percentile_threshold):
    """Otsu threshold fitted to the largest 4-connected region above the percentile, or None."""
    regions, _ = label(smoothed > percentile_threshold)
    sizes = np.bincount(regions.ravel())
    sizes[0] = 0
    if sizes.max() == 0:
        return None
    return otsu_threshold_of(smoothed[regions == sizes.argmax()])


def _threshold_percentile_otsu_roi(smoothed, percentile):
    q = np.percentile(smoothed, percentile)
    th = roi_otsu_threshold(smoothed, q)
    return smoothed > q if th is None else smoothed > th


def _threshold_multiotsu(smoothed, levels, selected_levels, class_map=None):
    if not selected_levels:
        return np.zeros(smoothed.shape, dtype=bool)
    if class_map is None:
        class_map = multiotsu_thresholds_and_classes(smoothed, levels)[1]
    return np.isin(class_map, list(selected_levels))


def _otsu_rows(hist, patch):
    """batched_otsu (float32) for histograms along axis 0: returns the first argmax per column."""
    hist = hist.astype(np.float32)
    bins = np.arange(256, dtype=np.float32)[:, None]
    w1 = np.cumsum(hist, axis=0, dtype=np.float32)
    w2 = np.float32(patch) - w1
    cs = np.cumsum(hist * bins, axis=0, dtype=np.float32)
    total = cs[-1:]
    eps = np.float32(1e-8)
    m1 = cs / (w1 + eps)
    m2 = (total - cs) / (w2 + eps)
    d = m1 - m2
    return np.argmax(w1 * w2 * (d * d), axis=0)


def _threshold_local_otsu(smoothed, percentile, block_size=32, interp=True):
    """Local Otsu (the former torch methods local_otsu_interp / local_otsu_pixel), in NumPy."""
    H, W = smoothed.shape
    vmin, vmax = smoothed.min(), smoothed.max()
    if not vmax > vmin:
        return smoothed > vmin
    img = np.clip((smoothed - vmin) / (vmax - vmin) * np.float32(255.0), 0, 255).astype(np.uint8)
    bs = max(1, int(block_size))
    if not interp:
        pad_l = bs // 2
        pad_r = pad_l - 1 if bs % 2 == 0 else pad_l
        padded = np.pad(img, ((pad_l, pad_r), (pad_l, pad_r)), mode="reflect")
        out = np.empty((H, W), dtype=np.float32)
        onehot = np.zeros((256, padded.shape[1] + 1), dtype=np.int32)
        for y in range(H):
            band = padded[y:y + bs]
            onehot[:] = 0
            np.add.at(onehot, (band, np.broadcast_to(np.arange(1, padded.shape[1] + 1), band.shape)), 1)
            cum = np.cumsum(onehot, axis=1)
            hist = cum[:, bs:bs + W] - cum[:, 0:W]
            out[y] = _otsu_rows(hist, bs * bs)
        thresh_index = out
    else:
        gh, gw = max(1, H // bs), max(1, W // bs)
        blocks = img[:gh * bs, :gw * bs].reshape(gh, bs, gw, bs).transpose(0, 2, 1, 3).reshape(gh * gw, bs * bs)
        hist = np.zeros((256, gh * gw), dtype=np.int64)
        np.add.at(hist, (blocks.T, np.broadcast_to(np.arange(gh * gw), blocks.T.shape)), 1)
        block = _otsu_rows(hist, bs * bs).astype(np.float32).reshape(gh, gw)

        def weights(out_size, in_size):
            scale = np.float32(in_size) / np.float32(out_size)
            real = np.maximum(scale * (np.arange(out_size, dtype=np.float32) + np.float32(0.5)) - np.float32(0.5), 0)
            i0 = np.minimum(np.floor(real).astype(int), in_size - 1)
            l1 = np.clip(real - i0, 0, 1).astype(np.float32)
            i1 = i0 + (i0 < in_size - 1)
            return i0, i1, (np.float32(1) - l1), l1

        y0, y1, ly0, ly1 = weights(H, gh)
        x0, x1, lx0, lx1 = weights(W, gw)
        top = lx0[None, :] * block[y0][:, x0] + lx1[None, :] * block[y0][:, x1]
        bottom = lx0[None, :] * block[y1][:, x0] + lx1[None, :] * block[y1][:, x1]
        thresh_index = ly0[:, None] * top + ly1[:, None] * bottom
    thresh = (thresh_index / np.float32(255.0)) * (vmax - vmin) + vmin
    return (smoothed > thresh) & (smoothed > np.percentile(smoothed, percentile))


def find_largest_mask_xy(smoothed, percentile, method="percentile", block_size=32, invert=False,
                         levels=3, selected_levels=None, class_map=None, centre="centroid"):
    """Threshold a 2-D image; return (mask of the largest 8-connected blob, [cy, cx]).

    Methods: 'percentile' (default and fallback), 'multiotsu', 'global_otsu',
    'percentile_otsu_roi', 'local_otsu_interp', 'local_otsu_pixel'.
    [cy, cx] is the centre of the mask, which is its centroid or its median as `centre` says.
    With no foreground the centre is the frame centre, so the shift is zero.
    """
    smoothed = np.asarray(smoothed, dtype=np.float32)
    if method == "multiotsu":
        if selected_levels is None:
            selected_levels = [int(np.clip(levels, 2, MAX_OTSU_LEVELS)) - 1]
        binary = _threshold_multiotsu(smoothed, levels, selected_levels, class_map=class_map)
    elif method == "global_otsu":
        binary = _threshold_global_otsu(smoothed)
    elif method == "percentile_otsu_roi":
        binary = _threshold_percentile_otsu_roi(smoothed, percentile)
    elif method == "local_otsu_interp":
        binary = _threshold_local_otsu(smoothed, percentile, block_size=block_size, interp=True)
    elif method == "local_otsu_pixel":
        binary = _threshold_local_otsu(smoothed, percentile, block_size=block_size, interp=False)
    else:
        binary = _threshold_percentile(smoothed, percentile)
    if invert:
        binary = ~binary
    labeled, _ = label(binary, structure=np.ones((3, 3)))
    sizes = np.bincount(labeled.ravel())
    sizes[0] = 0
    if sizes.max() == 0:
        return np.zeros(smoothed.shape, dtype=bool), np.array([smoothed.shape[0] / 2, smoothed.shape[1] / 2])
    mask = labeled == sizes.argmax()
    if centre == "median":
        return mask, np.median(np.argwhere(mask), axis=0)
    return mask, np.argwhere(mask).mean(axis=0)


def detect_embryo_xy(frame, params, backend=None):
    """Return the embryo mask of one (C, Z, Y, X) frame and its centre [cy, cx].

    `params` is a normalized threshold parameter dict (see get_threshold_params_for_timepoint).
    """
    backend = backend or get_backend()
    ch = params["channel_index"]
    if not 0 <= ch < frame.shape[0]:
        raise ValueError(f"Threshold channel index {ch} is out of range (the data has {frame.shape[0]} channel(s))")
    projection = backend.max_project(frame, ch)
    smoothed = backend.gaussian(projection, params["sigma"])
    return find_largest_mask_xy(smoothed, params["percentile"], method=params.get("method", "percentile"),
                                block_size=params.get("block_size", 64), invert=params.get("invert", False),
                                levels=params.get("levels", 3), selected_levels=params.get("selected_levels"),
                                centre=params.get("centre", "centroid"))


def shift_line(dy, dx):
    return f"dy={dy:+7.2f}  dx={dx:+7.2f}"


def content_box(frame):
    """Return the smallest box that holds every pixel above 0 of a (C, Z, Y, X) frame, in any channel and slice.

    The box is (top, bottom, left, right), the first and last row and the first and last column, with both ends inside
    the box. The result is None when every pixel is 0.
    """
    filled = np.asarray(frame).any(axis=(0, 1))
    rows, columns = np.flatnonzero(filled.any(axis=1)), np.flatnonzero(filled.any(axis=0))
    if rows.size == 0:
        return None
    return int(rows[0]), int(rows[-1]), int(columns[0]), int(columns[-1])


def covering_pad(dys, dxs):
    """(top, bottom, left, right) so that no shifted pixel leaves the canvas."""
    dys, dxs = np.asarray(dys, dtype=np.float64), np.asarray(dxs, dtype=np.float64)
    return (int(np.ceil(max(0, -dys.min()))), int(np.ceil(max(0, dys.max()))),
            int(np.ceil(max(0, -dxs.min()))), int(np.ceil(max(0, dxs.max()))))


# ── Display ──────────────────────────────────────────────────────────────────


def auto_contrast(img, percentile=99.5):
    """float32 image → uint8, clipped at the given percentile."""
    img = np.asarray(img, dtype=np.float32)
    vmax = np.percentile(img, percentile)
    if vmax == 0:
        vmax = 1
    return np.clip(img / vmax * 255, 0, 255).astype(np.uint8)


LEVEL_COLORS = [(255, 50, 50), (50, 200, 255), (120, 255, 80), (255, 220, 40), (220, 100, 255)]


def render_composite(img, mask, centre, class_map=None):
    """Gray image + translucent overlay of the mask (alpha 100, PIL alpha_composite arithmetic) + cyan crosshair.

    The overlay covers exactly the final mask: red, or with a class map, each pixel in its class colour.
    Returns an (Y, X, 4) uint8 RGBA array.
    """
    gray = auto_contrast(img)
    h, w = gray.shape
    out = np.empty((h, w, 4), dtype=np.uint8)
    out[..., :3] = gray[..., None]
    out[..., 3] = 255
    color = np.zeros((h, w, 3), dtype=np.uint32)
    covered = np.asarray(mask, dtype=bool)
    if class_map is None:
        color[covered] = (255, 50, 50)
    else:
        color[covered] = np.asarray(LEVEL_COLORS, dtype=np.uint32)[class_map[covered] % len(LEVEL_COLORS)]
    src_a = 100
    outa255 = src_a * 255 + 255 * (255 - src_a)
    coef1 = src_a * 255 * 255 * (1 << 7) // outa255
    coef2 = 255 * (1 << 7) - coef1
    tmp = color[covered] * coef1 + gray[covered][:, None].astype(np.uint32) * coef2 + (0x80 << 7)
    out[covered, :3] = ((((tmp >> 8) + tmp) >> 8) >> 7).astype(np.uint8)
    cy, cx = int(round(float(centre[0]))), int(round(float(centre[1])))
    for y0, y1, x0, x1 in ((cy - 3, cy + 3, cx - 25, cx + 25), (cy - 25, cy + 25, cx - 3, cx + 3)):
        ya, yb, xa, xb = max(0, y0), min(h - 1, y1), max(0, x0), min(w - 1, x1)
        if ya <= yb and xa <= xb:
            out[ya:yb + 1, xa:xb + 1] = (0, 255, 255, 255)
    return out


# ── Movies ───────────────────────────────────────────────────────────────────


class ChannelMovies:
    """One HEVC movie per channel: auto_contrast of the Z max-projection of each frame."""

    def __init__(self, paths, width, height, fps):
        from ffmpeg_runtime import MovieWriter

        self.paths = [Path(p) for p in paths]
        self._writers = [MovieWriter(p, width, height, fps) for p in self.paths]

    @staticmethod
    def gray_frames(projections):
        return [auto_contrast(p) for p in projections]

    def append(self, gray_frames):
        for w, g in zip(self._writers, gray_frames):
            w.append(g)

    def close(self):
        for w in self._writers:
            w.close()

    def cancel(self):
        for w in self._writers:
            w.cancel()
