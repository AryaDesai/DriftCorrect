"""This module turns the units of length and time that microscope files name into micrometres and seconds."""

# The size of each unit of length in micrometres, and of each unit of time in seconds. Files name their units in many
# ways. OME writes µm, nm or s. Fiji writes micron, or \u00B5m with the micro sign escaped, and sec or min.
LENGTH_UNITS = {
    **dict.fromkeys(("um", "micron", "microns", "micrometer", "micrometers", "micrometre", "micrometres"), 1.0),
    **dict.fromkeys(("nm", "nanometer", "nanometers", "nanometre", "nanometres"), 1e-3),
    **dict.fromkeys(("pm", "picometer", "picometers", "picometre", "picometres"), 1e-6),
    **dict.fromkeys(("å", "angstrom", "angstroms"), 1e-4),
    **dict.fromkeys(("mm", "millimeter", "millimeters", "millimetre", "millimetres"), 1e3),
    **dict.fromkeys(("cm", "centimeter", "centimeters", "centimetre", "centimetres"), 1e4),
    **dict.fromkeys(("m", "meter", "meters", "metre", "metres"), 1e6),
}
TIME_UNITS = {
    **dict.fromkeys(("s", "sec", "secs", "second", "seconds"), 1.0),
    **dict.fromkeys(("ms", "msec", "millisecond", "milliseconds"), 1e-3),
    **dict.fromkeys(("us", "usec", "microsecond", "microseconds"), 1e-6),
    **dict.fromkeys(("ns", "nanosecond", "nanoseconds"), 1e-9),
    **dict.fromkeys(("min", "mins", "minute", "minutes"), 60.0),
    **dict.fromkeys(("h", "hr", "hrs", "hour", "hours"), 3600.0),
    **dict.fromkeys(("d", "day", "days"), 86400.0),
}


def unit_size(unit, table):
    """Return the size of the unit named `unit` from `table`, LENGTH_UNITS or TIME_UNITS. The micro sign, the Greek mu
    and the escaped micro sign of Fiji are all read as u. A name that is not in the table, such as pixel, and an empty
    name give None."""
    name = str(unit).strip().lower().replace("\\u00b5", "u").replace("µ", "u").replace("μ", "u")
    return table.get(name)


def scaled(value, unit, table):
    """Return `value` multiplied by the size of `unit` from `table`, as a float. A missing value and a unit that is not
    known both give None."""
    size = unit_size(unit, table)
    return float(value) * size if value is not None and size is not None else None
