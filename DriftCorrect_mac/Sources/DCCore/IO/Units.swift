import Foundation

/// The conversion of the length and time units that microscope files name into micrometres and seconds.
///
/// Files name their units in many ways. OME writes µm, nm or s. Fiji writes micron, or µm with the micro sign
/// escaped, and sec or min. Every reader turns its values into micrometres and seconds with these functions, so the
/// rest of the program never sees another unit.
public enum Units {
    /// Return how many micrometres one `unit` is. The result is nil for a unit that is not a length, such as pixel, and
    /// for an empty name, which means that the file is not calibrated.
    public static func micrometres(_ unit: String) -> Double? {
        // Write the micro sign, the Greek mu and the escaped micro sign of Fiji all as u, then look the name up.
        let name = unit.trimmingCharacters(in: .whitespaces).lowercased()
            .replacingOccurrences(of: "\\u00b5", with: "u")
            .replacingOccurrences(of: "\u{00B5}", with: "u")
            .replacingOccurrences(of: "\u{03BC}", with: "u")
        switch name {
        case "um", "micron", "microns", "micrometer", "micrometers", "micrometre", "micrometres": return 1
        case "nm", "nanometer", "nanometers", "nanometre", "nanometres": return 1e-3
        case "pm", "picometer", "picometers", "picometre", "picometres": return 1e-6
        case "å", "angstrom", "angstroms": return 1e-4
        case "mm", "millimeter", "millimeters", "millimetre", "millimetres": return 1e3
        case "cm", "centimeter", "centimeters", "centimetre", "centimetres": return 1e4
        case "m", "meter", "meters", "metre", "metres": return 1e6
        default: return nil
        }
    }

    /// Return how many seconds one `unit` is. The result is nil for a name that is not a unit of time.
    public static func seconds(_ unit: String) -> Double? {
        // Write the micro sign and the Greek mu as u, then look the name up.
        let name = unit.trimmingCharacters(in: .whitespaces).lowercased()
            .replacingOccurrences(of: "\\u00b5", with: "u")
            .replacingOccurrences(of: "\u{00B5}", with: "u")
            .replacingOccurrences(of: "\u{03BC}", with: "u")
        switch name {
        case "s", "sec", "secs", "second", "seconds": return 1
        case "ms", "msec", "millisecond", "milliseconds": return 1e-3
        case "us", "usec", "microsecond", "microseconds": return 1e-6
        case "ns", "nanosecond", "nanoseconds": return 1e-9
        case "min", "mins", "minute", "minutes": return 60
        case "h", "hr", "hrs", "hour", "hours": return 3600
        case "d", "day", "days": return 86400
        default: return nil
        }
    }
}
