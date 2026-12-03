import Foundation

/// The physical calibration and channel names that are carried through every output file.
public struct ImageMetadata: Equatable, Sendable {
    public var channelNames: [String]
    public var physicalSizeX: Double?
    public var physicalSizeY: Double?
    public var physicalSizeZ: Double?
    public var timeIncrement: Double?
    public var physicalSizeXUnit: String? = "µm"
    public var physicalSizeYUnit: String? = "µm"
    public var physicalSizeZUnit: String? = "µm"
    public var timeIncrementUnit: String? = "s"
    /// The stage z position of the first slice of every timepoint, in micrometres. It is nil when the file does not
    /// record it. It is kept for the metadata and for checking results. It does not determine the z correction.
    public var stageZ: [Double]?
    /// The change in stage z from one slice to the next, in micrometres. It is negative when the stack was acquired
    /// from top to bottom.
    public var stageZStep: Double?
    /// The original acquisition time of every timepoint, which is kept when timepoints are left out of the output.
    public var timeOffsets: [Double]?
    /// The colour table and display range of each channel, as the microscope software or Fiji set them. It is nil
    /// when the file stores no colours, and the channels are then shown in gray.
    public var channelDisplays: [ChannelDisplay]?

    public init(channelNames: [String], physicalSizeX: Double? = nil, physicalSizeY: Double? = nil,
                physicalSizeZ: Double? = nil, timeIncrement: Double? = nil) {
        self.channelNames = channelNames
        self.physicalSizeX = physicalSizeX
        self.physicalSizeY = physicalSizeY
        self.physicalSizeZ = physicalSizeZ
        self.timeIncrement = timeIncrement
    }

    /// The metadata as `save_ome_tiff` writes it, where the units are always µm and s.
    public static func standard(channelNames: [String], voxel: VoxelSize, period: Double?) -> ImageMetadata {
        ImageMetadata(channelNames: channelNames, physicalSizeX: voxel.x, physicalSizeY: voxel.y,
                      physicalSizeZ: voxel.z, timeIncrement: period)
    }

    public var voxel: VoxelSize { VoxelSize(x: physicalSizeX ?? 1, y: physicalSizeY ?? 1, z: physicalSizeZ ?? 1) }

    /// The same metadata without the stage positions, which differ between the files of one experiment.
    public var withoutStagePositions: ImageMetadata {
        var m = self
        m.stageZ = nil
        m.stageZStep = nil
        return m
    }
}

public struct VoxelSize: Equatable, Sendable {
    public var x: Double
    public var y: Double
    public var z: Double
    public init(x: Double, y: Double, z: Double) { self.x = x; self.y = y; self.z = z }
}

/// The parsed `Pixels` element of an OME-XML block.
public struct OMEPixels: Equatable, Sendable {
    public var dimensionOrder = "XYZCT"
    public var type: String?
    public var sizeX = 1, sizeY = 1, sizeZ = 1, sizeC = 1, sizeT = 1
    public var attributes: [String: String] = [:]
    public var channelNames: [String?] = []
    /// The `Color` of each `Channel`, a signed 32-bit number holding red, green, blue and alpha from the highest byte.
    public var channelColors: [Int?] = []
    public var firstIFD = 0
    /// The `PositionZ` of the `Plane` elements of channel 0, by timepoint. Slice 0 gives the stage position and
    /// slice 1 gives the z step.
    public var positionZSlice0: [Int: Double] = [:]
    public var positionZSlice1: [Int: Double] = [:]
}

public enum OMEXML {
    /// Parse the first `Pixels` element of an OME-XML string.
    public static func parse(_ xml: String) -> OMEPixels? {
        guard let data = xml.data(using: .utf8) else { return nil }
        let delegate = Delegate()
        let parser = XMLParser(data: data)
        parser.shouldProcessNamespaces = false
        parser.delegate = delegate
        _ = parser.parse()
        return delegate.pixels
    }

    private final class Delegate: NSObject, XMLParserDelegate {
        var pixels: OMEPixels?
        var inPixels = false
        var done = false
        var sawTiffData = false

        static func local(_ name: String) -> String {
            if let i = name.lastIndex(of: ":") { return String(name[name.index(after: i)...]) }
            return name
        }

        func parser(_ parser: XMLParser, didStartElement elementName: String, namespaceURI: String?,
                    qualifiedName qName: String?, attributes: [String: String] = [:]) {
            if done { return }
            let name = Delegate.local(elementName)
            if name == "Pixels" && pixels == nil {
                var p = OMEPixels()
                p.attributes = attributes
                p.dimensionOrder = attributes["DimensionOrder"] ?? "XYZCT"
                p.type = attributes["Type"]
                p.sizeX = Int(attributes["SizeX"] ?? "") ?? 1
                p.sizeY = Int(attributes["SizeY"] ?? "") ?? 1
                p.sizeZ = Int(attributes["SizeZ"] ?? "") ?? 1
                p.sizeC = Int(attributes["SizeC"] ?? "") ?? 1
                p.sizeT = Int(attributes["SizeT"] ?? "") ?? 1
                pixels = p
                inPixels = true
            } else if inPixels && name == "Channel" {
                pixels?.channelNames.append(attributes["Name"])
                pixels?.channelColors.append(attributes["Color"].flatMap { Int($0) })
            } else if inPixels && name == "TiffData" && !sawTiffData {
                sawTiffData = true
                pixels?.firstIFD = Int(attributes["IFD"] ?? "0") ?? 0
            } else if inPixels && name == "Plane" {
                guard (Int(attributes["TheC"] ?? "0") ?? 0) == 0,
                      let pz = attributes["PositionZ"].flatMap({ Double($0) }), pz.isFinite else { return }
                let t = Int(attributes["TheT"] ?? "0") ?? 0
                switch Int(attributes["TheZ"] ?? "0") ?? 0 {
                case 0: pixels?.positionZSlice0[t] = pz
                case 1: pixels?.positionZSlice1[t] = pz
                default: break
                }
            }
        }

        func parser(_ parser: XMLParser, didEndElement elementName: String, namespaceURI: String?,
                    qualifiedName qName: String?) {
            if Delegate.local(elementName) == "Pixels" && inPixels {
                inPixels = false
                done = true
            }
        }
    }

    /// Read the metadata from OME-XML as `load_tif_metadata` does, with each field parsed on its own.
    ///
    /// The Python code drops every value, including the channel names, when any one of PhysicalSizeX, Y or Z is
    /// missing. Here only the missing size falls back to 1.0.
    public static func metadata(from pixels: OMEPixels, channelCount: Int) -> ImageMetadata {
        var names: [String] = []
        for (i, n) in pixels.channelNames.enumerated() { names.append(n ?? "ch\(i)") }
        if names.isEmpty { names = (0..<channelCount).map { "ch\($0)" } }
        func dbl(_ k: String) -> Double? { pixels.attributes[k].flatMap { Double($0) } }
        var m = ImageMetadata(channelNames: names,
                              physicalSizeX: dbl("PhysicalSizeX") ?? 1.0,
                              physicalSizeY: dbl("PhysicalSizeY") ?? 1.0,
                              physicalSizeZ: dbl("PhysicalSizeZ") ?? 1.0,
                              timeIncrement: dbl("TimeIncrement"))
        m.physicalSizeXUnit = pixels.attributes["PhysicalSizeXUnit"] ?? "µm"
        m.physicalSizeYUnit = pixels.attributes["PhysicalSizeYUnit"] ?? "µm"
        m.physicalSizeZUnit = pixels.attributes["PhysicalSizeZUnit"] ?? "µm"
        m.timeIncrementUnit = pixels.attributes["TimeIncrementUnit"] ?? "s"
        // A channel colour becomes a table from black to that colour. A channel without a colour is gray.
        if pixels.channelColors.contains(where: { $0 != nil }) {
            m.channelDisplays = pixels.channelColors.map { c in
                guard let c = c else { return .gray }
                let v = UInt32(truncatingIfNeeded: c)
                return .ramp(red: UInt8(v >> 24 & 255), green: UInt8(v >> 16 & 255), blue: UInt8(v >> 8 & 255))
            }
        }
        // The stage positions are used only when every timepoint has one.
        let z0 = (0..<pixels.sizeT).compactMap { pixels.positionZSlice0[$0] }
        if z0.count == pixels.sizeT && pixels.sizeT > 0 {
            m.stageZ = z0
            if let t = pixels.positionZSlice1.keys.min(), let a = pixels.positionZSlice0[t], let b = pixels.positionZSlice1[t] {
                m.stageZStep = b - a
            }
        }
        return m
    }

    static func escape(_ s: String) -> String {
        var out = ""
        for ch in s {
            switch ch {
            case "&": out += "&amp;"
            case "<": out += "&lt;"
            case ">": out += "&gt;"
            case "\"": out += "&quot;"
            case "'": out += "&apos;"
            default: out.append(ch)
            }
        }
        return out
    }

    /// Return the OME-XML in the form that tifffile writes for `save_ome_tiff`.
    public static func build(t: Int, c: Int, z: Int, y: Int, x: Int, type: SampleType, metadata m: ImageMetadata) -> String {
        var px = "<Pixels ID=\"Pixels:0\" DimensionOrder=\"XYZCT\" Type=\"\(type.omeType)\""
        px += " SizeX=\"\(x)\" SizeY=\"\(y)\" SizeZ=\"\(z)\" SizeC=\"\(c)\" SizeT=\"\(t)\""
        if let v = m.physicalSizeX { px += " PhysicalSizeX=\"\(PyFormat.repr(v))\"" }
        if let u = m.physicalSizeXUnit, m.physicalSizeX != nil { px += " PhysicalSizeXUnit=\"\(escape(u))\"" }
        if let v = m.physicalSizeY { px += " PhysicalSizeY=\"\(PyFormat.repr(v))\"" }
        if let u = m.physicalSizeYUnit, m.physicalSizeY != nil { px += " PhysicalSizeYUnit=\"\(escape(u))\"" }
        if let v = m.physicalSizeZ { px += " PhysicalSizeZ=\"\(PyFormat.repr(v))\"" }
        if let u = m.physicalSizeZUnit, m.physicalSizeZ != nil { px += " PhysicalSizeZUnit=\"\(escape(u))\"" }
        if let v = m.timeIncrement { px += " TimeIncrement=\"\(PyFormat.repr(v))\"" }
        if let u = m.timeIncrementUnit { px += " TimeIncrementUnit=\"\(escape(u))\"" }
        px += ">"
        for ci in 0..<c {
            let name = ci < m.channelNames.count ? " Name=\"\(escape(m.channelNames[ci]))\"" : ""
            // The colour is the last colour of the channel's table, written as OME stores it, red, green, blue and
            // alpha from the highest byte of a signed 32-bit number.
            var colour = ""
            if let d = m.channelDisplays, ci < d.count {
                let e = d[ci].endColour
                let v = UInt32(e.red) << 24 | UInt32(e.green) << 16 | UInt32(e.blue) << 8 | 255
                colour = " Color=\"\(Int32(bitPattern: v))\""
            }
            px += "<Channel ID=\"Channel:0:\(ci)\" SamplesPerPixel=\"1\"\(name)\(colour)><LightPath/></Channel>"
        }
        px += "<TiffData IFD=\"0\" PlaneCount=\"\(t * c * z)\"/>"
        // Write the stage z position of every slice of channel 0 as the `PositionZ` of a `Plane` element, when the
        // microscope recorded it.
        let stage = m.stageZ?.count == t ? m.stageZ : nil
        let times = m.timeOffsets?.count == t ? m.timeOffsets : nil
        if stage != nil || times != nil {
            let slices = m.stageZStep == nil ? 1 : z
            for ti in 0..<t {
                for zi in 0..<slices {
                    px += "<Plane TheC=\"0\" TheT=\"\(ti)\" TheZ=\"\(zi)\""
                    if let stage = stage {
                        let pz = stage[ti] + Double(zi) * (m.stageZStep ?? 0)
                        px += " PositionZ=\"\(PyFormat.repr(pz))\" PositionZUnit=\"µm\""
                    }
                    if let times = times { px += " DeltaT=\"\(PyFormat.repr(times[ti]))\" DeltaTUnit=\"s\"" }
                    px += "/>"
                }
            }
        }
        px += "</Pixels>"
        let uuid = UUID().uuidString.lowercased()
        return "<?xml version=\"1.0\" encoding=\"UTF-8\"?>"
            + "<OME xmlns=\"http://www.openmicroscopy.org/Schemas/OME/2016-06\""
            + " xmlns:xsi=\"http://www.w3.org/2001/XMLSchema-instance\""
            + " xsi:schemaLocation=\"http://www.openmicroscopy.org/Schemas/OME/2016-06 http://www.openmicroscopy.org/Schemas/OME/2016-06/ome.xsd\""
            + " UUID=\"urn:uuid:\(uuid)\" Creator=\"DriftCorrect\">"
            + "<Image ID=\"Image:0\" Name=\"Image0\">" + px + "</Image></OME>"
    }
}
