import Foundation

/// A TIFF file viewed as a (T, C, Z, Y, X) stack, as `tifffile.series[0]` shows it.
///
/// Axes of length 1 are kept. tifffile removes them, which made the Python scripts fail on files with one
/// channel or one slice.
public final class TIFFStack: @unchecked Sendable {
    public let url: URL
    public let tiff: TIFFFile
    public let t: Int, c: Int, z: Int, y: Int, x: Int
    public let sampleType: SampleType
    /// True when every page is an 8-bit RGB image, such as a stack that Fiji flattened. Each channel of the file is
    /// then shown as three channels, red, green and blue, so `c` is three times the number of channels in the file.
    public let isRGB: Bool
    public let metadata: ImageMetadata
    /// The drawings that Fiji saved on top of the images, with the channel, slice and frame each belongs to. The
    /// channel counts the channels of the file, so in an RGB file channel 1 is the whole RGB image.
    public let overlays: [Overlay]
    /// The number of Fiji drawings of a kind that cannot be drawn, such as an image pasted onto the image.
    public let skippedOverlays: Int
    /// The OME-XML text of the first page when present, which is `tif.ome_metadata` in tifffile.
    public let omeXML: String?
    /// The stride of each axis in the page index, in pages.
    private let strideT: Int, strideC: Int, strideZ: Int
    private let firstPage: Int

    public var shape: (t: Int, c: Int, z: Int, y: Int, x: Int) { (t, c, z, y, x) }
    public var pagesPerTimepoint: Int { c * z }

    public convenience init(url: URL) throws {
        try self.init(tiff: TIFFFile(url: url))
    }

    public init(tiff: TIFFFile) throws {
        self.tiff = tiff
        self.url = tiff.url
        let p0 = tiff.pages[0]
        guard let st = p0.sampleType else {
            throw DCError("Unsupported sample format in \(tiff.url.lastPathComponent): \(p0.bitsPerSample)-bit")
        }
        sampleType = st
        isRGB = p0.samplesPerPixel == 3
        y = p0.height
        x = p0.width
        let desc = p0.description ?? ""
        let n = tiff.pages.count

        var order = "XYZCT"
        var sizes: (t: Int, c: Int, z: Int)
        var meta: ImageMetadata?
        var ome: String?
        var first = 0
        // The settings that Fiji writes into the description, such as the display mode and range.
        var imageJ: [String: String]?

        // First try the JSON description of a tifffile "shaped" series, as `load_tif_metadata` does.
        if let json = TIFFStack.parseJSON(desc) {
            let shape = (json["shape"] as? [Any])?.compactMap { ($0 as? NSNumber)?.intValue } ?? []
            let axes = (json["axes"] as? String) ?? (shape.count == 5 ? "TCZYX" : "")
            var dims: [Character: Int] = [:]
            if shape.count == axes.count {
                for (a, s) in zip(axes, shape) { dims[a, default: 1] *= s }
            }
            sizes = (dims["T"] ?? 1, dims["C"] ?? 1, dims["Z"] ?? 1)
            if sizes.t * sizes.c * sizes.z != n {
                sizes = (n, 1, 1)
            }
            // The pages follow the axes as written, with T slowest, then C, then Z.
            let ordered = axes.filter { "TCZ".contains($0) }
            order = "XY" + String(ordered.reversed())
            if let ch = json["Channel"] as? [String: Any], let names = ch["Name"] {
                let list: [String] = (names as? [String]) ?? ((names as? String).map { [$0] } ?? [])
                meta = ImageMetadata(channelNames: list,
                                     physicalSizeX: (json["PhysicalSizeX"] as? NSNumber)?.doubleValue,
                                     physicalSizeY: (json["PhysicalSizeY"] as? NSNumber)?.doubleValue,
                                     physicalSizeZ: (json["PhysicalSizeZ"] as? NSNumber)?.doubleValue,
                                     timeIncrement: (json["TimeIncrement"] as? NSNumber)?.doubleValue)
            }
        } else if desc.contains("<OME"), let px = OMEXML.parse(desc) {
            // Next try OME-XML.
            ome = desc
            order = px.dimensionOrder
            sizes = (px.sizeT, px.sizeC, px.sizeZ)
            first = px.firstIFD
            if first + sizes.t * sizes.c * sizes.z > n {
                throw DCError("\(tiff.url.lastPathComponent): OME-XML declares \(sizes.t * sizes.c * sizes.z) planes but the file has \(n - first)")
            }
            meta = OMEXML.metadata(from: px, channelCount: sizes.c)
        } else if desc.hasPrefix("ImageJ=") {
            // Next try an ImageJ hyperstack, where C varies fastest, then Z, then T.
            var kv: [String: String] = [:]
            for line in desc.split(separator: "\n") {
                let parts = line.split(separator: "=", maxSplits: 1)
                if parts.count == 2 { kv[String(parts[0])] = String(parts[1]) }
            }
            imageJ = kv
            let cc = Int(kv["channels"] ?? "") ?? 1
            let zz = Int(kv["slices"] ?? "") ?? 1
            var tt = Int(kv["frames"] ?? "") ?? 1
            if cc * zz * tt != n { tt = max(1, n / max(1, cc * zz)) }
            sizes = (tt, cc, zz)
            order = "XYCZT"
            meta = ImageMetadata(channelNames: (0..<cc).map { "ch\($0)" },
                                 physicalSizeX: 1, physicalSizeY: 1,
                                 physicalSizeZ: Double(kv["spacing"] ?? "") ?? 1,
                                 timeIncrement: Double(kv["finterval"] ?? ""))
        } else {
            // Otherwise treat the file as a plain TIFF with one plane for each timepoint.
            sizes = (n, 1, 1)
        }

        t = sizes.t; z = sizes.z
        c = isRGB ? sizes.c * 3 : sizes.c
        firstPage = first
        omeXML = ome
        var m = meta ?? ImageMetadata(channelNames: (0..<sizes.c).map { "ch\($0)" },
                                      physicalSizeX: 1, physicalSizeY: 1, physicalSizeZ: 1, timeIncrement: nil)
        // An RGB file gets the names red, green and blue, with the file channel in front when there is more than one.
        // Each part is shown in its own colour over the full range of 8-bit values, so together they give back the
        // RGB image.
        var found: [(overlay: Overlay, stackPosition: Int)] = []
        var skipped = 0
        if isRGB {
            m.channelNames = (0..<sizes.c).flatMap { ci in
                ["red", "green", "blue"].map { sizes.c > 1 ? "ch\(ci)_\($0)" : $0 }
            }
            m.channelDisplays = (0..<sizes.c).flatMap { _ in
                [ChannelDisplay.ramp(red: 255, green: 0, blue: 0, range: 0...255),
                 ChannelDisplay.ramp(red: 0, green: 255, blue: 0, range: 0...255),
                 ChannelDisplay.ramp(red: 0, green: 0, blue: 255, range: 0...255)]
            }
        }
        // A palette image stores one colour table for its single channel in tag 320.
        let palette = TIFFStack.paletteTable(p0)
        if let kv = imageJ {
            // Fiji stores the colour table and display range of each channel, and its overlays, in tags 50838 and
            // 50839. A file of one channel stores its range as min and max in the description instead.
            let extras = ImageJExtras(data: p0.imageJMetadata ?? [], counts: p0.imageJMetadataCounts)
            found = extras.overlays
            skipped = extras.skippedOverlays
            if !isRGB {
                var luts: [[UInt8]]? = extras.luts.count == sizes.c ? extras.luts : palette.map { [$0] }
                var ranges: [ClosedRange<Double>]? = extras.ranges.count >= sizes.c ? Array(extras.ranges.prefix(sizes.c)) : nil
                if ranges == nil, sizes.c == 1, let lo = Double(kv["min"] ?? ""), let hi = Double(kv["max"] ?? ""), hi > lo {
                    ranges = [lo...hi]
                }
                // In grayscale mode Fiji shows every channel in gray, whatever its colour table.
                if kv["mode"] == "grayscale" { luts = nil }
                if luts?.count != sizes.c { luts = nil }
                if luts != nil || ranges != nil {
                    m.channelDisplays = (0..<sizes.c).map { ci in
                        ChannelDisplay(lut: luts?[ci] ?? ChannelDisplay.gray.lut, range: ranges?[ci])
                    }
                }
            }
        } else if let table = palette, sizes.c == 1, !isRGB {
            m.channelDisplays = [ChannelDisplay(lut: table)]
        }
        metadata = m
        // An overlay of a stack that is not a hyperstack stores its place in the stack, counted from 1. Fiji orders
        // the stack with the channel changing fastest, then the slice, then the frame.
        overlays = found.map { item in
            var o = item.overlay
            if item.stackPosition > 0 {
                let i = item.stackPosition - 1
                o.channel = i % sizes.c + 1
                o.slice = i / sizes.c % sizes.z + 1
                o.frame = i / (sizes.c * sizes.z) + 1
            }
            return o
        }
        skippedOverlays = skipped

        // Work out the page strides from the dimension order. The first letter after XY varies fastest.
        var stride = 1
        var sT = 0, sC = 0, sZ = 0
        let letters = Array(order.uppercased().dropFirst(2))
        let validOrder = letters.count == 3 && Set(letters) == Set(["Z", "C", "T"])
        for letter in validOrder ? letters : ["Z", "C", "T"] {
            switch letter {
            case "Z": sZ = stride; stride *= sizes.z
            case "C": sC = stride; stride *= sizes.c
            default: sT = stride; stride *= sizes.t
            }
        }
        strideT = sT; strideC = sC; strideZ = sZ

        for i in first..<min(n, first + sizes.t * sizes.c * sizes.z) {
            let p = tiff.pages[i]
            if p.width != x || p.height != y || p.sampleType != sampleType || (p.samplesPerPixel == 3) != isRGB {
                throw DCError("\(tiff.url.lastPathComponent): page \(i) has a different size or sample type")
            }
        }
    }

    /// Return the colour table of a palette image, scaled from 16 bits to 8 bits, or nil when the page has none.
    /// Only an 8-bit page has a table of 256 colours.
    static func paletteTable(_ page: TIFFPage) -> [UInt8]? {
        guard page.photometric == 3, page.colorMap.count == 768 else { return nil }
        var lut = [UInt8](repeating: 0, count: 768)
        for i in 0..<256 {
            for k in 0..<3 { lut[3 * i + k] = UInt8(page.colorMap[k * 256 + i] >> 8) }
        }
        return lut
    }

    static func parseJSON(_ s: String) -> [String: Any]? {
        let trimmed = s.trimmingCharacters(in: .whitespacesAndNewlines)
        guard trimmed.hasPrefix("{"), let data = trimmed.data(using: .utf8) else { return nil }
        return (try? JSONSerialization.jsonObject(with: data)) as? [String: Any]
    }

    public func pageIndex(t ti: Int, c ci: Int, z zi: Int) -> Int {
        firstPage + ti * strideT + ci * strideC + zi * strideZ
    }

    /// Read timepoint `ti` as a (C, Z, Y, X) volume in the sample type of the file.
    public func readFrame(_ ti: Int) throws -> Volume {
        let v = Volume(c: c, z: z, y: y, x: x, type: sampleType)
        try readFrame(ti, into: v)
        return v
    }

    public func readFrame(_ ti: Int, into v: Volume) throws {
        precondition(v.c == c && v.z == z && v.y == y && v.x == x && v.type == sampleType)
        for ci in 0..<c {
            for zi in 0..<z {
                try readPlane(t: ti, c: ci, z: zi, into: v.planePointer(c: ci, z: zi))
            }
        }
    }

    /// Read only channel `ci` of timepoint `ti` as a (1, Z, Y, X) volume.
    public func readChannel(_ ti: Int, channel ci: Int) throws -> Volume {
        let v = Volume(c: 1, z: z, y: y, x: x, type: sampleType)
        for zi in 0..<z {
            try readPlane(t: ti, c: ci, z: zi, into: v.planePointer(c: 0, z: zi))
        }
        return v
    }

    /// Read one plane of channel `ci` into `destination`. A gray file stores each plane as its own page. An RGB file
    /// stores red, green and blue of a pixel next to each other in one page, so the page is read whole and every
    /// third byte, starting at the colour of the channel, is copied out.
    private func readPlane(t ti: Int, c ci: Int, z zi: Int, into destination: UnsafeMutableRawPointer) throws {
        guard isRGB else {
            try tiff.readPage(pageIndex(t: ti, c: ci, z: zi), into: destination)
            return
        }
        let colour = ci % 3
        var rgb = [UInt8](repeating: 0, count: x * y * 3)
        try rgb.withUnsafeMutableBytes { try tiff.readPage(pageIndex(t: ti, c: ci / 3, z: zi), into: $0.baseAddress!) }
        let out = destination.assumingMemoryBound(to: UInt8.self)
        for i in 0..<(x * y) { out[i] = rgb[3 * i + colour] }
    }
}
