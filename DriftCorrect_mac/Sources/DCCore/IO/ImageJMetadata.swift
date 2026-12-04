import Foundation

/// This describes how a viewer shows one channel. It holds the colour of each level and the values that the lowest and
/// the highest level stand for.
public struct ChannelDisplay: Equatable, Sendable {
    /// The colour table. It holds 256 colours from the lowest value to the highest. The red, green and blue of each
    /// colour sit next to each other, and the table is 768 bytes long.
    public var lut: [UInt8]
    /// The value shown with the first colour and the value shown with the last colour. Values outside the range take
    /// the nearest end colour. Nil means that the export sets the brightness automatically.
    public var range: ClosedRange<Double>?

    public init(lut: [UInt8], range: ClosedRange<Double>? = nil) {
        precondition(lut.count == 768, "A colour table holds 256 colours of 3 bytes")
        self.lut = lut
        self.range = range
    }

    /// Return a colour table that runs in a straight line from black to the colour (red, green, blue), as the Green and
    /// Magenta tables of Fiji do. Each of red, green and blue runs from 0 to 255. A larger value gives more of that
    /// colour at the top of the table, and 0 leaves the colour out. A range of nil lets the export set the brightness.
    public static func ramp(red: UInt8, green: UInt8, blue: UInt8, range: ClosedRange<Double>? = nil) -> ChannelDisplay {
        var lut = [UInt8](repeating: 0, count: 768)
        for i in 0..<256 {
            // Each part of the colour grows in proportion to the value, rounded to the nearest level.
            lut[3 * i] = UInt8((Int(red) * i + 127) / 255)
            lut[3 * i + 1] = UInt8((Int(green) * i + 127) / 255)
            lut[3 * i + 2] = UInt8((Int(blue) * i + 127) / 255)
        }
        return ChannelDisplay(lut: lut, range: range)
    }

    /// The gray table from black to white, which shows a channel that has no colour of its own.
    public static let gray = ramp(red: 255, green: 255, blue: 255)

    /// The colours that the guesses below choose from, as red, green and blue.
    static let red: (UInt8, UInt8, UInt8) = (255, 0, 0), green: (UInt8, UInt8, UInt8) = (0, 255, 0)
    static let blue: (UInt8, UInt8, UInt8) = (0, 0, 255), cyan: (UInt8, UInt8, UInt8) = (0, 255, 255)
    static let magenta: (UInt8, UInt8, UInt8) = (255, 0, 255), yellow: (UInt8, UInt8, UInt8) = (255, 255, 0)
    static let white: (UInt8, UInt8, UInt8) = (255, 255, 255)

    /// The names of transmitted light channels, which show the sample without a dye and stay gray. A name counts when
    /// one of its words, split at anything that is not a letter or a digit, is one of these.
    static let transmittedWords: Set<String> = ["td", "bf", "brightfield", "dic", "trans", "transmitted", "phase", "tl",
                                                "pmt-t", "dodt"]
    /// Parts of dye and protein names and the colour that microscopists show them in. The name of a channel is
    /// written in lower case without spaces and other marks, and the first part found in it decides. Longer parts come
    /// before shorter ones that they contain, such as cy5 before cy.
    static let dyeColours: [(String, (UInt8, UInt8, UInt8))] = [
        ("dapi", blue), ("hoechst", blue), ("bfp", blue), ("alexa405", blue), ("af405", blue),
        ("cfp", cyan), ("cerulean", cyan), ("turquoise", cyan),
        ("yfp", yellow), ("venus", yellow), ("citrine", yellow),
        ("gfp", green), ("fitc", green), ("alexa488", green), ("af488", green), ("neongreen", green), ("cy2", green),
        ("cy55", magenta), ("cy5", magenta), ("cy7", magenta), ("alexa647", magenta), ("af647", magenta),
        ("farred", magenta), ("irfp", magenta),
        ("rfp", red), ("cherry", red), ("tomato", red), ("scarlet", red), ("tritc", red), ("cy3", red),
        ("texasred", red), ("alexa568", red), ("alexa594", red), ("af568", red), ("af594", red), ("dsred", red),
        ("ruby", red), ("kate", red),
    ]
    /// The colours that Fiji gives channels without a colour, in the order of the channels.
    static let fijiOrder = [red, green, blue, white, cyan, magenta, yellow]

    /// Return whether the channel `name` holds transmitted light, such as brightfield or DIC.
    public static func isTransmitted(_ name: String) -> Bool {
        let words = name.lowercased().split(whereSeparator: { !$0.isLetter && !$0.isNumber && $0 != "-" })
        return words.contains { transmittedWords.contains(String($0)) }
    }

    /// Return the colour of a channel from the wavelength of the laser or light that excites it, in nanometres. The
    /// usual laser lines fall in the middle of each band. 405 nm gives blue, 445 nm cyan, 488 nm green, 514 nm yellow,
    /// 561 nm red and 640 nm magenta, which stands for the far red that the eye cannot see.
    static func colour(excitation nm: Double) -> (UInt8, UInt8, UInt8) {
        switch nm {
        case ..<430: return blue
        case ..<470: return cyan
        case ..<500: return green
        case ..<530: return yellow
        case ..<600: return red
        default: return magenta
        }
    }

    /// Return the colour of a channel from the wavelength of the light it gives off, in nanometres. Each band holds
    /// the light of the usual dyes of that colour, such as 460 nm for DAPI, 510 nm for GFP, 610 nm for mCherry and
    /// 670 nm for Cy5.
    static func colour(emission nm: Double) -> (UInt8, UInt8, UInt8) {
        switch nm {
        case ..<470: return blue
        case ..<500: return cyan
        case ..<560: return green
        case ..<580: return yellow
        case ..<650: return red
        default: return magenta
        }
    }

    /// Return a colour table for each channel of a file that stores no colours, chosen the way a microscopist would.
    ///
    /// `names` holds the channel names. `excitations` and `emissions` hold the wavelengths of each channel in
    /// nanometres, and nil where they are not known. Each channel takes the first colour that one of these gives.
    /// A transmitted light channel is gray. A wavelength of excitation, then one of emission, then a known dye or
    /// protein in the name gives its colour. Any other channel takes the next colour of Fiji's order of red, green,
    /// blue and gray, counted among the channels that reach this step. A file with only one channel stays gray when
    /// nothing else decides, as Fiji shows it.
    public static func guessed(names: [String], excitations: [Double?]?, emissions: [Double?]?) -> [ChannelDisplay] {
        var next = 0
        return names.indices.map { ci in
            let name = names[ci]
            let compact = name.lowercased().filter { $0.isLetter || $0.isNumber }
            let colour: (UInt8, UInt8, UInt8)
            if isTransmitted(name) {
                colour = white
            } else if let list = excitations, ci < list.count, let nm = list[ci] {
                colour = Self.colour(excitation: nm)
            } else if let list = emissions, ci < list.count, let nm = list[ci] {
                colour = Self.colour(emission: nm)
            } else if let dye = dyeColours.first(where: { compact.contains($0.0) }) {
                colour = dye.1
            } else if names.count == 1 {
                colour = white
            } else {
                colour = fijiOrder[next % fijiOrder.count]
                next += 1
            }
            return ramp(red: colour.0, green: colour.1, blue: colour.2)
        }
    }

    /// The last colour of the table, which is the colour of the brightest value.
    public var endColour: (red: UInt8, green: UInt8, blue: UInt8) { (lut[765], lut[766], lut[767]) }
}

/// A point of an overlay, in pixels of the image with the origin at the top left corner.
public struct OverlayPoint: Equatable, Sendable {
    public var x: Double, y: Double
    public init(x: Double, y: Double) { self.x = x; self.y = y }
}

/// A rectangle of an overlay, in pixels of the image with the origin at the top left corner.
public struct OverlayRect: Equatable, Sendable {
    public var x: Double, y: Double, width: Double, height: Double
    public init(x: Double, y: Double, width: Double, height: Double) {
        self.x = x; self.y = y; self.width = width; self.height = height
    }
}

/// One step of an outline made of lines and curves, as Fiji's composite shapes store it.
public enum OverlayPathStep: Equatable, Sendable {
    case move(OverlayPoint)
    case line(OverlayPoint)
    case quadratic(control: OverlayPoint, end: OverlayPoint)
    case cubic(control1: OverlayPoint, control2: OverlayPoint, end: OverlayPoint)
    case close
}

/// One drawing that Fiji keeps on top of an image, such as a scale bar, a time stamp, an arrow or an outline.
public struct Overlay: Equatable, Sendable {
    /// The forms an overlay can take.
    public enum Shape: Equatable, Sendable {
        /// A rectangle. A corner diameter above 0 rounds the corners with circles of that diameter in pixels.
        case rectangle(OverlayRect, cornerDiameter: Double)
        /// An ellipse that fills the rectangle.
        case oval(OverlayRect)
        /// A straight line. An arrow head of the given length in pixels sits at the end when it is not nil.
        case line(from: OverlayPoint, to: OverlayPoint, arrowHead: Double?)
        /// Points joined by straight lines. A closed path also joins the last point to the first.
        case path([OverlayPoint], closed: Bool)
        /// Single points, each drawn as a dot.
        case points([OverlayPoint])
        /// An outline made of lines and curves.
        case outline([OverlayPathStep])
        /// Text inside a box. Each line of the text starts at the left of the box, at its centre or at its right
        /// for a justification of 0, 1 or 2. The angle turns the text about the top left corner of the box, in
        /// degrees anticlockwise as the image is seen. An angle of 0 leaves the text level.
        case text(String, box: OverlayRect, font: String, size: Double, bold: Bool, italic: Bool, justification: Int,
                  angle: Double)
    }

    public var shape: Shape
    /// The colour of the outline or of the text, as alpha, red, green and blue from the highest byte to the lowest.
    /// Nil means that Fiji uses its default colour.
    public var strokeColour: UInt32?
    /// The colour that fills the shape, or the background of text, in the same form. Nil means no filling.
    public var fillColour: UInt32?
    /// The width of the outline in pixels. Fiji draws a width of 0 as 1 pixel.
    public var strokeWidth: Double
    /// The channel, slice and frame the overlay belongs to, counted from 1. A value of 0 shows it on all of them.
    public var channel: Int, slice: Int, frame: Int

    public init(shape: Shape, strokeColour: UInt32? = nil, fillColour: UInt32? = nil, strokeWidth: Double = 0,
                channel: Int = 0, slice: Int = 0, frame: Int = 0) {
        self.shape = shape
        self.strokeColour = strokeColour
        self.fillColour = fillColour
        self.strokeWidth = strokeWidth
        self.channel = channel
        self.slice = slice
        self.frame = frame
    }

    /// Return whether the overlay shows on this channel, slice and frame, all counted from 1.
    public func shows(channel c: Int, slice z: Int, frame t: Int) -> Bool {
        (channel == 0 || channel == c) && (slice == 0 || slice == z) && (frame == 0 || frame == t)
    }
}

/// The colours, display ranges and overlays that Fiji stores in a TIFF file in its own tags 50838 and 50839.
public struct ImageJExtras: Sendable {
    /// One colour table for each channel, 768 bytes each, in the order of the channels.
    public var luts: [[UInt8]] = []
    /// The display range of each channel, in the order of the channels.
    public var ranges: [ClosedRange<Double>] = []
    /// The overlays that could be read, with their stack position still to be turned into channel, slice and frame.
    public var overlays: [(overlay: Overlay, stackPosition: Int)] = []
    /// The number of overlays of a kind that is not drawn, such as an image pasted onto the image.
    public var skippedOverlays = 0

    public init() {}

    /// Read the extras from the bytes of tag 50839 and the lengths of its parts from tag 50838.
    ///
    /// The first part is a header, the word IJIJ followed by a type and a count for each kind of entry. The other
    /// parts follow in the order of the header, one part for each entry.
    public init(data: [UInt8], counts: [Int]) {
        guard data.count >= 4, counts.count >= 1 else { return }
        // The header word shows the byte order of the numbers. Fiji writes IJIJ in the byte order of the file.
        let bigEndian: Bool
        switch Array(data[0..<4]) {
        case Array("IJIJ".utf8): bigEndian = true
        case Array("JIJI".utf8): bigEndian = false
        default: return
        }
        let r = ByteReader(data, bigEndian: bigEndian)
        let headerSize = counts[0]
        var offset = headerSize
        var part = 1
        // Walk through the header, which lists each kind of entry with the number of parts it takes.
        var h = 4
        while h + 8 <= headerSize, h + 8 <= data.count {
            let type = r.u32(at: h), n = Int(r.u32(at: h + 4))
            h += 8
            for _ in 0..<n {
                guard part < counts.count, offset + counts[part] <= data.count else { return }
                let bytes = Array(data[offset..<offset + counts[part]])
                switch type {
                case 0x7261_6E67:
                    // "rang" holds the lowest and highest shown value of every channel as pairs of doubles.
                    let rr = ByteReader(bytes, bigEndian: bigEndian)
                    for k in stride(from: 0, to: bytes.count / 16 * 16, by: 16) {
                        let lo = Double(bitPattern: rr.u64(at: k)), hi = Double(bitPattern: rr.u64(at: k + 8))
                        if lo.isFinite && hi.isFinite && hi > lo { ranges.append(lo...hi) }
                    }
                case 0x6C75_7473:
                    // "luts" holds the colour table of one channel, as 256 reds, then 256 greens, then 256 blues.
                    if bytes.count == 768 {
                        var lut = [UInt8](repeating: 0, count: 768)
                        for i in 0..<256 { lut[3 * i] = bytes[i]; lut[3 * i + 1] = bytes[256 + i]; lut[3 * i + 2] = bytes[512 + i] }
                        luts.append(lut)
                    }
                case 0x6F76_6572:
                    // "over" holds one overlay in the format of a Fiji .roi file.
                    if let o = ImageJROI.decode(bytes) { overlays.append(o) } else { skippedOverlays += 1 }
                default:
                    break
                }
                offset += counts[part]
                part += 1
            }
        }
    }
}

/// A decoder for the binary format of Fiji .roi files, which Fiji also uses for each overlay in a TIFF file.
///
/// Every number is stored with its most significant byte first. The layout follows ij.io.RoiDecoder.
public enum ImageJROI {
    /// Return the overlay and its position in a stack that is not a hyperstack, counted from 1 with 0 meaning every
    /// image. Return nil for a kind of overlay that is not drawn, such as an image pasted onto the image.
    public static func decode(_ b: [UInt8]) -> (overlay: Overlay, stackPosition: Int)? {
        guard b.count >= 64, b[0] == 0x49, b[1] == 0x6F, b[2] == 0x75, b[3] == 0x74 else { return nil }  // "Iout"
        let r = ByteReader(b, bigEndian: true)
        func i16(_ o: Int) -> Int { Int(Int16(bitPattern: r.u16(at: o))) }
        func u16(_ o: Int) -> Int { Int(r.u16(at: o)) }
        func i32(_ o: Int) -> Int { Int(Int32(bitPattern: r.u32(at: o))) }
        func f32(_ o: Int) -> Double { Double(Float(bitPattern: r.u32(at: o))) }
        func safe(_ o: Int, _ n: Int) -> Bool { o >= 0 && o + n <= b.count }

        // Read the fixed header.
        let version = u16(4)
        let type = Int(b[6])
        let top = Double(i16(8)), left = Double(i16(10)), bottom = Double(i16(12)), right = Double(i16(14))
        let options = u16(50)
        let subtype = u16(48)
        let subPixel = version >= 222 && options & 128 != 0
        var n = u16(16)
        // Outlines with more than 65535 points store the count as a number of 4 bytes in the place of the line ends.
        if n == 0 && type != 1 && type != 2 && type != 3 && safe(18, 4) { n = max(0, i32(18)) }
        let strokeArgb = UInt32(bitPattern: Int32(truncatingIfNeeded: i32(40)))
        let fillArgb = UInt32(bitPattern: Int32(truncatingIfNeeded: i32(44)))
        var strokeWidth = Double(u16(34))
        let shapeSize = i32(36)
        let position = i32(56)
        let header2 = i32(60)

        // Read the second header, which holds the hyperstack position and the exact stroke width.
        var channel = 0, slice = 0, frame = 0
        if header2 > 0, safe(header2, 16) {
            channel = i32(header2 + 4); slice = i32(header2 + 8); frame = i32(header2 + 12)
            if safe(header2 + 36, 4) {
                let w = f32(header2 + 36)
                if w > 0 { strokeWidth = w }
            }
        }

        // The bounding box, exact to a fraction of a pixel when the file stores it that way.
        var box = OverlayRect(x: left, y: top, width: right - left, height: bottom - top)
        if subPixel && (type == 1 || type == 2) {
            box = OverlayRect(x: f32(18), y: f32(22), width: f32(26), height: f32(30))
        }

        // Read the points of an outline. Points on whole pixels are stored relative to the box. Points exact to a
        // fraction of a pixel are stored after them as positions in the image.
        func points() -> [OverlayPoint]? {
            if subPixel {
                let base = 64 + 4 * n
                guard safe(base, 8 * n) else { return nil }
                return (0..<n).map { OverlayPoint(x: f32(base + 4 * $0), y: f32(base + 4 * n + 4 * $0)) }
            }
            guard safe(64, 4 * n) else { return nil }
            return (0..<n).map { OverlayPoint(x: left + Double(i16(64 + 2 * $0)), y: top + Double(i16(64 + 2 * n + 2 * $0))) }
        }

        // Turn the type and the subtype into a shape. Text and pictures are subtypes of the rectangle type.
        let shape: Overlay.Shape
        if shapeSize > 0 {
            // A composite shape stores its outline as a list of steps, each a step type followed by its points.
            guard let steps = outline(r, count: shapeSize, left: left, top: top) else { return nil }
            shape = .outline(steps)
        } else {
            switch (type, subtype) {
            case (1, 1):
                // A text overlay stores its font, style and text after the header.
                guard let t = text(r, box: box, version: version) else { return nil }
                shape = t
            case (1, 4):
                // A picture pasted onto the image is not drawn.
                return nil
            case (1, _):
                shape = .rectangle(box, cornerDiameter: Double(u16(54)))
            case (2, _):
                shape = .oval(box)
            case (3, _):
                // A line stores its two ends as absolute positions. An arrow has subtype 2 and stores the length of
                // its head in byte 53.
                let head = subtype == 2 ? Double(b[53] == 0 ? 10 : Int(b[53])) : nil
                shape = .line(from: OverlayPoint(x: f32(18), y: f32(22)), to: OverlayPoint(x: f32(26), y: f32(30)),
                              arrowHead: head)
            case (0, _), (7, _), (8, _):
                // A polygon, a freehand outline and a traced outline are closed.
                guard let p = points() else { return nil }
                shape = .path(p, closed: true)
            case (4, _), (5, _), (9, _):
                // A freehand line, a segmented line and an angle are open.
                guard let p = points() else { return nil }
                shape = .path(p, closed: false)
            case (10, _):
                // A point overlay holds single points.
                guard let p = points() else { return nil }
                shape = .points(p)
            default:
                return nil
            }
        }
        // A colour of 0 is not set. Fiji then draws the outline in its default colour and fills nothing.
        let overlay = Overlay(shape: shape, strokeColour: strokeArgb == 0 ? nil : strokeArgb,
                              fillColour: fillArgb == 0 ? nil : fillArgb, strokeWidth: strokeWidth,
                              channel: channel, slice: slice, frame: frame)
        return (overlay, channel == 0 && slice == 0 && frame == 0 ? position : 0)
    }

    /// Read the font, style and text of a text overlay, which follow the header at byte 64.
    static func text(_ r: ByteReader, box: OverlayRect, version: Int) -> Overlay.Shape? {
        let b = r.bytes
        guard b.count >= 80 else { return nil }
        let size = Int(Int32(bitPattern: r.u32(at: 64)))
        let style = Int(Int32(bitPattern: r.u32(at: 68)))
        let nameLength = Int(r.u32(at: 72)), textLength = Int(r.u32(at: 76))
        let nameStart = 80, textStart = 80 + 2 * nameLength
        guard nameLength >= 0, textLength >= 0, textStart + 2 * textLength <= b.count else { return nil }
        // The font name and the text are stored as characters of 2 bytes each.
        func chars(_ start: Int, _ count: Int) -> String {
            String(decoding: (0..<count).map { r.u16(at: start + 2 * $0) }, as: UTF16.self)
        }
        // Files from version 225 on store the angle after the text.
        let angleAt = textStart + 2 * textLength
        let angle = version >= 225 && angleAt + 4 <= b.count ? Double(Float(bitPattern: r.u32(at: angleAt))) : 0
        // The lowest byte of the style holds bold (1) and italic (2). Bits 8 and 9 hold the justification.
        return .text(chars(textStart, textLength), box: box, font: chars(nameStart, nameLength), size: Double(size),
                     bold: style & 1 != 0, italic: style & 2 != 0, justification: (style >> 8) & 3,
                     angle: angle.isFinite ? angle : 0)
    }

    /// Read the steps of a composite shape. Each step is a float holding its type, followed by its points as floats.
    /// The points are relative to the top left corner of the outline, which sits at (left, top) in the image.
    static func outline(_ r: ByteReader, count: Int, left: Double, top: Double) -> [OverlayPathStep]? {
        guard 64 + 4 * count <= r.bytes.count else { return nil }
        let v = (0..<count).map { Double(Float(bitPattern: r.u32(at: 64 + 4 * $0))) }
        // Walk through the steps. Each step type is followed by a known number of coordinates, and an unknown type
        // ends the outline.
        var raw: [OverlayPathStep] = []
        var i = 0
        func p(_ k: Int) -> OverlayPoint { OverlayPoint(x: v[k], y: v[k + 1]) }
        while i < v.count {
            switch Int(v[i]) {
            case 0 where i + 2 < v.count: raw.append(.move(p(i + 1))); i += 3
            case 1 where i + 2 < v.count: raw.append(.line(p(i + 1))); i += 3
            case 2 where i + 4 < v.count: raw.append(.quadratic(control: p(i + 1), end: p(i + 3))); i += 5
            case 3 where i + 6 < v.count: raw.append(.cubic(control1: p(i + 1), control2: p(i + 3), end: p(i + 5))); i += 7
            case 4: raw.append(.close); i += 1
            default: return raw.isEmpty ? nil : raw
            }
        }
        // Move the outline until its top left corner sits at (left, top). The corner counts the control points of the
        // curves, as Java does when it measures the box of an outline.
        let all = raw.flatMap { step -> [OverlayPoint] in
            switch step {
            case .move(let a), .line(let a): return [a]
            case .quadratic(let a, let b): return [a, b]
            case .cubic(let a, let b, let c): return [a, b, c]
            case .close: return []
            }
        }
        let dx = left - (all.map(\.x).min() ?? 0), dy = top - (all.map(\.y).min() ?? 0)
        func m(_ a: OverlayPoint) -> OverlayPoint { OverlayPoint(x: a.x + dx, y: a.y + dy) }
        return raw.map { step in
            switch step {
            case .move(let a): return .move(m(a))
            case .line(let a): return .line(m(a))
            case .quadratic(let a, let b): return .quadratic(control: m(a), end: m(b))
            case .cubic(let a, let b, let c): return .cubic(control1: m(a), control2: m(b), end: m(c))
            case .close: return .close
            }
        }
    }
}
