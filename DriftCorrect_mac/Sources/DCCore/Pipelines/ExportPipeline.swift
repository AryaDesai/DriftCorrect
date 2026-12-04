import Foundation

/// The codec decides how the frames of a movie file are compressed.
public enum MovieCodec: String, CaseIterable, Sendable {
    /// HEVC is also called H.265. Its files are about half the size of H.264 files at the same quality.
    case hevc
    /// H.264 plays on almost every computer and in most programs, which makes it the safer choice for sharing.
    case h264
}

/// These are the settings of the Export tool.
public struct ExportOptions {
    /// This is the OME-TIFF, TIFF or ND2 movie to export.
    public var source: URL
    /// This is the channel to export, given by index or by name. When both are nil, every channel gets its own movie.
    public var channelIndex: Int?
    public var channelName: String?
    /// When this is true, one movie shows several channels at once, each in its colour, added together as Fiji's
    /// composite view does. The channel setting is then not used.
    public var composite = false
    /// These are the channels that the composite shows, each given as a name or as an index that starts at 0. When it
    /// is nil, the composite shows every channel. The names of the chosen channels are added to the name of the movie.
    public var compositeChannels: [String]?
    /// This is the slice to show, counted from 1. When it is nil, the movie shows the maximum projection along z.
    public var slice: Int?
    /// This is the playback speed in frames per second. Each timepoint is one frame.
    public var fps = 2.0
    /// When this is true, the automatic brightness is set once for the whole movie. When it is false, each frame sets
    /// its own. It applies only to channels without a display range in the file.
    public var wholeMovieContrast = true
    /// When this is set, the frames of this second movie are shown to the right of the first one.
    public var compare: URL?
    /// When this is set, each frame shows the time at its top left and a scale bar of this length in micrometres at
    /// its bottom right. A larger value gives a longer bar. When it is nil, neither is drawn.
    public var scaleBar: Double?
    /// This is the size of a pixel in micrometres, which sets the length of the scale bar on every movie. When it is
    /// nil, each movie uses the pixel size that its file stores.
    public var pixelSize: Double?
    /// This is the time between two frames in seconds. The time stamp of every movie counts in steps of this length,
    /// and shows the time in minutes. When it is nil, each movie uses the time step that its file stores.
    public var frameInterval: Double?
    public init(source: URL) { self.source = source }
}

/// Something that draws the overlays Fiji saved, such as scale bars and time stamps, onto a colour frame.
/// `DCApple.OverlayPainter` does it with Core Graphics.
public protocol OverlayDrawer {
    /// Draw the overlays onto `canvas`, which holds `width * height` pixels with red, green and blue of each pixel
    /// next to each other. The image the overlays belong to has its top left corner at column `left` of the canvas
    /// and is `imageWidth` by `imageHeight` pixels. A larger `left` moves the drawing to the right, and 0 puts it at
    /// the left edge. Nothing is drawn outside the image.
    func draw(_ overlays: [Overlay], on canvas: inout [UInt8], width: Int, height: Int, left: Int,
              imageWidth: Int, imageHeight: Int)
}

/// The Export tool. It writes MP4 movies next to the source movie. Each frame is the maximum projection along z or
/// one slice.
///
/// Each channel is shown with the colour table and the display range that the file stores, as Fiji or the microscope
/// software set them. A channel without a colour is gray. A channel without a display range gets an automatic one,
/// from 0 to the value above which the brightest 0.5% of the pixels lie. A movie of one channel shows that channel,
/// and a composite movie adds the colours of the chosen channels. An RGB file, such as a stack that Fiji flattened, is
/// shown as it is. The drawings that Fiji saved on top of the images, such as scale bars and time stamps, are drawn
/// on the frames when an overlay drawer is given.
public enum ExportPipeline {
    /// The share of the pixels that is shown as the brightest colour is 100 minus this percentile. This is the same
    /// rule that the movies of the alignment use.
    static let percentile = 99.5
    /// The brightness of the whole movie comes from this many timepoints, spread evenly over the movie. Reading every
    /// timepoint for it would read the whole movie twice.
    static let contrastSamples = 20

    /// Each side of a frame shows one movie file. This holds the file, its embryo position, the colour of each of its
    /// channels, and the channels that each output movie shows from it.
    struct Side {
        var source: FrameSource
        var position: Int
        var displays: [ChannelDisplay]
        var movieChannels: [[Int]]
        /// The time stamp and scale bar of this side. It is nil when neither is drawn.
        var marks: Marks?
        /// The part of the frames that the movie shows. It leaves out the rows and columns that are 0 in every
        /// timepoint.
        var crop: PixelBox
        /// Every channel that some output movie shows, in order.
        var usedChannels: [Int] { Array(Set(movieChannels.flatMap { $0 })).sorted() }
    }

    /// The calibration that the time stamp and the scale bar of one movie use. `pixelSize` is in micrometres,
    /// `minutes` is the time between two frames and `barLength` is the length of the scale bar in micrometres.
    struct Marks {
        var pixelSize: Double
        var minutes: Double
        var barLength: Double
    }

    /// Write the movies and return their paths. Every setting is checked before the first movie is started, so that
    /// a wrong setting does not leave some movies written and others missing.
    public static func run(options o: ExportOptions, backend: ComputeBackend, movies: MovieWriterFactory,
                           overlays drawer: OverlayDrawer? = nil, context ctx: RunContext) throws -> [URL] {
        guard o.fps.isFinite && o.fps > 0 else { throw DCError("The movie speed must be a positive number") }
        // Open the first movie and report its size and colours.
        ctx.log("Loading \(o.source.lastPathComponent) ...")
        let a = try ZPass.open(o.source)
        let namesA = Array(a.metadata.channelNames.prefix(a.c))
        ctx.log("  Shape: T=\(a.t), P=\(a.positions), Z=\(a.z), C=\(a.c), Y=\(a.y), X=\(a.x)")
        describe(a, names: namesA, context: ctx)

        // Decide which channels each output movie shows. A composite shows the chosen channels, or every channel when
        // none were chosen. A colour (RGB) file without
        // a chosen channel also gives a composite, because its red, green and blue together make the picture.
        let all = Array(0..<a.c)
        let composite = o.composite || (a.isRGB && o.channelIndex == nil && o.channelName == nil)
        let channelsA: [[Int]]
        if composite, let chosen = o.compositeChannels {
            // Find each chosen channel by its index or its name, and keep them in the order of the file.
            let found = try chosen.map { entry in
                try resolveChannel(index: Int(entry), name: entry, names: namesA, count: a.c, fallback: 0, label: "Composite")
            }
            guard !found.isEmpty else { throw DCError("Choose at least one channel for the composite.") }
            channelsA = [Array(Set(found)).sorted()]
        } else if composite {
            channelsA = [all]
        } else if o.channelIndex == nil && o.channelName == nil {
            channelsA = all.map { [$0] }
        } else {
            channelsA = [[try resolveChannel(index: o.channelIndex, name: o.channelName, names: namesA, count: a.c,
                                             fallback: 0, label: "Export")]]
        }
        var compared: FrameSource?
        var channelsB: [[Int]] = []
        if let url = o.compare {
            ctx.log("Comparing with \(url.lastPathComponent)")
            let b = try ZPass.open(url)
            ctx.log("  Shape: T=\(b.t), P=\(b.positions), Z=\(b.z), C=\(b.c), Y=\(b.y), X=\(b.x)")
            let namesB = Array(b.metadata.channelNames.prefix(b.c))
            describe(b, names: namesB, context: ctx)
            // The second movie shows the channel with the same name. The channel order can differ between files, and a
            // match by name finds the right channel then. When no name matches, the channel with the same index is used.
            func matching(_ c: Int) throws -> Int {
                if let match = namesB.firstIndex(of: name(c, namesA)) { return match }
                guard c < b.c else {
                    throw DCError("The second movie has no channel \(name(c, namesA)). Its channels are \(namesB.joined(separator: ", ")).")
                }
                return c
            }
            if composite && o.compositeChannels == nil {
                // A composite of every channel also shows every channel of the second movie.
                channelsB = [Array(0..<b.c)]
            } else {
                channelsB = try channelsA.map { list in try list.map(matching) }
            }
            // A file with one embryo can be compared with every embryo of the first movie. Files with several embryos
            // must hold the same number, so that each embryo is compared with the same embryo.
            if b.positions > 1 && b.positions != a.positions {
                throw DCError("The two movies hold a different number of embryos (\(a.positions) and \(b.positions)).")
            }
            compared = b
        }
        let b = compared
        // Find the pixel size and the time step of each movie for its time stamp and scale bar. A size or a step that
        // was typed in replaces the one of the file. The step of the file is the stored one, or the one measured from
        // the acquisition times of the first embryo when the file stores 0. A movie that needs a value its file does
        // not hold stops the export here, before any movie is started.
        func marks(_ src: FrameSource, _ url: URL) throws -> Marks? {
            guard let bar = o.scaleBar else { return nil }
            guard drawer != nil else { throw DCError("The time stamp and scale bar need an overlay drawer.") }
            guard bar.isFinite && bar > 0 else { throw DCError("The scale bar must be longer than 0 µm.") }
            guard let size = o.pixelSize ?? src.metadata.physicalSizeX, size.isFinite, size > 0 else {
                throw DCError("\(url.lastPathComponent) stores no pixel size. Type in the pixel size for the scale bar.")
            }
            guard let seconds = o.frameInterval ?? src.metadata(position: 0).timeStep, seconds.isFinite, seconds >= 0 else {
                throw DCError("\(url.lastPathComponent) stores no time between frames. Type in the time step for the time stamp.")
            }
            guard bar / size <= Double(src.x) else {
                throw DCError("A scale bar of \(number(bar)) µm is wider than \(url.lastPathComponent), which is \(number(size * Double(src.x))) µm wide.")
            }
            return Marks(pixelSize: size, minutes: seconds / 60, barLength: bar)
        }
        let marksA = try marks(a, o.source)
        let marksB = try b.map { try marks($0, o.compare!) } ?? nil
        // The slice must exist in both movies. A stack that z correction enlarged has more slices than its input.
        if let s = o.slice {
            for (url, src) in [(o.source, a)] + (b.map { [(o.compare!, $0)] } ?? []) where s < 1 || s > src.z {
                throw DCError("Slice \(s) is outside \(url.lastPathComponent), which has \(src.z) slices.")
            }
        }
        // The two movies can differ in length, for example when z correction dropped timepoints. The export then
        // stops after the shorter movie, because there is nothing to show on the other side.
        var T = a.t
        if let b = b, b.t != a.t {
            T = min(a.t, b.t)
            ctx.log("  The two movies have \(a.t) and \(b.t) timepoints. The export stops after \(T).")
        }

        // The movies are saved next to the first movie. The name says the channel, the view and the compared movie,
        // so that exports with different settings do not overwrite each other.
        let folder = o.source.deletingLastPathComponent()
        let view = o.slice.map { "z\($0)" } ?? "max"
        let versus = o.compare.map { "_vs_" + PyFormat.stemWithoutOME($0) } ?? ""
        var written: [URL] = []
        // Each embryo of an ND2 file gets its own movies.
        for p in 0..<a.positions {
            // Leave out the black borders of each movie, which are the rows and columns that are 0 in every channel,
            // slice and timepoint. An alignment adds them when it moves the image. This reads every timepoint once.
            ctx.log("  Finding the black borders in \(T) timepoints ...")
            let cropA = try imageBox(a, position: p, count: T, context: ctx)
            var sides = [Side(source: a, position: p, displays: displays(a), movieChannels: channelsA, marks: marksA,
                              crop: cropA)]
            if let b = b {
                let q = b.positions > 1 ? p : 0
                sides.append(Side(source: b, position: q, displays: displays(b), movieChannels: channelsB, marks: marksB,
                                  crop: try imageBox(b, position: q, count: T, context: ctx)))
            }
            for side in sides where side.crop.width != side.source.x || side.crop.height != side.source.y {
                ctx.log("  Black borders left out: rows \(side.crop.top) to \(side.crop.bottom), columns "
                        + "\(side.crop.left) to \(side.crop.right), \(side.crop.width) × \(side.crop.height) px")
            }
            let stem = PyFormat.stemWithoutOME(o.source) + (a.positions > 1 ? "_P\(p)" : "")
            let urls = channelsA.map { list in
                // A composite names every channel it shows, such as composite_GFP_RFP.
                let names = (composite ? ["composite"] : []) + list.map { name($0, namesA) }
                let label = names.joined(separator: "_").replacingOccurrences(of: " ", with: "_")
                return folder.appendingPathComponent("\(stem)_\(label)_\(view)\(versus).mp4")
            }
            // The two movies sit side by side. The frame is therefore as wide as both and as tall as the taller one.
            let width = sides.reduce(0) { $0 + $1.crop.width }, height = sides.map { $0.crop.height }.max()!

            // Set the automatic brightness of each channel without a display range, from a sample of timepoints
            // spread over the movie. Each side gets its own value, which keeps a dimmer movie from looking darker.
            let needsAuto = sides.contains { side in side.usedChannels.contains { side.displays[$0].range == nil } }
            if o.wholeMovieContrast && needsAuto {
                ctx.log("  Setting the brightness from \(min(T, contrastSamples)) timepoints ...")
            }
            let whites = o.wholeMovieContrast && needsAuto
                ? try sides.map { side in try brightness(side, slice: o.slice, count: T, backend: backend) } : nil

            // Read the timepoints in parallel and write the frames in order. A failure deletes the partial movies.
            var writers: [MovieWriter] = []
            do {
                for u in urls { writers.append(try movies.makeWriter(url: u, width: width, height: height, fps: o.fps)) }
                try orderedPipeline(count: T, width: pipelineWidth(frameBytes: sides.reduce(0) { $0 + $1.source.frameBytes }),
                                    context: ctx, produce: { t -> [[UInt8]] in
                    // Each movie gets a black frame, and each side is drawn into it at its place from the left.
                    var frames = [[UInt8]](repeating: [UInt8](repeating: 0, count: width * height * 3), count: urls.count)
                    var left = 0
                    for (k, side) in sides.enumerated() {
                        let frame = try side.source.readFrame(t: t, p: side.position)
                        let box = side.crop
                        // Make the image of each channel once. Several movies can show the same channel.
                        var images: [Int: [Float]] = [:]
                        for c in side.usedChannels { images[c] = try image(frame, channel: c, slice: o.slice, backend: backend) }
                        for (m, list) in side.movieChannels.enumerated() {
                            // Draw the whole image first, because Fiji placed its overlays on the whole image.
                            var whole = [UInt8](repeating: 0, count: frame.x * frame.y * 3)
                            for c in list {
                                let pixels = images[c]!
                                // Take the range from the file when it saved one. Otherwise black stays at 0 and full
                                // colour comes from the brightness of the whole movie or of this frame alone. The
                                // brightness leaves out the black borders.
                                let range = side.displays[c].range
                                    ?? 0...Double(whites?[k][c] ?? white(cut(pixels, width: frame.x, box: box, step: 1)))
                                add(pixels, display: side.displays[c].lut, range: range, width: frame.x, height: frame.y,
                                    into: &whole, canvasWidth: frame.x, left: 0)
                            }
                            // Draw the overlays of the first channel of the movie, its slice and this timepoint.
                            let fileChannel = side.source.isRGB ? list[0] / 3 : list[0]
                            let saved = side.source.overlays.filter {
                                $0.shows(channel: fileChannel + 1, slice: o.slice ?? 1, frame: t + 1)
                            }
                            if let drawer = drawer, !saved.isEmpty {
                                drawer.draw(saved, on: &whole, width: frame.x, height: frame.y, left: 0,
                                            imageWidth: frame.x, imageHeight: frame.y)
                            }
                            // Cut out the part that holds image, and draw the time stamp and the scale bar in its
                            // corners.
                            var shown = cut(whole, width: frame.x, box: box, step: 3)
                            if let drawer = drawer, let marks = side.marks {
                                drawer.draw(Self.overlays(marks, time: t, width: box.width, height: box.height),
                                            on: &shown, width: box.width, height: box.height, left: 0,
                                            imageWidth: box.width, imageHeight: box.height)
                            }
                            // Copy the side into the frame of the movie, at its place from the left and at the top.
                            for row in 0..<box.height {
                                let from = row * box.width * 3, to = (row * width + left) * 3
                                frames[m].replaceSubrange(to..<(to + box.width * 3), with: shown[from..<(from + box.width * 3)])
                            }
                        }
                        left += box.width
                    }
                    return frames
                }, consume: { t, frames in
                    for (w, f) in zip(writers, frames) { try w.append(rgb: f) }
                    ctx.progress("Exporting" + (a.positions > 1 ? " (embryo \(p))" : ""), t + 1, T)
                })
                for w in writers { try w.finish() }
            } catch {
                writers.forEach { $0.cancel() }
                throw error
            }
            for u in urls { ctx.log("  Saved \(u.lastPathComponent)") }
            written += urls
        }
        return written
    }

    /// Return the time stamp and the scale bar of timepoint `t`, counted from 0, as overlays of an image of `width` by
    /// `height` pixels.
    ///
    /// The time stamp sits at the top left and gives the minutes since the first frame. The scale bar sits at the
    /// bottom right with its length written above it. Both are white and in bold. Their size grows with the image. The
    /// text is a fortieth of the shorter side of the image tall, and at least 12 pixels. The bar is a quarter of the
    /// text height thick, and at least 2 pixels. The gap to the edges of the image is as large as the text.
    static func overlays(_ marks: Marks, time t: Int, width: Int, height: Int) -> [Overlay] {
        let size = max(12, (Double(min(width, height)) / 40).rounded())
        let thickness = max(2, (size / 4).rounded())
        let line = size * 1.25
        let white: UInt32 = 0xFFFF_FFFF
        // The bar ends one text height from the right and the bottom edges. Its label is centred on the bar, in a box
        // of one line just above it.
        let length = marks.barLength / marks.pixelSize
        let bar = OverlayRect(x: Double(width) - size - length, y: Double(height) - size - thickness,
                              width: length, height: thickness)
        let label = OverlayRect(x: bar.x, y: bar.y - line, width: length, height: line)
        // The time stamp is one line at the top left, one text height from both edges.
        let stamp = OverlayRect(x: size, y: size, width: Double(width) - 2 * size, height: line)
        func text(_ s: String, _ box: OverlayRect, centred: Bool) -> Overlay {
            Overlay(shape: .text(s, box: box, font: "SansSerif", size: size, bold: true, italic: false,
                                 justification: centred ? 1 : 0, angle: 0), strokeColour: white)
        }
        return [
            text("\(number(Double(t) * marks.minutes)) min", stamp, centred: false),
            Overlay(shape: .rectangle(bar, cornerDiameter: 0), fillColour: white),
            text("\(number(marks.barLength)) \u{00B5}m", label, centred: true),
        ]
    }

    /// Return a number with at most two decimals and without zeros at its end, such as 12, 12.5 or 0.25.
    public static func number(_ v: Double) -> String {
        var s = String(format: "%.2f", v)
        while s.hasSuffix("0") { s.removeLast() }
        if s.hasSuffix(".") { s.removeLast() }
        return s
    }

    /// Return the name of a channel. A file without channel names gets ch0, ch1 and so on.
    static func name(_ c: Int, _ names: [String]) -> String { c < names.count ? names[c] : "ch\(c)" }

    /// Return the colour table and display range of every channel of a file. A file without colours, or with a
    /// different number of colours than channels, gets the colours that its wavelengths and channel names suggest,
    /// with automatic brightness.
    static func displays(_ src: FrameSource) -> [ChannelDisplay] {
        if let d = src.metadata.channelDisplays, d.count == src.c { return d }
        let m = src.metadata
        return ChannelDisplay.guessed(names: (0..<src.c).map { name($0, m.channelNames) },
                                      excitations: m.excitationWavelengths, emissions: m.emissionWavelengths)
    }

    /// Log the colour and display range of each channel and the number of overlays. The log then shows how the file
    /// will look in the movie.
    static func describe(_ src: FrameSource, names: [String], context ctx: RunContext) {
        // Log the pixel size, the stored time between frames and the time between frames measured from the
        // acquisition times, or that the file does not hold them.
        let size = src.metadata.physicalSizeX.map { "\(number($0)) µm" } ?? "not stored"
        let step = src.metadata.timeIncrement.map { "\(number($0)) s" } ?? "not stored"
        let measured = src.metadata(position: 0).measuredStep.map { "\(number($0)) s" } ?? "no frame times"
        ctx.log("  Pixel size: \(size), time between frames: \(step), measured: \(measured)")
        for (c, d) in displays(src).enumerated() {
            let e = d.endColour
            let range = d.range.map { String(format: "%g to %g", $0.lowerBound, $0.upperBound) } ?? "automatic"
            ctx.log("  Channel \(name(c, names)): colour (\(e.red), \(e.green), \(e.blue)), range \(range)")
        }
        if !src.overlays.isEmpty || src.skippedOverlays > 0 {
            ctx.log("  Overlays: \(src.overlays.count)" + (src.skippedOverlays > 0 ? ", \(src.skippedOverlays) of a kind that is not drawn" : ""))
        }
    }

    /// Return the image of one channel of a frame, which is one slice or the maximum projection along z.
    static func image(_ frame: Volume, channel: Int, slice: Int?, backend: ComputeBackend) throws -> [Float] {
        if let s = slice { return frame.floatPlane(frame.planeIndex(c: channel, z: s - 1)) }
        return try backend.maxProjectZ(frame, channel: channel).pixels
    }

    /// Return the value shown as the brightest colour when one image sets its own brightness. It is the percentile of
    /// its pixels. An image whose percentile is 0 gets 1, which keeps it black, as `auto_contrast` does.
    static func white(_ pixels: [Float]) -> Float {
        let v = Stats.percentile(pixels, percentile)
        return v > 0 ? v : 1
    }

    /// Return the value that is shown as the brightest colour for each channel of one side, indexed by channel. It is
    /// the percentile of the pixels of timepoints spread evenly over the movie. Every fourth pixel is used, which
    /// gives the same value to within a gray level and keeps the memory small. Channels that no movie shows get 1.
    static func brightness(_ side: Side, slice: Int?, count T: Int, backend: ComputeBackend) throws -> [Float] {
        // The black borders that the movie leaves out are left out of the brightness too.
        let n = min(T, contrastSamples)
        let times = (0..<n).map { n > 1 ? $0 * (T - 1) / (n - 1) : 0 }
        let used = side.usedChannels.filter { side.displays[$0].range == nil }
        var values = [[Float]](repeating: [], count: side.source.c)
        for t in times {
            let frame = try side.source.readFrame(t: t, p: side.position)
            for c in used {
                let pixels = cut(try image(frame, channel: c, slice: slice, backend: backend), width: frame.x,
                                 box: side.crop, step: 1)
                values[c] += stride(from: 0, to: pixels.count, by: 4).map { pixels[$0] }
            }
        }
        return values.map { v in
            guard !v.isEmpty else { return 1 }
            let white = Stats.percentile(v, percentile)
            return white > 0 ? white : 1
        }
    }

    /// Return the smallest box that holds every pixel above 0 of position `position` of `source`, in any channel, slice
    /// and of the first `count` timepoints. The timepoints are read in parallel. The result is the whole frame when
    /// every pixel is 0.
    static func imageBox(_ source: FrameSource, position: Int, count: Int, context ctx: RunContext) throws -> PixelBox {
        var boxes: [PixelBox?] = []
        try orderedPipeline(count: count, width: pipelineWidth(frameBytes: source.frameBytes), context: ctx, produce: { t in
            try source.readFrame(t: t, p: position).contentBox()
        }, consume: { t, box in
            boxes.append(box)
            ctx.progress("Finding the black borders", t + 1, count)
        })
        // The boxes do not move, so each one is placed by a transform that leaves it where it is.
        return PixelBox.reached(boxes: boxes, transforms: Array(repeating: .identity, count: boxes.count), pad: .none,
                                width: source.x, height: source.y)
    }

    /// Return the part of an image of `width` pixels across that `box` holds, row by row. Each pixel takes `step`
    /// values, such as 1 for a gray image and 3 for red, green and blue.
    static func cut<T>(_ values: [T], width: Int, box: PixelBox, step: Int) -> [T] {
        var out: [T] = []
        out.reserveCapacity(box.width * box.height * step)
        for row in box.top...box.bottom {
            let start = (row * width + box.left) * step
            out += values[start..<(start + box.width * step)]
        }
        return out
    }

    /// Add the colours of one channel to a wider RGB canvas, with the left edge of the image at column `left` and its
    /// top at the top. Each value is placed in the display range, where the lowest value takes the first colour of
    /// the table and the highest takes the last. The colours of several channels add up and stop at full brightness.
    static func add(_ pixels: [Float], display lut: [UInt8], range: ClosedRange<Double>, width: Int, height: Int,
                    into canvas: inout [UInt8], canvasWidth: Int, left: Int) {
        let lo = Float(range.lowerBound), span = Float(range.upperBound - range.lowerBound)
        pixels.withUnsafeBufferPointer { src in
            lut.withUnsafeBufferPointer { table in
                canvas.withUnsafeMutableBufferPointer { dst in
                    let out = dst
                    Parallel.forChunks(height, minChunk: 16) { rows in
                        for y in rows {
                            for x in 0..<width {
                                // This is the scaling of `Contrast.scale`. A gray channel therefore matches the earlier
                                // movies.
                                var v = (src[y * width + x] - lo) / span * Float(255)
                                if !(v > 0) { v = 0 }
                                if v > 255 { v = 255 }
                                let i = 3 * Int(v)
                                let o = 3 * (y * canvasWidth + left + x)
                                out[o] = UInt8(min(255, Int(out[o]) + Int(table[i])))
                                out[o + 1] = UInt8(min(255, Int(out[o + 1]) + Int(table[i + 1])))
                                out[o + 2] = UInt8(min(255, Int(out[o + 2]) + Int(table[i + 2])))
                            }
                        }
                    }
                }
            }
        }
    }
}
