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
    /// When this is true, one movie shows every channel at once, each in its colour, added together as Fiji's
    /// composite view does. The channel setting is then not used.
    public var composite = false
    /// This is the slice to show, counted from 1. When it is nil, the movie shows the maximum projection along z.
    public var slice: Int?
    /// This is the playback speed in frames per second. Each timepoint is one frame.
    public var fps = 2.0
    /// When this is true, the automatic brightness is set once for the whole movie. When it is false, each frame sets
    /// its own. It applies only to channels without a display range in the file.
    public var wholeMovieContrast = true
    /// When this is set, the frames of this second movie are shown to the right of the first one.
    public var compare: URL?
    public init(source: URL) { self.source = source }
}

/// Draws Fiji overlays, such as scale bars and time stamps, onto a colour frame. `DCApple.OverlayPainter` implements
/// it with Core Graphics.
public protocol OverlayDrawer {
    /// Draw the overlays onto `canvas`, which holds `width * height` pixels with red, green and blue of each pixel
    /// next to each other. The image the overlays belong to has its top left corner at column `left` of the canvas
    /// and is `imageWidth` by `imageHeight` pixels. Nothing is drawn outside the image.
    func draw(_ overlays: [Overlay], on canvas: inout [UInt8], width: Int, height: Int, left: Int,
              imageWidth: Int, imageHeight: Int)
}

/// The Export tool. It writes MP4 movies next to the source movie. Each frame is the maximum projection along z or
/// one slice.
///
/// Each channel is shown with the colour table and the display range that the file stores, as Fiji or the microscope
/// software set them. A channel without a colour is gray. A channel without a display range gets an automatic one,
/// from 0 to the value above which the brightest 0.5% of the pixels lie. A movie of one channel shows that channel,
/// and a composite movie adds the colours of every channel. An RGB file, such as a stack that Fiji flattened, is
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
        /// Every channel that some output movie shows, in order.
        var usedChannels: [Int] { Array(Set(movieChannels.flatMap { $0 })).sorted() }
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

        // Decide which channels each output movie shows. A composite shows every channel. An RGB file without a
        // chosen channel is also shown whole, because its red, green and blue parts mean little on their own.
        let all = Array(0..<a.c)
        let composite = o.composite || (a.isRGB && o.channelIndex == nil && o.channelName == nil)
        let channelsA: [[Int]]
        if composite {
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
            if composite {
                // A composite of the second movie also shows all of its channels.
                channelsB = [Array(0..<b.c)]
            } else {
                // The second movie shows the channel with the same name. The channel order can differ between files,
                // so a match by name is safer. When no name matches, the channel with the same index is used.
                channelsB = try channelsA.map { list in
                    let c = list[0]
                    if let match = namesB.firstIndex(of: name(c, namesA)) { return [match] }
                    guard c < b.c else {
                        throw DCError("The second movie has no channel \(name(c, namesA)). Its channels are \(namesB.joined(separator: ", ")).")
                    }
                    return [c]
                }
            }
            // A file with one embryo can be compared with every embryo of the first movie. Files with several embryos
            // must hold the same number, so that each embryo is compared with the same embryo.
            if b.positions > 1 && b.positions != a.positions {
                throw DCError("The two movies hold a different number of embryos (\(a.positions) and \(b.positions)).")
            }
            compared = b
        }
        let b = compared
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
            var sides = [Side(source: a, position: p, displays: displays(a), movieChannels: channelsA)]
            if let b = b {
                sides.append(Side(source: b, position: b.positions > 1 ? p : 0, displays: displays(b), movieChannels: channelsB))
            }
            let stem = PyFormat.stemWithoutOME(o.source) + (a.positions > 1 ? "_P\(p)" : "")
            let urls = channelsA.map { list in
                let label = composite ? "composite" : name(list[0], namesA).replacingOccurrences(of: " ", with: "_")
                return folder.appendingPathComponent("\(stem)_\(label)_\(view)\(versus).mp4")
            }
            // The two movies sit side by side, so the frame is as wide as both and as tall as the taller one.
            let width = sides.reduce(0) { $0 + $1.source.x }, height = sides.map { $0.source.y }.max()!

            // Set the automatic brightness of each channel without a display range, from a sample of timepoints
            // spread over the movie. Each side gets its own value, so that a dimmer movie is not shown darker.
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
                        // Make the image of each channel once, since several movies can show the same channel.
                        var images: [Int: [Float]] = [:]
                        for c in side.usedChannels { images[c] = try image(frame, channel: c, slice: o.slice, backend: backend) }
                        for (m, list) in side.movieChannels.enumerated() {
                            for c in list {
                                let pixels = images[c]!
                                // The file's display range comes first, then the brightness of the whole movie, then
                                // the brightness of this frame alone.
                                let range = side.displays[c].range
                                    ?? 0...Double(whites?[k][c] ?? white(pixels))
                                add(pixels, display: side.displays[c].lut, range: range, width: frame.x, height: frame.y,
                                    into: &frames[m], canvasWidth: width, left: left)
                            }
                            // Draw the overlays of the first channel of the movie, its slice and this timepoint.
                            if let drawer = drawer, !side.source.overlays.isEmpty {
                                let fileChannel = side.source.isRGB ? list[0] / 3 : list[0]
                                let shown = side.source.overlays.filter {
                                    $0.shows(channel: fileChannel + 1, slice: o.slice ?? 1, frame: t + 1)
                                }
                                drawer.draw(shown, on: &frames[m], width: width, height: height, left: left,
                                            imageWidth: frame.x, imageHeight: frame.y)
                            }
                        }
                        left += frame.x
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

    /// Return the name of a channel. A file without channel names gets ch0, ch1 and so on.
    static func name(_ c: Int, _ names: [String]) -> String { c < names.count ? names[c] : "ch\(c)" }

    /// Return the colour table and display range of every channel of a file. A file without colours, or with a
    /// different number of colours than channels, is shown in gray with automatic brightness.
    static func displays(_ src: FrameSource) -> [ChannelDisplay] {
        if let d = src.metadata.channelDisplays, d.count == src.c { return d }
        return [ChannelDisplay](repeating: .gray, count: src.c)
    }

    /// Log the colour and display range of each channel and the number of overlays, so that the user can see what the
    /// file holds.
    static func describe(_ src: FrameSource, names: [String], context ctx: RunContext) {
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
    /// its pixels, or 1 when that is 0, as `auto_contrast` does.
    static func white(_ pixels: [Float]) -> Float {
        let v = Stats.percentile(pixels, percentile)
        return v > 0 ? v : 1
    }

    /// Return the value that is shown as the brightest colour for each channel of one side, indexed by channel. It is
    /// the percentile of the pixels of timepoints spread evenly over the movie. Every fourth pixel is used, which
    /// gives the same value to within a gray level and keeps the memory small. Channels that no movie shows get 1.
    static func brightness(_ side: Side, slice: Int?, count T: Int, backend: ComputeBackend) throws -> [Float] {
        let n = min(T, contrastSamples)
        let times = (0..<n).map { n > 1 ? $0 * (T - 1) / (n - 1) : 0 }
        let used = side.usedChannels.filter { side.displays[$0].range == nil }
        var values = [[Float]](repeating: [], count: side.source.c)
        for t in times {
            let frame = try side.source.readFrame(t: t, p: side.position)
            for c in used {
                let pixels = try image(frame, channel: c, slice: slice, backend: backend)
                values[c] += stride(from: 0, to: pixels.count, by: 4).map { pixels[$0] }
            }
        }
        return values.map { v in
            guard !v.isEmpty else { return 1 }
            let white = Stats.percentile(v, percentile)
            return white > 0 ? white : 1
        }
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
                                // The same scaling as `Contrast.scale`, so a gray channel matches the earlier movies.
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
