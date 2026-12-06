import ArgumentParser
import DCApple
import DCCore
import Foundation
#if canImport(CryptoKit)
import CryptoKit
#endif

/// The command line tool. Options that are written with dashes can also be written with underscores, such as
/// `--output_dir` and `--output-dir`.
@main
struct DC: ParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "dc",
        abstract: "Embryo drift-correction tools (Apple silicon).",
        subcommands: [Convert.self, Align.self, CorrectZ.self, Export.self, Accuracy.self, TrackBox.self, ND2Info.self, Bench.self])
}

struct BackendOption: ParsableArguments {
    @Flag(help: "Use the CPU reference implementation instead of Metal.")
    var cpu = false

    func make() -> ComputeBackend { cpu ? CPUBackend() : MetalBackend.best() }
}

func consoleContext() -> RunContext {
    let ctx = RunContext(log: { line in
        FileHandle.standardOutput.write((line + "\n").data(using: .utf8)!)
    }, progress: { phase, current, total in
        let text = "\r\(phase): \(current)/\(total)"
        FileHandle.standardError.write(((current == total) ? text + "\n" : text).data(using: .utf8)!)
    })
    signal(SIGINT, SIG_IGN)
    let source = DispatchSource.makeSignalSource(signal: SIGINT, queue: .global())
    source.setEventHandler { ctx.cancel() }
    source.resume()
    signalSources.append(source)
    return ctx
}
var signalSources: [DispatchSourceSignal] = []

func parseBool(_ s: String) throws -> Bool {
    switch s.lowercased() {
    case "true", "1", "yes": return true
    case "false", "0", "no": return false
    default: throw ValidationError("Expected true or false")
    }
}

/// Read a channel given as a name or as an index that starts at 0.
func parseChannel(_ c: String?) -> (index: Int?, name: String?) {
    guard let c = c else { return (nil, nil) }
    return Int(c).map { ($0, nil) } ?? (nil, c)
}

/// Read the region to follow from a `--…-region` option and a `--…-box` option. `prefix` is z or xy.
func parseRegion(_ region: String?, box: String?, prefix: String, default fallback: FollowRegion) throws -> FollowRegion {
    var parsed: FollowRegion?
    if let b = box {
        let v = b.split(separator: ",").map { Int($0.trimmingCharacters(in: .whitespaces)) }
        guard v.count == 4, v.allSatisfy({ $0 != nil }), v[2]! > 0, v[3]! > 0 else {
            throw ValidationError("--\(prefix)-box needs x,y,width,height in pixels")
        }
        parsed = .box(x: v[0]!, y: v[1]!, width: v[2]!, height: v[3]!)
    }
    switch region?.lowercased() {
    case nil: return parsed ?? fallback
    case "mask": return .embryoMask
    case "whole": return .wholeFrame
    case "box":
        guard let b = parsed else { throw ValidationError("--\(prefix)-region box needs --\(prefix)-box x,y,width,height") }
        return b
    default: throw ValidationError("--\(prefix)-region must be mask, whole or box")
    }
}

/// The z correction settings that `align --z-correct` and `correct-z` share.
struct ZOptionGroup: ParsableArguments {
    @Option(name: [.customLong("z-channel"), .customLong("z_channel")],
            help: "The channel to follow in z, given as a name or as an index that starts at 0. A nuclear marker is the best choice. The default is the threshold channel of the YAML file, or channel 0 when there is no YAML file.")
    var zChannel: String?

    @Option(name: [.customLong("z-region"), .customLong("z_region")],
            help: "The part of the image to follow in z. It is whole for the whole frame (default), mask for the embryo mask, or box for the box that --z-box gives.")
    var zRegion: String?

    @Option(name: [.customLong("z-box"), .customLong("z_box")],
            help: "A box over cells that should stay in the same slice, as x,y,width,height in pixels of the first timepoint.")
    var zBox: String?

    @Option(name: [.customLong("z-drop-above"), .customLong("z_drop_above")],
            help: "Leave out timepoints whose movement from the last kept timepoint exceeds this many slices.")
    var zDropAbove: Double?

    @Option(name: [.customLong("z-span"), .customLong("z_span")],
            help: "Each timepoint is also compared with the one this many timepoints earlier, which catches slow movement (default 5). With 1 only neighbours are compared.")
    var zSpan: Int?

    func make() throws -> ZCorrectionOptions {
        var o = ZCorrectionOptions()
        if let v = zSpan {
            guard v >= 1 else { throw ValidationError("--z-span must be 1 or more") }
            o.span = v
        }
        (o.channelIndex, o.channelName) = parseChannel(zChannel)
        o.region = try parseRegion(zRegion, box: zBox, prefix: "z", default: .wholeFrame)
        if let limit = zDropAbove, !limit.isFinite || limit <= 0 {
            throw ValidationError("--z-drop-above must be a positive number of slices")
        }
        o.maximumStep = zDropAbove
        return o
    }
}

/// The settings of the xy alignment.
struct XYOptionGroup: ParsableArguments {
    @Option(name: [.customLong("xy-method"), .customLong("xy_method")],
            help: "image matches the image of each timepoint with the timepoint before it (default). centroid moves the centre of the embryo mask to the centre of the frame, as the original script did, and uses none of the other xy options.")
    var xyMethod = "image"

    @Option(name: [.customLong("xy-channel"), .customLong("xy_channel")],
            help: "The channel that image matching compares, given as a name or as an index that starts at 0. A nuclear marker is the best choice. The default is the threshold channel of the YAML file.")
    var xyChannel: String?

    @Option(name: [.customLong("xy-region"), .customLong("xy_region")],
            help: "The part of the image that image matching follows. It is whole for the whole frame (default), mask for the embryo mask, or box for the box that --xy-box gives.")
    var xyRegion: String?

    @Option(name: [.customLong("xy-box"), .customLong("xy_box")],
            help: "A box over cells that should stay still, as x,y,width,height in pixels of the first timepoint.")
    var xyBox: String?

    @Flag(name: [.customLong("xy-no-hold"), .customLong("xy_no_hold")],
          help: "Do not hold the body in place with the embryo mask. The frame can then slowly travel when the cells move through the body.")
    var xyNoHold = false

    @Option(name: [.customLong("xy-smoothing"), .customLong("xy_smoothing")],
            help: "The number of timepoints over which the position of the body and the turn are averaged (default 10).")
    var xySmoothing: Double?

    @Option(name: [.customLong("xy-max-angle"), .customLong("xy_max_angle")],
            help: "The largest turn between two neighbouring timepoints that image matching looks for, in degrees (default 3). With 0 the matching only shifts.")
    var xyMaxAngle: Double?

    @Flag(name: [.customLong("xy-no-rotation"), .customLong("xy_no_rotation")],
          help: "Do not correct rotation. Image matching then only shifts.")
    var xyNoRotation = false

    func method() throws -> XYMethod {
        switch xyMethod.lowercased() {
        case "image": return .imageMatching
        case "centroid": return .maskCentre
        default: throw ValidationError("--xy-method must be image or centroid")
        }
    }

    func make() throws -> XYMatchOptions {
        var o = XYMatchOptions()
        (o.channelIndex, o.channelName) = parseChannel(xyChannel)
        o.region = try parseRegion(xyRegion, box: xyBox, prefix: "xy", default: .wholeFrame)
        o.holdInPlace = !xyNoHold
        if let v = xySmoothing {
            guard v.isFinite, v >= 0 else { throw ValidationError("--xy-smoothing must be 0 or a positive number of timepoints") }
            o.smoothing = v
        }
        if let v = xyMaxAngle {
            guard v.isFinite, v >= 0 else { throw ValidationError("--xy-max-angle must be 0 or a positive number of degrees") }
            o.maximumAngle = v
        }
        if xyNoRotation { o.maximumAngle = 0 }
        return o
    }
}

struct Convert: ParsableCommand {
    static let configuration = CommandConfiguration(abstract: "Convert a folder of ND2 files into per-embryo concatenated OME-TIFFs.")

    @Argument(help: "Directory containing .nd2 files. Defaults to the current directory.")
    var nd2Folder: String = "."

    @Option(name: [.customLong("output-dir"), .customLong("output_dir")], help: "Output directory (default: tifs inside the ND2 folder).")
    var outputDir: String?

    @Option(help: "Process positions in parallel (default: true).")
    var parallel: String = "true"

    @Option(help: "Extract only this embryo position index (e.g. 0).")
    var position: Int?

    @Flag(name: [.customLong("concat-only"), .customLong("concat_only")], help: "Skip conversion; only join existing per-embryo TIFFs.")
    var concatOnly = false

    func run() throws {
        var o = ConvertOptions(folder: URL(fileURLWithPath: nd2Folder))
        o.outputDirectory = outputDir.map { URL(fileURLWithPath: $0) }
        o.parallel = try parseBool(parallel)
        o.position = position
        o.concatOnly = concatOnly
        try ConvertPipeline(options: o, context: consoleContext()).run()
    }
}

struct Align: ParsableCommand {
    static let configuration = CommandConfiguration(abstract: "Align an embryo movie in xy, by image matching or by the centre of the embryo mask, and optionally correct z drift.")

    @Argument(help: "An OME-TIFF or ND2 movie.")
    var movie: String

    @Option(help: "Threshold YAML from the Mask tool. It is needed for the centroid method, to hold the body in place and to follow the embryo mask.")
    var yaml: String?

    @Option(help: "Frames per second of the movies (default: 2).")
    var fps: Double = 2

    @Flag(name: [.customLong("no-enlarge-canvas"), .customLong("no_enlarge_canvas")], help: "Keep the original canvas (edge data may be clipped).")
    var noEnlargeCanvas = false

    @Flag(name: [.customLong("low-memory"), .customLong("low_memory")], help: "Do not keep frames in memory between the two passes.")
    var lowMemory = false

    @Flag(help: "Do not write MP4 movies.")
    var noMovies = false

    @Flag(name: [.customLong("z-correct"), .customLong("z_correct")],
          help: "Also correct z drift after the xy alignment. Whole slices move and empty slices fill the gaps.")
    var zCorrect = false

    @OptionGroup var xy: XYOptionGroup

    @OptionGroup var z: ZOptionGroup

    @OptionGroup var backend: BackendOption

    func run() throws {
        var o = AlignOptions(source: URL(fileURLWithPath: movie), yaml: yaml.map { URL(fileURLWithPath: $0) })
        o.xyMethod = try xy.method()
        o.xyMatching = try xy.make()
        if zCorrect { o.zCorrection = try z.make() }
        o.fps = fps
        o.enlargeCanvas = !noEnlargeCanvas
        o.lowMemory = lowMemory
        let start = Date()
        _ = try AlignPipeline(options: o, backend: backend.make(), movies: noMovies ? nil : (MovieFileFactory() as MovieWriterFactory),
                              context: consoleContext()).run()
        print(String(format: "Finished in %.1f s", Date().timeIntervalSince(start)))
    }
}

struct CorrectZ: ParsableCommand {
    static let configuration = CommandConfiguration(commandName: "correct-z",
        abstract: "Correct z drift of an OME-TIFF or ND2 file without the xy alignment. Writes {name}_z.ome.tif next to the file.")

    @Argument(help: "An OME-TIFF or ND2 file, for example the _xy.ome.tif that align wrote.")
    var file: String

    @Option(help: "Threshold YAML from the Mask tool. It is needed only with --z-region mask.")
    var yaml: String?

    @Option(help: "Embryo position (ND2 only).")
    var position = 0

    @Flag(name: [.customLong("no-enlarge-stack"), .customLong("no_enlarge_stack")],
          help: "Keep the depth of the stack. Slices that leave it are dropped.")
    var noEnlargeStack = false

    @Flag(name: [.customLong("low-memory"), .customLong("low_memory")], help: "Do not keep frames in memory between the two passes.")
    var lowMemory = false

    @OptionGroup var z: ZOptionGroup
    @OptionGroup var backend: BackendOption

    func run() throws {
        var o = ZCorrectOptions(input: URL(fileURLWithPath: file))
        o.yaml = yaml.map { URL(fileURLWithPath: $0) }
        o.position = position
        o.enlargeStack = !noEnlargeStack
        o.lowMemory = lowMemory
        o.z = try z.make()
        let start = Date()
        _ = try ZCorrectPipeline.run(options: o, backend: backend.make(), context: consoleContext())
        print(String(format: "Finished in %.1f s", Date().timeIntervalSince(start)))
    }
}

struct Export: ParsableCommand {
    static let configuration = CommandConfiguration(
        abstract: "Write MP4 movies of a TIFF or ND2 file, one for each channel or one composite, next to the file.",
        discussion: "Each channel is shown in the colour and display range that the file stores, from Fiji or from the microscope. Channels without a range get automatic brightness. The overlays that Fiji saved, such as scale bars and time stamps, are drawn.")

    @Argument(help: "An OME-TIFF or ND2 file.")
    var movie: String

    @Option(help: "The channel to export, given as a name or as an index that starts at 0. Without it every channel is exported.")
    var channel: String?

    @Flag(help: "Write one movie with several channels in their colours, added together as in the composite view of Fiji. The channel option is then not used.")
    var composite = false

    @Option(help: "The channels of the composite, given as names or as indices that start at 0, separated by commas, such as GFP,RFP. Without it the composite shows every channel.")
    var compositeChannels: String?

    @Option(help: "Show this slice, counted from 1. Without it the movie shows the maximum projection along z.")
    var slice: Int?

    @Option(help: "Frames per second (default: 2).")
    var fps: Double = 2

    @Option(help: "movie sets the brightness once for the whole movie (default). frame sets it for each frame.")
    var contrast = "movie"

    @Option(help: "A second OME-TIFF or ND2 file, shown to the right of the first one.")
    var compare: String?

    @Option(help: "Draw the time at the top left and a scale bar of this length in µm at the bottom right of every frame. Without it neither is drawn.")
    var scaleBar: Double?

    @Option(help: "The size of a pixel in µm for the scale bar. Without it each file's own pixel size is used.")
    var pixelSize: Double?

    @Option(help: "The time between frames in seconds. The time stamp shows the time in minutes. Without it each file's own time step is used.")
    var frameInterval: Double?

    @Option(help: "hevc (default) or h264. H.264 plays in more programs, and its files are larger.")
    var codec = "hevc"

    @Option(help: "The quality from 1 to 100 (default: 65). Higher values give larger files with fewer artefacts.")
    var quality: Double = 65

    @OptionGroup var backend: BackendOption

    func run() throws {
        var o = ExportOptions(source: URL(fileURLWithPath: movie))
        (o.channelIndex, o.channelName) = parseChannel(channel)
        o.composite = composite
        o.compositeChannels = compositeChannels.map { list in
            list.split(separator: ",").map { $0.trimmingCharacters(in: .whitespaces) }
        }
        o.slice = slice
        o.fps = fps
        switch contrast.lowercased() {
        case "movie": o.wholeMovieContrast = true
        case "frame": o.wholeMovieContrast = false
        default: throw ValidationError("--contrast must be movie or frame")
        }
        o.compare = compare.map { URL(fileURLWithPath: $0) }
        o.scaleBar = scaleBar
        o.pixelSize = pixelSize
        o.frameInterval = frameInterval
        guard let c = MovieCodec(rawValue: codec.lowercased()) else { throw ValidationError("--codec must be hevc or h264") }
        guard quality.isFinite && quality >= 1 && quality <= 100 else { throw ValidationError("--quality must be between 1 and 100") }
        let start = Date()
        _ = try ExportPipeline.run(options: o, backend: backend.make(), movies: MovieFileFactory(codec: c, quality: quality),
                                   overlays: OverlayPainter(), context: consoleContext())
        print(String(format: "Finished in %.1f s", Date().timeIntervalSince(start)))
    }
}

struct Accuracy: ParsableCommand {
    static let configuration = CommandConfiguration(
        abstract: "Measure how well the xy and z matching recover known moves on a real movie. Nothing is written.")

    @Argument(help: "An OME-TIFF or ND2 file.")
    var movie: String

    @Option(help: "The channel to match, given as a name or as an index that starts at 0 (default: the first channel).")
    var channel: String?

    @Option(help: "The number of timepoints to test, spread evenly over the movie (default: 12).")
    var pairs = 12

    @Option(name: [.customLong("xy-max-angle"), .customLong("xy_max_angle")],
            help: "The largest turn that the matching looks for, in degrees (default: 3). With 0 the matching only shifts.")
    var xyMaxAngle = 3.0

    @OptionGroup var backend: BackendOption

    func run() throws {
        var o = AccuracyCheck.Options(source: URL(fileURLWithPath: movie))
        (o.channelIndex, o.channelName) = parseChannel(channel)
        guard pairs >= 1, xyMaxAngle >= 0 else {
            throw ValidationError("--pairs must be 1 or more, and --xy-max-angle must be 0 or more")
        }
        o.pairs = pairs
        o.maximumAngle = xyMaxAngle
        let start = Date()
        try AccuracyCheck.run(options: o, backend: backend.make(), context: consoleContext())
        print(String(format: "Finished in %.1f s", Date().timeIntervalSince(start)))
    }
}

/// A rotated box in pixels. The centre is counted from the centre of the top left pixel, and a positive angle turns
/// the box clockwise on screen, as `Rigid` does.
struct RotatedBox {
    var cx: Double, cy: Double, width: Double, height: Double, angle: Double

    /// Return the pixels of a `width` by `height` image that lie inside the box, row by row.
    func mask(width w: Int, height h: Int) -> [Bool] {
        // Turn each pixel's offset from the centre into the box's own axes and compare it with the half sides.
        let r = angle * .pi / 180, co = cos(r), si = sin(r)
        var inside = [Bool](repeating: false, count: w * h)
        for y in 0..<h {
            for x in 0..<w {
                let dx = Double(x) - cx, dy = Double(y) - cy
                let along = dx * co + dy * si, across = -dx * si + dy * co
                inside[y * w + x] = abs(along) <= width / 2 && abs(across) <= height / 2
            }
        }
        return inside
    }

    /// Return the pixels of a `width` by `height` image that lie within half of `bandWidth` of a line through
    /// `points`, row by row. Each point is given in the box's own axes, in pixels from the centre along the box's width
    /// and along its height, so the line moves and turns with the box.
    func bandMask(points: [(x: Double, y: Double)], bandWidth: Double, width w: Int, height h: Int) -> [Bool] {
        // Place the points in the image by turning them with the box and adding the centre.
        let r = angle * .pi / 180, co = cos(r), si = sin(r)
        let placed = points.map { (x: cx + $0.x * co - $0.y * si, y: cy + $0.x * si + $0.y * co) }
        let reach = bandWidth / 2
        var inside = [Bool](repeating: false, count: w * h)
        // Mark each pixel whose distance to the nearest point of a segment is at most half the band width. The nearest
        // point is the pixel projected onto the segment, held at the segment's two ends.
        for (a, b) in zip(placed, placed.dropFirst()) {
            let ex = b.x - a.x, ey = b.y - a.y, length2 = ex * ex + ey * ey
            // Only the pixels around the segment can be inside its part of the band.
            let x0 = max(0, Int(floor(min(a.x, b.x) - reach))), x1 = min(w - 1, Int(ceil(max(a.x, b.x) + reach)))
            let y0 = max(0, Int(floor(min(a.y, b.y) - reach))), y1 = min(h - 1, Int(ceil(max(a.y, b.y) + reach)))
            guard x0 <= x1, y0 <= y1 else { continue }
            for y in y0...y1 {
                for x in x0...x1 {
                    let px = Double(x) - a.x, py = Double(y) - a.y
                    let t = length2 > 0 ? min(max((px * ex + py * ey) / length2, 0), 1) : 0
                    let dx = px - t * ex, dy = py - t * ey
                    if dx * dx + dy * dy <= reach * reach { inside[y * w + x] = true }
                }
            }
        }
        return inside
    }

    /// Return the box carried to the later timepoint by `step`, the transform that `XYMatch.match` returns, which
    /// moves the later timepoint onto the earlier one. The box keeps its size.
    func moved(by step: Rigid) -> RotatedBox {
        let forward = step.inverse
        let centre = forward.apply(x: cx, y: cy)
        // Keep the angle between -180 and 180 degrees, with 180 standing for both ends.
        var turned = (angle + forward.degrees + 180).truncatingRemainder(dividingBy: 360)
        if turned < 0 { turned += 360 }
        turned -= 180
        return RotatedBox(cx: centre.x, cy: centre.y, width: width, height: height, angle: turned == -180 ? 180 : turned)
    }
}

struct TrackBoxError: Error, CustomStringConvertible {
    let description: String
}

struct TrackBox: ParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "track-box",
        abstract: "Carry a rotated box along a list of timepoints by image matching. Prints one JSON line per timepoint.")

    @Argument(help: "A TIFF or ND2 movie. The maximum over z of the chosen channel is matched.")
    var movie: String

    @Option(help: "The timepoints to visit in order, counted from 1 and separated by commas, such as 5,4,3 or 1,2,3. The box is given at the first one.")
    var frames: String

    @Option(help: "The box at the first timepoint as centre x, centre y, width, height and clockwise angle in degrees, in pixels counted from the centre of the top left pixel.")
    var box: String

    @Option(help: "The channel to match, as an index that starts at 0 (default: 0).")
    var channel = 0

    @Option(help: "The position to match in a file that holds several, as an index that starts at 0 (default: 0).")
    var position = 0

    @Option(name: [.customLong("max-angle"), .customLong("max_angle")],
            help: "The largest turn between two neighbouring timepoints that the matching looks for, in degrees (default: 10). A larger value follows steeper turns and takes longer. With 0 the matching only shifts.")
    var maxAngle = 10.0

    @Option(help: "The width in pixels of the Gaussian blur applied to each projection before matching (default: 12). A larger value hides single nuclei so the box follows the outline of the tissue. With 0 the box follows the nuclei.")
    var sigma = 12.0

    @Option(help: "A line that the matching follows instead of the whole box, as x, y pairs separated by commas, such as -50,0,0,20,50,0. Each point is in pixels from the box centre along the box's width and along its height, so the line moves and turns with the box.")
    var band: String?

    @Option(name: [.customLong("band-width"), .customLong("band_width")],
            help: "The width in pixels of the band around the --band line that the matching uses (default: 150). A larger value covers more tissue on both sides of the line.")
    var bandWidth = 150.0

    @OptionGroup var backend: BackendOption

    func run() throws {
        // Read the timepoints and the starting box.
        let order = frames.split(separator: ",").compactMap { Int($0.trimmingCharacters(in: .whitespaces)) }
        let b = box.split(separator: ",").compactMap { Double($0.trimmingCharacters(in: .whitespaces)) }
        guard !order.isEmpty, order.count == frames.split(separator: ",").count else {
            throw ValidationError("--frames must be whole numbers separated by commas")
        }
        guard b.count == 5, b[2] > 0, b[3] > 0 else {
            throw ValidationError("--box must be cx,cy,width,height,angle with a positive width and height")
        }
        guard maxAngle >= 0, sigma >= 0 else { throw ValidationError("--max-angle and --sigma must be 0 or more") }
        // Read the band line as x, y pairs. Without --band the whole box is matched.
        var line: [(x: Double, y: Double)] = []
        if let band {
            let v = band.split(separator: ",").compactMap { Double($0.trimmingCharacters(in: .whitespaces)) }
            guard v.count == band.split(separator: ",").count, v.count >= 4, v.count % 2 == 0 else {
                throw ValidationError("--band must be at least two x, y pairs separated by commas")
            }
            line = stride(from: 0, to: v.count, by: 2).map { (x: v[$0], y: v[$0 + 1]) }
            guard bandWidth > 0 else { throw ValidationError("--band-width must be positive") }
        }
        let url = URL(fileURLWithPath: movie)
        let source: FrameSource = url.pathExtension.lowercased() == "nd2" ? try ND2Source(url: url) : try TIFFSource(url: url)
        guard order.allSatisfy({ (1...source.t).contains($0) }) else {
            throw ValidationError("Every timepoint in --frames must be between 1 and \(source.t)")
        }
        guard (0..<source.positions).contains(position) else {
            throw ValidationError("--position must be between 0 and \(source.positions - 1)")
        }
        guard (0..<source.c).contains(channel) else {
            throw ValidationError("--channel must be between 0 and \(source.c - 1)")
        }
        let compute = backend.make()

        // Project one timepoint over z, blur it into an outline when asked, and prepare it for matching. The blur adds
        // a small floor so that dark pixels outside the tissue still count as data.
        func prepared(_ t: Int) throws -> XYFrame {
            var image = try compute.maxProjectZ(try source.readFrame(t: t - 1, p: position), channel: channel)
            if sigma > 0 {
                image = try compute.gaussian(image, sigma: sigma)
                image.pixels = image.pixels.map { $0 + 1e-3 }
            }
            return XYMatch.prepare(image)
        }

        // Print each box as soon as it is found, so a reader sees the progress and keeps the boxes before a failure.
        func emit(_ t: Int, _ b: RotatedBox, cost: Double) {
            let line = String(format: "{\"frame\": %d, \"cx\": %.6f, \"cy\": %.6f, \"width\": %.6f, \"height\": %.6f, \"angle_deg\": %.6f, \"cost\": %.6f}\n",
                              t, b.cx, b.cy, b.width, b.height, b.angle, cost)
            FileHandle.standardOutput.write(line.data(using: .utf8)!)
        }

        // Match each timepoint with the one before it inside the current box, or inside the band when one is given,
        // then carry the box along.
        var current = RotatedBox(cx: b[0], cy: b[1], width: b[2], height: b[3], angle: b[4])
        emit(order[0], current, cost: 0)
        var previous = try prepared(order[0])
        for t in order.dropFirst() {
            let next = try prepared(t)
            let region = line.isEmpty
                ? current.mask(width: previous.width, height: previous.height)
                : current.bandMask(points: line, bandWidth: bandWidth, width: previous.width, height: previous.height)
            let m = XYMatch.match(previous, next, region: region, maximumAngle: maxAngle)
            guard m.cost.isFinite else {
                throw TrackBoxError(description: "No valid match at timepoint \(t). Pin a keyframe at this timepoint.")
            }
            current = current.moved(by: m.step)
            emit(t, current, cost: m.cost)
            previous = next
        }
    }
}

struct ND2Info: ParsableCommand {
    static let configuration = CommandConfiguration(commandName: "nd2-info",
        abstract: "Print ND2 metadata (and per-frame checksums) as JSON, for comparison with scripts/nd2_dump.py.")
    @Argument var file: String
    @Flag var checksums = false

    func run() throws {
        let f = try ND2File(url: URL(fileURLWithPath: file))
        var out: [String: Any] = [
            "sizes": ["T": f.sizeT, "P": f.sizeP, "Z": f.sizeZ, "C": f.sizeC, "Y": f.sizeY, "X": f.sizeX],
            "channels": f.channelNames,
            "voxel": [f.voxelSize.x, f.voxelSize.y, f.voxelSize.z],
            "period_s": f.periodSeconds.map { $0 as Any } ?? NSNull(),
            "dtype": f.sampleType.rawValue,
            "loops": f.loopAxes.map(String.init),
        ]
        #if canImport(CryptoKit)
        if checksums {
            var sums: [String] = []
            let v = Volume(c: f.sizeC, z: 1, y: f.sizeY, x: f.sizeX, type: f.sampleType)
            for t in 0..<f.sizeT {
                for p in 0..<f.sizeP {
                    for z in 0..<f.sizeZ {
                        try f.readPlanes(t: t, p: p, z: z, into: v, zSlot: 0)
                        let digest = SHA256.hash(data: UnsafeRawBufferPointer(start: v.storage.raw, count: v.byteCount))
                        sums.append(String(digest.map { String(format: "%02x", $0) }.joined().prefix(16)))
                    }
                }
            }
            out["frame_sha256_16"] = sums
        }
        #endif
        let data = try JSONSerialization.data(withJSONObject: out, options: [.prettyPrinted, .sortedKeys])
        print(String(decoding: data, as: UTF8.self))
    }
}

struct Bench: ParsableCommand {
    static let configuration = CommandConfiguration(abstract: "Time the Gaussian, the shift, and the shift with rotation on CPU and Metal.")
    @Option var size = 1024
    @Option var sigma = 30.0
    @Option var planes = 82

    func run() throws {
        let n = size * size
        var img = Image2D(width: size, height: size)
        for i in 0..<n { img.pixels[i] = Float((i * 7919) % 4096) }
        let frame = Volume(c: 1, z: planes, y: size, x: size, type: .uint16)
        let p = frame.storage.raw.assumingMemoryBound(to: UInt16.self)
        for i in 0..<frame.elementCount { p[i] = UInt16(i % 60000) }
        func median(_ runs: Int, _ body: () throws -> Void) rethrows -> Double {
            try body()  // Run once to warm up, which covers the first GPU use and the allocation.
            var times: [Double] = []
            for _ in 0..<runs {
                let t = Date()
                try body()
                times.append(Date().timeIntervalSince(t))
            }
            return times.sorted()[runs / 2]
        }
        for backend in [CPUBackend() as ComputeBackend, MetalBackend.best()] {
            var g = img
            let tg = try median(7) { g = try backend.gaussian(img, sigma: sigma) }
            let ts = try median(7) {
                _ = try backend.shift(frame, pad: Padding(top: 10, bottom: 10, left: 10, right: 10), dy: 3.37, dx: -2.61)
            }
            let move = Rigid.shift(dx: -2.61, dy: 3.37).after(Rigid.rotation(degrees: 4, aboutX: Double(size) / 2, y: Double(size) / 2))
            let tw = try median(7) {
                _ = try backend.warp(frame, pad: Padding(top: 10, bottom: 10, left: 10, right: 10), transform: move)
            }
            print(String(format: "%@: gaussian %dx%d sigma %.0f: %.1f ms | shift of %d planes: %.1f ms | shift with rotation: %.1f ms | checksum %.3f",
                         backend.name, size, size, sigma, tg * 1000, planes, ts * 1000, tw * 1000, g.pixels[n / 2]))
        }
    }
}
