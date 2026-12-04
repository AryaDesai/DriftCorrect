import DCApple
import DCCore
import SwiftUI

/// The Export window. It writes MP4 movies of an OME-TIFF or ND2 file, such as the input of the alignment or its
/// output. Each setting shows an explanation when the pointer rests on it.
struct ExportView: View {
    @ObservedObject var job: JobRunner

    // These hold the files and the channel. The channel is -1 when every channel gets its own movie, and -2 for one
    // composite movie. `composited` holds the indices of the channels that the composite shows.
    @State private var moviePath = ""
    @State private var comparePath = ""
    @State private var channels: [String] = []
    @State private var channel = -1
    @State private var composited: Set<Int> = []
    // These hold the view. `slices` is the number of slices of the movie, which limits the slice number.
    @State private var slices = 0
    @State private var oneSlice = false
    @State private var slice = 1
    // These hold the time stamp and the scale bar. `marks` turns both on. `barLength` is in micrometres. The pixel
    // size and the time step hold what was typed in, and an empty field uses the value that the file stores.
    // `filePixelSize` and `fileStep` hold the values of the file, in micrometres and seconds, for the placeholders.
    @State private var marks = false
    @State private var barLength = 20.0
    @State private var pixelSizeText = ""
    @State private var stepText = ""
    @State private var filePixelSize: Double?
    @State private var fileStep: Double?
    // These hold the playback speed and the encoding.
    @State private var fps = 2.0
    @State private var wholeMovieContrast = true
    @State private var codec: MovieCodec = .hevc
    @State private var quality = 65.0

    private var hasMovie: Bool { !moviePath.trimmingCharacters(in: .whitespaces).isEmpty }

    // Each setting shows its explanation when the pointer rests on it.
    static let movieHelp = "The TIFF, OME-TIFF or ND2 file to export. The movies are saved next to it. Each channel is shown in the colour and display range that the file stores, from Fiji or from the microscope. The overlays that Fiji saved, such as scale bars and time stamps, are drawn."
    static let channelHelp = "All channels writes one movie for each channel. Composite writes one movie with the ticked channels in their colours, added together as in the composite view of Fiji. A single channel writes one movie."
    static let compositeHelp = "The channels that the composite shows. Their names are added to the name of the movie, such as _composite_GFP_RFP."
    static let viewHelp = "Maximum projection shows the brightest value along z at each pixel. One slice shows a single slice, counted from 1, which is the way to see z correction."
    static let marksHelp = "Draws the time in minutes at the top left and a scale bar at the bottom right of every frame, in white."
    static let barHelp = "The length of the scale bar in µm. Its label shows the same length."
    static let pixelSizeHelp = "The size of one pixel in µm, which sets the length of the scale bar. Leave it empty to use the size that the file stores, which shows in gray. Files without one need it typed in."
    static let stepHelp = "The time between two frames in seconds. The time stamp shows the time in minutes. Leave it empty to use the time that shows in gray. That is the time the file stores, or the time measured from the frame times when the file stores 0. Files with neither need it typed in."
    static let compareHelp = "A second OME-TIFF or ND2 file shown to the right of the first one, such as the unaligned movie next to the aligned one. Each side keeps its own size and brightness. Leave this empty for a movie of one file."
    static let fpsHelp = "The playback speed in frames per second. Each timepoint is one frame."
    static let contrastHelp = "This applies to channels without a display range saved in the file. Whole movie sets the brightness once from timepoints spread over the movie, and a cell then keeps its brightness from frame to frame. Each frame sets the brightness of every frame on its own, which shows dim frames better and can flicker."
    static let codecHelp = "HEVC gives files about half the size of H.264 at the same quality. H.264 plays in more programs, such as older versions of PowerPoint and some web tools."
    static let qualityHelp = "From 1 to 100. Higher values keep more detail and give larger files. The default is 65."
    static let convertHelp = "Choose a movie in any format FFmpeg reads, such as an AVI from Fiji, and save it as an MP4 next to it with the codec and quality set above. A movie that is already an MP4 is saved with _converted added to its name."

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            Form {
                LabeledContent("Movie:") {
                    PathField(placeholder: "Select an OME-TIFF or ND2 file", path: $moviePath, types: [.tiff, .nd2])
                }
                .help(Self.movieHelp)
                Picker("Channel:", selection: $channel) {
                    Text("All channels").tag(-1)
                    Text("Composite").tag(-2)
                    ForEach(channels.indices, id: \.self) { Text(channels[$0]).tag($0) }
                }
                .help(Self.channelHelp)
                // Show a checkbox for each channel while Composite is chosen.
                if channel == -2 && !channels.isEmpty {
                    LabeledContent("Composite of:") {
                        HStack {
                            ForEach(channels.indices, id: \.self) { i in
                                Toggle(channels[i], isOn: Binding(
                                    get: { composited.contains(i) },
                                    set: { on in if on { composited.insert(i) } else { composited.remove(i) } }))
                                .toggleStyle(.checkbox)
                            }
                        }
                    }
                    .help(Self.compositeHelp)
                }
                Picker("View:", selection: $oneSlice) {
                    Text("Maximum projection").tag(false)
                    Text("One slice").tag(true)
                }
                .help(Self.viewHelp)
                if oneSlice {
                    LabeledContent("Slice:") {
                        Stepper(value: $slice, in: 1...max(1, slices)) {
                            HStack {
                                TextField("", value: $slice, format: .number).frame(width: 60)
                                if slices > 0 { Text("of \(slices)").foregroundStyle(.secondary) }
                            }
                        }
                    }
                    .help(Self.viewHelp)
                }
                Toggle("Time and scale bar", isOn: $marks)
                    .help(Self.marksHelp)
                // Show the settings of the time stamp and the scale bar only while they are drawn.
                if marks {
                    LabeledContent("Scale bar:") {
                        HStack {
                            TextField("", value: $barLength, format: .number).frame(width: 80)
                            Text("µm")
                        }
                    }
                    .help(Self.barHelp)
                    LabeledContent("Pixel size:") {
                        HStack {
                            TextField("", text: $pixelSizeText, prompt: Text(filePixelSize.map { ExportPipeline.number($0) } ?? "not stored"))
                                .frame(width: 80)
                            Text("µm")
                        }
                    }
                    .help(Self.pixelSizeHelp)
                    LabeledContent("Time step:") {
                        HStack {
                            TextField("", text: $stepText, prompt: Text(fileStep.map { ExportPipeline.number($0) } ?? "not stored"))
                                .frame(width: 80)
                            Text("s")
                        }
                    }
                    .help(Self.stepHelp)
                }
                LabeledContent("Compare with:") {
                    PathField(placeholder: "Optional second movie shown on the right", path: $comparePath, types: [.tiff, .nd2])
                }
                .help(Self.compareHelp)
                LabeledContent("Speed:") {
                    HStack {
                        TextField("", value: $fps, format: .number.precision(.fractionLength(2))).frame(width: 80)
                        Text("fps")
                    }
                }
                .help(Self.fpsHelp)
                Picker("Contrast:", selection: $wholeMovieContrast) {
                    Text("Whole movie").tag(true)
                    Text("Each frame").tag(false)
                }
                .help(Self.contrastHelp)
                Picker("Codec:", selection: $codec) {
                    Text("HEVC").tag(MovieCodec.hevc)
                    Text("H.264").tag(MovieCodec.h264)
                }
                .help(Self.codecHelp)
                LabeledContent("Quality:") {
                    HStack {
                        Slider(value: $quality, in: 1...100, step: 1).frame(width: 200)
                        Text("\(Int(quality))").monospacedDigit().frame(width: 30, alignment: .trailing)
                    }
                }
                .help(Self.qualityHelp)
            }
            .disabled(job.isRunning)
            HStack {
                Spacer()
                Button("Cancel") { job.cancel() }.disabled(!job.isRunning)
                Button("Convert…") { convert() }
                    .help(Self.convertHelp)
                    .disabled(job.isRunning)
                Button("Export") { run() }
                    .keyboardShortcut(.defaultAction)
                    .disabled(job.isRunning || !hasMovie)
            }
            JobStatusView(job: job)
            LogView(text: job.log)
        }
        .padding()
        .frame(minWidth: 640, minHeight: 560)
        .onChange(of: moviePath) { _, _ in movieChanged() }
    }

    /// List the channels and count the slices of the selected movie.
    private func movieChanged() {
        let url = expand(moviePath)
        Task.detached(priority: .userInitiated) {
            var names: [String] = []
            var depth = 0
            var size: Double?, step: Double?
            if FileManager.default.fileExists(atPath: url.path),
               let src: FrameSource = url.pathExtension.lowercased() == "nd2" ? try? ND2Source(url: url) : try? TIFFSource(url: url) {
                names = Array(src.metadata.channelNames.prefix(src.c))
                depth = src.z
                size = src.metadata.physicalSizeX
                step = src.metadata(position: 0).timeStep
            }
            let foundNames = names, foundDepth = depth, foundSize = size, foundStep = step
            await MainActor.run {
                filePixelSize = foundSize
                fileStep = foundStep
                // A new movie starts with every channel shown separately. The composite starts with every channel
                // ticked except transmitted light, such as brightfield, which would cover the other channels. A movie
                // of only transmitted light keeps all of them ticked.
                if foundNames != channels {
                    channels = foundNames
                    channel = -1
                    let dyes = foundNames.indices.filter { !ChannelDisplay.isTransmitted(foundNames[$0]) }
                    composited = Set(dyes.isEmpty ? Array(foundNames.indices) : dyes)
                }
                slices = foundDepth
                slice = min(max(1, slice), max(1, foundDepth))
            }
        }
    }

    private func run() {
        let movie = expand(moviePath)
        guard FileManager.default.fileExists(atPath: movie.path) else {
            showAlert("Invalid movie", "Select an existing OME-TIFF or ND2 file."); return
        }
        var compare: URL?
        if !comparePath.trimmingCharacters(in: .whitespaces).isEmpty {
            let url = expand(comparePath)
            guard FileManager.default.fileExists(atPath: url.path) else {
                showAlert("Invalid movie to compare", "Select an existing OME-TIFF or ND2 file, or leave the field empty."); return
            }
            compare = url
        }
        guard fps.isFinite && fps > 0 else { showAlert("Invalid speed", "The speed must be a positive number."); return }
        // An empty field uses the value of the file. Anything else must be a positive number.
        var pixelSize: Double?, step: Double?
        if marks {
            guard barLength.isFinite && barLength > 0 else {
                showAlert("Invalid scale bar", "The scale bar must be longer than 0 µm."); return
            }
            for (text, label, target) in [(pixelSizeText, "pixel size", 0), (stepText, "time step", 1)] {
                let trimmed = text.trimmingCharacters(in: .whitespaces)
                guard !trimmed.isEmpty else { continue }
                guard let v = Double(trimmed), v.isFinite, v > 0 else {
                    showAlert("Invalid \(label)", "Type a positive number, or leave the field empty to use the file's value."); return
                }
                if target == 0 { pixelSize = v } else { step = v }
            }
        }
        guard channel != -2 || channels.isEmpty || !composited.isEmpty else {
            showAlert("No channels", "Tick at least one channel for the composite."); return
        }
        var o = ExportOptions(source: movie)
        if channel >= 0 { o.channelIndex = channel }
        o.composite = channel == -2
        // The composite gets the ticked channels by index. When the channels of the movie could not be read, it shows
        // every channel.
        if channel == -2 && !channels.isEmpty { o.compositeChannels = composited.sorted().map(String.init) }
        o.slice = oneSlice ? slice : nil
        o.fps = fps
        o.wholeMovieContrast = wholeMovieContrast
        o.compare = compare
        if marks {
            o.scaleBar = barLength
            o.pixelSize = pixelSize
            o.frameInterval = step
        }
        let options = o, factory = MovieFileFactory(codec: codec, quality: quality)
        job.clearLog()
        job.append("Exporting: \(movie.path)\n")
        job.start(runningStatus: "Exporting…") { ctx in
            let start = Date()
            _ = try ExportPipeline.run(options: options, backend: Services.backend, movies: factory,
                                       overlays: OverlayPainter(), context: ctx)
            return String(format: "Completed successfully in %.1f s", Date().timeIntervalSince(start))
        }
    }

    /// Ask for a movie and convert it to an MP4 next to it with the codec and quality set in the window.
    private func convert() {
        let panel = NSOpenPanel()
        panel.canChooseFiles = true
        panel.canChooseDirectories = false
        panel.allowsMultipleSelection = false
        panel.allowedContentTypes = [.movie]
        guard panel.runModal() == .OK, let source = panel.url else { return }
        // The MP4 goes next to the source with the same name. A source that is already an MP4 keeps its file, because
        // the new name gets _converted added.
        let stem = source.deletingPathExtension().lastPathComponent
        let name = source.pathExtension.lowercased() == "mp4" ? "\(stem)_converted.mp4" : "\(stem).mp4"
        let destination = source.deletingLastPathComponent().appendingPathComponent(name)
        let codec = self.codec, quality = self.quality
        job.clearLog()
        job.append("Converting: \(source.path)\n")
        job.start(runningStatus: "Converting…") { ctx in
            let start = Date()
            try MovieConverter.run(source: source, destination: destination, codec: codec, quality: quality, context: ctx)
            return String(format: "Completed successfully in %.1f s", Date().timeIntervalSince(start))
        }
    }
}
