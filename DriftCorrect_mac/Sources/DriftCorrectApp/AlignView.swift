import DCApple
import DCCore
import SwiftUI

/// The Alignment window. It corrects a movie in xy and z, in xy only, or in z only. The user picks a movie and a
/// channel and runs. When the chosen settings use the embryo mask, the Mask window opens from here. The settings
/// that change how the correction works are under Advanced options. Each one shows an explanation when the pointer
/// rests on it.
struct AlignView: View {
    @ObservedObject var job: JobRunner
    @ObservedObject var mask: MaskModel
    @Environment(\.openWindow) private var openWindow

    /// What the run corrects.
    enum Mode: Int { case xyz, xy, z }
    /// The part of the image that image matching or z correction follows.
    enum Follow: Int { case mask, region, whole }

    @State private var mode: Mode = .xyz
    @State private var moviePath = ""
    @State private var yamlPath = ""
    @State private var channels: [String] = []
    @State private var source: URL?
    @State private var channel = 0
    /// The names of the regions saved next to the movie by the Region window.
    @State private var regionNames: [String] = []
    /// True while the Region window is open. The window waits for it to close.
    @State private var drawing = false
    @State private var showAdvanced = false

    // Advanced options for xy
    @State private var method = XYMethod.imageMatching
    @State private var xyFollow: Follow = .whole
    @State private var xyRegionName = ""
    @State private var hold = true
    @State private var smoothing = 10.0
    @State private var correctRotation = true
    @State private var maximumAngle = 3.0

    // Advanced options for z
    @State private var zFollow: Follow = .whole
    @State private var zRegionName = ""
    @State private var dropLargeShifts = false
    @State private var maximumShift = 5.0
    @State private var span = 5

    // Advanced options for the output
    @State private var enlargeCanvas = true
    @State private var fps = 2.0
    @State private var lowMemory = true

    private var doesXY: Bool { mode != .z }
    private var doesZ: Bool { mode != .xy }
    /// The embryo mask is needed for the mask centre method, for holding the body, and for following the mask.
    private var needsMask: Bool {
        (doesXY && (method == .maskCentre || hold || xyFollow == .mask)) || (doesZ && zFollow == .mask)
    }
    private var hasMovie: Bool { !moviePath.trimmingCharacters(in: .whitespaces).isEmpty }
    private var hasMask: Bool { !yamlPath.trimmingCharacters(in: .whitespaces).isEmpty }

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            Picker("", selection: $mode) {
                Text("XYZ").tag(Mode.xyz)
                Text("XY only").tag(Mode.xy)
                Text("Z only").tag(Mode.z)
            }
            .pickerStyle(.segmented)
            .labelsHidden()
            .disabled(job.isRunning)
            ScrollView {
                Form {
                    LabeledContent("Movie:") {
                        PathField(placeholder: "Select an OME-TIFF or ND2 file", path: $moviePath, types: [.tiff, .nd2])
                    }
                    channelPicker
                    if needsMask { maskRow }
                    DisclosureGroup("Advanced options", isExpanded: $showAdvanced) { advanced }
                }
                .padding(.trailing, 8)
            }
            .frame(minHeight: showAdvanced ? 320 : 150)
            .disabled(job.isRunning)
            HStack {
                Text("Compute: \(Services.backend.name)").font(.caption).foregroundStyle(.secondary)
                Spacer()
                if hasMovie && needsMask && !hasMask { Text("These settings need an embryo mask").font(.caption).foregroundStyle(.secondary) }
                Button("Cancel") { job.cancel() }.disabled(!job.isRunning)
                Button(mode == .xyz ? "Run xyz alignment" : mode == .xy ? "Run xy alignment" : "Run z correction") { run() }
                    .keyboardShortcut(.defaultAction)
                    .disabled(job.isRunning || !hasMovie || (needsMask && !hasMask))
            }
            JobStatusView(job: job)
            LogView(text: job.log)
        }
        .padding()
        .frame(minWidth: 700, minHeight: 620)
        .disabled(drawing)
        .onChange(of: moviePath) { _, _ in movieChanged() }
        .onChange(of: mask.lastSaved) { _, saved in
            // Pick up a mask that was just saved for this movie.
            if let url = saved, expand(mask.path) == expand(moviePath) { yamlPath = url.path }
        }
    }

    // The explanation of each setting. It is shown when the pointer rests on the setting.
    static let channelHelp = "The matching follows the pattern of this channel. A nuclear marker works best because its pattern stays the same between timepoints."
    static let maskHelp = "These settings need the embryo mask. Make mask opens the threshold window on this movie and starts from a threshold estimated from the image. Saving there writes a YAML file next to the movie, and this field then points to it. An existing threshold YAML file can also be selected."
    static let methodHelp = "Image matching compares each timepoint with the one before it and finds the shift and the turn at which the two images differ least. Mask centre moves the centre of the embryo mask to the centre of the frame, as the original script did, and does not turn the image. The Mask window sets whether that centre is the centroid or the median."
    static let xyFollowHelp = "The pixels that the matching compares. Whole frame uses every pixel that holds data. Embryo mask uses the pixels inside the mask. A region I draw uses the cells inside a region drawn on the movie, which can follow them as they move. Draw region… opens the Region window on this movie with the chosen channel and region, and New region… there makes another."
    static let holdHelp = "Image matching follows the cells. When the cells move through the body, the summed steps slowly carry the frame away and slowly turn it. With this option the centre of the embryo mask sets where the body sits, and the slow turning stays as it was acquired. The matching still removes the jumps and the sudden turns between neighbouring timepoints."
    static let smoothingHelp = "The centre of the mask and the summed turn are averaged over about this many timepoints. A small number follows the mask closely and passes on its wobble. A large number is steadier, and the body can then glide further before the mask pulls it back."
    static let rotationHelp = "Image matching also tries small turns between neighbouring timepoints and removes the sudden ones. With this off the matching only shifts, and the image is never turned."
    static let angleHelp = "The matching tries turns up to this angle between two neighbouring timepoints."
    static let zFollowHelp = "The pixels whose pattern must stay in the same slice. Whole frame uses every pixel that holds data. Embryo mask uses the pixels inside the mask. A region I draw uses the cells inside a region drawn on the movie, which can follow them as they move. Draw region… opens the Region window on this movie with the chosen channel and region, and New region… there makes another."
    static let spanHelp = "Each timepoint is compared with the one before it and with the one this many timepoints earlier. A slow movement is too small to measure between neighbours and adds up to a measurable amount over several timepoints. With 1 only neighbours are compared."
    static let dropHelp = "Timepoints whose z movement from the last kept timepoint exceeds the maximum are left out of the output. The other timepoints are aligned as if the dropped ones were never recorded. When the tissue stays at the new depth, only the first timepoint after the move is dropped."
    static let enlargeHelp = "Adds empty pixels around the frame and empty slices to the stack so that data moved by the correction stays in the file. Without it the file keeps its size and data that moves outside is lost."
    static let fpsHelp = "The playback speed of the MP4 movies written next to the corrected file."
    static let lowMemoryHelp = "Reads the movie from disk again when writing the output. Without it the frames are kept in memory between the two passes, which is faster and needs enough memory for the whole movie."

    @ViewBuilder
    private var channelPicker: some View {
        if channels.isEmpty {
            LabeledContent("Channel:") { Text("Select a movie to list the channels").foregroundStyle(.secondary) }
        } else {
            Picker("Channel:", selection: $channel) {
                ForEach(channels.indices, id: \.self) { Text(channels[$0]).tag($0) }
            }
            .help(Self.channelHelp)
        }
    }

    private var maskRow: some View {
        LabeledContent("Embryo mask:") {
            HStack {
                PathField(placeholder: "No mask yet", path: $yamlPath, types: [.yaml, .yml])
                Button("Make mask…") {
                    mask.open(path: moviePath, channel: channel)
                    openWindow(id: "mask")
                }
                .disabled(!hasMovie)
            }
        }
        .help(Self.maskHelp)
    }

    @ViewBuilder
    private var advanced: some View {
        if doesXY {
            Section("XY") {
                Picker("Method:", selection: $method) {
                    Text("Image matching").tag(XYMethod.imageMatching)
                    Text("Mask centre").tag(XYMethod.maskCentre)
                }
                .help(Self.methodHelp)
                // The settings below belong to image matching. The mask centre method has none.
                if method == .imageMatching {
                    followPicker(selection: $xyFollow, name: $xyRegionName, help: Self.xyFollowHelp)
                    Toggle("Hold the body in place with the embryo mask", isOn: $hold).toggleStyle(.checkbox)
                        .help(Self.holdHelp)
                    if hold {
                        LabeledContent("Averaging (timepoints):") { TextField("", value: $smoothing, format: .number).frame(width: 80) }
                            .help(Self.smoothingHelp)
                    }
                    Toggle("Correct rotation", isOn: $correctRotation).toggleStyle(.checkbox)
                        .help(Self.rotationHelp)
                    if correctRotation {
                        LabeledContent("Largest turn (degrees):") { TextField("", value: $maximumAngle, format: .number).frame(width: 80) }
                            .help(Self.angleHelp)
                    }
                }
            }
        }
        if doesZ {
            Section("Z") {
                followPicker(selection: $zFollow, name: $zRegionName, help: Self.zFollowHelp)
                LabeledContent("Also compare this many timepoints back:") {
                    Stepper("\(span)", value: $span, in: 1...50)
                }
                .help(Self.spanHelp)
                Toggle("Drop time points with large shifts", isOn: $dropLargeShifts).toggleStyle(.checkbox)
                    .help(Self.dropHelp)
                if dropLargeShifts {
                    LabeledContent("Maximum shift (slices):") { TextField("", value: $maximumShift, format: .number).frame(width: 80) }
                        .help(Self.dropHelp)
                }
            }
        }
        Section("Output") {
            Toggle("Enlarge the canvas and the stack so that nothing is cut off", isOn: $enlargeCanvas).toggleStyle(.checkbox)
                .help(Self.enlargeHelp)
            if doesXY {
                LabeledContent("Movie speed:") {
                    HStack {
                        TextField("", value: $fps, format: .number.precision(.fractionLength(2))).frame(width: 80)
                        Text("fps")
                    }
                }
                .help(Self.fpsHelp)
            }
            Toggle("Use low-memory streaming", isOn: $lowMemory).toggleStyle(.checkbox)
                .help(Self.lowMemoryHelp)
        }
    }

    /// A picker of the region to follow, with a picker of the saved regions when a drawn region is chosen.
    @ViewBuilder
    private func followPicker(selection: Binding<Follow>, name: Binding<String>, help: String) -> some View {
        Picker("Follow:", selection: selection) {
            Text("Whole frame").tag(Follow.whole)
            Text("Embryo mask").tag(Follow.mask)
            Text("A region I draw").tag(Follow.region)
        }
        .help(help)
        if selection.wrappedValue == .region {
            LabeledContent("Region:") {
                HStack {
                    if regionNames.isEmpty {
                        Text(source == nil ? "Select a movie first" : "No regions saved for this movie yet").foregroundStyle(.secondary)
                    } else {
                        Picker("", selection: name) {
                            ForEach(regionNames, id: \.self) { Text($0).tag($0) }
                        }
                        .labelsHidden()
                    }
                    Button("Draw region…") { drawRegion(name.wrappedValue) }.disabled(source == nil)
                }
            }
        }
    }

    /// The Python version of DriftCorrect that `install_mac.sh` installs, which holds the Region window.
    static let pythonFolder = FileManager.default.homeDirectoryForCurrentUser
        .appendingPathComponent("Library/Application Support/DriftCorrect/python")

    /// Open the Region window on the movie with the chosen channel and the region `name`, and wait until it closes.
    /// Every change there is saved at once, so closing it is all that finishing needs. An empty `name` lets the window
    /// choose the first saved region, or make a new one.
    private func drawRegion(_ name: String) {
        guard let movie = source else { return }
        let python = Self.pythonFolder.appendingPathComponent(".venv/bin/python")
        let script = Self.pythonFolder.appendingPathComponent("DriftCorrectPy_windows/region_window.py")
        guard FileManager.default.isExecutableFile(atPath: python.path), FileManager.default.fileExists(atPath: script.path) else {
            showAlert("Region window not installed", "Run install_mac.sh again to install the Region window."); return
        }
        var arguments = [script.path, movie.path, "--channel", String(channel)]
        if !name.isEmpty { arguments += ["--name", name] }
        // The app carries the dc tool next to its own program, and the Region window tracks regions with it.
        if let dc = Bundle.main.executableURL?.deletingLastPathComponent().appendingPathComponent("dc"),
           FileManager.default.isExecutableFile(atPath: dc.path) {
            arguments += ["--dc", dc.path]
        }
        let process = Process()
        process.executableURL = python
        process.arguments = arguments
        process.standardOutput = FileHandle.nullDevice
        process.standardInput = FileHandle.nullDevice
        // Collect the error messages as they arrive, so a full pipe never blocks the window.
        let errors = Pipe()
        let collected = PendingOutput()
        errors.fileHandleForReading.readabilityHandler = { handle in
            collected.add(String(decoding: handle.availableData, as: UTF8.self))
        }
        process.standardError = errors
        // When the window closes, list the regions again, and show its error messages when it stopped with an error.
        process.terminationHandler = { finished in
            errors.fileHandleForReading.readabilityHandler = nil
            let message = collected.take().0.joined()
            let failed = finished.terminationStatus != 0
            Task { @MainActor in
                drawing = false
                movieChanged()
                if failed { showAlert("Region window stopped", String(message.suffix(2000))) }
            }
        }
        do {
            try process.run()
            drawing = true
        } catch {
            showAlert("Cannot open the Region window", error.localizedDescription)
        }
    }

    /// Turn the choice of region into the setting of the pipeline. It is nil when a drawn region is needed but none
    /// is chosen.
    private func region(_ follow: Follow, name: String) -> FollowRegion? {
        switch follow {
        case .mask: return .embryoMask
        case .whole: return .wholeFrame
        case .region: return name.isEmpty ? nil : .region(name: name)
        }
    }

    /// List the channels of the selected movie and look for a mask that was saved for it.
    private func movieChanged() {
        let url = expand(moviePath)
        Task.detached(priority: .userInitiated) {
            var names: [String] = []
            var file: URL?
            var saved: URL?
            var regions: [String] = []
            if FileManager.default.fileExists(atPath: url.path), let src = try? ProjectionSource(url: url, backend: Services.backend) {
                names = Array(src.channelNames.prefix(src.c))
                file = url
                // The Region window saves the regions of the movie in `<movie name>_regions` next to it.
                regions = RegionFiles.names(movie: url, positions: src.p)
                // The Mask window saves `{name}_{channel}_threshold.yaml` next to the movie. Take the newest one.
                let stem = PyFormat.stemWithoutOME(url)
                let folder = url.deletingLastPathComponent()
                let found = ((try? FileManager.default.contentsOfDirectory(at: folder, includingPropertiesForKeys: [.contentModificationDateKey])) ?? [])
                    .filter { $0.lastPathComponent.hasPrefix(stem + "_") && $0.lastPathComponent.hasSuffix("_threshold.yaml") }
                saved = found.max { a, b in
                    let da = (try? a.resourceValues(forKeys: [.contentModificationDateKey]).contentModificationDate) ?? .distantPast
                    let db = (try? b.resourceValues(forKeys: [.contentModificationDateKey]).contentModificationDate) ?? .distantPast
                    return da < db
                }
            }
            // Start on a channel whose name looks like a nuclear marker.
            let nuclear = names.firstIndex { n in ["mcherry", "h2b", "nuc", "dapi", "hoechst"].contains { n.lowercased().contains($0) } }
            let foundNames = names, foundFile = file, foundMask = saved, foundRegions = regions
            await MainActor.run {
                if foundFile != source { yamlPath = foundMask?.path ?? "" }
                // Keep the chosen regions when the movie still has them, and otherwise choose the first.
                regionNames = foundRegions
                if !foundRegions.contains(xyRegionName) { xyRegionName = foundRegions.first ?? "" }
                if !foundRegions.contains(zRegionName) { zRegionName = foundRegions.first ?? "" }
                source = foundFile
                if foundNames != channels {
                    channels = foundNames
                    channel = nuclear ?? 0
                }
            }
        }
    }

    private func run() {
        let movie = expand(moviePath)
        guard FileManager.default.fileExists(atPath: movie.path) else {
            showAlert("Invalid movie", "Select an existing OME-TIFF or ND2 file."); return
        }
        var yaml: URL?
        if needsMask {
            let url = expand(yamlPath)
            guard FileManager.default.fileExists(atPath: url.path) else {
                showAlert("No mask", "These settings need an embryo mask. Make one with Make mask, or select a threshold YAML file."); return
            }
            yaml = url
        }
        if doesZ && dropLargeShifts && (!maximumShift.isFinite || maximumShift <= 0) {
            showAlert("Invalid maximum shift", "Enter a positive number of slices."); return
        }
        var z = ZCorrectionOptions()
        if doesZ {
            z.maximumStep = dropLargeShifts ? maximumShift : nil
            z.span = span
            if !channels.isEmpty { z.channelIndex = channel }
            guard let r = region(zFollow, name: zRegionName) else {
                showAlert("No region", "Choose a region drawn on the movie to follow in z, or choose another option."); return
            }
            z.region = r
        }
        job.clearLog()
        if mode == .z {
            var o = ZCorrectOptions(input: movie)
            o.z = z
            o.yaml = yaml
            o.enlargeStack = enlargeCanvas
            o.lowMemory = lowMemory
            let options = o
            job.append("Correcting z drift: \(movie.path)\n")
            job.start(runningStatus: "Running…") { ctx in
                let start = Date()
                _ = try ZCorrectPipeline.run(options: options, backend: Services.backend, context: ctx)
                ctx.log("\nZ correction completed.")
                return String(format: "Completed successfully in %.1f s", Date().timeIntervalSince(start))
            }
            return
        }
        guard fps.isFinite && fps > 0 else { showAlert("Invalid speed", "The movie speed must be a positive number."); return }
        guard smoothing.isFinite && smoothing >= 0 && maximumAngle.isFinite && maximumAngle >= 0 else {
            showAlert("Invalid setting", "The averaging and the largest turn must be 0 or positive."); return
        }
        var o = AlignOptions(source: movie, yaml: yaml)
        o.fps = fps
        o.enlargeCanvas = enlargeCanvas
        o.lowMemory = lowMemory
        o.xyMethod = method
        // The mask centre method uses none of the image matching settings, so they are not checked for it.
        if method == .imageMatching {
            if !channels.isEmpty { o.xyMatching.channelIndex = channel }
            guard let r = region(xyFollow, name: xyRegionName) else {
                showAlert("No region", "Choose a region drawn on the movie to follow in xy, or choose another option."); return
            }
            o.xyMatching.region = r
            o.xyMatching.holdInPlace = hold
            o.xyMatching.smoothing = smoothing
            o.xyMatching.maximumAngle = correctRotation ? maximumAngle : 0
        }
        if doesZ { o.zCorrection = z }
        let options = o
        job.append("Running alignment: \(movie.path)\n")
        job.start(runningStatus: "Running…") { ctx in
            let start = Date()
            _ = try AlignPipeline(options: options, backend: Services.backend, movies: Services.movies, context: ctx).run()
            ctx.log("\nAlignment completed.")
            return String(format: "Completed successfully in %.1f s", Date().timeIntervalSince(start))
        }
    }
}
