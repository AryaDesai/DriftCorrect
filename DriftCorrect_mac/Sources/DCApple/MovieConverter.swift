#if os(macOS)
import DCCore
import Foundation

/// This converter encodes a movie in any format that FFmpeg reads, such as an AVI from Fiji, again as an MP4.
///
/// FFmpeg is a separate program and is not part of the app. The Mac installer downloads it into the support folder of
/// DriftCorrect, and a copy installed with Homebrew works as well. FFmpeg encodes with VideoToolbox, the video encoder
/// of macOS, and takes the same options as the Windows export. The codec and the quality therefore mean the same as in
/// the export. The frame rate is kept and sound is left out.
public enum MovieConverter {
    /// The places where FFmpeg is looked for, in order. The first one is where the installer puts it. The other two are
    /// where Homebrew installs it on Apple silicon and on Intel Macs.
    public static let ffmpegLocations: [URL] = [
        FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent("Library/Application Support/DriftCorrect/ffmpeg"),
        URL(fileURLWithPath: "/opt/homebrew/bin/ffmpeg"),
        URL(fileURLWithPath: "/usr/local/bin/ffmpeg"),
    ]

    /// The FFmpeg filter that prepares each frame, the same as `VIDEO_FILTER` of the Windows export.
    ///
    /// Frames are padded with black to an even width and height of at least 64 pixels, because some encoders reject
    /// other sizes. Video stores each pixel as a brightness and two colour differences, and BT.709, the standard for HD
    /// video, gives the formulas that turn red, green and blue into them. Video also keeps the values between 16 and 235
    /// instead of using the full range from 0 to 255. The frames are tagged with this standard, and players then turn
    /// them back into the same red, green and blue. The tags are set in the filter, because FFmpeg drops the output
    /// options that would set them.
    static let videoFilter = "pad=w='max(ceil(iw/2)*2,64)':h='max(ceil(ih/2)*2,64)',"
        + "scale=out_color_matrix=bt709:out_range=tv,"
        + "setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv"

    /// Convert the movie at `source` and save it at `destination` with `codec`. A larger `quality`, from 1 to 100,
    /// keeps more detail and gives a larger file. The context can cancel the conversion.
    ///
    /// The MP4 is written under a temporary name next to `destination` and renamed when it is complete. A failed or
    /// cancelled run therefore leaves no partial movie.
    public static func run(source: URL, destination: URL, codec: MovieCodec, quality: Double,
                           context ctx: RunContext) throws {
        guard let ffmpeg = ffmpegLocations.first(where: { FileManager.default.isExecutableFile(atPath: $0.path) }) else {
            throw DCError("FFmpeg is not installed. Run the Mac installer again, which downloads it.")
        }
        ctx.log("Using FFmpeg at \(ffmpeg.path)")
        let temporary = destination.deletingLastPathComponent()
            .appendingPathComponent(".encoding-\(UUID().uuidString).mp4")
        defer { try? FileManager.default.removeItem(at: temporary) }

        // Read only the first video track, prepare the frames and encode them with VideoToolbox. VideoToolbox takes the
        // quality from 1 to 100 as it is. The tag hvc1 or avc1 lets QuickTime and Keynote play the movie, and fast
        // start puts the index at the front of the file so that playback can begin before the whole file is read.
        let process = Process()
        process.executableURL = ffmpeg
        process.arguments = [
            "-hide_banner", "-loglevel", "error", "-y", "-i", source.path, "-map", "0:v:0", "-an",
            "-vf", videoFilter,
            "-c:v", codec == .hevc ? "hevc_videotoolbox" : "h264_videotoolbox", "-allow_sw", "1",
            "-q:v", String(Int(quality.rounded())), "-pix_fmt", "yuv420p",
            "-tag:v", codec == .hevc ? "hvc1" : "avc1", "-movflags", "+faststart", temporary.path,
        ]
        // Collect the error messages of FFmpeg as they arrive. Reading them only at the end could block FFmpeg once the
        // pipe is full.
        let errors = Pipe()
        let lock = NSLock()
        var message = Data()
        errors.fileHandleForReading.readabilityHandler = { handle in
            let chunk = handle.availableData
            lock.lock(); message.append(chunk); lock.unlock()
        }
        process.standardError = errors
        process.standardOutput = FileHandle.nullDevice
        process.standardInput = FileHandle.nullDevice
        try process.run()

        // Wait for FFmpeg to finish, and stop it when the conversion is cancelled.
        while process.isRunning {
            if ctx.isCancelled { process.terminate() }
            Thread.sleep(forTimeInterval: 0.2)
        }
        // Stop collecting and take the messages that were still waiting in the pipe.
        errors.fileHandleForReading.readabilityHandler = nil
        lock.lock(); message.append(errors.fileHandleForReading.readDataToEndOfFile()); lock.unlock()
        try ctx.checkCancelled()
        guard process.terminationStatus == 0 else {
            let text = String(decoding: message.suffix(8000), as: UTF8.self)
            throw DCError("FFmpeg could not convert \(source.lastPathComponent) (exit \(process.terminationStatus)):\n\(text)")
        }
        // Put the finished movie in place, replacing an older file of the same name.
        _ = try FileManager.default.replaceItemAt(destination, withItemAt: temporary)
        ctx.log("Saved \(destination.lastPathComponent)")
    }
}
#endif
