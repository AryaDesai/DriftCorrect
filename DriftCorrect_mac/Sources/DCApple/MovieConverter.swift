#if canImport(VideoToolbox) && canImport(AVFoundation)
import AVFoundation
import CoreVideo
import DCCore
import Foundation

/// This converter re-encodes any movie that macOS can play, such as an AVI or MOV from Fiji, as an MP4.
///
/// Each frame is decoded by AVFoundation and encoded again by the same writer the export uses, so the codec and the
/// quality mean the same as there. The frame rate is the average rate of the video track. Sound is left out.
public enum MovieConverter {
    /// Convert the movie at `source` and save it at `destination`. A larger `quality`, from 1 to 100, keeps more
    /// detail and gives a larger file.
    public static func run(source: URL, destination: URL, codec: MovieCodec, quality: Double,
                           context ctx: RunContext) throws {
        // Find the video track and its size and frame rate.
        let asset = AVURLAsset(url: source)
        guard let track = asset.tracks(withMediaType: .video).first else {
            throw DCError("\(source.lastPathComponent) has no video that macOS can read")
        }
        let size = track.naturalSize.applying(track.preferredTransform)
        let width = Int(abs(size.width).rounded()), height = Int(abs(size.height).rounded())
        let fps = Double(track.nominalFrameRate)
        guard width > 0, height > 0, fps > 0 else { throw DCError("Cannot read the frame size or rate of \(source.lastPathComponent)") }
        let total = max(1, Int((asset.duration.seconds * fps).rounded()))
        ctx.log("Converting \(source.lastPathComponent): \(width) x \(height), \(String(format: "%.2f", fps)) fps, about \(total) frames")

        // Decode the frames as 8-bit BGRA, turned upright the way players show them.
        let reader = try AVAssetReader(asset: asset)
        let output = AVAssetReaderVideoCompositionOutput(videoTracks: [track], videoSettings: [
            kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
        ])
        output.videoComposition = AVVideoComposition(propertiesOf: asset)
        output.alwaysCopiesSampleData = false
        reader.add(output)
        guard reader.startReading() else {
            throw DCError("Cannot decode \(source.lastPathComponent): \(reader.error?.localizedDescription ?? "unknown")")
        }

        // Copy each frame into RGB and pass it to the writer.
        let writer = try MovieFileWriter(url: destination, width: width, height: height, fps: fps, codec: codec, quality: quality)
        var rgb = [UInt8](repeating: 0, count: width * height * 3)
        var n = 0
        do {
            while let sample = output.copyNextSampleBuffer() {
                try ctx.checkCancelled()
                guard let pb = CMSampleBufferGetImageBuffer(sample) else { continue }
                CVPixelBufferLockBaseAddress(pb, .readOnly)
                let base = CVPixelBufferGetBaseAddress(pb)!.assumingMemoryBound(to: UInt8.self)
                let stride = CVPixelBufferGetBytesPerRow(pb)
                let w = min(width, CVPixelBufferGetWidth(pb)), h = min(height, CVPixelBufferGetHeight(pb))
                for y in 0..<h {
                    let row = base + y * stride
                    for x in 0..<w {
                        let i = (y * width + x) * 3
                        rgb[i] = row[4 * x + 2]; rgb[i + 1] = row[4 * x + 1]; rgb[i + 2] = row[4 * x]
                    }
                }
                CVPixelBufferUnlockBaseAddress(pb, .readOnly)
                try writer.append(rgb: rgb)
                n += 1
                ctx.progress("Converting", min(n, total), total)
            }
            guard reader.status == .completed else {
                throw DCError("Cannot decode \(source.lastPathComponent): \(reader.error?.localizedDescription ?? "unknown")")
            }
            try writer.finish()
        } catch {
            reader.cancelReading()
            writer.cancel()
            throw error
        }
        ctx.log("Saved \(destination.lastPathComponent) with \(n) frames")
    }
}
#endif
