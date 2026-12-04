#if canImport(VideoToolbox) && canImport(AVFoundation)
import AVFoundation
import CoreMedia
import CoreVideo
import Foundation
import VideoToolbox
import DCCore

/// This writer encodes gray or colour frames with Apple VideoToolbox and saves them as HEVC or H.264 in an MP4 file.
///
/// The quality runs from 1 to 100, and 65 is the default. VideoToolbox takes it as a fraction from 0 to 1. The chroma format is 4:2:0 and fast start is on. Frames
/// are padded with black to an even width and height. The file is written under a temporary name and moved into
/// place only after a successful finish.
public final class MovieFileWriter: MovieWriter {
    public let url: URL
    let width: Int, height: Int
    let encodedWidth: Int, encodedHeight: Int
    let fps: Double
    private let tempURL: URL
    private var session: VTCompressionSession?
    private var writer: AVAssetWriter?
    private var input: AVAssetWriterInput?
    private var pending: [CMSampleBuffer] = []
    private let lock = NSLock()
    private var encodeError: OSStatus = noErr
    private var frameIndex: Int64 = 0
    private var finished = false

    public init(url: URL, width: Int, height: Int, fps: Double, codec: MovieCodec = .hevc, quality: Double = 65) throws {
        guard fps.isFinite && fps > 0 else { throw DCError("FPS must be a finite positive number") }
        guard quality.isFinite && quality >= 1 && quality <= 100 else { throw DCError("The quality must be between 1 and 100") }
        self.url = url
        self.width = width
        self.height = height
        self.encodedWidth = (width + 1) / 2 * 2
        self.encodedHeight = (height + 1) / 2 * 2
        self.fps = fps
        tempURL = url.deletingLastPathComponent().appendingPathComponent(".encoding-\(UUID().uuidString).mp4")

        let spec: [CFString: Any] = [kVTVideoEncoderSpecification_EnableHardwareAcceleratedVideoEncoder: true]
        let attrs: [CFString: Any] = [
            kCVPixelBufferPixelFormatTypeKey: kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange,
            kCVPixelBufferWidthKey: encodedWidth,
            kCVPixelBufferHeightKey: encodedHeight,
            kCVPixelBufferIOSurfacePropertiesKey: [:] as [CFString: Any],
        ]
        var s: VTCompressionSession?
        let status = VTCompressionSessionCreate(allocator: nil, width: Int32(encodedWidth), height: Int32(encodedHeight),
                                                codecType: codec == .hevc ? kCMVideoCodecType_HEVC : kCMVideoCodecType_H264,
                                                encoderSpecification: spec as CFDictionary,
                                                imageBufferAttributes: attrs as CFDictionary,
                                                compressedDataAllocator: nil, outputCallback: nil, refcon: nil,
                                                compressionSessionOut: &s)
        guard status == noErr, let session = s else {
            throw DCError("No working \(codec == .hevc ? "HEVC" : "H.264") encoder (VideoToolbox status \(status))")
        }
        self.session = session
        VTSessionSetProperty(session, key: kVTCompressionPropertyKey_RealTime, value: kCFBooleanFalse)
        // The quality and the profile depend on the codec. The automatic level lets the encoder pick it from the frame size.
        VTSessionSetProperty(session, key: kVTCompressionPropertyKey_Quality, value: NSNumber(value: quality / 100))
        VTSessionSetProperty(session, key: kVTCompressionPropertyKey_ProfileLevel,
                             value: codec == .hevc ? kVTProfileLevel_HEVC_Main_AutoLevel : kVTProfileLevel_H264_High_AutoLevel)
        VTSessionSetProperty(session, key: kVTCompressionPropertyKey_ExpectedFrameRate, value: NSNumber(value: fps))
        // Tag the file with BT.709, the standard for HD video, whose formulas turn colours into the values that video
        // stores. Players then turn the values back into the same red, green and blue. Gray frames look the same under
        // any standard.
        VTSessionSetProperty(session, key: kVTCompressionPropertyKey_ColorPrimaries, value: kCVImageBufferColorPrimaries_ITU_R_709_2)
        VTSessionSetProperty(session, key: kVTCompressionPropertyKey_TransferFunction, value: kCVImageBufferTransferFunction_ITU_R_709_2)
        VTSessionSetProperty(session, key: kVTCompressionPropertyKey_YCbCrMatrix, value: kCVImageBufferYCbCrMatrix_ITU_R_709_2)
        VTCompressionSessionPrepareToEncodeFrames(session)
    }

    deinit {
        if !finished { cancel() }
    }

    private func time(_ i: Int64) -> CMTime {
        let hundredths = fps * 100
        if abs(hundredths - hundredths.rounded()) < 1e-9 && hundredths.rounded() <= Double(Int32.max) {
            return CMTime(value: i * 100, timescale: Int32(hundredths.rounded()))
        }
        return CMTime(seconds: Double(i) / fps, preferredTimescale: 1_000_000)
    }

    public func append(gray: [UInt8]) throws {
        guard gray.count == width * height else { throw DCError("Movie frame has the wrong size") }
        let pb = try makeBuffer()
        CVPixelBufferLockBaseAddress(pb, [])
        let yBase = CVPixelBufferGetBaseAddressOfPlane(pb, 0)!.assumingMemoryBound(to: UInt8.self)
        let yStride = CVPixelBufferGetBytesPerRowOfPlane(pb, 0)
        let cBase = CVPixelBufferGetBaseAddressOfPlane(pb, 1)!.assumingMemoryBound(to: UInt8.self)
        let cStride = CVPixelBufferGetBytesPerRowOfPlane(pb, 1)
        gray.withUnsafeBufferPointer { g in
            // The luma of gray RGB in limited range is Y = 16 + (220 * v + 128) >> 8. The black padding has Y = 16.
            for y in 0..<encodedHeight {
                let row = yBase + y * yStride
                if y < height {
                    let src = g.baseAddress! + y * width
                    for x in 0..<width { row[x] = UInt8(16 + ((220 * Int(src[x]) + 128) >> 8)) }
                    if encodedWidth > width { row[width] = 16 }
                } else {
                    memset(row, 16, encodedWidth)
                }
            }
            for y in 0..<(encodedHeight / 2) { memset(cBase + y * cStride, 128, encodedWidth) }
        }
        CVPixelBufferUnlockBaseAddress(pb, [])
        try encode(pb)
    }

    /// Append the colour frame `rgb`, which holds the red, green and blue of each pixel row by row.
    ///
    /// Each pixel is turned into a brightness Y and two colour differences Cb and Cr by the formulas of BT.709. Video
    /// keeps Y between 16 and 235 and the colour differences between 16 and 240. The weights of Y add up to 220, the
    /// same scale as the gray frames, and a gray pixel therefore gets the same Y in both. The colour differences are
    /// stored once for each block of 2 by 2 pixels, from the average colour of the pixels of the block that lie inside
    /// the image.
    public func append(rgb: [UInt8]) throws {
        guard rgb.count == width * height * 3 else { throw DCError("Movie frame has the wrong size") }
        let pb = try makeBuffer()
        CVPixelBufferLockBaseAddress(pb, [])
        let yBase = CVPixelBufferGetBaseAddressOfPlane(pb, 0)!.assumingMemoryBound(to: UInt8.self)
        let yStride = CVPixelBufferGetBytesPerRowOfPlane(pb, 0)
        let cBase = CVPixelBufferGetBaseAddressOfPlane(pb, 1)!.assumingMemoryBound(to: UInt8.self)
        let cStride = CVPixelBufferGetBytesPerRowOfPlane(pb, 1)
        rgb.withUnsafeBufferPointer { c in
            // Fill the brightness of every pixel. The padding row and column are black, which is Y = 16.
            for y in 0..<encodedHeight {
                let row = yBase + y * yStride
                guard y < height else { memset(row, 16, encodedWidth); continue }
                let src = c.baseAddress! + y * width * 3
                for x in 0..<width {
                    let r = Int(src[3 * x]), g = Int(src[3 * x + 1]), b = Int(src[3 * x + 2])
                    row[x] = UInt8(16 + ((47 * r + 157 * g + 16 * b + 128) >> 8))
                }
                if encodedWidth > width { row[width] = 16 }
            }
            // Fill the colour differences of every block of 2 by 2 pixels. The plane stores Cb and Cr next to each other.
            for by in 0..<(encodedHeight / 2) {
                let row = cBase + by * cStride
                for bx in 0..<(encodedWidth / 2) {
                    var r = 0, g = 0, b = 0, n = 0
                    for y in (2 * by)..<min(2 * by + 2, height) {
                        for x in (2 * bx)..<min(2 * bx + 2, width) {
                            let i = (y * width + x) * 3
                            r += Int(c[i]); g += Int(c[i + 1]); b += Int(c[i + 2]); n += 1
                        }
                    }
                    if n > 0 { r /= n; g /= n; b /= n }
                    row[2 * bx] = UInt8(128 + ((-26 * r - 86 * g + 112 * b + 128) >> 8))
                    row[2 * bx + 1] = UInt8(128 + ((112 * r - 102 * g - 10 * b + 128) >> 8))
                }
            }
        }
        CVPixelBufferUnlockBaseAddress(pb, [])
        try encode(pb)
    }

    /// Return an empty video frame from the pool of the encoder.
    private func makeBuffer() throws -> CVPixelBuffer {
        guard let session = session else { throw DCError("Movie writer is closed") }
        guard let pool = VTCompressionSessionGetPixelBufferPool(session) else { throw DCError("No pixel buffer pool") }
        var pbOut: CVPixelBuffer?
        guard CVPixelBufferPoolCreatePixelBuffer(nil, pool, &pbOut) == kCVReturnSuccess, let pb = pbOut else {
            throw DCError("Cannot allocate a video frame")
        }
        return pb
    }

    /// Send a filled video frame to the encoder as the next frame of the movie.
    private func encode(_ pb: CVPixelBuffer) throws {
        guard let session = session else { throw DCError("Movie writer is closed") }
        let pts = time(frameIndex)
        let duration = CMTimeSubtract(time(frameIndex + 1), pts)
        frameIndex += 1
        let status = VTCompressionSessionEncodeFrame(session, imageBuffer: pb, presentationTimeStamp: pts,
                                                     duration: duration, frameProperties: nil, infoFlagsOut: nil) {
            [weak self] status, _, sample in
            guard let self = self else { return }
            self.lock.lock()
            if status != noErr { self.encodeError = status }
            if let sample = sample { self.pending.append(sample) }
            self.lock.unlock()
        }
        guard status == noErr else { throw DCError("Video encode failed (status \(status))") }
        try drain(waitForAll: false)
    }

    /// Move encoded samples into the MP4 file.
    private func drain(waitForAll: Bool) throws {
        lock.lock()
        let samples = pending
        pending.removeAll()
        let err = encodeError
        lock.unlock()
        if err != noErr { throw DCError("Video encode failed (status \(err))") }
        for sample in samples {
            if writer == nil { try startWriter(format: CMSampleBufferGetFormatDescription(sample)) }
            guard let input = input, let writer = writer else { continue }
            while !input.isReadyForMoreMediaData {
                if writer.status == .failed { throw DCError("MP4 writer failed: \(writer.error?.localizedDescription ?? "unknown")") }
                usleep(1000)
            }
            if !input.append(sample) {
                throw DCError("MP4 writer failed: \(writer.error?.localizedDescription ?? "unknown")")
            }
        }
    }

    private func startWriter(format: CMFormatDescription?) throws {
        try? FileManager.default.removeItem(at: tempURL)
        let w = try AVAssetWriter(outputURL: tempURL, fileType: .mp4)
        w.shouldOptimizeForNetworkUse = true  // This is `-movflags +faststart` in FFmpeg.
        let i = AVAssetWriterInput(mediaType: .video, outputSettings: nil, sourceFormatHint: format)
        i.expectsMediaDataInRealTime = false
        guard w.canAdd(i) else { throw DCError("Cannot add the video track to the MP4 file") }
        w.add(i)
        guard w.startWriting() else { throw DCError("Cannot write \(url.lastPathComponent): \(w.error?.localizedDescription ?? "")") }
        w.startSession(atSourceTime: .zero)
        writer = w
        input = i
    }

    public func finish() throws {
        guard !finished else { return }
        guard let session = session else { return }
        guard frameIndex > 0 else { throw DCError("Cannot encode a movie with no frames") }
        VTCompressionSessionCompleteFrames(session, untilPresentationTimeStamp: .invalid)
        try drain(waitForAll: true)
        VTCompressionSessionInvalidate(session)
        self.session = nil
        guard let writer = writer, let input = input else { throw DCError("The encoder produced no frames") }
        input.markAsFinished()
        writer.endSession(atSourceTime: time(frameIndex))
        let done = DispatchSemaphore(value: 0)
        writer.finishWriting { done.signal() }
        done.wait()
        guard writer.status == .completed else {
            throw DCError("MP4 writer failed: \(writer.error?.localizedDescription ?? "unknown")")
        }
        finished = true
        if FileManager.default.fileExists(atPath: url.path) {
            _ = try FileManager.default.replaceItemAt(url, withItemAt: tempURL)
        } else {
            try FileManager.default.moveItem(at: tempURL, to: url)
        }
    }

    public func cancel() {
        if let s = session {
            VTCompressionSessionInvalidate(s)
            session = nil
        }
        writer?.cancelWriting()
        try? FileManager.default.removeItem(at: tempURL)
        finished = true
    }
}

/// The factory makes one writer for each movie, all with the same codec and quality.
public struct MovieFileFactory: MovieWriterFactory {
    public var codec: MovieCodec
    public var quality: Double
    public init(codec: MovieCodec = .hevc, quality: Double = 65) { self.codec = codec; self.quality = quality }
    public func makeWriter(url: URL, width: Int, height: Int, fps: Double) throws -> MovieWriter {
        try MovieFileWriter(url: url, width: width, height: height, fps: fps, codec: codec, quality: quality)
    }
}
#endif
