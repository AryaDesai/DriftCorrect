import Foundation

/// The heavy operations that run on every frame. `CPUBackend` is the exact reference, and `MetalBackend` in
/// DCApple runs the same operations on the GPU.
///
/// Implementations must be safe to call from several threads at once.
public protocol ComputeBackend: AnyObject {
    var name: String { get }

    /// Blur a float32 image as `scipy.ndimage.gaussian_filter(image, sigma)` does.
    func gaussian(_ image: Image2D, sigma: Double) throws -> Image2D

    /// Return the maximum over Z of one channel of a (C, Z, Y, X) frame as float32.
    func maxProjectZ(_ frame: Volume, channel: Int) throws -> Image2D

    /// Return the maximum over Z of every channel.
    func maxProjectAll(_ frame: Volume) throws -> [Image2D]

    /// Shift every plane onto the canvas of the frame plus `pad` and convert the result to uint16, as `Shift.apply`
    /// does. The mask centre method uses it, and its result equals the original Python scripts in every pixel.
    func shift(_ frame: Volume, pad: Padding, dy: Double, dx: Double) throws -> Volume

    /// Move every plane by a rotation and a shift onto the canvas of the frame plus `pad`, as `Shift.warp` does.
    func warp(_ frame: Volume, pad: Padding, transform: Rigid) throws -> Volume
}

public extension ComputeBackend {
    /// The move runs on the CPU unless a backend provides its own.
    func warp(_ frame: Volume, pad: Padding, transform: Rigid) throws -> Volume {
        Shift.warp(frame, pad: pad, transform: transform)
    }
}

public final class CPUBackend: ComputeBackend {
    public init() {}
    public var name: String { "CPU" }

    public func gaussian(_ image: Image2D, sigma: Double) throws -> Image2D {
        Gaussian.filter(image, sigma: sigma)
    }

    public func maxProjectZ(_ frame: Volume, channel: Int) throws -> Image2D {
        Image2D(width: frame.x, height: frame.y, pixels: frame.maxProjectZ(channel: channel))
    }

    public func maxProjectAll(_ frame: Volume) throws -> [Image2D] {
        var out = [Image2D?](repeating: nil, count: frame.c)
        let lock = NSLock()
        Parallel.forEach(frame.c) { c in
            let img = Image2D(width: frame.x, height: frame.y, pixels: frame.maxProjectZ(channel: c))
            lock.lock(); out[c] = img; lock.unlock()
        }
        return out.map { $0! }
    }

    public func shift(_ frame: Volume, pad: Padding, dy: Double, dx: Double) throws -> Volume {
        Shift.apply(frame, pad: pad, dy: dy, dx: dx)
    }
}

/// The detection of the xy centroid, which the Mask tool and the alignment share.
public enum Detection {
    public struct Result {
        public var dy: Double
        public var dx: Double
        /// The centre of the mask as (row, column), which is its centroid or its median as the settings say.
        public var centre: (y: Double, x: Double)
        /// The mask that the centre came from. Z correction can follow this mask.
        public var mask: Mask2D?
    }

    /// Find the mask and the shift as `compute_shift_xy` does in the Python scripts, with the same settings.
    public static func computeShift(frame: Volume, params: ThresholdParams, backend: ComputeBackend) throws -> Result {
        guard params.channelIndex >= 0 && params.channelIndex < frame.c else {
            throw DCError("Threshold channel index \(params.channelIndex) is out of range (the data has \(frame.c) channel(s))")
        }
        let projection = try backend.maxProjectZ(frame, channel: params.channelIndex)
        let smoothed = try backend.gaussian(projection, sigma: params.sigma)
        let r = try Masking.findLargestMask(smoothed, percentile: params.percentile, method: params.method,
                                            blockSize: params.blockSize, invert: params.invert,
                                            levels: params.levels, selectedLevels: params.selectedLevels,
                                            centre: params.centre)
        let (dy, dx) = Masking.shift(toCenter: r.centre, height: frame.y, width: frame.x)
        return Result(dy: dy, dx: dx, centre: r.centre, mask: r.mask)
    }
}

/// The output of a movie. `DCApple.MovieFileWriter` implements it with VideoToolbox.
public protocol MovieWriter: AnyObject {
    /// Append one uint8 gray frame of `width * height` pixels, stored row by row.
    func append(gray: [UInt8]) throws
    /// Append one uint8 colour frame of `width * height` pixels, stored row by row with red, green and blue of each
    /// pixel next to each other.
    func append(rgb: [UInt8]) throws
    /// Finish the file and move it to its final path.
    func finish() throws
    /// Stop and delete the partial file.
    func cancel()
}

public protocol MovieWriterFactory {
    func makeWriter(url: URL, width: Int, height: Int, fps: Double) throws -> MovieWriter
}

/// The channel movies of one output stack. The gray frames are made with `auto_contrast` of the maximum
/// projection along z, as `tiff_to_mp4` does.
public final class ChannelMovies {
    private var writers: [MovieWriter]
    public let urls: [URL]

    public init(factory: MovieWriterFactory, urls: [URL], width: Int, height: Int, fps: Double) throws {
        guard fps.isFinite && fps > 0 else { throw DCError("FPS must be a finite positive number") }
        var ws: [MovieWriter] = []
        for u in urls {
            do { ws.append(try factory.makeWriter(url: u, width: width, height: height, fps: fps)) }
            catch { ws.forEach { $0.cancel() }; throw error }
        }
        self.writers = ws
        self.urls = urls
    }

    /// Return the frame of every channel from the projection of that channel.
    public static func grayFrames(_ projections: [Image2D]) -> [[UInt8]] {
        var out = [[UInt8]](repeating: [], count: projections.count)
        let lock = NSLock()
        Parallel.forEach(projections.count) { c in
            let g = Contrast.autoContrast(projections[c].pixels)
            lock.lock(); out[c] = g; lock.unlock()
        }
        return out
    }

    public func append(_ frames: [[UInt8]]) throws {
        for (w, f) in zip(writers, frames) { try w.append(gray: f) }
    }

    public func finish() throws { for w in writers { try w.finish() } }
    public func cancel() { writers.forEach { $0.cancel() } }
}
