import Foundation

/// The frames of one file, with one (C, Z, Y, X) volume for each timepoint.
public protocol FrameSource: AnyObject {
    var t: Int { get }
    var positions: Int { get }
    var c: Int { get }
    var z: Int { get }
    var y: Int { get }
    var x: Int { get }
    var sampleType: SampleType { get }
    var metadata: ImageMetadata { get }
    /// True when the file holds colour (RGB) images with one byte for each colour. Channels 0, 1 and 2 are then red,
    /// green and blue.
    var isRGB: Bool { get }
    /// The drawings that Fiji keeps on top of the images, such as scale bars and time stamps.
    var overlays: [Overlay] { get }
    /// The number of drawings that Fiji saved and that are left out, such as pictures pasted onto the image.
    var skippedOverlays: Int { get }
    /// Return the metadata of one position, with its stage z positions when the file records them.
    func metadata(position p: Int) -> ImageMetadata
    func readFrame(t: Int, p: Int) throws -> Volume
}

extension FrameSource {
    /// Only a TIFF file can hold RGB images. Every other source holds gray images.
    public var isRGB: Bool { false }
    /// Only a TIFF file saved by Fiji holds overlays.
    public var overlays: [Overlay] { [] }
    public var skippedOverlays: Int { 0 }
    public var frameBytes: Int { c * z * y * x * sampleType.byteCount }
}

public final class TIFFSource: FrameSource {
    public let stack: TIFFStack
    public init(_ stack: TIFFStack) { self.stack = stack }
    public convenience init(url: URL) throws { self.init(try TIFFStack(url: url)) }
    public var t: Int { stack.t }
    public var positions: Int { 1 }
    public var c: Int { stack.c }
    public var z: Int { stack.z }
    public var y: Int { stack.y }
    public var x: Int { stack.x }
    public var sampleType: SampleType { stack.sampleType }
    public var isRGB: Bool { stack.isRGB }
    public var overlays: [Overlay] { stack.overlays }
    public var skippedOverlays: Int { stack.skippedOverlays }
    public var metadata: ImageMetadata {
        // The reader has turned every size into micrometres and the time step into seconds, the units that
        // `save_ome_tiff` writes. A size or time step that the file does not store stays unknown, and the output then
        // leaves it out instead of claiming a value.
        var m = ImageMetadata(channelNames: stack.metadata.channelNames,
                              physicalSizeX: stack.metadata.physicalSizeX, physicalSizeY: stack.metadata.physicalSizeY,
                              physicalSizeZ: stack.metadata.physicalSizeZ, timeIncrement: stack.metadata.timeIncrement)
        m.stageZ = stack.metadata.stageZ
        m.stageZStep = stack.metadata.stageZStep
        m.timeOffsets = stack.metadata.timeOffsets
        m.excitationWavelengths = stack.metadata.excitationWavelengths
        m.emissionWavelengths = stack.metadata.emissionWavelengths
        m.channelDisplays = stack.metadata.channelDisplays
        return m
    }
    public func metadata(position p: Int) -> ImageMetadata { metadata }
    public func readFrame(t: Int, p: Int) throws -> Volume { try stack.readFrame(t) }
}

public final class ND2Source: FrameSource {
    public let file: ND2File
    public init(_ file: ND2File) { self.file = file }
    public convenience init(url: URL) throws { self.init(try ND2File(url: url)) }
    public var t: Int { file.sizeT }
    public var positions: Int { file.sizeP }
    public var c: Int { file.sizeC }
    public var z: Int { file.sizeZ }
    public var y: Int { file.sizeY }
    public var x: Int { file.sizeX }
    public var sampleType: SampleType { file.sampleType }
    public var metadata: ImageMetadata { file.metadata }
    public func metadata(position p: Int) -> ImageMetadata { file.metadata(position: p) }
    public func readFrame(t: Int, p: Int) throws -> Volume { try file.readFrame(t: t, p: p) }
}

/// Keeps frames read in Pass 1 for Pass 2 when they fit in memory.
final class FrameCache {
    private var frames: [Int: Volume] = [:]
    private let lock = NSLock()
    let enabled: Bool

    init(enabled: Bool) { self.enabled = enabled }

    func put(_ key: Int, _ v: Volume) {
        guard enabled else { return }
        lock.lock(); frames[key] = v; lock.unlock()
    }

    func take(_ key: Int) -> Volume? {
        guard enabled else { return nil }
        lock.lock(); defer { lock.unlock() }
        return frames.removeValue(forKey: key)
    }

    /// Return whether to cache, which is when the whole data set uses at most 40% of physical memory.
    static func fits(bytes: Int) -> Bool {
        Double(bytes) <= 0.4 * Double(ProcessInfo.processInfo.physicalMemory)
    }
}

/// Return the number of frames to work on at once for a given frame size, which is limited to about 2 GB.
func pipelineWidth(frameBytes: Int) -> Int {
    let budget = 2 << 30
    let byMemory = max(1, budget / max(1, frameBytes))
    return max(2, min(Parallel.workerCount, 8, byMemory))
}
