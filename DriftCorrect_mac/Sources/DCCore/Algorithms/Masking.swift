import Foundation

/// The point of the embryo mask that stands for the position of the body.
public enum MaskCentre: String, CaseIterable, Sendable {
    /// The mean row and the mean column of the mask pixels.
    case centroid
    /// The median row and the median column of the mask pixels. A small part of the mask that reaches far from the
    /// body moves the median less than it moves the mean.
    case median
}

/// The threshold settings for one timepoint, which is one entry of `timepoint_parameters` in the YAML file.
public struct ThresholdParams: Equatable, Sendable {
    public var channel: String
    public var channelIndex: Int
    public var sigma: Double
    public var percentile: Double
    /// One of "percentile", "multiotsu", "global_otsu", "percentile_otsu_roi", "local_otsu_interp" and
    /// "local_otsu_pixel". An unknown value acts as "percentile".
    public var method: String
    public var blockSize: Int
    public var invert: Bool
    public var levels: Int
    /// When this is nil, only the brightest class is selected.
    public var selectedLevels: [Int]?
    /// The point of the mask that the alignment uses as the position of the body.
    public var centre: MaskCentre

    public init(channel: String = "", channelIndex: Int = 0, sigma: Double = 2, percentile: Double = 90,
                method: String = "percentile", blockSize: Int = 64, invert: Bool = false,
                levels: Int = 3, selectedLevels: [Int]? = nil, centre: MaskCentre = .centroid) {
        self.channel = channel
        self.channelIndex = channelIndex
        self.sigma = sigma
        self.percentile = percentile
        self.method = method
        self.blockSize = blockSize
        self.invert = invert
        self.levels = levels
        self.selectedLevels = selectedLevels
        self.centre = centre
    }
}

public struct MaskResult: Sendable {
    public var mask: Mask2D
    /// The centre of the mask as (row, column), which is its centroid or its median. It is the frame centre when
    /// the mask is empty.
    public var centre: (y: Double, x: Double)
}

public enum Masking {
    /// Find the mask as `find_largest_mask_xy` does in the Python scripts, with the same arguments.
    public static func findLargestMask(_ smoothed: Image2D, percentile: Double, method: String = "percentile",
                                       blockSize: Int = 32, invert: Bool = false, levels: Int = 3,
                                       selectedLevels: [Int]? = nil, classMap: [Int32]? = nil,
                                       centre: MaskCentre = .centroid) throws -> MaskResult {
        var binary: Mask2D
        switch method {
        case "multiotsu":
            let selected = selectedLevels ?? [min(max(levels, 2), MultiOtsu.maxLevels) - 1]
            if selected.isEmpty {
                binary = Mask2D(width: smoothed.width, height: smoothed.height)
            } else {
                let map = classMap ?? MultiOtsu.thresholdsAndClasses(smoothed, levels: levels).classes
                let set = Set(selected.map(Int32.init))
                binary = Mask2D(width: smoothed.width, height: smoothed.height, bits: map.map { set.contains($0) })
            }
        case "global_otsu":
            binary = Otsu.globalMask(smoothed)
        case "percentile_otsu_roi":
            binary = Otsu.percentileOtsuROIMask(smoothed, percentile)
        case "local_otsu_interp":
            binary = try LocalOtsu.mask(smoothed, percentile: percentile, blockSize: blockSize, interpolate: true)
        case "local_otsu_pixel":
            binary = try LocalOtsu.mask(smoothed, percentile: percentile, blockSize: blockSize, interpolate: false)
        default:
            binary = Otsu.percentileMask(smoothed, percentile).mask
        }
        if invert { binary.bits = binary.bits.map { !$0 } }
        return largestComponent(binary, centre: centre)
    }

    /// Return the largest component, where pixels also connect diagonally, and its centre.
    public static func largestComponent(_ binary: Mask2D, centre: MaskCentre = .centroid) -> MaskResult {
        let comps = Labeling.label(binary, eightConnected: true)
        guard let l = comps.largest else {
            return MaskResult(mask: Mask2D(width: binary.width, height: binary.height),
                              centre: (Double(binary.height) / 2, Double(binary.width) / 2))
        }
        let mask = comps.mask(of: l)
        return MaskResult(mask: mask, centre: centre == .median ? median(of: mask) : comps.centroid(of: l))
    }

    /// Return the median row and the median column of the pixels of a mask, as `np.median` gives them. With an even
    /// number of pixels each one is the mean of the two middle values. The mask must not be empty.
    static func median(of mask: Mask2D) -> (y: Double, x: Double) {
        // Count the mask pixels in every row and in every column. The counts give the medians without sorting the
        // coordinates of all the pixels.
        var rows = [Int](repeating: 0, count: mask.height), columns = [Int](repeating: 0, count: mask.width)
        var count = 0
        for y in 0..<mask.height {
            for x in 0..<mask.width where mask.bits[y * mask.width + x] { rows[y] += 1; columns[x] += 1; count += 1 }
        }
        // When the coordinates are put in order, the two middle values are at these places. Both are the same
        // place when the number of pixels is odd.
        let lower = (count - 1) / 2, upper = count / 2
        func middle(_ counts: [Int]) -> Double {
            var passed = 0, first = 0
            for (coordinate, n) in counts.enumerated() {
                if passed <= lower && lower < passed + n { first = coordinate }
                passed += n
                if upper < passed { return Double(first + coordinate) / 2 }
            }
            return 0
        }
        return (middle(rows), middle(columns))
    }

    /// Return only the centroid, without building the mask image.
    public static func largestCentroid(_ binary: Mask2D) -> (y: Double, x: Double) {
        let comps = Labeling.label(binary, eightConnected: true)
        guard let l = comps.largest else { return (Double(binary.height) / 2, Double(binary.width) / 2) }
        return comps.centroid(of: l)
    }

    /// Return the shift that moves the centre of the mask to the frame centre, which is `dy = Y / 2 - cy` and
    /// `dx = X / 2 - cx`.
    public static func shift(toCenter centre: (y: Double, x: Double), height: Int, width: Int) -> (dy: Double, dx: Double) {
        (Double(height) / 2 - centre.y, Double(width) / 2 - centre.x)
    }

    /// Format the log line that `compute_shift_xy` prints, which is `dy=%+7.2f  dx=%+7.2f`.
    public static func shiftLine(_ dy: Double, _ dx: Double) -> String {
        PyFormat.fmt("dy=%+7.2f  dx=%+7.2f", dy, dx)
    }
}
