import Foundation

/// Rotated boxes, the bands they can carry, and the region files that the region window of DriftCorrect saves.
///
/// A region holds one shape per timepoint. A shape is a rotated box, and it can carry a band, which is a line of
/// points with a width placed in the box's own axes, so the band moves and turns with the box. A shape with a band
/// covers the band, and one without covers the box. This follows `tracked_region.py` of the Python version.

/// A rotated box in pixels. The centre is counted from the centre of the top left pixel, and a positive angle turns
/// the box clockwise on screen, as `Rigid` does.
public struct RotatedBox: Sendable {
    public var cx: Double, cy: Double, width: Double, height: Double, angle: Double

    public init(cx: Double, cy: Double, width: Double, height: Double, angle: Double) {
        self.cx = cx; self.cy = cy; self.width = width; self.height = height; self.angle = angle
    }

    /// Return the pixels of a `width` by `height` image that lie inside the box, row by row.
    public func mask(width w: Int, height h: Int) -> [Bool] {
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
    public func bandMask(points: [(x: Double, y: Double)], bandWidth: Double, width w: Int, height h: Int) -> [Bool] {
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
    public func moved(by step: Rigid) -> RotatedBox {
        let forward = step.inverse
        let centre = forward.apply(x: cx, y: cy)
        // Keep the angle between -180 and 180 degrees, with 180 standing for both ends.
        var turned = (angle + forward.degrees + 180).truncatingRemainder(dividingBy: 360)
        if turned < 0 { turned += 360 }
        turned -= 180
        return RotatedBox(cx: centre.x, cy: centre.y, width: width, height: height, angle: turned == -180 ? 180 : turned)
    }
}

/// The shape of a region at one timepoint, a rotated box that can carry a band.
public struct RegionShape: Sendable {
    public var box: RotatedBox
    /// The points of the band's line in the box's own axes, in pixels. With fewer than two the shape is the box.
    public var band: [(x: Double, y: Double)]
    /// The width of the band in pixels. A larger value covers more tissue on both sides of the line.
    public var bandWidth: Double

    public init(box: RotatedBox, band: [(x: Double, y: Double)] = [], bandWidth: Double = 0) {
        self.box = box; self.band = band; self.bandWidth = bandWidth
    }

    /// Return the pixels of a `width` by `height` image that lie inside the shape, row by row.
    public func mask(width w: Int, height h: Int) -> [Bool] {
        band.count < 2 ? box.mask(width: w, height: h) : box.bandMask(points: band, bandWidth: bandWidth, width: w, height: h)
    }
}

/// The region files that the region window saves next to a movie.
public enum RegionFiles {
    /// Return the file of the region `name` drawn on `movie` at `position`, counted from 0. Regions are saved in the
    /// folder `<movie name>_regions` next to the movie. A movie with several `positions` adds `_P<position>` to the
    /// region name, as DriftCorrect names its other files of one position.
    public static func url(movie: URL, name: String, position: Int, positions: Int) -> URL {
        let suffix = positions > 1 ? "_P\(position)" : ""
        return movie.deletingLastPathComponent()
            .appendingPathComponent("\(PyFormat.stemWithoutOME(movie))_regions")
            .appendingPathComponent("\(name)\(suffix).json")
    }

    /// Return the names of the regions saved for `movie`, in alphabetical order. In a movie with several
    /// `positions`, a name counts once however many positions it was drawn on.
    public static func names(movie: URL, positions: Int) -> [String] {
        let folder = url(movie: movie, name: "", position: 0, positions: positions).deletingLastPathComponent()
        let files = (try? FileManager.default.contentsOfDirectory(at: folder, includingPropertiesForKeys: nil)) ?? []
        var names = Set<String>()
        for file in files where file.pathExtension == "json" {
            var stem = file.deletingPathExtension().lastPathComponent
            // The name is the stem without its `_P<position>` ending.
            if positions > 1 {
                guard let range = stem.range(of: "_P", options: .backwards),
                      !stem[range.upperBound...].isEmpty, stem[range.upperBound...].allSatisfy(\.isNumber),
                      range.lowerBound > stem.startIndex else { continue }
                stem = String(stem[..<range.lowerBound])
            }
            names.insert(stem)
        }
        return names.sorted()
    }

    /// Return the shapes of the region `name` at every timepoint of each of the `positions` of `movie`, indexed by
    /// position and then by timepoint counted from 0. Each region needs a shape at every one of the `frames`
    /// timepoints. A missing file or timepoint throws an error that names it, so a run stops before it starts.
    public static func load(movie: URL, name: String, positions: Int, frames: Int) throws -> [[RegionShape]] {
        var all: [[RegionShape]] = []
        for position in 0..<positions {
            let file = url(movie: movie, name: name, position: position, positions: positions)
            guard FileManager.default.fileExists(atPath: file.path) else {
                throw DCError("The region \(name) has no file \(file.path). Draw it first.")
            }
            let data = try JSONSerialization.jsonObject(with: Data(contentsOf: file)) as? [String: Any]
            guard let saved = data?["frames"] as? [String: [String: Any]] else {
                throw DCError("The region file \(file.path) has no frames")
            }
            // The file counts frames from 1, and the shapes here count timepoints from 0.
            var shapes: [RegionShape] = []
            for frame in 1..<(frames + 1) {
                guard let item = saved[String(frame)], let shape = parse(item) else {
                    throw DCError("The region in \(file.path) has no shape at frame \(frame). Track or interpolate it over the whole movie.")
                }
                shapes.append(shape)
            }
            all.append(shapes)
        }
        return all
    }

    /// Return the shapes of every position and timepoint when `follow` is a drawn region, and nil otherwise.
    public static func shapes(for follow: FollowRegion, movie: URL, positions: Int, frames: Int) throws -> [[RegionShape]]? {
        guard case .region(let name) = follow else { return nil }
        return try load(movie: movie, name: name, positions: positions, frames: frames)
    }

    /// Read one shape saved by the region window, or return nil when a value is missing.
    static func parse(_ item: [String: Any]) -> RegionShape? {
        guard let cx = item["cx_px"] as? Double, let cy = item["cy_px"] as? Double,
              let w = item["width_px"] as? Double, let h = item["height_px"] as? Double else { return nil }
        let angle = item["angle_deg"] as? Double ?? 0
        // A shape saved without a band is a box.
        let band = (item["band_px"] as? [[Double]] ?? []).compactMap { $0.count == 2 ? (x: $0[0], y: $0[1]) : nil }
        let bandWidth = item["band_width_px"] as? Double ?? 0
        return RegionShape(box: RotatedBox(cx: cx, cy: cy, width: w, height: h, angle: angle), band: band, bandWidth: bandWidth)
    }
}
