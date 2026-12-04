#if canImport(CoreGraphics) && canImport(CoreText)
import CoreGraphics
import CoreText
import DCCore
import Foundation

/// This painter draws the overlays that Fiji saved onto colour frames with Core Graphics, the way Fiji shows them over
/// the image.
///
/// Fiji draws an outline that has no colour of its own in yellow, which is its default colour for overlays. A line
/// width of 0 is drawn 1 pixel wide. The font names SansSerif, Serif and Monospaced of Fiji become Helvetica, Times and
/// Courier, and a font that is not installed becomes Helvetica. Text can therefore differ slightly from Fiji in shape
/// and width.
public struct OverlayPainter: OverlayDrawer {
    /// The colour that Fiji uses for an overlay without a colour of its own, as alpha, red, green and blue.
    static let defaultColour: UInt32 = 0xFFFF_FF00

    public init() {}

    /// Draw the overlays on `canvas`, a frame of `width` by `height` pixels with the red, green and blue of each pixel,
    /// and change it in place. An empty list leaves the frame unchanged. The overlays belong to an image that starts
    /// `left` pixels from the left edge of the frame and is `imageWidth` by `imageHeight` pixels. A larger `left` moves
    /// the drawing to the right, and 0 puts it at the left edge. Nothing is drawn outside that image.
    public func draw(_ overlays: [Overlay], on canvas: inout [UInt8], width: Int, height: Int, left: Int,
                     imageWidth: Int, imageHeight: Int) {
        guard !overlays.isEmpty, width > 0, height > 0 else { return }
        // Copy the frame into a bitmap that Core Graphics can draw into, with four bytes for each pixel. The fourth
        // byte is unused.
        var rgba = [UInt8](repeating: 255, count: width * height * 4)
        for i in 0..<(width * height) {
            rgba[4 * i] = canvas[3 * i]; rgba[4 * i + 1] = canvas[3 * i + 1]; rgba[4 * i + 2] = canvas[3 * i + 2]
        }
        rgba.withUnsafeMutableBytes { buf in
            guard let ctx = CGContext(data: buf.baseAddress, width: width, height: height, bitsPerComponent: 8,
                                      bytesPerRow: width * 4, space: CGColorSpaceCreateDeviceRGB(),
                                      bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue) else { return }
            // Core Graphics puts the origin at the bottom left. Turn the drawing upside down, which makes y grow
            // downwards from the top left corner of the image as in Fiji, and keep the drawing inside the image.
            ctx.translateBy(x: CGFloat(left), y: CGFloat(height))
            ctx.scaleBy(x: 1, y: -1)
            ctx.clip(to: CGRect(x: 0, y: 0, width: imageWidth, height: imageHeight))
            ctx.setShouldAntialias(true)
            ctx.setLineCap(.butt)
            ctx.setLineJoin(.miter)
            for o in overlays { draw(o, in: ctx) }
        }
        // Copy the drawing back into the frame.
        for i in 0..<(width * height) {
            canvas[3 * i] = rgba[4 * i]; canvas[3 * i + 1] = rgba[4 * i + 1]; canvas[3 * i + 2] = rgba[4 * i + 2]
        }
    }

    /// Return a Core Graphics colour from alpha, red, green and blue packed from the highest byte to the lowest.
    static func colour(_ argb: UInt32) -> CGColor {
        CGColor(srgbRed: CGFloat(argb >> 16 & 255) / 255, green: CGFloat(argb >> 8 & 255) / 255,
                blue: CGFloat(argb & 255) / 255, alpha: CGFloat(argb >> 24 & 255) / 255)
    }

    /// Draw one overlay in the context `ctx`. A shape is filled first when it has a fill colour. Its outline is drawn
    /// when it has an outline colour, and also when it has no fill colour at all, because Fiji then draws it in its
    /// default colour.
    func draw(_ o: Overlay, in ctx: CGContext) {
        let stroke = Self.colour(o.strokeColour ?? Self.defaultColour)
        let lineWidth = CGFloat(max(1, o.strokeWidth))
        ctx.setLineWidth(lineWidth)
        ctx.setStrokeColor(stroke)
        let outline = o.strokeColour != nil || o.fillColour == nil

        // Fill and outline a path. Only a closed path is filled.
        func finish(_ path: CGPath, closed: Bool) {
            if let f = o.fillColour, closed {
                ctx.setFillColor(Self.colour(f))
                ctx.addPath(path); ctx.fillPath()
            }
            if outline { ctx.addPath(path); ctx.strokePath() }
        }

        switch o.shape {
        case .rectangle(let r, let corner):
            let rect = CGRect(x: r.x, y: r.y, width: r.width, height: r.height)
            let radius = min(CGFloat(corner) / 2, rect.width / 2, rect.height / 2)
            finish(CGPath(roundedRect: rect, cornerWidth: radius, cornerHeight: radius, transform: nil), closed: true)
        case .oval(let r):
            finish(CGPath(ellipseIn: CGRect(x: r.x, y: r.y, width: r.width, height: r.height), transform: nil), closed: true)
        case .line(let a, let b, let head):
            let path = CGMutablePath()
            path.move(to: CGPoint(x: a.x, y: a.y)); path.addLine(to: CGPoint(x: b.x, y: b.y))
            ctx.addPath(path); ctx.strokePath()
            // An arrow head is a filled triangle at the end of the line. Its sides are as long as the head size plus the
            // line width, and they open 30 degrees to each side of the line.
            if let h = head {
                let angle = atan2(b.y - a.y, b.x - a.x), len = h + Double(lineWidth)
                let tip = CGPoint(x: b.x, y: b.y)
                let p1 = CGPoint(x: b.x - len * cos(angle - .pi / 6), y: b.y - len * sin(angle - .pi / 6))
                let p2 = CGPoint(x: b.x - len * cos(angle + .pi / 6), y: b.y - len * sin(angle + .pi / 6))
                ctx.setFillColor(stroke)
                ctx.move(to: tip); ctx.addLine(to: p1); ctx.addLine(to: p2); ctx.closePath(); ctx.fillPath()
            }
        case .path(let points, let closed):
            guard let first = points.first else { return }
            let path = CGMutablePath()
            path.move(to: CGPoint(x: first.x, y: first.y))
            for p in points.dropFirst() { path.addLine(to: CGPoint(x: p.x, y: p.y)) }
            if closed { path.closeSubpath() }
            finish(path, closed: closed)
        case .points(let points):
            // Each point is a filled dot centred on the pixel, at least 3 pixels across.
            let d = max(3, lineWidth)
            ctx.setFillColor(stroke)
            for p in points { ctx.fillEllipse(in: CGRect(x: p.x + 0.5 - d / 2, y: p.y + 0.5 - d / 2, width: d, height: d)) }
        case .outline(let steps):
            let path = CGMutablePath()
            var closed = false
            for s in steps {
                switch s {
                case .move(let a): path.move(to: CGPoint(x: a.x, y: a.y))
                case .line(let a): path.addLine(to: CGPoint(x: a.x, y: a.y))
                case .quadratic(let c, let e): path.addQuadCurve(to: CGPoint(x: e.x, y: e.y), control: CGPoint(x: c.x, y: c.y))
                case .cubic(let c1, let c2, let e):
                    path.addCurve(to: CGPoint(x: e.x, y: e.y), control1: CGPoint(x: c1.x, y: c1.y), control2: CGPoint(x: c2.x, y: c2.y))
                case .close: path.closeSubpath(); closed = true
                }
            }
            finish(path, closed: closed)
        case .text(let string, let box, let fontName, let size, let bold, let italic, let justification, let angle):
            drawText(string, box: box, fontName: fontName, size: size, bold: bold, italic: italic,
                     justification: justification, angle: angle, colour: stroke, background: o.fillColour, in: ctx)
        }
    }

    /// Return the installed font that matches the Java font `name` at `size` pixels, with bold and italic applied when
    /// the font has them.
    static func font(_ name: String, size: Double, bold: Bool, italic: Bool) -> CTFont {
        let mapped: String
        switch name.lowercased() {
        case "sansserif", "sanserif", "dialog", "dialoginput", "": mapped = "Helvetica"
        case "serif": mapped = "Times"
        case "monospaced": mapped = "Courier"
        default: mapped = name
        }
        var f = CTFontCreateWithName(mapped as CFString, CGFloat(max(1, size)), nil)
        // A name that is not installed gives a different family. Use Helvetica then.
        if (CTFontCopyFamilyName(f) as String).lowercased() != mapped.lowercased()
            && (CTFontCopyPostScriptName(f) as String).lowercased() != mapped.lowercased() {
            f = CTFontCreateWithName("Helvetica" as CFString, CGFloat(max(1, size)), nil)
        }
        // Ask for the bold or italic face of the font.
        var traits = CTFontSymbolicTraits()
        if bold { traits.insert(.traitBold) }
        if italic { traits.insert(.traitItalic) }
        if !traits.isEmpty, let styled = CTFontCreateCopyWithSymbolicTraits(f, 0, nil, traits, traits) { f = styled }
        return f
    }

    /// Draw text the way Fiji draws its text overlays. Each line sits below the one before it, starting at the top of
    /// the box, and lies at the left, the centre or the right of the box for a justification of 0, 1 or 2. A
    /// background colour fills the box first, and nil leaves the image visible behind the text.
    func drawText(_ string: String, box: OverlayRect, fontName: String, size: Double, bold: Bool, italic: Bool,
                  justification: Int, angle: Double, colour: CGColor, background: UInt32?, in ctx: CGContext) {
        let font = Self.font(fontName, size: size, bold: bold, italic: italic)
        let ascent = CTFontGetAscent(font), descent = CTFontGetDescent(font), leading = CTFontGetLeading(font)
        let lineHeight = ascent + descent + leading
        // Fiji ends the text of a time stamp with a line break, which adds no visible line.
        // Helvetica draws the micro sign slanted. The Greek letter mu stays upright, and Unicode counts the two as the
        // same letter. The micro sign is therefore drawn as the Greek mu.
        var lines = string.replacingOccurrences(of: "\u{00B5}", with: "\u{03BC}").components(separatedBy: "\n")
        while lines.count > 1, lines.last?.isEmpty == true { lines.removeLast() }

        ctx.saveGState()
        // Turn the text about the top left corner of the box. Fiji measures the angle anticlockwise as the image is
        // seen. That direction is clockwise in the coordinates used here, which are upside down.
        ctx.translateBy(x: box.x, y: box.y)
        if angle != 0 { ctx.rotate(by: -CGFloat(angle) * .pi / 180) }
        if let bg = background {
            ctx.setFillColor(Self.colour(bg))
            ctx.fill(CGRect(x: 0, y: 0, width: box.width, height: box.height))
        }
        // Core Text draws letters upright in the usual coordinates. Each line is flipped back to stay upright here.
        ctx.textMatrix = CGAffineTransform(scaleX: 1, y: -1)
        let attributes: [NSAttributedString.Key: Any] = [
            NSAttributedString.Key(kCTFontAttributeName as String): font,
            NSAttributedString.Key(kCTForegroundColorAttributeName as String): colour,
        ]
        // Place each line at the left, the centre or the right of the box, as its justification asks.
        for (i, text) in lines.enumerated() {
            let line = CTLineCreateWithAttributedString(NSAttributedString(string: text, attributes: attributes))
            let lineWidth = CTLineGetTypographicBounds(line, nil, nil, nil)
            let x: CGFloat
            switch justification {
            case 1: x = (CGFloat(box.width) - lineWidth) / 2
            case 2: x = CGFloat(box.width) - lineWidth
            default: x = 0
            }
            // Fiji makes the box as tall as its lines in Java's font measurements, which differ from those of macOS.
            // Each line is therefore centred in its share of the height of the box. Without a box height the lines
            // follow one another at the line height of the font.
            let slot = box.height > 0 ? CGFloat(box.height) / CGFloat(lines.count) : lineHeight
            ctx.textPosition = CGPoint(x: x, y: CGFloat(i) * slot + (slot + ascent - descent) / 2)
            CTLineDraw(line, ctx)
        }
        ctx.restoreGState()
    }
}
#endif
