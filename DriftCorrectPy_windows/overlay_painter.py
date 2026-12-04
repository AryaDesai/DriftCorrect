"""This module draws the overlays that Fiji saved with a file onto colour movie frames, the way Fiji shows them over
the image. Qt does the drawing.

Fiji draws an outline that has no colour of its own in yellow, which is its default colour for overlays. A line width
of 0 is drawn 1 pixel wide. The font names SansSerif, Serif and Monospaced of Fiji become Arial, Times New Roman and
Courier New, which are the fonts that Java uses for them on Windows. Qt replaces a font that is not installed with a
similar one.
"""

import math

import numpy as np
import roifile
from PyQt6.QtCore import QPointF, QRectF, Qt
from PyQt6.QtGui import QBrush, QColor, QFont, QFontMetricsF, QGuiApplication, QImage, QPainter, QPainterPath, QPen

# The colour that Fiji uses for an overlay without a colour of its own, as red, green and blue from 0 to 255.
DEFAULT_COLOUR = (255, 255, 0)
# The font names that Fiji and Java use for kinds of font, in lower case, and the installed fonts that stand for them.
FONTS = {"sansserif": "Arial", "sanserif": "Arial", "dialog": "Arial", "dialoginput": "Courier New", "": "Arial",
         "serif": "Times New Roman", "monospaced": "Courier New"}
# The shape types of Fiji that are drawn as a closed outline through their points, and the types drawn as an open line.
CLOSED = {roifile.ROI_TYPE.POLYGON, roifile.ROI_TYPE.FREEHAND, roifile.ROI_TYPE.TRACED}
OPEN = {roifile.ROI_TYPE.FREELINE, roifile.ROI_TYPE.POLYLINE, roifile.ROI_TYPE.ANGLE}
# The numbers that Java gives the steps of an outline made of several pieces.
MOVE, LINE, QUAD, CUBIC, CLOSE = range(5)

# Qt measures and draws text only while an application object exists. The first drawing makes one and keeps it here.
_application = None


def colour(argb):
    """Return a Qt colour from the four colour bytes `argb` that Fiji stores, alpha, red, green and blue in that
    order. Four zero bytes mean that no colour is set, and the result is then None."""
    if argb == roifile.ROI_COLOR_NONE:
        return None
    alpha, red, green, blue = argb
    return QColor(red, green, blue, alpha)


def draw_overlays(canvas, overlays, left, image_width, image_height):
    """Draw the overlays on the frame `canvas`, a (height, width, 3) uint8 array, and change it in place.

    `overlays` is a list of Overlay entries, and an empty list leaves the frame unchanged. The overlays belong to an
    image that starts `left` pixels from the left edge of the frame and is `image_width` by `image_height` pixels.
    A larger `left` moves the drawing to the right, and 0 puts it at the left edge. Nothing is drawn outside that image.
    """
    global _application
    if not overlays:
        return
    # Make the application object that Qt needs for text, unless one already runs.
    if QGuiApplication.instance() is None:
        _application = QGuiApplication(["export"])
    height, width = canvas.shape[:2]
    # Copy the frame into an image that Qt can draw on. Qt draws fastest on images with four bytes for each pixel.
    frame = np.ascontiguousarray(canvas)
    image = QImage(frame.data, width, height, 3 * width, QImage.Format.Format_RGB888).convertToFormat(
        QImage.Format.Format_RGB32)
    # Smooth the edges of shapes and text. Move the origin to the top left corner of the image and keep the drawing
    # inside it.
    painter = QPainter(image)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setRenderHint(QPainter.RenderHint.TextAntialiasing)
    painter.translate(left, 0)
    painter.setClipRect(QRectF(0, 0, image_width, image_height))
    for overlay in overlays:
        painter.save()
        draw(painter, overlay.roi)
        painter.restore()
    painter.end()
    # Copy the drawing back into the frame. Each row of a Qt image can end with unused bytes, which are skipped.
    result = image.convertToFormat(QImage.Format.Format_RGB888)
    bits = result.constBits()
    bits.setsize(result.sizeInBytes())
    rows = np.frombuffer(bits, np.uint8).reshape(height, result.bytesPerLine())
    canvas[:] = rows[:, :3 * width].reshape(height, width, 3)


def draw(painter, roi):
    """Draw one overlay `roi`, as roifile decodes it, with the QPainter `painter`.

    A shape is filled first when it has a fill colour. Its outline is drawn when it has an outline colour, and also when
    it has no fill colour at all, because Fiji then draws it in its default colour.
    """
    # Find the colours and the line width. Fiji stores a width with fractions of a pixel separately, and 0 there
    # means that the whole number holds the width.
    stroke = colour(roi.stroke_color) or QColor(*DEFAULT_COLOUR)
    fill = colour(roi.fill_color)
    line_width = max(1.0, roi.float_stroke_width or roi.stroke_width)
    pen = QPen(stroke, line_width)
    pen.setCapStyle(Qt.PenCapStyle.FlatCap)
    pen.setJoinStyle(Qt.PenJoinStyle.MiterJoin)
    outline = colour(roi.stroke_color) is not None or fill is None

    # Fill and outline a path. Only a closed path is filled.
    def finish(path, closed):
        if fill is not None and closed:
            painter.fillPath(path, QBrush(fill))
        if outline:
            painter.strokePath(path, pen)

    # Draw the overlay according to its type. Text and pictures are subtypes of the rectangle type, and an outline
    # made of several pieces can belong to any type.
    kind, subtype = roi.roitype, roi.subtype
    if subtype == roifile.ROI_SUBTYPE.TEXT:
        draw_text(painter, roi, stroke, fill)
    elif subtype == roifile.ROI_SUBTYPE.IMAGE:
        return  # A picture pasted over the image is not drawn.
    elif roi.multi_coordinates is not None:
        finish(*composite_path(roi))
    elif kind == roifile.ROI_TYPE.RECT:
        box = rectangle(roi)
        path = QPainterPath()
        # Fiji gives the rounding of a corner as the diameter of its circle.
        radius = min(roi.rounded_rect_arc_size / 2, box.width() / 2, box.height() / 2)
        path.addRoundedRect(box, radius, radius)
        finish(path, True)
    elif kind == roifile.ROI_TYPE.OVAL and roi.subpixel_coordinates is None and roi.integer_coordinates is None:
        path = QPainterPath()
        path.addEllipse(rectangle(roi))
        finish(path, True)
    elif kind == roifile.ROI_TYPE.LINE:
        start, end = QPointF(roi.x1, roi.y1), QPointF(roi.x2, roi.y2)
        painter.setPen(pen)
        painter.drawLine(start, end)
        # An arrow head is a filled triangle at the end of the line. Its sides are as long as the head size of the
        # overlay plus the line width, and they open 30 degrees to each side of the line.
        if subtype == roifile.ROI_SUBTYPE.ARROW:
            angle = math.atan2(roi.y2 - roi.y1, roi.x2 - roi.x1)
            length = roi.arrow_head_size + line_width
            head = QPainterPath(end)
            for turn in (-math.pi / 6, math.pi / 6):
                head.lineTo(roi.x2 - length * math.cos(angle + turn), roi.y2 - length * math.sin(angle + turn))
            head.closeSubpath()
            painter.fillPath(head, QBrush(stroke))
    elif kind == roifile.ROI_TYPE.POINT:
        # Each point is a filled dot centred on its pixel, at least 3 pixels across.
        size = max(3.0, line_width)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QBrush(stroke))
        for x, y in roi.coordinates():
            painter.drawEllipse(QPointF(x + 0.5, y + 0.5), size / 2, size / 2)
    elif kind in CLOSED or kind in OPEN or kind == roifile.ROI_TYPE.OVAL:
        # Draw a line through the points. An oval with points is an ellipse that Fiji stores as its outline.
        points = roi.coordinates()
        if len(points) == 0:
            return
        path = QPainterPath(QPointF(*points[0]))
        for x, y in points[1:]:
            path.lineTo(x, y)
        closed = kind not in OPEN
        if closed:
            path.closeSubpath()
        finish(path, closed)


def rectangle(roi):
    """Return the box of a rectangle, an oval or a text overlay `roi`, in pixels of the image. The box holds fractions
    of a pixel when Fiji saved them."""
    if roi.subpixelrect:
        return QRectF(roi.xd, roi.yd, roi.widthd, roi.heightd)
    return QRectF(roi.left, roi.top, roi.right - roi.left, roi.bottom - roi.top)


def composite_path(roi):
    """Return the outline of the overlay `roi` that is made of several pieces, and whether the outline is closed.

    Fiji stores such an outline as the steps of a Java path. Each step is a step number followed by its points, and the
    points are measured from the top left corner of the box of the overlay. A move starts a new piece, a line or a
    curve continues it, and a close joins it back to its start.
    """
    steps = roi.multi_coordinates.tolist()
    path = QPainterPath()
    closed = False
    n = 0

    # Return the point whose x lies at place i of the steps, moved to its place in the image.
    def point(i):
        return QPointF(steps[i] + roi.left, steps[i + 1] + roi.top)

    # Walk through the steps. Each step type is followed by a known number of coordinates.
    while n < len(steps):
        step = int(steps[n])
        if step == MOVE:
            path.moveTo(point(n + 1))
            n += 3
        elif step == LINE:
            path.lineTo(point(n + 1))
            n += 3
        elif step == QUAD:
            path.quadTo(point(n + 1), point(n + 3))
            n += 5
        elif step == CUBIC:
            path.cubicTo(point(n + 1), point(n + 3), point(n + 5))
            n += 7
        elif step == CLOSE:
            path.closeSubpath()
            closed = True
            n += 1
        else:
            raise ValueError(f"Unknown step {step} in the outline of an overlay")
    return path, closed


def draw_text(painter, roi, text_colour, background):
    """Draw the text overlay `roi` the way Fiji draws it, in the colour `text_colour`.

    Each line sits below the one before it, starting at the top of the box, and lies at the left, the centre or the
    right of the box. A `background` colour fills the box first, and None leaves the image visible behind the text.
    """
    # Choose the font. Fiji gives the size in pixels, with bit 1 of the style for bold and bit 2 for italic.
    font = QFont(FONTS.get(roi.text_name.lower(), roi.text_name))
    font.setPixelSize(max(1, roi.text_size))
    font.setBold(bool(roi.text_style & 1))
    font.setItalic(bool(roi.text_style & 2))
    metrics = QFontMetricsF(font)
    ascent, descent = metrics.ascent(), metrics.descent()
    # Split the text into lines. Fiji ends the text of a time stamp with a line break, which adds no visible line.
    lines = roi.text.split("\n")
    while len(lines) > 1 and lines[-1] == "":
        lines.pop()

    box = rectangle(roi)
    # Turn the text about the top left corner of the box. Fiji measures the angle anticlockwise as the image is seen,
    # and Qt turns clockwise for a positive angle because y grows downwards in the image.
    painter.translate(box.x(), box.y())
    if roi.text_angle:
        painter.rotate(-roi.text_angle)
    if background is not None:
        painter.fillRect(QRectF(0, 0, box.width(), box.height()), background)
    painter.setFont(font)
    painter.setPen(text_colour)
    # Fiji makes the box as tall as its lines in Java's font measurements, which differ from Qt's. Each line is
    # therefore centred in its share of the height of the box. Without a box height the lines follow one another at
    # the line height of the font.
    slot = box.height() / len(lines) if box.height() > 0 else metrics.height()
    # Place each line at the left, the centre or the right of the box, as its justification asks.
    for i, text in enumerate(lines):
        line_width = metrics.horizontalAdvance(text)
        x = {1: (box.width() - line_width) / 2, 2: box.width() - line_width}.get(roi.text_justification, 0.0)
        painter.drawText(QPointF(x, i * slot + (slot + ascent - descent) / 2), text)
