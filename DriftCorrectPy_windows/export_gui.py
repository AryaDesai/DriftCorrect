"""The Export window. It writes MP4 movies of an OME-TIFF or ND2 file, such as the input of the alignment or its
output. Each setting shows an explanation when the pointer rests on it.

The window runs export_movies.py as a worker.
"""

import sys
from pathlib import Path

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout, QHBoxLayout, QLabel, QMainWindow, QMessageBox,
    QPushButton, QSlider, QSpinBox, QVBoxLayout, QWidget,
)

from common_gui import WorkerPanel, line_edit, path_row, run_in_background
from imagej_metadata import is_transmitted
from useful_functions import FrameSource, time_step

# Each setting shows its explanation when the pointer rests on it.
HELP = {
    "movie": "The TIFF, OME-TIFF or ND2 file to export. The movies are saved next to it. Each channel is shown in the colour and display range that the file stores, from Fiji or from the microscope. The overlays that Fiji saved, such as scale bars and time stamps, are drawn.",
    "channel": "All channels writes one movie for each channel. Composite writes one movie with the ticked channels in their colours, added together as in the composite view of Fiji. A single channel writes one movie.",
    "composite": "The channels that the composite shows. Their names are added to the name of the movie, such as _composite_GFP_RFP.",
    "view": "Maximum projection shows the brightest value along z at each pixel. One slice shows a single slice, counted from 1, which is the way to see z correction.",
    "marks": "Draws the time in minutes at the top left and a scale bar at the bottom right of every frame, in white.",
    "bar": "The length of the scale bar in µm. Its label shows the same length.",
    "pixel_size": "The size of one pixel in µm, which sets the length of the scale bar. Leave it empty to use the size that the file stores, which shows in gray. Files without one need it typed in.",
    "step": "The time between two frames in seconds. The time stamp shows the time in minutes. Leave it empty to use the time that shows in gray. That is the time the file stores, or the time measured from the frame times when the file stores 0. Files with neither need it typed in.",
    "compare": "A second OME-TIFF or ND2 file shown to the right of the first one, such as the unaligned movie next to the aligned one. Each side keeps its own size and brightness. Leave this empty for a movie of one file.",
    "fps": "The playback speed in frames per second. Each timepoint is one frame.",
    "contrast": "This applies to channels without a display range saved in the file. Whole movie sets the brightness once from timepoints spread over the movie, and a cell then keeps its brightness from frame to frame. Each frame sets the brightness of every frame on its own, which shows dim frames better and can flicker.",
    "codec": "HEVC gives files about half the size of H.264 at the same quality. H.264 plays in more programs, such as older versions of PowerPoint and some web tools.",
    "quality": "From 1 to 100. Higher values keep more detail and give larger files. The default is 65.",
    "convert": "Choose a movie in any common format, such as an AVI from Fiji, and save it as an MP4 next to it with the codec and quality set above. A movie that is already an MP4 is saved with _converted added to its name.",
}

# The Convert dialog lists common movie files first and can show every file.
CONVERT_FILTER = "Movies (*.avi *.mp4 *.mov *.m4v *.mkv *.wmv *.mpg *.mpeg *.webm);;All files (*)"

# The file dialogs show ND2 and TIFF files first.
MOVIE_FILTER = "ND2 or TIFF (*.nd2 *.tif *.tiff);;All files (*)"


def file_row(field, caption):
    """Return a file field and its Browse… button as one widget, so that the form can show or hide them together."""
    row = QWidget()
    layout = path_row(field, "file", caption, MOVIE_FILTER)
    layout.setContentsMargins(0, 0, 0, 0)
    row.setLayout(layout)
    return row


class ExportWindow(QMainWindow):
    """The window shows every setting at once. Export starts export_movies.py as a worker with these settings."""

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Export movies")
        self.setMinimumSize(640, 560)

        # These rows choose the movie, the channel and the view. The slice row shows only when one slice is chosen.
        self.movie_edit = line_edit("Select an OME-TIFF or ND2 file")
        self.movie_edit.editingFinished.connect(self._movie_changed)
        self.movie_edit.textChanged.connect(lambda: self._update())
        movie_row = file_row(self.movie_edit, "Select movie")
        for child in movie_row.findChildren(QPushButton):
            child.clicked.connect(self._movie_changed)
        # Each channel entry holds the channel index. The first two entries hold None for every channel and
        # "composite" for one composite movie.
        self.channel_combo = QComboBox()
        self.channel_combo.addItem("All channels", None)
        self.channel_combo.addItem("Composite", "composite")
        self.channel_combo.currentIndexChanged.connect(lambda: self._update())
        # This row holds a checkbox for each channel of the movie and shows only while Composite is chosen.
        self.composite_boxes = []
        self.composite_layout = QHBoxLayout()
        self.composite_layout.setContentsMargins(0, 0, 0, 0)
        self.composite_layout.addStretch()
        self.composite_row = QWidget()
        self.composite_row.setLayout(self.composite_layout)
        self.view_combo = QComboBox()
        self.view_combo.addItem("Maximum projection", "max")
        self.view_combo.addItem("One slice", "slice")
        self.view_combo.currentIndexChanged.connect(lambda: self._update())
        self.slice_spin = QSpinBox()
        self.slice_spin.setRange(1, 10000)
        self.slice_count = QLabel("")
        self.slice_count.setStyleSheet("color: gray;")
        slice_layout = QHBoxLayout()
        slice_layout.setContentsMargins(0, 0, 0, 0)
        slice_layout.addWidget(self.slice_spin)
        slice_layout.addWidget(self.slice_count)
        slice_layout.addStretch()
        self.slice_row = QWidget()
        self.slice_row.setLayout(slice_layout)
        # These rows turn on the time stamp and the scale bar and set them. The rows below the checkbox show only while
        # it is ticked. An empty pixel size or time step uses the value of the file, which shows in gray.
        self.marks_check = QCheckBox("Time and scale bar")
        self.marks_check.toggled.connect(lambda: self._update())
        self.bar_spin = QDoubleSpinBox()
        self.bar_spin.setRange(0.01, 100000.0)
        self.bar_spin.setDecimals(2)
        self.bar_spin.setValue(20.0)
        self.bar_spin.setSuffix(" µm")
        self.pixel_edit = line_edit("not stored")
        self.step_edit = line_edit("not stored")
        # These rows choose the movie to compare and how the movie is played and encoded.
        self.compare_edit = line_edit("Optional second movie shown on the right")
        compare_row = file_row(self.compare_edit, "Select a movie to compare")
        self.fps_spin = QDoubleSpinBox()
        self.fps_spin.setRange(0.01, 1000.0)
        self.fps_spin.setDecimals(2)
        self.fps_spin.setValue(2.0)
        self.fps_spin.setSuffix(" fps")
        self.contrast_combo = QComboBox()
        self.contrast_combo.addItem("Whole movie", "movie")
        self.contrast_combo.addItem("Each frame", "frame")
        self.codec_combo = QComboBox()
        self.codec_combo.addItem("HEVC", "hevc")
        self.codec_combo.addItem("H.264", "h264")
        self.quality_slider = QSlider(Qt.Orientation.Horizontal)
        self.quality_slider.setRange(1, 100)
        self.quality_slider.setValue(65)
        quality_label = QLabel("65")
        quality_label.setMinimumWidth(30)
        self.quality_slider.valueChanged.connect(lambda value: quality_label.setText(str(value)))
        quality_layout = QHBoxLayout()
        quality_layout.setContentsMargins(0, 0, 0, 0)
        quality_layout.addWidget(self.quality_slider, 1)
        quality_layout.addWidget(quality_label)
        quality_row = QWidget()
        quality_row.setLayout(quality_layout)

        # Every row and its label show the explanation of the setting when the pointer rests on them.
        self.form = QFormLayout()
        for label, widget, key in (("Movie:", movie_row, "movie"), ("Channel:", self.channel_combo, "channel"),
                                   ("Composite of:", self.composite_row, "composite"),
                                   ("View:", self.view_combo, "view"), ("Slice:", self.slice_row, "view"),
                                   ("", self.marks_check, "marks"), ("Scale bar:", self.bar_spin, "bar"),
                                   ("Pixel size (µm):", self.pixel_edit, "pixel_size"),
                                   ("Time step (s):", self.step_edit, "step"),
                                   ("Compare with:", compare_row, "compare"), ("Speed:", self.fps_spin, "fps"),
                                   ("Contrast:", self.contrast_combo, "contrast"), ("Codec:", self.codec_combo, "codec"),
                                   ("Quality:", quality_row, "quality")):
            name = QLabel(label)
            for item in [name, widget] + widget.findChildren(QWidget):
                item.setToolTip(HELP[key])
            self.form.addRow(name, widget)
        self.settings = QWidget()
        self.settings.setLayout(self.form)

        # The buttons sit above the log of the worker.
        self.run_button = QPushButton("Export")
        self.run_button.clicked.connect(self._run)
        self.convert_button = QPushButton("Convert…")
        self.convert_button.setToolTip(HELP["convert"])
        self.convert_button.clicked.connect(self._convert)
        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.setEnabled(False)
        self.panel = WorkerPanel()
        self.panel.on_finished = self._finished
        self.cancel_button.clicked.connect(self.panel.cancel)
        buttons = QHBoxLayout()
        buttons.addStretch()
        buttons.addWidget(self.cancel_button)
        buttons.addWidget(self.convert_button)
        buttons.addWidget(self.run_button)
        layout = QVBoxLayout()
        layout.addWidget(self.settings)
        layout.addLayout(buttons)
        layout.addWidget(self.panel, 1)
        container = QWidget()
        container.setLayout(layout)
        self.setCentralWidget(container)
        self._update()

    def _update(self):
        """Show the slice row only for one slice and the checkboxes only for a composite, and allow Export once a movie
        is chosen and no export runs."""
        one_slice = self.view_combo.currentData() == "slice"
        self.form.setRowVisible(self.slice_row, one_slice)
        composite = self.channel_combo.currentData() == "composite"
        self.form.setRowVisible(self.composite_row, composite and bool(self.composite_boxes))
        for row in (self.bar_spin, self.pixel_edit, self.step_edit):
            self.form.setRowVisible(row, self.marks_check.isChecked())
        has_movie = bool(self.movie_edit.text().strip())
        self.run_button.setEnabled(has_movie and not self.panel.running)
        self.convert_button.setEnabled(not self.panel.running)

    def _movie_changed(self):
        """List the channels and count the slices of the selected movie."""
        path = Path(self.movie_edit.text().strip()).expanduser()
        if not path.is_file():
            return

        def read():
            try:
                source = FrameSource(path)
                names, depth = list(source.channel_names[:source.C]), source.Z
                size = source.vox.x
                step = time_step(source.period_s, source.times())
                source.close()
                return path, names, depth, size, step
            except Exception:
                return path, [], 0, None, None

        run_in_background(read, self._movie_ready, self)

    def _movie_ready(self, result):
        """Fill in the channels, the number of slices, and the pixel size and time step of the file, unless the user
        chose another movie meanwhile."""
        path, names, depth, size, step = result
        if path != Path(self.movie_edit.text().strip()).expanduser():
            return
        # Show the values of the file in gray in the empty fields.
        self.pixel_edit.setPlaceholderText(f"{size:.4g}" if size is not None else "not stored")
        self.step_edit.setPlaceholderText(f"{step:.4g}" if step is not None else "not stored")
        self.channel_combo.clear()
        self.channel_combo.addItem("All channels", None)
        self.channel_combo.addItem("Composite", "composite")
        for index, name in enumerate(names):
            self.channel_combo.addItem(name, index)
        # Replace the checkboxes with one for each channel of the new movie. Every channel starts ticked except
        # transmitted light, such as brightfield, which would cover the other channels. A movie of only transmitted
        # light keeps all of them ticked. The stretch stays last and keeps the boxes at the left.
        for box in self.composite_boxes:
            box.deleteLater()
        self.composite_boxes = []
        only_transmitted = all(is_transmitted(name) for name in names)
        for name in names:
            box = QCheckBox(name)
            box.setChecked(only_transmitted or not is_transmitted(name))
            box.setToolTip(HELP["composite"])
            self.composite_layout.insertWidget(len(self.composite_boxes), box)
            self.composite_boxes.append(box)
        self._update()
        if depth:
            self.slice_spin.setMaximum(depth)
            self.slice_count.setText(f"of {depth}")

    def _run(self):
        """Check the files and start the worker with the settings of the window."""
        movie = Path(self.movie_edit.text().strip()).expanduser()
        if not movie.is_file():
            QMessageBox.warning(self, "Invalid movie", "Select an existing OME-TIFF or ND2 file.")
            return
        args = [str(movie.resolve())]
        compare = self.compare_edit.text().strip()
        if compare:
            compare_path = Path(compare).expanduser()
            if not compare_path.is_file():
                QMessageBox.warning(self, "Invalid movie to compare",
                                    "Select an existing OME-TIFF or ND2 file, or leave the field empty.")
                return
            args += ["--compare", str(compare_path.resolve())]
        channel = self.channel_combo.currentData()
        if channel == "composite":
            args += ["--composite"]
            # The composite gets the ticked channels by index. When the channels of the movie could not be read, it
            # shows every channel.
            if self.composite_boxes:
                ticked = [str(i) for i, box in enumerate(self.composite_boxes) if box.isChecked()]
                if not ticked:
                    QMessageBox.warning(self, "No channels", "Tick at least one channel for the composite.")
                    return
                args += ["--composite-channels", ",".join(ticked)]
        elif channel is not None:
            args += ["--channel", str(channel)]
        if self.view_combo.currentData() == "slice":
            args += ["--slice", str(self.slice_spin.value())]
        # Pass the scale bar, and the pixel size and time step that were typed in. An empty field uses the file.
        if self.marks_check.isChecked():
            args += ["--scale-bar", str(self.bar_spin.value())]
            for option, field, label in (("--pixel-size", self.pixel_edit, "pixel size"),
                                         ("--frame-interval", self.step_edit, "time step")):
                text = field.text().strip()
                if not text:
                    continue
                # Accept only a plain positive number, such as 0.22 or 5.
                if not text.replace(".", "", 1).isdigit() or not float(text) > 0:
                    QMessageBox.warning(self, f"Invalid {label}",
                                        "Type a positive number, or leave the field empty to use the file's value.")
                    return
                args += [option, text]
        args += ["--fps", str(self.fps_spin.value()), "--contrast", self.contrast_combo.currentData(),
                 "--codec", self.codec_combo.currentData(), "--quality", str(self.quality_slider.value())]
        self._start(args, "Exporting…")

    def _convert(self):
        """Ask for a movie and convert it to an MP4 next to it with the codec and quality set in the window."""
        # Stop when the dialog is closed without a choice.
        path, _ = QFileDialog.getOpenFileName(self, "Select a movie to convert", "", CONVERT_FILTER)
        if not path:
            return
        self._start([str(Path(path).resolve()), "--convert", "--codec", self.codec_combo.currentData(),
                     "--quality", str(self.quality_slider.value())], "Converting…")

    def _start(self, args, running_text):
        """Lock the settings and buttons and start the export worker with the arguments `args`. The status line shows
        `running_text` while the worker runs."""
        self.settings.setEnabled(False)
        self.run_button.setEnabled(False)
        self.convert_button.setEnabled(False)
        self.cancel_button.setEnabled(True)
        self.panel.start("export-worker", args, running_text)

    def _finished(self, ok):
        """Unlock the settings when the worker stops."""
        self.settings.setEnabled(True)
        self.cancel_button.setEnabled(False)
        self._update()

    def closeEvent(self, event):
        event.accept() if self.panel.confirm_close(self) else event.ignore()


def main():
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    window = ExportWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
