#
# DeepLabCut Toolbox (deeplabcut.org)
# © A. & M.W. Mathis Labs
# https://github.com/DeepLabCut/DeepLabCut
#
# Please see AUTHORS for contributors.
# https://github.com/DeepLabCut/DeepLabCut/blob/master/AUTHORS
#
# Licensed under GNU Lesser General Public License v3.0
#
"""Log panel: what DeepLabCut logs during a GUI session, by level, opened from a bell in the status bar."""

from __future__ import annotations

import logging
import re
import threading
from collections import deque
from pathlib import Path

from qtpy import QtCore, QtGui, QtWidgets
from qtpy.QtCore import Qt

from deeplabcut.core.debug import DLC_LOGGER_NAME, collect_debug_sections, format_debug_sections
from deeplabcut.gui.gui_assets import pixmap_from_resource

LOG_LINE_CAP = 1000
WARNING_LINE_CAP = 500
ERROR_LINE_CAP = 200

WARNING_COLOR = "#f0a030"
ERROR_COLOR = "#d32f2f"
NEUTRAL_COLOR = "#6b7785"
LOG_STRIP_COLOR = "#455364"

# Section strips params
STRIP_WIDTH = 4
STRIP_GAP = 2

# Also caps how long a line waits while the GUI thread is free
REFRESH_INTERVAL_MS = 250


class _LineFormatter(logging.Formatter):
    """``HH:MM:SS logger  message``, the logger named relative to ``deeplabcut``."""

    def __init__(self):
        super().__init__("%(asctime)s %(short_name)s  %(message)s", datefmt="%H:%M:%S")

    def format(self, record: logging.LogRecord) -> str:
        name = record.name
        prefix = f"{DLC_LOGGER_NAME}."
        record.short_name = name[len(prefix) :] if name.startswith(prefix) else name
        return super().format(record)


class _Pending:
    """Lines logged at one level since the panel last refreshed."""

    def __init__(self, cap: int):
        self.lines: deque[str] = deque(maxlen=cap)
        self.count = 0


class _BufferingLogHandler(logging.Handler):
    """Buffer formatted lines per level, bounded by each pane's cap; no Qt.

    Called from any thread. No matter how long the GUI thread remains busy
    (e.g. a worker blocking during training, which is something we should really fix eventually),
    memory stays bounded and the panel takes the backlog in one ``take()``.
    """

    def __init__(self, caps: dict[int, int]):
        """
        Args:
            caps: Line cap per section, keyed by the lowest level the section shows. A record goes to the
                section with the highest such level not above its own.
        """
        super().__init__(min(caps))
        self.setFormatter(_LineFormatter())
        self._caps = caps
        self._thresholds = sorted(caps, reverse=True)
        self._lock = threading.Lock()
        self._pending = {level: _Pending(cap) for level, cap in caps.items()}

    def emit(self, record: logging.LogRecord) -> None:
        try:
            line = self.format(record)
            pending = self._pending[next(t for t in self._thresholds if record.levelno >= t)]
            with self._lock:
                pending.lines.append(line)
                pending.count += 1
        except Exception:
            self.handleError(record)

    def take(self) -> dict[str, _Pending]:
        """Return the pending lines per level, and start new buffers."""
        with self._lock:
            taken = self._pending
            self._pending = {level: _Pending(cap) for level, cap in self._caps.items()}
        return taken


def to_github_markdown(title: str, text: str, *, environment: str | None = None) -> str:
    """Return ``text`` as a fenced block under ``title``, ready to paste into a GitHub issue.

    The home directory is replaced by ``~``, for privacy.

    Args:
        title: Heading, e.g. the pane's name.
        text: The lines, as shown.
        environment: Markdown placed in a collapsed ``Environment`` section; omitted when ``None``.
    """
    home = Path.home()
    for form in {str(home), home.as_posix()}:
        text = text.replace(form, "~")
    longest_run = max((len(run) for run in re.findall(r"`+", text)), default=0)
    fence = "`" * max(3, longest_run + 1)
    parts = [f"### {title}", f"{fence}text", text, fence]
    if environment:
        parts += ["", "<details><summary>Environment</summary>", "", environment, "", "</details>"]
    return "\n".join(parts) + "\n"


def environment_markdown() -> str:
    """The runtime, library versions and external tools, as listed by the debug report."""
    return format_debug_sections(collect_debug_sections(), heading="####").rstrip()


_HEADER_RADIUS = 8
# How far the count pill reaches under the title, so it reads as tucked behind it
_PILL_OVERLAP = 10


def _log_font() -> QtGui.QFont:
    """A modern monospace font where installed, else the system's fixed-width one."""
    font = QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.FixedFont)
    font.setFamilies(["Cascadia Mono", "Consolas", "Menlo", "DejaVu Sans Mono", font.family()])
    font.setPointSizeF(font.pointSizeF() - 1)
    return font


class _TitleWithCount(QtWidgets.QWidget):
    """A section's title button with its count pill tucked behind the title's right edge.

    Placed by hand: a layout cannot overlap widgets. The title is raised above the pill and has an opaque
    background, so the pill's overlapping part is hidden.
    """

    def __init__(self, title: QtWidgets.QToolButton, pill: QtWidgets.QLabel, parent: QtWidgets.QWidget):
        super().__init__(parent)
        self.title, self.pill = title, pill
        title.setParent(self)
        pill.setParent(self)
        title.raise_()
        self.setSizePolicy(QtWidgets.QSizePolicy.Fixed, QtWidgets.QSizePolicy.Fixed)

    def sizeHint(self) -> QtCore.QSize:
        title = self.title.sizeHint()
        width = title.width()
        if not self.pill.isHidden():
            width += self.pill.sizeHint().width() - _PILL_OVERLAP
        return QtCore.QSize(width, title.height())

    def relayout(self) -> None:
        """Place the title and pill again, e.g. after either's text changed."""
        title = self.title.sizeHint()
        self.title.setGeometry(0, 0, title.width(), title.height())
        self.pill.setGeometry(title.width() - _PILL_OVERLAP, 0, self.pill.sizeHint().width(), title.height())
        self.updateGeometry()

    def resizeEvent(self, event: QtGui.QResizeEvent) -> None:
        super().resizeEvent(event)
        self.relayout()


class LogSection(QtWidgets.QWidget):
    """Scoped log category, with a line cap and a copy menu.

    The count is shown in a pill once non-zero: of the ``accent`` color, matching the bell's dot, or neutral without
    one. The panel draws a strip along the section's left edge, in ``strip_color``.

    Attributes:
        min_level: The lowest level the section shows; higher levels may belong to another section.
        accent: The section's color, e.g. ``ERROR_COLOR``; ``None`` for a neutral pill.
        strip_color: The accent, or ``LOG_STRIP_COLOR`` without one.
    """

    expanded_toggled = QtCore.Signal(bool)

    def __init__(
        self,
        title: str,
        min_level: int,
        line_cap: int,
        *,
        accent: str | None = None,
        parent: QtWidgets.QWidget | None = None,
    ):
        super().__init__(parent)
        self.title = title
        self.min_level = min_level
        self.accent = accent
        self.strip_color = accent or LOG_STRIP_COLOR
        self.count = 0

        self.header = QtWidgets.QToolButton(self)
        self.header.setCheckable(True)
        self.header.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.header.setStyleSheet(
            "QToolButton { border: none; font-weight: bold; text-align: left;"
            f" background-color: palette(button); border-radius: {_HEADER_RADIUS}px; padding: 1px 6px; }}"
        )
        self.header.toggled.connect(self.set_expanded)

        # Every section counts in a pill; neutral without an accent
        self.pill = QtWidgets.QLabel(self)
        self.pill.setStyleSheet(
            f"QLabel {{ background-color: {accent or NEUTRAL_COLOR}; color: white; font-weight: bold;"
            f" border-radius: {_HEADER_RADIUS}px; padding: 0px 8px 0px {8 + _PILL_OVERLAP}px; }}"
        )
        self.pill.hide()
        self.title_row = _TitleWithCount(self.header, self.pill, self)

        self.text = QtWidgets.QPlainTextEdit(self)
        self.text.setReadOnly(True)
        self.text.setLineWrapMode(QtWidgets.QPlainTextEdit.NoWrap)
        self.text.setMaximumBlockCount(line_cap)
        self.text.setFrameShape(QtWidgets.QFrame.NoFrame)
        self.text.setStyleSheet("QPlainTextEdit { border: none; background: transparent; }")
        self.text.setFont(_log_font())
        self.text.setPlaceholderText(f"No {title.lower()} yet")
        self.text.setContextMenuPolicy(Qt.CustomContextMenu)
        self.text.customContextMenuRequested.connect(self._show_menu)

        header_row = QtWidgets.QHBoxLayout()
        header_row.setContentsMargins(0, 0, 0, 0)
        header_row.addWidget(self.title_row)
        header_row.addStretch()

        column = QtWidgets.QVBoxLayout()
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(4)
        column.addLayout(header_row)
        column.addWidget(self.text)

        # The left margin leaves room for the strip the panel draws
        layout = QtWidgets.QHBoxLayout(self)
        layout.setContentsMargins(STRIP_WIDTH + 6, 0, 0, 0)
        layout.addLayout(column)

        self.set_expanded(False)

    @property
    def expanded(self) -> bool:
        return self.header.isChecked()

    def set_expanded(self, expanded: bool) -> None:
        if self.header.isChecked() != expanded:
            self.header.setChecked(expanded)  # re-enters through ``toggled``
            return
        self.text.setVisible(expanded)
        self.header.setArrowType(Qt.DownArrow if expanded else Qt.RightArrow)
        self._update_header()
        self.expanded_toggled.emit(expanded)

    def add_lines(self, lines: list[str], count: int) -> None:
        """Show a batch of lines in one update.

        Args:
            lines: The newest lines of the batch, at most the line cap.
            count: How many lines the batch had; more than ``len(lines)`` when older ones were dropped.
        """
        if not count:
            return
        self.count += count
        if count >= self.text.maximumBlockCount():
            # Every line shown would be new: replace instead of appending and trimming
            self.text.setPlainText("\n".join(lines))
            self.text.moveCursor(QtGui.QTextCursor.End)
        else:
            self.text.appendPlainText("\n".join(lines))
        self._update_header()

    def selected_or_all_text(self) -> str:
        """The selected text, or every line when nothing is selected."""
        cursor = self.text.textCursor()
        if cursor.hasSelection():
            # Line breaks come back as U+2029, as documented: https://doc.qt.io/qt-6/qtextcursor.html#selectedText
            return cursor.selectedText().replace(chr(0x2029), "\n")
        return self.text.toPlainText()

    def copy(self) -> None:
        QtWidgets.QApplication.clipboard().setText(self.selected_or_all_text())

    def copy_as_github_markdown(self) -> None:
        markdown = to_github_markdown(self.title, self.selected_or_all_text(), environment=environment_markdown())
        QtWidgets.QApplication.clipboard().setText(markdown)

    def _show_menu(self, position: QtCore.QPoint) -> None:
        menu = QtWidgets.QMenu(self)
        menu.addAction("Copy", self.copy)
        menu.addAction("Copy as GitHub Markdown", self.copy_as_github_markdown)
        for action in menu.actions():
            action.setEnabled(not self.text.document().isEmpty())
        menu.exec(self.text.mapToGlobal(position))

    def _update_header(self) -> None:
        self.header.setText(self.title)
        self.pill.setText(str(self.count))
        self.pill.setVisible(self.count > 0)
        self.title_row.relayout()


class LogPanel(QtWidgets.QWidget):
    """Log, Warnings and Errors sections fed by the ``deeplabcut`` logger while the panel exists.

    Records are buffered by a handler and taken every ``REFRESH_INTERVAL_MS`` by a timer.
    One update per section so that bursts of records, or a backlog built while the GUI thread was blocked,
    only cost one bounded refresh.
    Log stays collapsed until opened; Warnings and Errors expand on their first line.
    """

    counts_changed = QtCore.Signal(int, int)  # warnings, errors

    def __init__(self, parent: QtWidgets.QWidget | None = None):
        super().__init__(parent)
        self.log = LogSection("Log", logging.INFO, LOG_LINE_CAP, parent=self)
        self.warnings = LogSection("Warnings", logging.WARNING, WARNING_LINE_CAP, accent=WARNING_COLOR, parent=self)
        self.errors = LogSection("Errors", logging.ERROR, ERROR_LINE_CAP, accent=ERROR_COLOR, parent=self)

        self._layout = QtWidgets.QVBoxLayout(self)
        self._layout.setContentsMargins(6, 6, 6, 6)
        self._layout.setSpacing(10)
        for section in self.sections:
            self._layout.addWidget(section)
            section.expanded_toggled.connect(self._redistribute)
            section.installEventFilter(self)  # strips follow the sections' geometry
        self._layout.addStretch()
        self._redistribute()

        self._handler = _BufferingLogHandler({s.min_level: s.text.maximumBlockCount() for s in self.sections})
        logging.getLogger(DLC_LOGGER_NAME).addHandler(self._handler)

        self._timer = QtCore.QTimer(self)
        self._timer.setInterval(REFRESH_INTERVAL_MS)
        self._timer.timeout.connect(self.refresh)
        self._timer.start()

    @property
    def sections(self) -> tuple[LogSection, LogSection, LogSection]:
        return self.log, self.warnings, self.errors

    def detach(self) -> None:
        """Stop receiving records; safe to call more than once."""
        self._timer.stop()
        logging.getLogger(DLC_LOGGER_NAME).removeHandler(self._handler)

    @QtCore.Slot()
    def refresh(self) -> None:
        """Show the lines buffered since the last refresh."""
        pending = self._handler.take()
        for section in self.sections:
            batch = pending[section.min_level]
            was_empty = section.count == 0
            section.add_lines(list(batch.lines), batch.count)
            if section is not self.log and was_empty and section.count:
                section.set_expanded(True)
        if pending[self.warnings.min_level].count or pending[self.errors.min_level].count:
            self.counts_changed.emit(self.warnings.count, self.errors.count)

    def _redistribute(self, *_) -> None:
        # Expanded sections share the height; collapsed ones keep to their header
        any_expanded = False
        for index, section in enumerate(self.sections):
            self._layout.setStretch(index, 1 if section.expanded else 0)
            any_expanded |= section.expanded
        self._layout.setStretch(len(self.sections), 0 if any_expanded else 1)

    def strip_paths(self) -> list[tuple[str, QtGui.QPainterPath]]:
        """Each section's strip and its color, from the panel's top edge to its bottom edge.

        A strip runs to the next section's top, ending in a concave notch; the next strip's convex cap nests in it,
        ``STRIP_GAP`` lower. The first strip starts flat at the top edge and the last ends flat at the bottom edge.
        """
        paths = []
        sections = self.sections
        for index, section in enumerate(sections):
            first, last = index == 0, index == len(sections) - 1
            x = section.x()
            top = 0 if first else section.y() + STRIP_GAP
            bottom = self.height() if last else sections[index + 1].y()
            paths.append((section.strip_color, _strip_path(x, top, bottom, cap=not first, notch=not last)))
        return paths

    def paintEvent(self, event: QtGui.QPaintEvent) -> None:
        super().paintEvent(event)
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing)
        painter.setPen(Qt.NoPen)
        for color, path in self.strip_paths():
            painter.setBrush(QtGui.QColor(color))
            painter.drawPath(path)
        painter.end()

    def eventFilter(self, watched: QtCore.QObject, event: QtCore.QEvent) -> bool:
        if event.type() in (QtCore.QEvent.Move, QtCore.QEvent.Resize):
            self.update()
        return super().eventFilter(watched, event)


def _strip_path(x: float, top: float, bottom: float, *, cap: bool, notch: bool) -> QtGui.QPainterPath:
    """A ``STRIP_WIDTH`` strip: a convex half-circle above ``top`` if ``cap``, a concave one into ``bottom`` if
    ``notch``, flat ends otherwise."""
    width = STRIP_WIDTH
    radius = width / 2
    path = QtGui.QPainterPath()
    path.moveTo(x, top)
    if cap:
        path.arcTo(QtCore.QRectF(x, top - radius, width, width), 180, -180)
    else:
        path.lineTo(x + width, top)
    path.lineTo(x + width, bottom)
    if notch:
        path.arcTo(QtCore.QRectF(x, bottom - radius, width, width), 0, 180)
    else:
        path.lineTo(x, bottom)
    path.closeSubpath()
    return path


class LogBellIcon(QtGui.QAction):
    """Toolbar action with a bell icon and a dot counting the session's warnings and errors.

    The dot is drawn into the icon: orange for warnings only, red once there is an error. Being an action, it
    survives ``QToolBar.clear()`` like the other toolbar actions.
    """

    def __init__(self, icon_name: str = "bell_white.svg", parent: QtCore.QObject | None = None):
        """
        Args:
            icon_name: The bell's file in ``assets/icons``; the main window sets it from its theme
                (``ThemedIcon.BELL``).
            parent: The owner, e.g. the main window.
        """
        super().__init__("Log", parent)
        self.warnings = 0
        self.errors = 0
        self.set_bell(icon_name)

    def set_bell(self, icon_name: str) -> None:
        """Use another bell file, e.g. on a theme change; keeps the dot."""
        self._bell = pixmap_from_resource("icons", icon_name)
        self._render()

    @property
    def total(self) -> int:
        return self.warnings + self.errors

    @property
    def dot_color(self) -> str | None:
        """The dot's color; ``None`` when there is nothing to count."""
        if self.errors:
            return ERROR_COLOR
        return WARNING_COLOR if self.warnings else None

    @QtCore.Slot(int, int)
    def set_counts(self, warnings: int, errors: int) -> None:
        self.warnings, self.errors = warnings, errors
        self._render()

    def _render(self) -> None:
        self.setToolTip(f"Log: {self.warnings} warning(s), {self.errors} error(s) this session")
        color = self.dot_color
        if color is None:
            self.setIcon(QtGui.QIcon(self._bell))
            return
        pixmap = self._bell.copy()
        text = str(self.total) if self.total < 100 else "99+"
        painter = QtGui.QPainter(pixmap)
        painter.setRenderHint(QtGui.QPainter.Antialiasing)
        font = painter.font()
        font.setPixelSize(pixmap.height() * 3 // 8)
        font.setBold(True)
        painter.setFont(font)
        height = pixmap.height() // 2
        width = max(height, painter.fontMetrics().horizontalAdvance(text) + height // 2)
        dot = QtCore.QRectF(pixmap.width() - width, 0, width, height)
        painter.setPen(Qt.NoPen)
        painter.setBrush(QtGui.QColor(color))
        painter.drawRoundedRect(dot, height / 2, height / 2)
        painter.setPen(QtGui.QColor("white"))
        painter.drawText(dot, Qt.AlignCenter, text)
        painter.end()
        self.setIcon(QtGui.QIcon(pixmap))


def add_log_panel(window: QtWidgets.QMainWindow) -> tuple[LogPanel, LogBellIcon]:
    """Add the log panel, hidden, at the bottom of ``window``, and the bell action that toggles it.

    The caller places the action, e.g. in its toolbar.
    """
    panel = LogPanel()
    dock = QtWidgets.QDockWidget("Log", window)
    dock.setObjectName("Log panel")
    dock.setWidget(panel)
    window.addDockWidget(Qt.BottomDockWidgetArea, dock)
    dock.hide()

    bell = LogBellIcon(parent=window)
    bell.triggered.connect(dock.toggleViewAction().trigger)
    panel.counts_changed.connect(bell.set_counts)
    return panel, bell
