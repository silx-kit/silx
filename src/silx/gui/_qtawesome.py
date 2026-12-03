import weakref

import qtawesome

from . import qt
from .qt import inspect as qtinspect


class _PaletteColor:
    """Use palette from widget (or application for QAction) for icon colors"""

    def __init__(self, parent: qt.QWidget | qt.QAction) -> None:
        self._parent_ref = weakref.ref(parent)

    @property
    def parent_widget(self):
        # API needed by qtawesome
        return self._parent_ref()

    def setup(self, icon_painter, painter: qt.QPainter, rect: qt.QRect) -> None:
        parent = self._parent_ref()
        if parent is None or not qtinspect.isValid(parent):
            return

        if isinstance(parent, qt.QWidget):
            palette = parent.palette()
        else:
            palette = qt.QApplication.instance().palette()

        color = palette.color(
            qt.QPalette.Active if parent.isEnabled() else qt.QPalette.Disabled,
            qt.QPalette.Text,
        )
        painter.setPen(color)


def icon(*names, parent: qt.QWidget | qt.QAction, **kwargs) -> qt.QIcon:
    """Wrapper over qtawesome.icon to use palette color as icon color.

    This enables qtawesome icons to follow the application color scheme.

    Can be removed when this issue is fixed:
    https://github.com/spyder-ide/qtawesome/issues/306
    """
    if "animation" in kwargs:
        raise NotImplementedError("'animation' argument is not supported")
    icon = qtawesome.icon(*names, animation=_PaletteColor(parent), **kwargs)
    # _PaletteColor instance is used as cache key: prevent the cache to ever grow
    qtawesome.reset_cache()
    return icon
