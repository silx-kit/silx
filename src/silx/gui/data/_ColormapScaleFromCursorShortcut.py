"""Keyboard shortcut toggling the colormap dialog "Cursor" mode"""

from .. import qt
from ..plot import PlotWindow


class ColormapScaleFromCursorShortcut(qt.QShortcut):
    """W keyboard shortcut toggling the colormap dialog "Cursor" mode of a plot.

    The shortcut is active when the plot or one of its children has the
    keyboard focus.

    :param plot: The plot on which to add the shortcut, it is the shortcut's parent.
        It must be a :class:`PlotWindow` to provide its colormap action.
    """

    def __init__(self, plot: PlotWindow):
        super().__init__(qt.QKeySequence(qt.Qt.Key_W), plot)
        self.setContext(qt.Qt.WidgetWithChildrenShortcut)
        self.activated.connect(self._activated)

    def _activated(self):
        colormapAction = self.parent().getColormapAction()
        # The dialog is retrieved here since it can be set after the shortcut is added
        action = colormapAction.getColormapDialog().getScaleToCursorAction()
        if not action.isChecked():
            # The dialog can be shared with other plots: target this one
            colormapAction._updateColormap()
        action.trigger()
