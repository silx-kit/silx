"""Test of the colormap dialog scale to cursor shortcut"""

import gc

import numpy

from silx.gui import qt
from silx.gui.data._ColormapScaleFromCursorShortcut import (
    ColormapScaleFromCursorShortcut,
)
from silx.gui.dialog.ColormapDialog import ColormapDialog
from silx.gui.plot import Plot2D


def testShortcutTargetsItsPlot(qWidgetFactory, qapp_utils):
    """With a shared dialog, the shortcut targets its own plot"""
    dialog = ColormapDialog()
    action = dialog.getScaleToCursorAction()
    for _ in range(2):
        plot = qWidgetFactory(Plot2D)
        ColormapScaleFromCursorShortcut(plot)  # No reference kept, as in silx view
        gc.collect()
        # Set the dialog after the shortcut to check it is retrieved when used
        plot.getColormapAction().setColormapDialog(dialog)
        plot.addImage(numpy.random.random((10, 10)))
        widget = plot.getWidgetHandle()
        widget.activateWindow()
        widget.setFocus(qt.Qt.OtherFocusReason)
        qapp_utils.qWait()

        qapp_utils.keyClick(widget, qt.Qt.Key_W)
        assert action.isChecked()
        assert dialog._getItem() is plot.getActiveImage()
        qapp_utils.keyClick(widget, qt.Qt.Key_W)
        assert not action.isChecked()
    dialog.deleteLater()
