"""Tests for the silx.gui._qtawesome.icon wrapper"""

import gc

from silx.gui import qt
from silx.gui import _qtawesome
from silx.gui.qt import inspect as qtinspect


def test_icon_follows_palette_change(qWidgetFactory):
    """Test that the icon color follows changes of the widget's palette"""
    widget = qWidgetFactory(qt.QPushButton, "Test")
    palette = widget.palette()
    palette.setColor(qt.QPalette.Active, qt.QPalette.Text, qt.QColor("red"))
    palette.setColor(qt.QPalette.Disabled, qt.QPalette.Text, qt.QColor("green"))
    widget.setPalette(palette)

    icon = _qtawesome.icon("fa5s.square", parent=widget)
    widget.setIcon(icon)

    centerColor = icon.pixmap(32, 32).toImage().pixelColor(16, 16)
    assert centerColor == qt.QColor("red")

    widget.setEnabled(False)
    centerColor = icon.pixmap(32, 32).toImage().pixelColor(16, 16)
    assert centerColor == qt.QColor("green")

    palette.setColor(qt.QPalette.Active, qt.QPalette.Text, qt.QColor("blue"))
    palette.setColor(qt.QPalette.Disabled, qt.QPalette.Text, qt.QColor("yellow"))
    widget.setPalette(palette)

    widget.setEnabled(True)
    centerColor = icon.pixmap(32, 32).toImage().pixelColor(16, 16)
    assert centerColor == qt.QColor("blue")

    widget.setEnabled(False)
    centerColor = icon.pixmap(32, 32).toImage().pixelColor(16, 16)
    assert centerColor == qt.QColor("yellow")


def test_icon_action_parent(qapp):
    """Test that QApplication palette is used when parent is a QAction"""
    action = qt.QAction("Test")
    icon = _qtawesome.icon("fa5s.square", parent=action)

    expected = qapp.palette().color(qt.QPalette.Active, qt.QPalette.Text)
    centerColor = icon.pixmap(32, 32).toImage().pixelColor(16, 16)
    assert centerColor == expected

    action.setEnabled(False)
    expected = qapp.palette().color(qt.QPalette.Disabled, qt.QPalette.Text)
    centerColor = icon.pixmap(32, 32).toImage().pixelColor(16, 16)
    assert centerColor == expected


def test_icon_parent_deleted(qapp):
    """Test that the icon can still be rendered once its parent is deleted"""
    action = qt.QAction("Test")
    icon = _qtawesome.icon("fa5s.square", parent=action)
    del action
    gc.collect()

    assert not icon.pixmap(32, 32).toImage().isNull()


def test_icon_parent_cpp_deleted(qapp):
    """Test that the icon renders once the parent C++ object is deleted

    The parent Python wrapper is kept alive.
    """
    widget = qt.QWidget()
    button = qt.QPushButton(widget)
    icon = _qtawesome.icon("fa5s.square", parent=button)

    widget.deleteLater()
    qapp.sendPostedEvents(None, qt.QEvent.DeferredDelete)
    assert not qtinspect.isValid(button)

    assert not icon.pixmap(32, 32).toImage().isNull()
