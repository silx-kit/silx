# /*##########################################################################
#
# Copyright (c) 2026 European Synchrotron Radiation Facility
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.
#
# ###########################################################################*/

"""Tests for OpenGLWidget"""

import pytest

from silx.gui import qt
from silx.gui._glutils import OpenGLWidget


class _MouseMoveLogger(OpenGLWidget):
    """OpenGLWidget logging the position of mouse move events"""

    def __init__(self):
        super().__init__()
        self.resize(100, 100)
        self.setMouseTracking(True)
        self.positions = []

    def mouseMoveEvent(self, event):
        self.positions.append(qt.getMouseEventPosition(event))


@pytest.mark.usefixtures("use_opengl")
def test_mouse_position(qWidgetFactory):
    """Mouse events reach the widget at their sub-pixel position"""
    if qt.BINDING == "PyQt5":
        pytest.skip("Qt5 mouse event positions are integers")
    widget = qWidgetFactory(_MouseMoveLogger)
    # The event must land on the inner OpenGL widget, which Qt forwarded rounded
    inner = widget.layout().itemAt(0).widget()
    assert inner.geometry().contains(10, 20)

    # Let Qt pick the receiver as for an event from the window system
    window = widget.windowHandle()
    position = qt.QPointF(10.5, 20.25)
    event = qt.QMouseEvent(
        qt.QEvent.MouseMove,
        position,
        window.mapToGlobal(position),
        qt.Qt.NoButton,
        qt.Qt.NoButton,
        qt.Qt.NoModifier,
    )
    widget.positions.clear()
    qt.QApplication.sendEvent(window, event)

    assert widget.positions == [(10.5, 20.25)]
