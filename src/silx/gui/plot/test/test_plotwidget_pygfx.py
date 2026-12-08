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
"""Tests of the PlotWidget pygfx backend"""

__authors__ = ["S. Kim"]
__license__ = "MIT"


import numpy
import pytest

from silx.gui import qt
from silx.gui.qt.inspect import isValid
from silx.gui.plot import PlotWidget
from silx.gui.utils.image import convertQImageToArray

from .utils import RED, imagePixels, renderPlot, rgbImage

pytestmark = pytest.mark.usefixtures("use_pygfx")


@pytest.mark.parametrize("presentMethod", ["screen", "bitmap"])
def testPygfxGrab(qWidgetFactory, monkeypatch, presentMethod):
    """Grabbing the widget gets the rendered plot"""
    from silx.gui.plot.backends.BackendPygfx import BackendPygfx

    monkeypatch.setattr(BackendPygfx, "PRESENT_METHOD", presentMethod)
    plot = qWidgetFactory(PlotWidget, backend="pygfx")
    plot.addImage(rgbImage(RED))
    plot.setLimits(0, 10, 0, 10)

    image = convertQImageToArray(plot.grab().toImage())[..., :3]
    ratio = image.shape[0] / plot.height()
    x, y = plot.dataToPixel(5, 5)
    assert tuple(image[int(y * ratio), int(x * ratio)]) == RED


def testPygfxPanBackReusesObjects(qWidgetFactory, monkeypatch):
    """Panning back and forth draws the views again without creating objects"""
    import pygfx

    plot = qWidgetFactory(PlotWidget, backend="pygfx")
    plot.setLimits(0, 10, 0, 10)
    first = renderPlot(plot)[0].copy()
    plot.pan("right", 0.1)  # The tick label 0 leaves the view
    renderPlot(plot)
    plot.pan("left", 0.1)
    renderPlot(plot)

    created = []
    init = pygfx.WorldObject.__init__

    def countedInit(self, *args, **kwargs):
        created.append(type(self).__name__)
        init(self, *args, **kwargs)

    monkeypatch.setattr(pygfx.WorldObject, "__init__", countedInit)
    for _ in range(2):
        plot.pan("right", 0.1)
        renderPlot(plot)
        plot.pan("left", 0.1)
        image = renderPlot(plot)[0]
    assert created == []
    assert numpy.array_equal(image, first)


def _inkCrop(coverage):
    """coverage cropped to its pixels with ink"""
    rows, columns = numpy.nonzero(coverage > 0.1)
    return coverage[rows.min() : rows.max() + 1, columns.min() : columns.max() + 1]


def _titleCoverage(plot: PlotWidget, text: str) -> numpy.ndarray:
    """Set the plot title and return its cropped ink coverage"""
    plot.setGraphTitle(text)
    image, ratio = renderPlot(plot)
    top = imagePixels(plot.getPlotBoundsInPixels(), ratio)[1] - 2  # Above the frame
    width = image.shape[1]
    value = image[:top, width // 4 : 3 * width // 4].min(axis=2) / 255
    return _inkCrop(1 - value)


@pytest.mark.usefixtures("use_opengl")
@pytest.mark.parametrize("text", ["HHHH", "\u22121.5", r"$2\theta^2$"])
def testPygfxTextRaster(qWidgetFactory, text):
    """The title is the OpenGL backend raster of the text, pixel for pixel"""
    coverage = _titleCoverage(qWidgetFactory(PlotWidget, backend="pygfx"), text)
    glCoverage = _titleCoverage(qWidgetFactory(PlotWidget, backend="gl"), text)
    assert coverage.shape == glCoverage.shape
    assert numpy.allclose(coverage, glCoverage, atol=0.02)


def testPygfxCanvasClosedWithWidget(qapp, qapp_utils):
    """Deleting the plot closes its canvas, which stops its draw scheduling"""
    plot = PlotWidget(backend="pygfx")
    plot.show()
    qapp_utils.qWaitForWindowExposed(plot)
    widget = plot.getWidgetHandle()
    assert not widget.get_closed()

    plot.setAttribute(qt.Qt.WA_DeleteOnClose)
    plot.close()
    plot = None
    qapp_utils.qWait(100)
    assert not isValid(widget)
    assert widget.get_closed()


@pytest.mark.usefixtures("use_opengl")
def testPygfxCanvasClosedAfterOpenGLPlot(qapp_utils):
    """pygfx plots shown after an OpenGL plot are deleted again and again"""
    for _ in range(3):
        plots = PlotWidget(backend="gl"), PlotWidget(backend="pygfx")
        for plot in plots:
            plot.setAttribute(qt.Qt.WA_DeleteOnClose)
            plot.show()
            qapp_utils.qWaitForWindowExposed(plot)
            qapp_utils.qWait(100)
        widget = plots[1].getWidgetHandle()
        for plot in plots:
            plot.close()
        plots = plot = None
        qapp_utils.qWait(100)
        assert not isValid(widget)
        assert widget.get_closed()
