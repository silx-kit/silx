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
"""Tests of the PlotWidget behavior with the OpenGL and pygfx backends"""

__authors__ = ["S. Kim"]
__license__ = "MIT"


import math

import numpy
import pytest

from silx.gui import qt
from silx.gui.plot import PlotWidget
from silx.gui.plot.items.axis import TickMode
from silx.gui.colors import Colormap

from .utils import BLUE, RED, imagePixels, renderPlot, rgbImage

_BACKENDS = pytest.mark.parametrize("plotWidget", ("gl", "pygfx"), indirect=True)


@pytest.fixture
def plotWidget(plotWidget):
    """The plot widget at 640x480, whatever the size of the screen"""
    plotWidget.resize(640, 480)
    return plotWidget


@_BACKENDS
@pytest.mark.parametrize(
    "zFirst,zSecond,expected",
    [(0, 0, BLUE), (5, 0, RED)],
)
def testItemOrder(plotWidget, zFirst, zSecond, expected):
    """Higher z is painted on top, then the item added last"""
    plotWidget.addImage(rgbImage(RED), legend="first", z=zFirst)
    plotWidget.addImage(rgbImage(BLUE), legend="second", z=zSecond)
    plotWidget.setLimits(0, 10, 0, 10)

    image, ratio = renderPlot(plotWidget)
    x, y = plotWidget.dataToPixel(5, 5)
    assert tuple(image[int(y * ratio), int(x * ratio)]) == expected


@_BACKENDS
@pytest.mark.parametrize(
    "first,second,expected", [("red", "blue", RED), ("blue", "red", BLUE)]
)
def testPointMarkerOrder(plotWidget, first, second, expected):
    """Point markers are painted in their order, those of the same style too"""
    for index, color in enumerate((first, second, first)):
        marker = plotWidget.addMarker(5, 5, legend=str(index), color=color, symbol="s")
        marker.setSymbolSize(20)
    plotWidget.setLimits(0, 10, 0, 10)

    image, ratio = renderPlot(plotWidget)
    x, y = plotWidget.dataToPixel(5, 5)
    assert tuple(image[int(y * ratio), int(x * ratio)]) == expected


@_BACKENDS
def testCurveAddedAfterImage(plotWidget):
    plotWidget.addImage(rgbImage(BLUE), legend="image")
    plotWidget.addCurve((0, 10), (5, 5), legend="curve", color="red", linewidth=5, z=0)
    plotWidget.setLimits(0, 10, 0, 10)

    image, ratio = renderPlot(plotWidget)
    x, y = plotWidget.dataToPixel(5, 5)
    assert tuple(image[int(y * ratio), int(x * ratio)]) == RED


@_BACKENDS
@pytest.mark.parametrize(
    "rgba",
    [
        numpy.array((0.5, 0.0, 1.0, 1.0), dtype=numpy.float16),
        numpy.array((32768, 0, 65535, 65535), dtype=numpy.uint16),
    ],
)
def testRgbaImageDtype(plotWidget, rgba):
    """RGBA images of any floating or uint16 dtype span the full color range"""
    plotWidget.addImage(numpy.tile(rgba, (10, 10, 1)))
    plotWidget.setLimits(0, 10, 0, 10)

    image, ratio = renderPlot(plotWidget)
    x, y = plotWidget.dataToPixel(5, 5)
    red, green, blue = image[int(y * ratio), int(x * ratio)].astype(int)
    assert abs(red - 128) <= 1 and green == 0 and blue == 255


@_BACKENDS
def testBackgroundColor(plotWidget):
    """The background color fills the widget around the plot area"""
    plotWidget.setBackgroundColor("red")
    image, _ = renderPlot(plotWidget)
    assert tuple(image[1, 1]) == RED


@_BACKENDS
def testPlotAreaLayers(plotWidget):
    """Grid and data background are under items, markers are over them"""
    plotWidget.setGraphGrid("both")
    plotWidget.setDataBackgroundColor("yellow")
    plotWidget.addImage(rgbImage(BLUE), legend="image")
    marker = plotWidget.addYMarker(2, legend="marker", color="red")
    marker.setLineWidth(5)
    plotWidget.setLimits(0, 10, 0, 10)

    image, ratio = renderPlot(plotWidget)
    x, y = plotWidget.dataToPixel(5, 2)
    assert tuple(image[int(y * ratio), int(x * ratio)]) == RED

    # Center of the plot area: crosses grid lines, away from ticks and marker
    left, top, width, height = (v * ratio for v in plotWidget.getPlotBoundsInPixels())
    center = image[
        int(top + height * 0.3) : int(top + height * 0.7),
        int(left + width * 0.3) : int(left + width * 0.7),
    ]
    assert numpy.all(center == BLUE)


@_BACKENDS
@pytest.mark.parametrize("scale,inverted", [("linear", True), ("log", False)])
def testOverlayShapePosition(plotWidget, scale, inverted):
    plotWidget.setDataBackgroundColor("yellow")
    plotWidget.getXAxis().setScale(scale)
    plotWidget.getYAxis().setScale(scale)
    plotWidget.getYAxis().setInverted(inverted)
    plotWidget.addShape(
        (10, 40),
        (10, 40),
        legend="overlay",
        shape="rectangle",
        color="blue",
        fill=True,
        overlay=True,
    )
    plotWidget.setLimits(1, 100, 1, 100)

    image, ratio = renderPlot(plotWidget)
    for (x, y), inside in (((20, 20), True), ((20, 70), False), ((70, 20), False)):
        px, py = plotWidget.dataToPixel(x, y)
        px, py = int(px * ratio), int(py * ratio)
        # Wide enough to hold a line of the 20 pixels hatch
        area = image[py - 10 : py + 11, px - 10 : px + 11]
        isYellow = numpy.all(area == (255, 255, 0))
        assert isYellow != inside, (x, y)


@_BACKENDS
@pytest.mark.parametrize("inverted", [False, True])
def testRightAxisCurve(plotWidget, inverted):
    """A curve on the right Y axis uses its limits and shows that axis"""
    plotWidget.getYAxis().setInverted(inverted)
    plotWidget.addCurve(
        (0, 10), (80, 80), legend="curve", color="red", linewidth=5, yaxis="right"
    )
    plotWidget.setLimits(0, 10, 0, 10, 0, 100)

    image, ratio = renderPlot(plotWidget)
    assert plotWidget.getYAxis(axis="right").isVisible()
    x, y = plotWidget.dataToPixel(5, 80, axis="right")
    assert tuple(image[int(y * ratio), int(x * ratio)]) == RED


@_BACKENDS
def testImagePixelExact(plotWidget):
    """An image at one texel per pixel is drawn texel for texel, not smoothed"""
    left, top, width, height = plotWidget.getPlotBoundsInPixels()
    checkerboard = numpy.indices((height, width)).sum(axis=0) % 2 * 255
    plotWidget.addImage(
        checkerboard.astype(numpy.uint8),
        colormap=Colormap("gray", vmin=0, vmax=255),
    )
    plotWidget.setLimits(0, width, 0, height)

    image, ratio = renderPlot(plotWidget)
    x0, y0 = imagePixels((left + 1, top + 1), ratio)
    x1, y1 = imagePixels((left + width - 1, top + height - 1), ratio)
    area = image[y0:y1, x0:x1]
    assert numpy.all((area == 0) | (area == 255))


@_BACKENDS
def testLogAxesMarkers(plotWidget):
    """Markers are drawn and picked at their data position on log axes"""
    plotWidget.getXAxis().setScale("log")
    plotWidget.getYAxis().setScale("log")
    plotWidget.addYMarker(500, legend="hline", color="red").setLineWidth(5)
    plotWidget.addXMarker(500, legend="vline", color="red").setLineWidth(5)
    plotWidget.addMarker(
        200,
        300,
        legend="point",
        color="red",
        symbol="o",
        draggable=True,
        constraint=lambda x, y: (x, 200),
    )
    plotWidget.setLimits(1, 1000, 1, 1000)

    image, ratio = renderPlot(plotWidget)
    for name, (x, y) in (
        ("hline", (5, 500)),
        ("vline", (500, 5)),
        ("point", (200, 200)),
    ):
        px, py = plotWidget.dataToPixel(x, y)
        assert tuple(image[int(py * ratio), int(px * ratio)]) == RED, name
        assert [r.getItem().getName() for r in plotWidget.pickItems(px, py)] == [name]


@_BACKENDS
def testLogAxesCurvePick(plotWidget):
    plotWidget.getXAxis().setScale("log")
    plotWidget.getYAxis().setScale("log")
    plotWidget.addCurve((10, 100), (10, 100), legend="curve", symbol="o", linestyle=" ")
    plotWidget.setLimits(1, 1000, 1, 1000)
    renderPlot(plotWidget)

    px, py = plotWidget.dataToPixel(100, 100)
    results = [
        (r.getItem().getName(), list(r.getIndices()))
        for r in plotWidget.pickItems(px, py)
    ]
    assert results == [("curve", [1])]


@_BACKENDS
@pytest.mark.parametrize(
    "linestyle,position,expected",
    # Between the points, on the second segment, or on no line
    [("-", (75, 50), [[1]]), ("-", (25, 25), []), (" ", (75, 50), [])],
)
def testCurveSegmentPick(plotWidget, linestyle, position, expected):
    """A line is picked between its points by the index of the segment start"""
    plotWidget.addCurve((0, 50, 100), (0, 100, 0), symbol="o", linestyle=linestyle)
    plotWidget.setLimits(0, 100, 0, 100)
    renderPlot(plotWidget)

    px, py = plotWidget.dataToPixel(*position)
    assert [list(r.getIndices()) for r in plotWidget.pickItems(px, py)] == expected


@_BACKENDS
@pytest.mark.parametrize(
    "symbol,linestyle,expected", [("", "-", [[0]]), ("o", " ", [[0]]), ("", " ", [])]
)
def testOnePointCurvePick(plotWidget, symbol, linestyle, expected):
    """A one-point curve is picked at its point if it has a symbol or a line style"""
    plotWidget.addCurve((50,), (50,), symbol=symbol, linestyle=linestyle)
    plotWidget.setLimits(0, 100, 0, 100)
    renderPlot(plotWidget)

    px, py = plotWidget.dataToPixel(50, 50)
    assert [list(r.getIndices()) for r in plotWidget.pickItems(px, py)] == expected


@_BACKENDS
@pytest.mark.parametrize(
    "symbol,linestyle,size,expected",
    [("o", " ", 20, [[0]]), ("", "-", 20, [[0]]), ("", "-", 1, [])],
)
def testCurvePickSize(plotWidget, symbol, linestyle, size, expected):
    """The pick area covers the symbols and the line width"""
    curve = plotWidget.addCurve(
        (25, 75), (50, 50), symbol=symbol, linestyle=linestyle, linewidth=size
    )
    curve.setSymbolSize(size)
    plotWidget.setLimits(0, 100, 0, 100)
    renderPlot(plotWidget)

    px, py = plotWidget.dataToPixel(25, 50)
    assert [
        list(r.getIndices()) for r in plotWidget.pickItems(px + 6, py + 6)
    ] == expected


@_BACKENDS
def testMarkerLabelBox(plotWidget):
    """A marker label is the raster of its font in its padded background box"""
    from silx.gui.utils.matplotlib import rasterMathText

    plotWidget.setLimits(0, 100, 0, 100)
    font = qt.QFont("DejaVu Sans", 20)
    marker = plotWidget.addXMarker(50, text="Label", color="black")
    marker.setFont(font)
    marker.setBackgroundColor("red")
    image, ratio = renderPlot(plotWidget)

    x, y = (value + 3 for value in imagePixels(plotWidget.dataToPixel(50, 100), ratio))
    dpi = plotWidget.getWidgetHandle().getDotsPerInch()
    raster, _ = rasterMathText("Label", font, dpi)
    padding = int(4 * ratio)
    height, width = (size + 2 * padding for size in raster.shape)
    rows, columns = numpy.nonzero(numpy.all(image == RED, axis=2))
    assert (rows.min(), columns.min()) == (y, x)
    assert (rows.max() + 1 - y, columns.max() + 1 - x) == (height, width)


@_BACKENDS
@pytest.mark.parametrize("inverted", [False, True])
def testPointMarkerLabelPosition(plotWidget, inverted):
    """A point marker label is below its right, above it with the Y axis inverted"""
    plotWidget.setLimits(0, 100, 0, 100)
    plotWidget.getYAxis().setInverted(inverted)
    marker = plotWidget.addMarker(50, 50, text="Label", color="black", symbol="o")
    marker.setBackgroundColor("red")
    image, ratio = renderPlot(plotWidget)

    px, py = imagePixels(plotWidget.dataToPixel(50, 50), ratio)
    rows, columns = numpy.nonzero(numpy.all(image == RED, axis=2))
    assert columns.min() == px + 3
    if inverted:
        assert rows.max() + 1 == py - 3
    else:
        assert rows.min() == py + 3


@_BACKENDS
@pytest.mark.parametrize("kind", ["curve", "marker"])
@pytest.mark.parametrize(
    "symbol,reaches",
    [
        # Whether the ink goes beyond 2 pixels left, right, up, down of the center
        ("_", (True, True, False, False)),
        ("|", (False, False, True, True)),
        ("tickleft", (True, False, False, False)),
        ("tickright", (False, True, False, False)),
        ("tickup", (False, False, True, False)),
        ("tickdown", (False, False, False, True)),
        ("♥", (True, True, True, True)),
        ("", None),
    ],
)
def testSymbolShape(plotWidget, kind, symbol, reaches):
    """Each symbol draws its shape, no symbol draws nothing"""
    plotWidget.setLimits(0, 100, 0, 100)
    if kind == "curve":
        item = plotWidget.addCurve(
            (50,), (50,), color="red", symbol=symbol, linestyle=" "
        )
    else:
        item = plotWidget.addMarker(50, 50, color="red", symbol=symbol)
    item.setSymbolSize(20)
    image, ratio = renderPlot(plotWidget)

    rows, columns = numpy.nonzero((image[..., 0] > 128) & (image[..., 1] < 128))
    if reaches is None:
        assert len(rows) == 0
        return
    x, y = imagePixels(plotWidget.dataToPixel(50, 50), ratio)
    distances = (x - columns.min(), columns.max() - x, y - rows.min(), rows.max() - y)
    assert tuple(d > 2 for d in distances) == reaches
    if symbol == "♥":  # Notch between the lobes
        assert x not in columns[rows == rows.min()]


@_BACKENDS
@pytest.mark.parametrize(
    "symbol,tip",
    [
        ("caretleft", "left"),
        ("caretright", "right"),
        ("caretup", "top"),
        ("caretdown", "bottom"),
    ],
)
def testCaretDirection(plotWidget, symbol, tip):
    """A caret narrows toward the side it points to"""
    plotWidget.setLimits(0, 100, 0, 100)
    plotWidget.addMarker(50, 50, color="red", symbol=symbol).setSymbolSize(20)
    image, _ = renderPlot(plotWidget)

    ink = (image[..., 0] > 128) & (image[..., 1] < 128)
    profile = ink.sum(axis=0 if tip in ("left", "right") else 1)
    profile = profile[profile > 0]
    if tip in ("right", "bottom"):
        profile = profile[::-1]
    assert profile[0] < profile[-1]


@_BACKENDS
@pytest.mark.parametrize("kind", ["curve", "marker"])
@pytest.mark.parametrize("symbol,points", [("s", 20), ("o", 20), (".", 11)])
def testSymbolSize(plotWidget, monkeypatch, kind, symbol, points):
    """Symbol size is in points at the current DPI"""
    widget = plotWidget.getWidgetHandle()
    monkeypatch.setattr(
        widget, "getDotsPerInch", lambda: 144.0 * widget.devicePixelRatioF()
    )
    plotWidget.setLimits(0, 100, 0, 100)
    if kind == "curve":
        item = plotWidget.addCurve(
            (50,), (50,), color="red", symbol=symbol, linestyle=" "
        )
    else:
        item = plotWidget.addMarker(50, 50, color="red", symbol=symbol)
    item.setSymbolSize(20)
    image, ratio = renderPlot(plotWidget)

    columns = numpy.nonzero(image[..., 0].astype(int) - image[..., 1] > 10)[1]
    width = columns.max() - columns.min() + 1
    assert abs(width - points * 2 * ratio) <= 1


@_BACKENDS
@pytest.mark.parametrize(
    "kind,points",
    [
        ("curve", 3),
        ("curve", 0.1),
        ("errorbar", 1),
        ("shape", 3),
        ("shape", 0.1),
        ("overlay", 1),
        ("marker", 3),
        ("marker", 0.1),
    ],
)
def testLineWidth(request, plotWidget, monkeypatch, kind, points):
    """Line widths are in points, and at least 1 device pixel"""
    if points != 1 and request.node.callspec.params["plotWidget"] == "gl":
        request.applymarker(
            pytest.mark.xfail(reason="OpenGL line widths are limited by the driver")
        )
    widget = plotWidget.getWidgetHandle()
    monkeypatch.setattr(
        widget, "getDotsPerInch", lambda: 306.0 * widget.devicePixelRatioF()
    )
    plotWidget.setLimits(0, 100, 0, 100)
    if kind == "curve":
        plotWidget.addCurve(
            (10, 90), (50, 50), color="red", linewidth=points, resetzoom=False
        )
    elif kind == "errorbar":
        plotWidget.addCurve(
            (50,), (50,), xerror=20, color="red", linestyle=" ", resetzoom=False
        )
    elif kind in ("shape", "overlay"):
        plotWidget.addShape(
            (10, 90),
            (50, 50),
            shape="polylines",
            color="red",
            overlay=kind == "overlay",
            linewidth=points,
        )
    else:
        plotWidget.addYMarker(50, color="red").setLineWidth(points)
    image, ratio = renderPlot(plotWidget)

    x = imagePixels(plotWidget.dataToPixel(45, 50), ratio)[0]
    _, top, _, height = imagePixels(plotWidget.getPlotBoundsInPixels(), ratio)
    # Red over white, inside the frame and off the ticks
    coverage = 1 - image[top + 1 : top + height - 1, x, 1] / 255
    width = max(points * 4.25 * ratio, 1)
    assert abs(coverage.sum() - width) <= 0.5


@_BACKENDS
def testCrosshair(qapp, plotWidget):
    """The crosshair covers the pixel under the mouse"""
    plotWidget.setLimits(0, 1, 0, 1)
    plotWidget.setGraphCursor(True, color="red", linewidth=1)
    pos = qt.QPointF(*(int(v) for v in plotWidget.dataToPixel(0.3, 0.3)))
    event = qt.QMouseEvent(
        qt.QEvent.MouseMove, pos, pos, qt.Qt.NoButton, qt.Qt.NoButton, qt.Qt.NoModifier
    )
    qapp.sendEvent(plotWidget.getWidgetHandle(), event)
    image, ratio = renderPlot(plotWidget)

    x, y = imagePixels((pos.x(), pos.y()), ratio)
    isRed = image[..., 0].astype(int) - image[..., 1] > 100
    assert numpy.nonzero(isRed[y + 10])[0].tolist() == [x]
    assert numpy.nonzero(isRed[:, x + 10])[0].tolist() == [y]


@_BACKENDS
@pytest.mark.parametrize("grid", [False, True])
def testFrameLineWidth(plotWidget, grid):
    """Frame and grid lines are 1 device pixel wide"""
    plotWidget.setLimits(0, 99, 0, 99)
    plotWidget.setGraphGrid(grid)
    image, ratio = renderPlot(plotWidget)

    x, y = imagePixels(plotWidget.dataToPixel(40, 45), ratio)
    if not grid:  # Left border, on the pixel left of the plot area
        x = imagePixels(plotWidget.dataToPixel(0, 45), ratio)[0] - 1
    columns = numpy.nonzero(image[y, x - 5 : x + 5].min(axis=1) < 250)[0] + x - 5
    assert len(columns) == 1 and abs(columns[0] - x) <= 1, columns


@_BACKENDS
def testGridWithoutAxes(plotWidget):
    """The grid is drawn with the axes hidden"""
    plotWidget.setLimits(0, 99, 0, 99)
    plotWidget.setGraphGrid(True)
    plotWidget.setAxesDisplayed(False)
    image, ratio = renderPlot(plotWidget)

    x, y = imagePixels(plotWidget.dataToPixel(40, 45), ratio)
    assert image[y, x - 5 : x + 5].min() < 250


@pytest.mark.parametrize(
    "backend",
    [
        pytest.param(
            "gl",
            marks=pytest.mark.xfail(
                strict=True, reason="OpenGL has no context before the widget is shown"
            ),
        ),
        "pygfx",
    ],
)
def testSaveGraphHidden(request, qapp, tmp_path, backend):
    """saveGraph renders a plot that is not shown"""
    request.getfixturevalue("use_opengl" if backend == "gl" else "use_pygfx")
    plot = PlotWidget(backend=backend)
    plot.setAttribute(qt.Qt.WA_DeleteOnClose)
    try:
        plot.resize(200, 100)
        plot.addCurve((0, 1), (0, 1), color="red", linewidth=4)
        filename = str(tmp_path / "plot.png")
        assert plot.saveGraph(filename)
    finally:
        plot.close()
        qapp.processEvents()

    image = qt.QImage(filename, "png").convertToFormat(qt.QImage.Format_RGB32)
    red = [
        image.pixelColor(x, y) == qt.QColor("red")
        for x in range(image.width())
        for y in range(image.height())
    ]
    assert any(red)


@_BACKENDS
def testTimeSeriesTickDensity(plotWidget, monkeypatch):
    """Time series have 1 tick per inch"""
    widget = plotWidget.getWidgetHandle()
    monkeypatch.setattr(
        widget, "getDotsPerInch", lambda: 101.6 * widget.devicePixelRatioF()
    )
    plotWidget.getXAxis().setTickMode(TickMode.TIME_SERIES)
    plotWidget.getXAxis().setTimeZone("UTC")
    plotWidget.getXAxis().setLimits(0, 48 * 3600)
    image, ratio = renderPlot(plotWidget)

    left, top, width, height = imagePixels(plotWidget.getPlotBoundsInPixels(), ratio)
    assert round(width / ratio / 101.6) == 5
    row = image[top + height - round(3 * ratio), left + 1 : left + width - 1]
    columns = numpy.flatnonzero(row.max(axis=1) < 128) + left + 1
    hours = {
        round(plotWidget.pixelToData(c / ratio, top / ratio)[0] / 3600) for c in columns
    }
    assert sorted(hours) == [12, 24, 36]


def _renderLineRow(plot: PlotWidget, kind: str, linestyle):
    """Middle row and width in device pixels of a 4 points wide horizontal line"""
    plot.setLimits(0, 1, 0, 1)
    if kind == "curve":
        plot.addCurve(
            (0, 1), (0.5, 0.5), linestyle=linestyle, linewidth=4, resetzoom=False
        )
    elif kind == "shape":
        plot.addShape(
            (0, 1),
            (0.5, 0.5),
            shape="polylines",
            fill=False,
            linestyle=linestyle,
            linewidth=4,
        )
    else:
        marker = plot.addYMarker(0.5)
        marker.setLineStyle(linestyle)
        marker.setLineWidth(4)
    image, ratio = renderPlot(plot)

    left, y = imagePixels(plot.dataToPixel(0, 0.5), ratio)
    right = imagePixels(plot.dataToPixel(1, 0.5), ratio)[0]
    row = image[y, left:right].min(axis=1)
    return row, 4 / 72 * plot.getWidgetHandle().getDotsPerInch()


@_BACKENDS
@pytest.mark.parametrize("kind", ["curve", "gapcolor", "shape"])
def testLineEnds(plotWidget, kind):
    """Lines end at most half their width beyond their points"""
    if kind == "shape":
        plotWidget.addShape(
            (0.2, 0.8), (0.5, 0.5), shape="polylines", color="black", linewidth=8
        )
    else:
        plotWidget.addCurve((0.2, 0.8), (0.5, 0.5), color="black", linewidth=8)
        if kind == "gapcolor":
            plotWidget.getCurve().setLineStyle("--")
            plotWidget.getCurve().setLineGapColor("black")
    plotWidget.setLimits(0, 1, 0, 1)
    image, ratio = renderPlot(plotWidget)
    image = image.max(axis=2)

    left, row = imagePixels(plotWidget.dataToPixel(0.2, 0.5), ratio)
    right = imagePixels(plotWidget.dataToPixel(0.8, 0.5), ratio)[0]
    cap = math.ceil(4 / 72 * plotWidget.getWidgetHandle().getDotsPerInch())
    assert image[row, left + 2] < 128 and image[row, right - 2] < 128
    assert image[row, left - cap - 2] > 250 and image[row, right + cap + 2] > 250


@_BACKENDS
def testErrorBarEnds(plotWidget, monkeypatch):
    """Error bars end at most half their width beyond their points"""
    widget = plotWidget.getWidgetHandle()
    monkeypatch.setattr(
        widget, "getDotsPerInch", lambda: 288.0 * widget.devicePixelRatioF()
    )
    plotWidget.addCurve(
        (50,), (50,), xerror=20, color="black", linestyle=" ", resetzoom=False
    )
    plotWidget.setLimits(0, 100, 0, 100)
    image, ratio = renderPlot(plotWidget)
    image = image.max(axis=2)

    left, row = imagePixels(plotWidget.dataToPixel(30, 50), ratio)
    right = imagePixels(plotWidget.dataToPixel(70, 50), ratio)[0]
    cap = math.ceil(0.5 / 72 * widget.getDotsPerInch())
    assert image[row, left + 2] < 128 and image[row, right - 2] < 128
    assert image[row, left - cap - 2] > 250 and image[row, right + cap + 2] > 250


@_BACKENDS
@pytest.mark.parametrize("kind", ["curve", "shape", "marker"])
def testDashLength(plotWidget, kind):
    """Dash lengths scale with the line width"""
    row, width = _renderLineRow(plotWidget, kind, (0, (2, 2)))
    runs = numpy.diff(numpy.flatnonzero(numpy.diff(row < 128)))
    # Dashes and gaps twice the line width
    assert numpy.abs(runs - 2 * width).max() <= 1.5


@_BACKENDS
@pytest.mark.parametrize("kind", ["curve", "shape", "marker"])
def testDashOffset(plotWidget, kind):
    """The dash offset moves the pattern back along the line"""
    row, width = _renderLineRow(plotWidget, kind, (0, (2, 2)))
    plotWidget.clear()
    offsetRow = _renderLineRow(plotWidget, kind, (1, (2, 2)))[0]
    # An offset of 1 line width moves the dashes 1 line width to the left
    shift = round(width)
    mismatch = (offsetRow[:-shift] < 128) != (row[shift:] < 128)
    assert mismatch.mean() < 0.2


@_BACKENDS
@pytest.mark.parametrize("kind", ["curve", "shape", "marker"])
def testNoLineStyle(plotWidget, kind):
    """An empty linestyle draws no line"""
    row = _renderLineRow(plotWidget, kind, "")[0]
    assert row.min() >= 128


@_BACKENDS
@pytest.mark.parametrize("kind", ["curve", "shape"])
def testGapColorBetweenDashes(plotWidget, kind):
    """The gap color is drawn only between the dashes"""
    plotWidget.setLimits(0, 1, 0, 1)
    style = dict(color=(0, 0, 1, 0.5), linestyle=(1, (2, 1, 3, 2)), linewidth=4)
    if kind == "curve":
        plotWidget.addCurve((0, 1), (0.5, 0.5), **style)
        plotWidget.getCurve().setLineGapColor("red")
    else:
        plotWidget.addShape(
            (0, 1), (0.5, 0.5), shape="polylines", fill=False, gapcolor="red", **style
        )
    image, ratio = renderPlot(plotWidget)

    left, y = imagePixels(plotWidget.dataToPixel(0, 0.5), ratio)
    right = imagePixels(plotWidget.dataToPixel(1, 0.5), ratio)[0]
    row = image[y, left:right].astype(int)
    dash = (row[:, 1] > 64) & (row[:, 2] > 192)  # Translucent blue over white
    gap = (row[:, 0] > 192) & (row[:, 1] < 64) & (row[:, 2] < 64)
    assert dash.any() and gap.any()
    # Only the pixels where a dash meets a gap may mix them
    assert numpy.count_nonzero(~(dash | gap)) <= numpy.count_nonzero(numpy.diff(gap))


@_BACKENDS
@pytest.mark.parametrize("vertical", [False, True])
def testMarkerDashPhase(plotWidget, vertical):
    """Marker dashes start at the widget edge"""
    plotWidget.setLimits(0, 1, 0, 1)
    marker = plotWidget.addXMarker(0.5) if vertical else plotWidget.addYMarker(0.5)
    marker.setLineStyle((0, (2, 2)))
    marker.setLineWidth(5)
    image, ratio = renderPlot(plotWidget)

    x, y = imagePixels(plotWidget.dataToPixel(0.5, 0.5), ratio)
    left, top, width, height = imagePixels(plotWidget.getPlotBoundsInPixels(), ratio)
    if vertical:
        pixels = numpy.arange(top, top + height)
        line = image[pixels, x]
    else:
        pixels = numpy.arange(left, left + width)
        line = image[y, pixels]
    width = 5 / 72 * plotWidget.getWidgetHandle().getDotsPerInch()
    # Dashes and gaps of 2 line widths counted from the widget edge
    expected = (pixels + 0.5) / width % 4 < 2
    assert numpy.mean((line.min(axis=1) < 128) != expected) < 0.2


@_BACKENDS
@pytest.mark.parametrize("shape", ["hline", "vline"])
@pytest.mark.parametrize("x, y", [((0.2, 0.4), (0.3, 0.6)), (0.4, 0.6)])
def testShapeAxisLine(plotWidget, shape, x, y):
    """hline and vline shapes cross the plot area at their last point"""
    plotWidget.setLimits(0, 1, 0, 1)
    plotWidget.addShape(x, y, shape=shape, fill=False, linewidth=3)
    image, ratio = renderPlot(plotWidget)

    col, row = imagePixels(plotWidget.dataToPixel(0.4, 0.6), ratio)
    left, top, width, height = imagePixels(plotWidget.getPlotBoundsInPixels(), ratio)
    if shape == "vline":
        line = image[top : top + height, col]
    else:
        line = image[row, left : left + width]
    assert line.max() < 128


@_BACKENDS
def testAlphaBlending(plotWidget):
    """Colors are blended in sRGB, not in linear light"""
    green = numpy.zeros((10, 10, 4), dtype=numpy.uint8)
    green[..., 1], green[..., 3] = 255, 128
    plotWidget.addImage(rgbImage(RED), legend="red", z=0)
    plotWidget.addImage(green, legend="green", z=1)
    plotWidget.setLimits(0, 10, 0, 10)
    image, ratio = renderPlot(plotWidget)

    px, py = imagePixels(plotWidget.dataToPixel(5, 5), ratio)
    pixel = image[py, px].astype(int)
    assert numpy.abs(pixel - (127, 128, 0)).max() <= 2, pixel


@_BACKENDS
def testTrianglesVertexColors(plotWidget):
    """Vertex colors are sRGB"""
    plotWidget.addScatter(
        (0, 1, 0, 1),
        (0, 0, 1, 1),
        (0.5,) * 4,
        colormap=Colormap("gray", vmin=0, vmax=1),
    )
    plotWidget.getScatter().setVisualization("solid")
    plotWidget.setLimits(0, 1, 0, 1)
    image, ratio = renderPlot(plotWidget)

    px, py = imagePixels(plotWidget.dataToPixel(0.5, 0.5), ratio)
    pixel = image[py, px].astype(int)
    assert numpy.abs(pixel - 128).max() <= 3, pixel


@_BACKENDS
def testShapeSubShapes(plotWidget):
    """Not finite points split a shape in sub-shapes, each closed"""
    plotWidget.setLimits(0, 1, 0, 1)
    x = (0.1, 0.3, 0.2, numpy.nan, 0.6, 0.9, 0.75)
    y = (0.1, 0.1, 0.3, numpy.nan, 0.6, 0.6, 0.9)
    plotWidget.addShape(x, y, shape="polygon", color="black", fill=False, linewidth=2)
    image, ratio = renderPlot(plotWidget)
    image = image.max(axis=2)
    for x, y, drawn in ((0.15, 0.2, True), (0.675, 0.75, True), (0.425, 0.5, False)):
        px, py = imagePixels(plotWidget.dataToPixel(x, y), ratio)
        darkest = image[py - 2 : py + 3, px - 2 : px + 3].min()
        assert (darkest < 128) == drawn, (x, y)


@_BACKENDS
def testShapeFillHatch(plotWidget):
    """Shapes are filled with a hatch, a line every 20 pixels"""
    plotWidget.setLimits(0, 1, 0, 1)
    plotWidget.addShape(
        (0.2, 0.8), (0.2, 0.8), shape="rectangle", color="black", fill=True
    )
    image, ratio = renderPlot(plotWidget)
    image = image.max(axis=2)

    left, top = imagePixels(plotWidget.dataToPixel(0.2, 0.8), ratio)
    right, bottom = imagePixels(plotWidget.dataToPixel(0.8, 0.2), ratio)
    rows, columns = numpy.mgrid[top + 3 : bottom - 3, left + 3 : right - 3]
    hatch = (columns + rows + 1 - image.shape[0]) % 20 == 0
    inside = image[rows, columns]
    assert inside[hatch].max() < 128
    assert inside[~hatch].min() > 250


@pytest.mark.parametrize(
    "plotWidget",
    [
        pytest.param(
            "gl",
            marks=pytest.mark.xfail(
                reason="OpenGL drivers may cut the fill of shapes far out of the view"
            ),
        ),
        "pygfx",
    ],
    indirect=True,
)
def testShapeFillZoomed(plotWidget):
    """The hatch of a shape far larger than the plot area is drawn in it"""
    plotWidget.setLimits(0, 1, 0, 1)
    plotWidget.addShape(
        (-1e9, 1e9), (-1e9, 1e9), shape="rectangle", color="black", fill=True
    )
    image, ratio = renderPlot(plotWidget)
    image = image.max(axis=2)

    left, top = imagePixels(plotWidget.dataToPixel(0.1, 0.9), ratio)
    right, bottom = imagePixels(plotWidget.dataToPixel(0.9, 0.1), ratio)
    rows, columns = numpy.mgrid[top:bottom, left:right]
    hatch = (columns + rows + 1 - image.shape[0]) % 20 == 0
    inside = image[rows, columns]
    assert inside[hatch].max() < 128
    assert inside[~hatch].min() > 250


@_BACKENDS
def testShapeFillConcave(plotWidget):
    """Concave polygons are filled inside only"""
    plotWidget.setLimits(0, 1, 0, 1)
    x = (0.1, 0.9, 0.9, 0.5, 0.1)
    y = (0.1, 0.1, 0.9, 0.3, 0.9)
    plotWidget.addShape(x, y, shape="polygon", color="black", fill=True)
    image, ratio = renderPlot(plotWidget)
    image = image.max(axis=2)

    for x, y, filled in ((0.5, 0.2, True), (0.5, 0.7, False)):
        px, py = imagePixels(plotWidget.dataToPixel(x, y), ratio)
        darkest = image[py - 20 : py + 21, px - 20 : px + 21].min()
        assert (darkest < 128) if filled else (darkest > 250), (x, y)


@_BACKENDS
def testErrorBarTicks(plotWidget):
    """Error bars have 7 points ticks at their ends and at the data point"""
    plotWidget.addCurve(
        (0.5,), (0.5,), xerror=0.2, yerror=0.2, color="black", linestyle=" "
    )
    plotWidget.setLimits(0, 1, 0, 1)
    image, ratio = renderPlot(plotWidget)

    half = int(7 / 72 * plotWidget.getWidgetHandle().getDotsPerInch()) // 2 - 1
    for x, y, vertical in (
        (0.3, 0.5, True),
        (0.5, 0.5, True),
        (0.7, 0.5, True),
        (0.5, 0.3, False),
        (0.5, 0.5, False),
        (0.5, 0.7, False),
    ):
        px, py = imagePixels(plotWidget.dataToPixel(x, y), ratio)
        if vertical:
            tick = image[py - half : py + half + 1, px]
        else:
            tick = image[py, px - half : px + half + 1]
        assert tick.max() < 128, (x, y)


@_BACKENDS
def testOnePointAsymmetricErrorBar(plotWidget):
    """A 2x1 error of one point holds its lower and upper errors"""
    plotWidget.addCurve(
        (0.5,),
        (0.5,),
        yerror=numpy.array(((0.1,), (0.3,))),
        color="black",
        linestyle=" ",
    )
    plotWidget.setLimits(0, 1, 0, 1)
    image, ratio = renderPlot(plotWidget)

    half = int(7 / 72 * plotWidget.getWidgetHandle().getDotsPerInch()) // 2 - 1
    for y, drawn in ((0.4, True), (0.8, True), (0.2, False)):
        px, py = imagePixels(plotWidget.dataToPixel(0.5, y), ratio)
        tick = image[py, px - half : px + half + 1]
        assert (tick.max() < 128) if drawn else (tick.min() > 250), y


@pytest.mark.parametrize("plotWidget", ["mpl", "gl", "pygfx"], indirect=True)
@pytest.mark.parametrize("axis", ["x", "y"])
@pytest.mark.parametrize("scale", ["linear", "log"])
@pytest.mark.parametrize(
    "positions, errors",
    [((0.25, 0.5, 0.75), ((1.0,), (2.0,), (4.0,))), ((0.5,), ((2.0,),))],
)
def testErrorBarColumn(qapp, plotWidget, axis, scale, positions, errors):
    """An Nx1 error holds the error of each point"""

    def point(value, position):
        return (value, position) if axis == "x" else (position, value)

    errors = numpy.array(errors)
    getattr(plotWidget, f"get{axis.upper()}Axis")().setScale(scale)
    plotWidget.addCurve(
        *point((10,) * len(positions), positions),
        **{f"{axis}error": errors},
        color="black",
        linestyle=" ",
        resetzoom=False,
    )
    (xmin, xmax), (ymin, ymax) = point((5, 20), (0, 1))
    plotWidget.setLimits(xmin, xmax, ymin, ymax)
    qapp.processEvents()
    image, ratio = renderPlot(plotWidget)
    image = image.max(axis=2)

    def pixel(value, position):
        return numpy.array(
            imagePixels(plotWidget.dataToPixel(*point(value, position)), ratio)
        )

    for position, error in zip(positions, errors.ravel()):
        for end in (10 - error, 10 + error):
            inward = numpy.sign(pixel(10, position) - pixel(end, position))
            across = numpy.abs(inward[::-1])
            for step, ink in ((3, True), (-4, False)):
                center = pixel(end, position) + step * inward
                column, row = numpy.transpose([center + k * across for k in (-1, 0, 1)])
                darkest = image[row, column].min()
                assert (darkest < 128) if ink else (darkest > 250), (position, end)


@pytest.mark.parametrize("plotWidget", ["mpl", "pygfx"], indirect=True)
@pytest.mark.parametrize(
    "color, expected",
    [
        ("red", (255, 0, 0)),
        (numpy.array(((255, 0, 0, 255),), dtype=numpy.uint8), (0, 0, 0)),
    ],
)
def testErrorBarColor(qapp, plotWidget, color, expected):
    """Error bars have the curve color, black for per point colors"""
    plotWidget.addCurve((0.5,), (0.5,), xerror=0.2, yerror=0.2, color=color)
    plotWidget.setLimits(0, 1, 0, 1)
    qapp.processEvents()
    image, ratio = renderPlot(plotWidget)
    image = image.astype(int)
    px, py = imagePixels(plotWidget.dataToPixel(0.5, 0.4), ratio)
    assert numpy.abs(image[py, px - 2 : px + 3] - expected).max(axis=1).min() < 64
    px, py = imagePixels(plotWidget.dataToPixel(0.4, 0.5), ratio)
    assert numpy.abs(image[py - 2 : py + 3, px] - expected).max(axis=1).min() < 64


@_BACKENDS
@pytest.mark.parametrize(
    "color, expected",
    [
        ("red", (255, 0, 0)),
        (numpy.array(((0, 0, 255, 255),) * 2, dtype=numpy.uint8), (0, 0, 0)),
    ],
)
def testCurveFillColor(plotWidget, color, expected):
    """Curve fill has the curve color, and per vertex colors have no fill"""
    plotWidget.setDataBackgroundColor("black")
    plotWidget.addCurve((0, 1), (0.5, 0.5), color=color, fill=True)
    plotWidget.setLimits(0, 1, 0, 1)
    image, ratio = renderPlot(plotWidget)
    px, py = imagePixels(plotWidget.dataToPixel(0.5, 0.25), ratio)
    assert numpy.abs(image[py, px].astype(int) - expected).max() <= 2, image[py, px]


@_BACKENDS
@pytest.mark.parametrize("baseline", [None, 0])
def testCurveFillLogBaseline(plotWidget, baseline):
    """On a log Y axis, a fill to 0 goes down to the bottom of the plot"""
    plotWidget.getYAxis().setScale("log")
    plotWidget.addCurve((0, 1), (10, 10), color="red", fill=True, baseline=baseline)
    plotWidget.setLimits(0, 1, 0.1, 100)
    image, ratio = renderPlot(plotWidget)
    for y in (0.2, 5):
        px, py = imagePixels(plotWidget.dataToPixel(0.5, y), ratio)
        assert tuple(image[py, px]) == (255, 0, 0), y


@_BACKENDS
@pytest.mark.parametrize("x, y", [((0, 1), (1, -1)), ((1, 0), (-1, 1))])
def testCurveFillCrossing(plotWidget, x, y):
    """A fill crossing its baseline covers each side between curve and baseline"""
    plotWidget.addCurve(x, y, color="red", fill=True, baseline=0, linestyle=" ")
    plotWidget.setLimits(0, 1, -1, 1)
    image, ratio = renderPlot(plotWidget)
    points = (
        (0.25, 0.1, True),
        (0.25, -0.1, False),
        (0.75, -0.1, True),
        (0.75, 0.1, False),
    )
    for x, y, filled in points:
        px, py = imagePixels(plotWidget.dataToPixel(x, y), ratio)
        assert (tuple(image[py, px]) == (255, 0, 0)) == filled, (x, y)


@_BACKENDS
@pytest.mark.parametrize("x, filled", [((0, 1, 0.5), False), ((0, 1, 0.5, 1), True)])
def testCurveFillEvenOdd(plotWidget, x, filled):
    """Where the curve goes back along x, the fill follows the even-odd rule"""
    plotWidget.setDataBackgroundColor("black")
    y = numpy.ones(len(x))
    plotWidget.addCurve(
        x, y, color=(1, 0, 0, 0.5), fill=True, baseline=0, linestyle=" "
    )
    plotWidget.setLimits(0, 1, 0, 2)
    image, ratio = renderPlot(plotWidget)
    for xPos, expected in ((0.25, (128, 0, 0)), (0.75, (128, 0, 0) if filled else 0)):
        px, py = imagePixels(plotWidget.dataToPixel(xPos, 0.5), ratio)
        pixel = image[py, px].astype(int)
        assert numpy.abs(pixel - expected).max() <= 2, (xPos, pixel)


_LARGE = 1.79e9


@_BACKENDS
@pytest.mark.parametrize("kind", ["curve", "scatter", "errorbars", "fill", "solid"])
def testLargeCoordinates(plotWidget, kind):
    """Items at large coordinates are drawn as precisely as near 0"""
    redColormap = Colormap(colors=((1.0, 0.0, 0.0),), vmin=0, vmax=1)
    center = _LARGE + 0.5
    if kind == "curve":
        plotWidget.addCurve(
            (center, center), (_LARGE, _LARGE + 1), color="red", linewidth=5
        )
    elif kind == "scatter":
        plotWidget.addScatter(
            (center,), (_LARGE + 0.45,), (0,), colormap=redColormap, symbol="s"
        )
        plotWidget.getScatter().setSymbolSize(20)
    elif kind == "errorbars":  # Black, crossing from points out of the plot
        style = dict(color="black", linestyle=" ")
        plotWidget.addCurve(
            (_LARGE - 1,), (_LARGE + 0.45,), legend="x", xerror=1.75, **style
        )
        plotWidget.addCurve((center,), (_LARGE - 1,), legend="y", yerror=1.75, **style)
    elif kind == "fill":
        plotWidget.addCurve(
            (_LARGE, center, _LARGE + 1),
            (_LARGE, center, _LARGE),
            baseline=_LARGE,
            fill=True,
            color="red",
            linestyle=" ",
        )
    else:
        corners = numpy.array(((0.25, 0.75, 0.25, 0.75), (0.25, 0.25, 0.75, 0.75)))
        plotWidget.addScatter(
            _LARGE + corners[0], _LARGE + corners[1], (0,) * 4, colormap=redColormap
        )
        plotWidget.getScatter().setVisualization("solid")
    plotWidget.setLimits(_LARGE, _LARGE + 1, _LARGE, _LARGE + 1)
    image, ratio = renderPlot(plotWidget)

    def isDrawn(x, y):
        """Whether a line of 1 pixel or more covers that data point"""
        x, y = plotWidget.dataToPixel(x, y)
        col, row = int(x * ratio), int(y * ratio)
        area = image[row - 1 : row + 2, col - 1 : col + 2].astype(int)
        if kind == "errorbars":
            return numpy.all(area < 64, axis=2).any()
        return numpy.all(area == RED, axis=2).any()

    assert isDrawn(center, _LARGE + 0.45)
    assert not isDrawn(center - 0.4, _LARGE + 0.85)
    assert not isDrawn(center + 0.4, _LARGE + 0.85)


@_BACKENDS
@pytest.mark.parametrize(
    "visualization,position",
    # On the point, or inside the triangle holding it
    [("points", (0.75, 0.25)), ("solid", (0.7, 0.3))],
)
def testLargeCoordinatesPick(plotWidget, visualization, position):
    """Items at large coordinates are picked as precisely as near 0"""
    offsets = numpy.array(((0.25, 0.75, 0.25, 0.75), (0.25, 0.25, 0.75, 0.75)))
    plotWidget.addScatter(_LARGE + offsets[0], _LARGE + offsets[1], (0, 1, 2, 3))
    plotWidget.getScatter().setVisualization(visualization)
    plotWidget.setLimits(_LARGE, _LARGE + 1, _LARGE, _LARGE + 1)
    renderPlot(plotWidget)

    def pick(x, y):
        px, py = plotWidget.dataToPixel(_LARGE + x, _LARGE + y)
        return [list(r.getIndices()) for r in plotWidget.pickItems(px, py)]

    results = pick(*position)
    assert len(results) == 1 and 1 in results[0], results
    assert pick(0.1, 0.9) == []
