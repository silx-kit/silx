# /*##########################################################################
#
# Copyright (c) 2016-2024 European Synchrotron Radiation Facility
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
"""Basic tests for PlotWidget"""

__authors__ = ["T. Vincent"]
__license__ = "MIT"
__date__ = "03/01/2019"


import gc
import io
import unittest
import numpy
import pytest

from packaging.version import Version

from silx.utils.testutils import ParametricTestCase
from silx.gui.utils.testutils import SignalListener
from silx.gui.utils.testutils import TestCaseQt

from silx.gui import qt
from silx.gui.qt.inspect import isValid
from silx.gui.plot import PlotWidget
from silx.gui.plot.items import BoundingRect, Curve, XAxisExtent, YAxisExtent, Axis
from silx.gui.plot.items.axis import TickMode
from silx.gui.colors import Colormap
from silx.gui.utils.image import convertQImageToArray

from .utils import PlotWidgetTestCase

SIZE = 1024
"""Size of the test image"""

DATA_2D = numpy.arange(SIZE**2).reshape(SIZE, SIZE)
"""Image data set"""


class TestSpecialBackend(PlotWidgetTestCase, ParametricTestCase):
    def __init__(self, methodName="runTest", backend=None):
        TestCaseQt.__init__(self, methodName=methodName)
        self.__backend = backend

    def _createPlot(self):
        return PlotWidget(backend=self.__backend)

    def testPlot(self):
        self.assertIsNotNone(self.plot)


class TestPlotWidget(PlotWidgetTestCase, ParametricTestCase):
    """Basic tests for PlotWidget"""

    def testShow(self):
        """Most basic test"""
        pass

    def testSetTitleLabels(self):
        """Set title and axes labels"""

        title, xlabel, ylabel = "the title", "x label", "y label"
        self.plot.setGraphTitle(title)
        self.plot.getXAxis().setLabel(xlabel)
        self.plot.getYAxis().setLabel(ylabel)
        self.qapp.processEvents()

        self.assertEqual(self.plot.getGraphTitle(), title)
        self.assertEqual(self.plot.getXAxis().getLabel(), xlabel)
        self.assertEqual(self.plot.getYAxis().getLabel(), ylabel)

    def _checkLimits(self, expectedXLim=None, expectedYLim=None, expectedRatio=None):
        """Assert that limits are as expected"""
        xlim = self.plot.getXAxis().getLimits()
        ylim = self.plot.getYAxis().getLimits()
        ratio = abs(xlim[1] - xlim[0]) / abs(ylim[1] - ylim[0])

        if expectedXLim is not None:
            self.assertEqual(expectedXLim, xlim)

        if expectedYLim is not None:
            self.assertEqual(expectedYLim, ylim)

        if expectedRatio is not None:
            self.assertTrue(numpy.allclose(expectedRatio, ratio, atol=0.01))

    def testChangeLimitsWithAspectRatio(self):
        self.plot.setKeepDataAspectRatio(True)
        self.qapp.processEvents()
        xlim = self.plot.getXAxis().getLimits()
        ylim = self.plot.getYAxis().getLimits()
        defaultRatio = abs(xlim[1] - xlim[0]) / abs(ylim[1] - ylim[0])

        self.plot.getXAxis().setLimits(1.0, 10.0)
        self._checkLimits(expectedXLim=(1.0, 10.0), expectedRatio=defaultRatio)
        self.qapp.processEvents()
        self._checkLimits(expectedXLim=(1.0, 10.0), expectedRatio=defaultRatio)

        self.plot.getYAxis().setLimits(1.0, 10.0)
        self._checkLimits(expectedYLim=(1.0, 10.0), expectedRatio=defaultRatio)
        self.qapp.processEvents()
        self._checkLimits(expectedYLim=(1.0, 10.0), expectedRatio=defaultRatio)

    def testResizeWidget(self):
        """Test resizing the widget and receiving limitsChanged events"""
        self.plot.resize(200, 200)
        self.qapp.processEvents()
        self.qWait(100)

        xlim = self.plot.getXAxis().getLimits()
        ylim = self.plot.getYAxis().getLimits()

        listener = SignalListener()
        self.plot.getXAxis().sigLimitsChanged.connect(listener.partial("x"))
        self.plot.getYAxis().sigLimitsChanged.connect(listener.partial("y"))

        # Resize without aspect ratio
        self.plot.resize(200, 300)
        self.qapp.processEvents()
        self.qWait(100)
        self._checkLimits(expectedXLim=xlim, expectedYLim=ylim)
        self.assertEqual(listener.callCount(), 0)

        # Resize with aspect ratio
        self.plot.setKeepDataAspectRatio(True)
        self.qapp.processEvents()
        self.qWait(1000)
        listener.clear()  # Clean-up received signal

        self.plot.resize(200, 200)
        self.qapp.processEvents()
        self.qWait(100)
        self.assertNotEqual(listener.callCount(), 0)

    def testAddRemoveItemSignals(self):
        """Test sigItemAdded and sigItemAboutToBeRemoved"""
        listener = SignalListener()
        self.plot.sigItemAdded.connect(listener.partial("add"))
        self.plot.sigItemAboutToBeRemoved.connect(listener.partial("remove"))

        self.plot.addCurve((1, 2, 3), (3, 2, 1), legend="curve")
        self.assertEqual(listener.callCount(), 1)

        curve = self.plot.getCurve("curve")
        self.plot.remove("curve")
        self.assertEqual(listener.callCount(), 2)
        self.assertEqual(listener.arguments(callIndex=0), ("add", curve))
        self.assertEqual(listener.arguments(callIndex=1), ("remove", curve))

    def testGetItems(self):
        """Test getItems method"""
        curve_x = 1, 2
        self.plot.addCurve(curve_x, (3, 4))
        image = (0, 1), (2, 3)
        self.plot.addImage(image)
        scatter_x = 10, 11
        self.plot.addScatter(scatter_x, (12, 13), (0, 1))
        marker_pos = 5, 5
        self.plot.addMarker(*marker_pos)
        marker_x = 6
        self.plot.addXMarker(marker_x)
        self.plot.addShape((0, 5), (2, 10), shape="rectangle")

        items = self.plot.getItems()
        self.assertEqual(len(items), 6)
        self.assertTrue(numpy.all(numpy.equal(items[0].getXData(), curve_x)))
        self.assertTrue(numpy.all(numpy.equal(items[1].getData(), image)))
        self.assertTrue(numpy.all(numpy.equal(items[2].getXData(), scatter_x)))
        self.assertTrue(numpy.all(numpy.equal(items[3].getPosition(), marker_pos)))
        self.assertTrue(numpy.all(numpy.equal(items[4].getPosition()[0], marker_x)))
        self.assertEqual(items[5].getType(), "rectangle")

    def testRemoveDiscardItem(self):
        """Test removeItem and discardItem"""
        self.plot.addCurve((1, 2, 3), (1, 2, 3))
        curve = self.plot.getItems()[0]
        self.plot.removeItem(curve)
        with self.assertRaises(ValueError):
            self.plot.removeItem(curve)

        self.plot.addCurve((1, 2, 3), (1, 2, 3))
        curve = self.plot.getItems()[0]
        result = self.plot.discardItem(curve)
        self.assertTrue(result)
        result = self.plot.discardItem(curve)
        self.assertFalse(result)

    def testBackGroundColors(self):
        self.plot.setVisible(True)
        self.qWaitForWindowExposed(self.plot)
        self.qapp.processEvents()

        # Custom the full background
        color = self.plot.getBackgroundColor()
        self.assertTrue(color.isValid())
        self.assertEqual(color, qt.QColor(255, 255, 255))
        self.plot.setBackgroundColor("red")
        color = self.plot.getBackgroundColor()
        self.assertTrue(color.isValid())
        self.qapp.processEvents()

        # Custom the data background
        color = self.plot.getDataBackgroundColor()
        self.assertFalse(color.isValid())
        self.plot.setDataBackgroundColor("red")
        color = self.plot.getDataBackgroundColor()
        self.assertTrue(color.isValid())
        self.qapp.processEvents()

        # Back to default
        self.plot.setBackgroundColor("white")
        self.plot.setDataBackgroundColor(None)
        color = self.plot.getBackgroundColor()
        self.assertTrue(color.isValid())
        self.assertEqual(color, qt.QColor(255, 255, 255))
        color = self.plot.getDataBackgroundColor()
        self.assertFalse(color.isValid())
        self.qapp.processEvents()


class TestPlotImage(PlotWidgetTestCase, ParametricTestCase):
    """Basic tests for addImage"""

    def setUp(self):
        super().setUp()

        self.plot.getYAxis().setLabel("Rows")
        self.plot.getXAxis().setLabel("Columns")

    def testPlotColormapTemperature(self):
        self.plot.setGraphTitle("Temp. Linear")

        colormap = Colormap(
            name="temperature", normalization="linear", vmin=None, vmax=None
        )
        self.plot.addImage(DATA_2D, legend="image 1", colormap=colormap)

    def testPlotColormapGray(self):
        self.plot.setKeepDataAspectRatio(False)
        self.plot.setGraphTitle("Gray Linear")

        colormap = Colormap(name="gray", normalization="linear", vmin=None, vmax=None)
        self.plot.addImage(DATA_2D, legend="image 1", colormap=colormap)

    def testPlotColormapTemperatureLog(self):
        self.plot.setGraphTitle("Temp. Log")

        colormap = Colormap(
            name="temperature", normalization=Colormap.LOGARITHM, vmin=None, vmax=None
        )
        self.plot.addImage(DATA_2D, legend="image 1", colormap=colormap)

    def testPlotRgbRgba(self):
        self.plot.setKeepDataAspectRatio(False)
        self.plot.setGraphTitle("RGB + RGBA")

        rgb = numpy.array(
            (
                ((0, 0, 0), (128, 0, 0), (255, 0, 0)),
                ((0, 128, 0), (0, 128, 128), (0, 128, 255)),
            ),
            dtype=numpy.uint8,
        )

        self.plot.addImage(
            rgb, legend="rgb_uint8", origin=(0, 0), scale=(1, 1), resetzoom=False
        )

        rgb = numpy.array(
            (
                ((0, 0, 0), (32768, 0, 0), (65535, 0, 0)),
                ((0, 32768, 0), (0, 32768, 32768), (0, 32768, 65535)),
            ),
            dtype=numpy.uint16,
        )

        self.plot.addImage(
            rgb, legend="rgb_uint16", origin=(3, 2), scale=(2, 2), resetzoom=False
        )

        rgba = numpy.array(
            (
                ((0, 0, 0, 0.5), (0.5, 0, 0, 1), (1, 0, 0, 0.5)),
                ((0, 0.5, 0, 1), (0, 0.5, 0.5, 1), (0, 1, 1, 0.5)),
            ),
            dtype=numpy.float32,
        )

        self.plot.addImage(
            rgba, legend="rgba_float32", origin=(9, 6), scale=(1, 1), resetzoom=False
        )

        self.plot.resetZoom()

    def testPlotColormapCustom(self):
        self.plot.setKeepDataAspectRatio(False)
        self.plot.setGraphTitle("Custom colormap")

        colormap = Colormap(
            name=None,
            normalization=Colormap.LINEAR,
            vmin=None,
            vmax=None,
            colors=((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
        )
        self.plot.addImage(
            DATA_2D, legend="image 1", colormap=colormap, resetzoom=False
        )

        colormap = Colormap(
            name=None,
            normalization=Colormap.LINEAR,
            vmin=None,
            vmax=None,
            colors=numpy.array(
                (
                    (0, 0, 0, 0),
                    (0, 0, 0, 128),
                    (128, 128, 128, 128),
                    (255, 255, 255, 255),
                ),
                dtype=numpy.uint8,
            ),
        )
        self.plot.addImage(
            DATA_2D,
            legend="image 2",
            colormap=colormap,
            origin=(DATA_2D.shape[0], 0),
            resetzoom=False,
        )
        self.plot.resetZoom()

    def testPlotColormapNaNColor(self):
        self.plot.setKeepDataAspectRatio(False)
        self.plot.setGraphTitle("Colormap with NaN color")

        colormap = Colormap()
        colormap.setNaNColor("red")
        self.assertEqual(colormap.getNaNColor(), qt.QColor(255, 0, 0))
        data = DATA_2D.astype(numpy.float32)
        data[len(data) // 2 :] = numpy.nan
        self.plot.addImage(data, legend="image 1", colormap=colormap, resetzoom=False)
        self.plot.resetZoom()

        colormap.setNaNColor((0.0, 1.0, 0.0, 1.0))
        self.assertEqual(colormap.getNaNColor(), qt.QColor(0, 255, 0))
        self.qapp.processEvents()

    def testImageOriginScale(self):
        """Test of image with different origin and scale"""
        self.plot.setGraphTitle("origin and scale")

        tests = [  # (origin, scale)
            ((10, 20), (1, 1)),
            ((10, 20), (-1, -1)),
            ((-10, 20), (2, 1)),
            ((10, -20), (-1, -2)),
            (100, 2),
            (-100, (1, 1)),
            ((10, 20), 2),
        ]

        for origin, scale in tests:
            with self.subTest(origin=origin, scale=scale):
                self.plot.addImage(DATA_2D, origin=origin, scale=scale)

                try:
                    ox, oy = origin
                except TypeError:
                    ox, oy = origin, origin
                try:
                    sx, sy = scale
                except TypeError:
                    sx, sy = scale, scale
                xbounds = ox, ox + DATA_2D.shape[1] * sx
                ybounds = oy, oy + DATA_2D.shape[0] * sy

                # Check limits without aspect ratio
                xmin, xmax = self.plot.getXAxis().getLimits()
                ymin, ymax = self.plot.getYAxis().getLimits()
                self.assertEqual(xmin, min(xbounds))
                self.assertEqual(xmax, max(xbounds))
                self.assertEqual(ymin, min(ybounds))
                self.assertEqual(ymax, max(ybounds))

                # Check limits with aspect ratio
                self.plot.setKeepDataAspectRatio(True)
                xmin, xmax = self.plot.getXAxis().getLimits()
                ymin, ymax = self.plot.getYAxis().getLimits()
                self.assertTrue(round(xmin, 7) <= min(xbounds))
                self.assertTrue(round(xmax, 7) >= max(xbounds))
                self.assertTrue(round(ymin, 7) <= min(ybounds))
                self.assertTrue(round(ymax, 7) >= max(ybounds))

                self.plot.setKeepDataAspectRatio(False)  # Reset aspect ratio
                self.plot.clear()
                self.plot.resetZoom()

    def testPlotColormapDictAPI(self):
        """Test that the addImage API using a colormap dictionary is still
        working"""
        self.plot.setGraphTitle("Temp. Log")

        colormap = {
            "name": "temperature",
            "normalization": "log",
            "vmin": None,
            "vmax": None,
        }
        self.plot.addImage(DATA_2D, legend="image 1", colormap=colormap)

    def testPlotComplexImage(self):
        """Test that a complex image is displayed as its absolute value."""
        data = numpy.linspace(1, 1j, 100).reshape(10, 10)
        self.plot.addImage(data, legend="complex")

        image = self.plot.getActiveImage()
        retrievedData = image.getData(copy=False)
        self.assertTrue(numpy.all(numpy.equal(retrievedData, numpy.absolute(data))))

    def testPlotBooleanImage(self):
        """Test that a boolean image is displayed and converted to int8."""
        data = numpy.zeros((10, 10), dtype=bool)
        data[::2, ::2] = True
        self.plot.addImage(data, legend="boolean")

        image = self.plot.getActiveImage()
        retrievedData = image.getData(copy=False)
        self.assertTrue(numpy.all(numpy.equal(retrievedData, data)))
        self.assertIs(retrievedData.dtype.type, numpy.int8)

    def testPlotAlphaImage(self):
        """Test with an alpha image layer"""
        data = numpy.random.random((10, 10))
        alpha = numpy.linspace(0, 1, 100).reshape(10, 10)
        self.plot.addImage(data, legend="image")
        image = self.plot.getActiveImage()
        image.setData(data, alpha=alpha)
        self.qapp.processEvents()
        self.assertTrue(numpy.array_equal(alpha, image.getAlphaData()))


class TestPlotCurve(PlotWidgetTestCase):
    """Basic tests for addCurve."""

    # Test data sets
    xData = numpy.arange(1000)
    yData = -500 + 100 * numpy.sin(xData)
    xData2 = xData + 1000
    yData2 = xData - 1000 + 200 * numpy.random.random(1000)

    def setUp(self):
        super().setUp()
        self.plot.setGraphTitle("Curve")
        self.plot.getYAxis().setLabel("Rows")
        self.plot.getXAxis().setLabel("Columns")

        self.plot.setActiveCurveHandling(False)

    def testPlotCurveInfinite(self):
        """Test plot curves with not finite data"""
        tests = {
            "y all not finite": ([0, 1, 2], [numpy.inf, numpy.nan, -numpy.inf]),
            "x all not finite": ([numpy.inf, numpy.nan, -numpy.inf], [0, 1, 2]),
            "x some inf": ([0, numpy.inf, 2], [0, 1, 2]),
            "y some inf": ([0, 1, 2], [0, numpy.inf, 2]),
        }
        for name, args in tests.items():
            with self.subTest(name):
                self.plot.addCurve(*args)
                self.plot.resetZoom()
                self.qapp.processEvents()
                self.plot.clear()

    def testPlotCurveColorFloat(self):
        color = numpy.array(numpy.random.random(3 * 1000), dtype=numpy.float32).reshape(
            1000, 3
        )

        self.plot.addCurve(
            self.xData,
            self.yData,
            legend="curve 1",
            replace=False,
            resetzoom=False,
            color=color,
            linestyle="",
            symbol="s",
        )
        self.plot.addCurve(
            self.xData2,
            self.yData2,
            legend="curve 2",
            replace=False,
            resetzoom=False,
            color="green",
            linestyle="-",
            symbol="o",
        )
        self.plot.resetZoom()

    def testPlotCurveColorByte(self):
        color = numpy.array(
            255 * numpy.random.random(3 * 1000), dtype=numpy.uint8
        ).reshape(1000, 3)

        self.plot.addCurve(
            self.xData,
            self.yData,
            legend="curve 1",
            replace=False,
            resetzoom=False,
            color=color,
            linestyle="",
            symbol="s",
        )
        self.plot.addCurve(
            self.xData2,
            self.yData2,
            legend="curve 2",
            replace=False,
            resetzoom=False,
            color="green",
            linestyle="-",
            symbol="o",
        )
        self.plot.resetZoom()

    def testPlotCurveColors(self):
        color = numpy.array(numpy.random.random(3 * 1000), dtype=numpy.float32).reshape(
            1000, 3
        )

        self.plot.addCurve(
            self.xData,
            self.yData,
            legend="curve 2",
            replace=False,
            resetzoom=False,
            color=color,
            linestyle="-",
            symbol="o",
        )
        self.plot.resetZoom()

        # Test updating color array

        # From array to array
        newColors = numpy.ones((len(self.xData), 3), dtype=numpy.float32)
        self.plot.addCurve(
            self.xData,
            self.yData,
            legend="curve 2",
            replace=False,
            resetzoom=False,
            color=newColors,
            symbol="o",
        )

        # Array to single color
        self.plot.addCurve(
            self.xData,
            self.yData,
            legend="curve 2",
            replace=False,
            resetzoom=False,
            color="green",
            symbol="o",
        )

        # single color to array
        self.plot.addCurve(
            self.xData,
            self.yData,
            legend="curve 2",
            replace=False,
            resetzoom=False,
            color=color,
            symbol="o",
        )

    def testPlotBaselineNumpyArray(self):
        """simple test of the API with baseline as a numpy array"""
        x = numpy.arange(0, 10, step=0.1)
        my_sin = numpy.sin(x)
        y = numpy.arange(-4, 6, step=0.1) + my_sin
        baseline = y - 1.0

        self.plot.addCurve(
            x=x, y=y, color="grey", legend="curve1", fill=True, baseline=baseline
        )

    def testPlotBaselineScalar(self):
        """simple test of the API with baseline as an int"""
        x = numpy.arange(0, 10, step=0.1)
        my_sin = numpy.sin(x)
        y = numpy.arange(-4, 6, step=0.1) + my_sin

        self.plot.addCurve(
            x=x, y=y, color="grey", legend="curve1", fill=True, baseline=0
        )

    def testPlotBaselineList(self):
        """simple test of the API with baseline as an int"""
        x = numpy.arange(0, 10, step=0.1)
        my_sin = numpy.sin(x)
        y = numpy.arange(-4, 6, step=0.1) + my_sin

        self.plot.addCurve(
            x=x,
            y=y,
            color="grey",
            legend="curve1",
            fill=True,
            baseline=list(range(0, 100, 1)),
        )

    def testPlotCurveComplexData(self):
        """Test curve with complex data"""
        data = numpy.arange(100.0) + 1j
        self.plot.addCurve(x=data, y=data, xerror=data, yerror=data)

    def testPlotCurveGapColor(self):
        """Test dashed curve with gap color"""
        data = numpy.arange(100)
        self.plot.addCurve(
            x=data, y=data, legend="curve1", linestyle="--", color="blue"
        )
        curve = self.plot.getCurve("curve1")
        assert curve.getLineGapColor() is None
        curve.setLineGapColor("red")
        assert curve.getLineGapColor() == (1.0, 0.0, 0.0, 1.0)

    def testPickFilledCurveArea(self):
        """Test picking in the filled area of a curve, with linear and log Y axis"""
        # A horizontal curve at y=10 from x=0 to x=10, filled down to the baseline
        x = numpy.arange(11.0)
        y = numpy.full(11, 10.0)
        curve = self.plot.addCurve(x, y, legend="curve", fill=True)
        self.plot.setLimits(0, 10, 0.1, 12)

        for scale in ("linear", "log"):
            self.plot.getYAxis().setScale(scale)
            self.qapp.processEvents()

            # Inside the fill: the first point of the segment is picked
            result = curve.pick(*self.plot.dataToPixel(7.8, 0.5))
            self.assertIsNotNone(result, scale)
            self.assertEqual(result.getIndices().tolist(), [7], scale)

            # On a point: only that point is picked
            for xData in (4, 10):
                result = curve.pick(*self.plot.dataToPixel(xData, 0.5))
                self.assertEqual(result.getIndices().tolist(), [xData], scale)

            # Above the fill: nothing is picked
            self.assertIsNone(curve.pick(*self.plot.dataToPixel(7.8, 11.9)), scale)


class TestPlotHistogram(PlotWidgetTestCase):
    """Basic tests for add Histogram"""

    def setUp(self):
        super().setUp()
        self.edges = numpy.arange(0, 10, step=1)
        self.histogram = numpy.random.random(len(self.edges))

    def testPlot(self):
        self.plot.addHistogram(
            histogram=self.histogram, edges=self.edges, legend="histogram1"
        )

    def testPlotBaseline(self):
        self.plot.addHistogram(
            histogram=self.histogram,
            edges=self.edges,
            legend="histogram1",
            color="blue",
            baseline=-2,
            z=2,
            fill=True,
        )

    def testPlotGapColor(self):
        """Test dashed histogram with gap color"""
        self.plot.addHistogram(
            histogram=self.histogram,
            edges=self.edges,
            legend="histogram1",
            color="blue",
            linestyle=":",
        )
        histogram = self.plot.getItems()[0]
        assert histogram.getLineGapColor() is None
        histogram.setLineGapColor("red")
        assert histogram.getLineGapColor() == (1.0, 0.0, 0.0, 1.0)


class TestPlotScatter(PlotWidgetTestCase, ParametricTestCase):
    """Basic tests for addScatter"""

    def testScatter(self):
        x = numpy.arange(100)
        y = numpy.arange(100)
        value = numpy.arange(100)
        self.plot.addScatter(x, y, value)
        self.plot.resetZoom()

    def testScatterComplexData(self):
        """Test scatter item with complex data"""
        data = numpy.arange(100.0) + 1j
        self.plot.addScatter(x=data, y=data, value=data, xerror=data, yerror=data)
        self.plot.resetZoom()

    def testScatterVisualization(self):
        self.plot.addScatter((0, 1, 0, 1), (0, 0, 2, 2), (0, 1, 2, 3))
        self.plot.resetZoom()
        self.qapp.processEvents()

        scatter = self.plot.getItems()[0]

        for visualization in (
            "solid",
            "points",
            "regular_grid",
            "irregular_grid",
            "binned_statistic",
            scatter.Visualization.SOLID,
            scatter.Visualization.POINTS,
            scatter.Visualization.REGULAR_GRID,
            scatter.Visualization.IRREGULAR_GRID,
            scatter.Visualization.BINNED_STATISTIC,
        ):
            with self.subTest(visualization=visualization):
                scatter.setVisualization(visualization)
                self.qapp.processEvents()

    def testGridVisualization(self):
        """Test regular and irregular grid mode with different points"""
        points = {  # name: (x, y, order)
            "single point": ((1.0,), (1.0,), "row"),
            "horizontal line": ((0, 1, 2), (0, 0, 0), "row"),
            "horizontal line backward": ((2, 1, 0), (0, 0, 0), "row"),
            "vertical line": ((0, 0, 0), (0, 1, 2), "row"),
            "vertical line backward": ((0, 0, 0), (2, 1, 0), "row"),
            "grid fast x, +x +y": ((0, 1, 2, 0, 1, 2), (0, 0, 0, 1, 1, 1), "row"),
            "grid fast x, +x -y": ((0, 1, 2, 0, 1, 2), (1, 1, 1, 0, 0, 0), "row"),
            "grid fast x, -x -y": ((2, 1, 0, 2, 1, 0), (1, 1, 1, 0, 0, 0), "row"),
            "grid fast x, -x +y": ((2, 1, 0, 2, 1, 0), (0, 0, 0, 1, 1, 1), "row"),
            "grid fast y, +x +y": ((0, 0, 0, 1, 1, 1), (0, 1, 2, 0, 1, 2), "column"),
            "grid fast y, +x -y": ((0, 0, 0, 1, 1, 1), (2, 1, 0, 2, 1, 0), "column"),
            "grid fast y, -x -y": ((1, 1, 1, 0, 0, 0), (2, 1, 0, 2, 1, 0), "column"),
            "grid fast y, -x +y": ((1, 1, 1, 0, 0, 0), (0, 1, 2, 0, 1, 2), "column"),
        }

        self.plot.addScatter((), (), ())
        scatter = self.plot.getItems()[0]

        self.qapp.processEvents()

        for visualization in (
            scatter.Visualization.REGULAR_GRID,
            scatter.Visualization.IRREGULAR_GRID,
        ):
            scatter.setVisualization(visualization)
            self.assertIs(scatter.getVisualization(), visualization)

            for name, (x, y, ref_order) in points.items():
                with self.subTest(name=name, visualization=visualization.name):
                    scatter.setData(x, y, numpy.arange(len(x)))
                    self.plot.setGraphTitle(name)
                    self.plot.resetZoom()
                    self.qapp.processEvents()

                    order = scatter.getCurrentVisualizationParameter(
                        scatter.VisualizationParameter.GRID_MAJOR_ORDER
                    )
                    self.assertEqual(ref_order, order)

                    ref_bounds = (x[0], y[0]), (x[-1], y[-1])
                    bounds = scatter.getCurrentVisualizationParameter(
                        scatter.VisualizationParameter.GRID_BOUNDS
                    )
                    self.assertEqual(ref_bounds, bounds)

                    scatter.getCurrentVisualizationParameter(
                        scatter.VisualizationParameter.GRID_SHAPE
                    )

                    self.plot.getXAxis().setLimits(numpy.min(x) - 1, numpy.max(x) + 1)
                    self.plot.getYAxis().setLimits(numpy.min(y) - 1, numpy.max(y) + 1)
                    self.qapp.processEvents()

                    for index, position in enumerate(zip(x, y)):
                        xpixel, ypixel = self.plot.dataToPixel(*position)
                        result = scatter.pick(xpixel, ypixel)
                        self.assertIsNotNone(result)
                        self.assertIs(result.getItem(), scatter)
                        self.assertEqual(result.getIndices(), (index,))

    def testBinnedStatisticVisualization(self):
        """Test binned display"""
        self.plot.addScatter((), (), ())
        scatter = self.plot.getItems()[0]
        scatter.setVisualization(scatter.Visualization.BINNED_STATISTIC)
        self.assertIs(
            scatter.getVisualization(), scatter.Visualization.BINNED_STATISTIC
        )
        self.assertEqual(
            scatter.getVisualizationParameter(
                scatter.VisualizationParameter.BINNED_STATISTIC_FUNCTION
            ),
            "mean",
        )

        self.qapp.processEvents()

        scatter.setData(*numpy.random.random(300).reshape(3, -1))
        self.qapp.processEvents()

        # Update data
        scatter.setData(*numpy.random.random(3000).reshape(3, -1))
        self.qapp.processEvents()

        for reduction in ("count", "sum", "mean"):
            with self.subTest(reduction=reduction):
                scatter.setVisualizationParameter(
                    scatter.VisualizationParameter.BINNED_STATISTIC_FUNCTION, reduction
                )
                self.assertEqual(
                    scatter.getVisualizationParameter(
                        scatter.VisualizationParameter.BINNED_STATISTIC_FUNCTION
                    ),
                    reduction,
                )

                self.qapp.processEvents()


class TestPlotMarker(PlotWidgetTestCase):
    """Basic tests for add*Marker"""

    def setUp(self):
        super().setUp()
        self.plot.getYAxis().setLabel("Rows")
        self.plot.getXAxis().setLabel("Columns")

        self.plot.getXAxis().setAutoScale(False)
        self.plot.getYAxis().setAutoScale(False)
        self.plot.setKeepDataAspectRatio(False)
        self.plot.setLimits(0.0, 100.0, -100.0, 100.0)

    def testPlotMarkerX(self):
        self.plot.setGraphTitle("Markers X")

        markers = [
            (10.0, "blue", False, False),
            (20.0, "red", False, False),
            (40.0, "green", True, False),
            (60.0, "gray", True, True),
            (80.0, "black", False, True),
        ]

        for x, color, select, drag in markers:
            name = str(x)
            if select:
                name += " sel."
            if drag:
                name += " drag"
            self.plot.addXMarker(x, name, name, color, select, drag)
        self.plot.resetZoom()

    def testPlotMarkerY(self):
        self.plot.setGraphTitle("Markers Y")

        markers = [
            (-50.0, "blue", False, False),
            (-30.0, "red", False, False),
            (0.0, "green", True, False),
            (10.0, "gray", True, True),
            (80.0, "black", False, True),
        ]

        for y, color, select, drag in markers:
            name = str(y)
            if select:
                name += " sel."
            if drag:
                name += " drag"
            self.plot.addYMarker(y, name, name, color, select, drag)
        self.plot.resetZoom()

    def testPlotMarkerPt(self):
        self.plot.setGraphTitle("Markers Pt")

        markers = [
            (10.0, -50.0, "blue", False, False),
            (40.0, -30.0, "red", False, False),
            (50.0, 0.0, "green", True, False),
            (50.0, 20.0, "gray", True, True),
            (70.0, 50.0, "black", False, True),
        ]
        for x, y, color, select, drag in markers:
            name = f"{x},{y}"
            if select:
                name += " sel."
            if drag:
                name += " drag"
            self.plot.addMarker(x, y, name, name, color, select, drag)

        self.plot.resetZoom()

    def testPlotMarkerWithoutLegend(self):
        self.plot.setGraphTitle("Markers without legend")
        self.plot.getYAxis().setInverted(True)

        # Markers without legend
        self.plot.addMarker(10, 10)
        self.plot.addMarker(10, 20)
        self.plot.addMarker(40, 50, text="test", symbol=None)
        self.plot.addMarker(40, 50, text="test", symbol="+")
        self.plot.addXMarker(25)
        self.plot.addXMarker(35)
        self.plot.addXMarker(45, text="test")
        self.plot.addYMarker(55)
        self.plot.addYMarker(65)
        self.plot.addYMarker(75, text="test")

        self.plot.resetZoom()

    def testPlotMarkerYAxis(self):
        # Check only the API

        item = self.plot.addMarker(10, 10)
        self.assertEqual(item.getYAxis(), "left")

        item = self.plot.addMarker(10, 10, yaxis="right")
        self.assertEqual(item.getYAxis(), "right")

        item = self.plot.addMarker(10, 10, yaxis="left")
        self.assertEqual(item.getYAxis(), "left")

        item = self.plot.addXMarker(10, yaxis="right")
        self.assertEqual(item.getYAxis(), "right")

        item = self.plot.addXMarker(10, yaxis="left")
        self.assertEqual(item.getYAxis(), "left")

        item = self.plot.addYMarker(10, yaxis="right")
        self.assertEqual(item.getYAxis(), "right")

        item = self.plot.addYMarker(10, yaxis="left")
        self.assertEqual(item.getYAxis(), "left")

        self.plot.resetZoom()

    def test_marker_text_overlapping_view_is_displayed(self):
        self.plot.getXAxis().setAutoScale(False)
        self.plot.getYAxis().setAutoScale(False)

        def redPixelCount():
            # Number of red pixels drawn in the widget
            for _ in range(10):
                self.qapp.processEvents()
            image = convertQImageToArray(self.plot.getWidgetHandle().grab().toImage())
            red = image[..., 0].astype(int)
            green = image[..., 1].astype(int)
            return int(((red > 200) & (green < 60)).sum())

        # Red marker with a long text, far outside a wide view
        self.plot.setLimits(1000.0, 3000.0, 0.0, 10.0)
        self.plot.addMarker(
            -1, 5, legend="m", text="a long marker label", color="red", symbol="o"
        )
        self.assertEqual(redPixelCount(), 0)

        # Zoom in: the marker symbol is outside the view (x starts at 0),
        # but its text extends into the view: the text is drawn.
        self.plot.setLimits(0.0, 10.0, 0.0, 10.0)
        self.assertGreater(redPixelCount(), 0)


# TestPlotItem ################################################################


class TestPlotItem(PlotWidgetTestCase):
    """Basic tests for addItem."""

    # Polygon coordinates and color
    POLYGONS = [  # legend, x coords, y coords, color
        ("triangle", numpy.array((10, 30, 50)), numpy.array((55, 70, 55)), "red"),
        (
            "square",
            numpy.array((10, 10, 50, 50)),
            numpy.array((10, 50, 50, 10)),
            "green",
        ),
        (
            "star",
            numpy.array((60, 70, 80, 60, 80)),
            numpy.array((25, 50, 25, 40, 40)),
            "blue",
        ),
        (
            "2 triangles-simple",
            numpy.array((90.0, 95.0, 100.0, numpy.nan, 90.0, 95.0, 100.0)),
            numpy.array((25.0, 5.0, 25.0, numpy.nan, 30.0, 50.0, 30.0)),
            "pink",
        ),
        (
            "2 triangles-extra NaN",
            numpy.array(
                (
                    numpy.nan,
                    90.0,
                    95.0,
                    100.0,
                    numpy.nan,
                    0.0,
                    90.0,
                    95.0,
                    100.0,
                    numpy.nan,
                )
            ),
            numpy.array(
                (
                    0.0,
                    55.0,
                    70.0,
                    55.0,
                    numpy.nan,
                    numpy.nan,
                    75.0,
                    90.0,
                    75.0,
                    numpy.nan,
                )
            ),
            "black",
        ),
    ]

    # Rectangle coordinantes and color
    RECTANGLES = [  # legend, x coords, y coords, color
        ("square 1", numpy.array((1.0, 10.0)), numpy.array((1.0, 10.0)), "red"),
        ("square 2", numpy.array((10.0, 20.0)), numpy.array((10.0, 20.0)), "green"),
        ("square 3", numpy.array((20.0, 30.0)), numpy.array((20.0, 30.0)), "blue"),
        ("rect 1", numpy.array((1.0, 30.0)), numpy.array((35.0, 40.0)), "black"),
        ("line h", numpy.array((1.0, 30.0)), numpy.array((45.0, 45.0)), "darkRed"),
    ]

    SCALES = Axis.LINEAR, Axis.LOGARITHMIC

    def setUp(self):
        super().setUp()

        self.plot.getYAxis().setLabel("Rows")
        self.plot.getXAxis().setLabel("Columns")
        self.plot.getXAxis().setAutoScale(False)
        self.plot.getYAxis().setAutoScale(False)
        self.plot.setKeepDataAspectRatio(False)
        self.plot.setLimits(0.0, 100.0, -100.0, 100.0)

    def testPlotItemPolygonFill(self):
        for scale in self.SCALES:
            with self.subTest(scale=scale):
                self.plot.clear()
                self.plot.getXAxis().setScale(scale)
                self.plot.getYAxis().setScale(scale)
                self.plot.setGraphTitle("Item Fill %s" % scale)

                for legend, xList, yList, color in self.POLYGONS:
                    self.plot.addShape(
                        xList,
                        yList,
                        legend=legend,
                        replace=False,
                        linestyle="--",
                        shape="polygon",
                        fill=True,
                        color=color,
                    )
                self.plot.resetZoom()

    def testPlotItemPolygonNoFill(self):
        for scale in self.SCALES:
            with self.subTest(scale=scale):
                self.plot.clear()
                self.plot.getXAxis().setScale(scale)
                self.plot.getYAxis().setScale(scale)
                self.plot.setGraphTitle("Item No Fill %s" % scale)

                for legend, xList, yList, color in self.POLYGONS:
                    self.plot.addShape(
                        xList,
                        yList,
                        legend=legend,
                        replace=False,
                        linestyle="--",
                        shape="polygon",
                        fill=False,
                        color=color,
                    )
                self.plot.resetZoom()

    def testPlotItemRectangleFill(self):
        for scale in self.SCALES:
            with self.subTest(scale=scale):
                self.plot.clear()
                self.plot.getXAxis().setScale(scale)
                self.plot.getYAxis().setScale(scale)
                self.plot.setGraphTitle("Rectangle Fill %s" % scale)

                for legend, xList, yList, color in self.RECTANGLES:
                    self.plot.addShape(
                        xList,
                        yList,
                        legend=legend,
                        replace=False,
                        shape="rectangle",
                        fill=True,
                        color=color,
                    )
                self.plot.resetZoom()

    def testPlotItemRectangleNoFill(self):
        for scale in self.SCALES:
            with self.subTest(scale=scale):
                self.plot.clear()
                self.plot.getXAxis().setScale(scale)
                self.plot.getYAxis().setScale(scale)
                self.plot.setGraphTitle("Rectangle No Fill %s" % scale)

                for legend, xList, yList, color in self.RECTANGLES:
                    self.plot.addShape(
                        xList,
                        yList,
                        legend=legend,
                        replace=False,
                        shape="rectangle",
                        fill=False,
                        color=color,
                    )
                self.plot.resetZoom()


##############################################################################
# Log
##############################################################################


class TestPlotEmptyLog(PlotWidgetTestCase):
    """Basic tests for log plot"""

    def testEmptyPlotTitleLabelsLog(self):
        self.plot.setGraphTitle("Empty Log Log")
        self.plot.getXAxis().setLabel("X")
        self.plot.getYAxis().setLabel("Y")
        self.plot.getXAxis()._setLogarithmic(True)
        self.plot.getYAxis()._setLogarithmic(True)
        self.plot.resetZoom()


class TestPlotAxes(TestCaseQt, ParametricTestCase):
    # Test data
    xData = numpy.arange(1, 10)
    yData = xData**2

    def __init__(self, methodName="runTest", backend=None):
        unittest.TestCase.__init__(self, methodName)
        self.__backend = backend

    def setUp(self):
        super().setUp()
        self.plot = PlotWidget(backend=self.__backend)
        # It is not needed to display the plot
        # It saves a lot of time
        # self.plot.show()
        # self.qWaitForWindowExposed(self.plot)

    def tearDown(self):
        self.qapp.processEvents()
        self.plot.setAttribute(qt.Qt.WA_DeleteOnClose)
        self.plot.close()
        del self.plot
        super().tearDown()

    def testDefaultAxes(self):
        axis = self.plot.getXAxis()
        self.assertEqual(axis.getScale(), axis.LINEAR)
        axis = self.plot.getYAxis()
        self.assertEqual(axis.getScale(), axis.LINEAR)
        axis = self.plot.getYAxis(axis="right")
        self.assertEqual(axis.getScale(), axis.LINEAR)

    def testOldPlotAxis_getterSetter(self):
        """Test silx API prior to silx 0.6"""
        x = self.plot.getXAxis()
        y = self.plot.getYAxis()
        p = self.plot

        tests = [
            # setters
            (p.setGraphXLimits, (10, 20), x.getLimits, (10, 20)),
            (p.setGraphYLimits, (10, 20), y.getLimits, (10, 20)),
            (p.setGraphXLabel, "foox", x.getLabel, "foox"),
            (p.setGraphYLabel, "fooy", y.getLabel, "fooy"),
            (p.setYAxisInverted, True, y.isInverted, True),
            (p.setXAxisLogarithmic, True, x.getScale, x.LOGARITHMIC),
            (p.setYAxisLogarithmic, True, y.getScale, y.LOGARITHMIC),
            (p.setXAxisAutoScale, False, x.isAutoScale, False),
            (p.setYAxisAutoScale, False, y.isAutoScale, False),
            # getters
            (x.setLimits, (11, 20), p.getGraphXLimits, (11, 20)),
            (y.setLimits, (11, 20), p.getGraphYLimits, (11, 20)),
            (x.setLabel, "fooxx", p.getGraphXLabel, "fooxx"),
            (y.setLabel, "fooyy", p.getGraphYLabel, "fooyy"),
            (y.setInverted, False, p.isYAxisInverted, False),
            (x.setScale, x.LINEAR, p.isXAxisLogarithmic, False),
            (y.setScale, y.LINEAR, p.isYAxisLogarithmic, False),
            (x.setAutoScale, True, p.isXAxisAutoScale, True),
            (y.setAutoScale, True, p.isYAxisAutoScale, True),
        ]
        for testCase in tests:
            setter, value, getter, expected = testCase
            with self.subTest():
                if setter is not None:
                    if not isinstance(value, tuple):
                        value = (value,)
                    setter(*value)
                if getter is not None:
                    self.assertEqual(getter(), expected)

    def testOldPlotAxis_Logarithmic(self):
        """Test silx API prior to silx 0.6"""
        x = self.plot.getXAxis()
        y = self.plot.getYAxis()
        yright = self.plot.getYAxis(axis="right")

        self.assertEqual(x.getScale(), x.LINEAR)
        self.assertEqual(y.getScale(), x.LINEAR)
        self.assertEqual(yright.getScale(), x.LINEAR)

        self.plot.setXAxisLogarithmic(True)
        self.assertEqual(x.getScale(), x.LOGARITHMIC)
        self.assertEqual(y.getScale(), x.LINEAR)
        self.assertEqual(yright.getScale(), x.LINEAR)
        self.assertEqual(self.plot.isXAxisLogarithmic(), True)
        self.assertEqual(self.plot.isYAxisLogarithmic(), False)

        self.plot.setYAxisLogarithmic(True)
        self.assertEqual(x.getScale(), x.LOGARITHMIC)
        self.assertEqual(y.getScale(), x.LOGARITHMIC)
        self.assertEqual(yright.getScale(), x.LOGARITHMIC)
        self.assertEqual(self.plot.isXAxisLogarithmic(), True)
        self.assertEqual(self.plot.isYAxisLogarithmic(), True)

        yright.setScale(yright.LINEAR)
        self.assertEqual(x.getScale(), x.LOGARITHMIC)
        self.assertEqual(y.getScale(), x.LINEAR)
        self.assertEqual(yright.getScale(), x.LINEAR)
        self.assertEqual(self.plot.isXAxisLogarithmic(), True)
        self.assertEqual(self.plot.isYAxisLogarithmic(), False)

    def testOldPlotAxis_AutoScale(self):
        """Test silx API prior to silx 0.6"""
        x = self.plot.getXAxis()
        y = self.plot.getYAxis()
        yright = self.plot.getYAxis(axis="right")

        self.assertEqual(x.isAutoScale(), True)
        self.assertEqual(y.isAutoScale(), True)
        self.assertEqual(yright.isAutoScale(), True)

        self.plot.setXAxisAutoScale(False)
        self.assertEqual(x.isAutoScale(), False)
        self.assertEqual(y.isAutoScale(), True)
        self.assertEqual(yright.isAutoScale(), True)
        self.assertEqual(self.plot.isXAxisAutoScale(), False)
        self.assertEqual(self.plot.isYAxisAutoScale(), True)

        self.plot.setYAxisAutoScale(False)
        self.assertEqual(x.isAutoScale(), False)
        self.assertEqual(y.isAutoScale(), False)
        self.assertEqual(yright.isAutoScale(), False)
        self.assertEqual(self.plot.isXAxisAutoScale(), False)
        self.assertEqual(self.plot.isYAxisAutoScale(), False)

        yright.setAutoScale(True)
        self.assertEqual(x.isAutoScale(), False)
        self.assertEqual(y.isAutoScale(), True)
        self.assertEqual(yright.isAutoScale(), True)
        self.assertEqual(self.plot.isXAxisAutoScale(), False)
        self.assertEqual(self.plot.isYAxisAutoScale(), True)

    def testOldPlotAxis_Inverted(self):
        """Test silx API prior to silx 0.6"""
        x = self.plot.getXAxis()
        y = self.plot.getYAxis()
        yright = self.plot.getYAxis(axis="right")

        self.assertEqual(x.isInverted(), False)
        self.assertEqual(y.isInverted(), False)
        self.assertEqual(yright.isInverted(), False)

        self.plot.setYAxisInverted(True)
        self.assertEqual(x.isInverted(), False)
        self.assertEqual(y.isInverted(), True)
        self.assertEqual(yright.isInverted(), True)
        self.assertEqual(self.plot.isYAxisInverted(), True)

        yright.setInverted(False)
        self.assertEqual(x.isInverted(), False)
        self.assertEqual(y.isInverted(), False)
        self.assertEqual(yright.isInverted(), False)
        self.assertEqual(self.plot.isYAxisInverted(), False)

    def testLogXWithData(self):
        self.plot.setGraphTitle("Curve X: Log Y: Linear")
        self.plot.addCurve(
            self.xData,
            self.yData,
            legend="curve",
            replace=False,
            resetzoom=True,
            color="green",
            linestyle="-",
            symbol="o",
        )
        axis = self.plot.getXAxis()
        axis.setScale(axis.LOGARITHMIC)

        self.assertEqual(axis.getScale(), axis.LOGARITHMIC)

    def testLogYWithData(self):
        self.plot.setGraphTitle("Curve X: Linear Y: Log")
        self.plot.addCurve(
            self.xData,
            self.yData,
            legend="curve",
            replace=False,
            resetzoom=True,
            color="green",
            linestyle="-",
            symbol="o",
        )
        axis = self.plot.getYAxis()
        axis.setScale(axis.LOGARITHMIC)

        self.assertEqual(axis.getScale(), axis.LOGARITHMIC)
        axis = self.plot.getYAxis(axis="right")
        self.assertEqual(axis.getScale(), axis.LOGARITHMIC)

    def testLogYRightWithData(self):
        self.plot.setGraphTitle("Curve X: Linear Y: Log")
        self.plot.addCurve(
            self.xData,
            self.yData,
            legend="curve",
            replace=False,
            resetzoom=True,
            color="green",
            linestyle="-",
            symbol="o",
        )
        axis = self.plot.getYAxis(axis="right")
        axis.setScale(axis.LOGARITHMIC)

        self.assertEqual(axis.getScale(), axis.LOGARITHMIC)
        axis = self.plot.getYAxis()
        self.assertEqual(axis.getScale(), axis.LOGARITHMIC)

    def testLimitsChanged_setLimits(self):
        self.plot.addCurve(
            self.xData,
            self.yData,
            legend="curve",
            replace=False,
            resetzoom=False,
            color="green",
            linestyle="-",
            symbol="o",
        )
        listener = SignalListener()
        self.plot.getXAxis().sigLimitsChanged.connect(listener.partial(axis="x"))
        self.plot.getYAxis().sigLimitsChanged.connect(listener.partial(axis="y"))
        self.plot.getYAxis(axis="right").sigLimitsChanged.connect(
            listener.partial(axis="y2")
        )
        self.plot.setLimits(0, 1, 0, 1, 0, 1)
        # at least one event per axis
        self.assertEqual(len(set(listener.karguments(argumentName="axis"))), 3)

    def testLimitsChanged_resetZoom(self):
        self.plot.addCurve(
            self.xData,
            self.yData,
            legend="curve",
            replace=False,
            resetzoom=False,
            color="green",
            linestyle="-",
            symbol="o",
        )
        listener = SignalListener()
        self.plot.getXAxis().sigLimitsChanged.connect(listener.partial(axis="x"))
        self.plot.getYAxis().sigLimitsChanged.connect(listener.partial(axis="y"))
        self.plot.getYAxis(axis="right").sigLimitsChanged.connect(
            listener.partial(axis="y2")
        )
        self.plot.resetZoom()
        # at least one event per axis
        self.assertEqual(len(set(listener.karguments(argumentName="axis"))), 3)

    def testLimitsChanged_setXLimit(self):
        self.plot.addCurve(
            self.xData,
            self.yData,
            legend="curve",
            replace=False,
            resetzoom=False,
            color="green",
            linestyle="-",
            symbol="o",
        )
        listener = SignalListener()
        axis = self.plot.getXAxis()
        axis.sigLimitsChanged.connect(listener)
        axis.setLimits(20, 30)
        # at least one event per axis
        self.assertEqual(listener.arguments(callIndex=-1), (20.0, 30.0))
        self.assertEqual(axis.getLimits(), (20.0, 30.0))

    def testLimitsChanged_setYLimit(self):
        self.plot.addCurve(
            self.xData,
            self.yData,
            legend="curve",
            replace=False,
            resetzoom=False,
            color="green",
            linestyle="-",
            symbol="o",
        )
        listener = SignalListener()
        axis = self.plot.getYAxis()
        axis.sigLimitsChanged.connect(listener)
        axis.setLimits(20, 30)
        # at least one event per axis
        self.assertEqual(listener.arguments(callIndex=-1), (20.0, 30.0))
        self.assertEqual(axis.getLimits(), (20.0, 30.0))

    def testLimitsChanged_setYRightLimit(self):
        self.plot.addCurve(
            self.xData,
            self.yData,
            legend="curve",
            replace=False,
            resetzoom=False,
            color="green",
            linestyle="-",
            symbol="o",
        )
        listener = SignalListener()
        axis = self.plot.getYAxis(axis="right")
        axis.sigLimitsChanged.connect(listener)
        axis.setLimits(20, 30)
        # at least one event per axis
        self.assertEqual(listener.arguments(callIndex=-1), (20.0, 30.0))
        self.assertEqual(axis.getLimits(), (20.0, 30.0))

    def testScaleProxy(self):
        listener = SignalListener()
        y = self.plot.getYAxis()
        yright = self.plot.getYAxis(axis="right")
        y.sigScaleChanged.connect(listener.partial("left"))
        yright.sigScaleChanged.connect(listener.partial("right"))
        yright.setScale(yright.LOGARITHMIC)

        self.assertEqual(y.getScale(), y.LOGARITHMIC)
        events = listener.arguments()
        self.assertEqual(len(events), 2)
        self.assertIn(("left", y.LOGARITHMIC), events)
        self.assertIn(("right", y.LOGARITHMIC), events)

    def testAutoScaleProxy(self):
        listener = SignalListener()
        y = self.plot.getYAxis()
        yright = self.plot.getYAxis(axis="right")
        y.sigAutoScaleChanged.connect(listener.partial("left"))
        yright.sigAutoScaleChanged.connect(listener.partial("right"))
        yright.setAutoScale(False)

        self.assertEqual(y.isAutoScale(), False)
        events = listener.arguments()
        self.assertEqual(len(events), 2)
        self.assertIn(("left", False), events)
        self.assertIn(("right", False), events)

    def testInvertedProxy(self):
        listener = SignalListener()
        y = self.plot.getYAxis()
        yright = self.plot.getYAxis(axis="right")
        y.sigInvertedChanged.connect(listener.partial("left"))
        yright.sigInvertedChanged.connect(listener.partial("right"))
        yright.setInverted(True)

        self.assertEqual(y.isInverted(), True)
        events = listener.arguments()
        self.assertEqual(len(events), 2)
        self.assertIn(("left", True), events)
        self.assertIn(("right", True), events)

    def testAxesDisplayedFalse(self):
        """Test coverage on setAxesDisplayed(False)"""
        self.plot.setAxesDisplayed(False)

    def testAxesDisplayedTrue(self):
        """Test coverage on setAxesDisplayed(True)"""
        self.plot.setAxesDisplayed(True)

    def testAxesMargins(self):
        """Test PlotWidget's getAxesMargins and setAxesMargins"""
        self.plot.show()
        self.qWaitForWindowExposed(self.plot)

        margins = self.plot.getAxesMargins()
        self.assertEqual(margins, (0.15, 0.1, 0.1, 0.15))

        for margins in ((0.0, 0.0, 0.0, 0.0), (0.15, 0.1, 0.1, 0.15)):
            with self.subTest(margins=margins):
                self.plot.setAxesMargins(*margins)
                self.qapp.processEvents()
                self.assertEqual(self.plot.getAxesMargins(), margins)

    def testBoundingRectItem(self):
        item = BoundingRect()
        item.setBounds((-1000, 1000, -2000, 2000))
        self.plot.addItem(item)
        self.plot.resetZoom()
        limits = numpy.array(self.plot.getXAxis().getLimits())
        numpy.testing.assert_almost_equal(limits, numpy.array([-1000, 1000]))
        limits = numpy.array(self.plot.getYAxis().getLimits())
        numpy.testing.assert_almost_equal(limits, numpy.array([-2000, 2000]))

    def testBoundingRectRightItem(self):
        item = BoundingRect()
        item.setYAxis("right")
        item.setBounds((-1000, 1000, -2000, 2000))
        self.plot.addItem(item)
        self.plot.resetZoom()
        limits = numpy.array(self.plot.getXAxis().getLimits())
        numpy.testing.assert_almost_equal(limits, numpy.array([-1000, 1000]))
        limits = numpy.array(self.plot.getYAxis("right").getLimits())
        numpy.testing.assert_almost_equal(limits, numpy.array([-2000, 2000]))

    def testBoundingRectArguments(self):
        item = BoundingRect()
        with self.assertRaises(Exception):
            item.setBounds((1000, -1000, -2000, 2000))
        with self.assertRaises(Exception):
            item.setBounds((-1000, 1000, 2000, -2000))

    @pytest.mark.filterwarnings(
        "ignore:Attempting to set identical low and high ylims makes transformation singular; automatically expanding.:UserWarning"
    )
    def testBoundingRectWithLog(self):
        item = BoundingRect()
        self.plot.addItem(item)

        item.setBounds((-1000, 1000, -2000, 2000))
        self.plot.getXAxis()._setLogarithmic(True)
        self.plot.getYAxis()._setLogarithmic(False)
        self.assertEqual(item.getBounds(), (1000, 1000, -2000, 2000))

        item.setBounds((-1000, 1000, -2000, 2000))
        self.plot.getXAxis()._setLogarithmic(False)
        self.plot.getYAxis()._setLogarithmic(True)
        self.assertEqual(item.getBounds(), (-1000, 1000, 2000, 2000))

        item.setBounds((-1000, 0, -2000, 2000))
        self.plot.getXAxis()._setLogarithmic(True)
        self.plot.getYAxis()._setLogarithmic(False)
        self.assertIsNone(item.getBounds())

    @pytest.mark.filterwarnings(
        "ignore:Attempting to set identical low and high ylims makes transformation singular; automatically expanding.:UserWarning"
    )
    def testAxisExtent(self):
        """Test XAxisExtent and yAxisExtent"""
        for cls, axis in (
            (XAxisExtent, self.plot.getXAxis()),
            (YAxisExtent, self.plot.getYAxis()),
        ):
            for range_, logRange in (
                ((2, 3), (2, 3)),
                ((-2, -1), (1, 100)),
                ((-1, 3), (3.0 * 0.9, 3.0 * 1.1)),
            ):
                extent = cls()
                extent.setRange(*range_)
                self.plot.addItem(extent)

                for isLog, plotRange in ((False, range_), (True, logRange)):
                    with self.subTest(cls=cls.__name__, range=range_, isLog=isLog):
                        axis._setLogarithmic(isLog)
                        self.plot.resetZoom()
                        self.qapp.processEvents()
                        self.assertEqual(axis.getLimits(), plotRange)

                axis._setLogarithmic(False)
                self.plot.clear()

    def testAxisLimitOverflow(self):
        """Test setting limis beyond supported range"""
        xaxis, yaxis = self.plot.getXAxis(), self.plot.getYAxis()
        for scale in ("linear", "log"):
            xaxis.setScale(scale)
            yaxis.setScale(scale)
            for limits in ((1e300, 1e308), (-1e308, 1e308), (1e-300, 2e-300)):
                with self.subTest(scale=scale, limits=limits):
                    xaxis.setLimits(*limits)
                    self.qapp.processEvents()
                    self.assertNotEqual(xaxis.getLimits(), limits)
                    yaxis.setLimits(*limits)
                    self.qapp.processEvents()
                    self.assertNotEqual(yaxis.getLimits(), limits)


class TestPlotCurveLog(PlotWidgetTestCase, ParametricTestCase):
    """Basic tests for addCurve with log scale axes"""

    # Test data
    xData = numpy.arange(1000) + 1
    yData = xData**2

    def _setLabels(self):
        self.plot.getXAxis().setLabel("X")
        self.plot.getYAxis().setLabel("X * X")

    def testPlotCurveLogX(self):
        self._setLabels()
        self.plot.getXAxis()._setLogarithmic(True)
        self.plot.setGraphTitle("Curve X: Log Y: Linear")

        self.plot.addCurve(
            self.xData,
            self.yData,
            legend="curve",
            replace=False,
            resetzoom=True,
            color="green",
            linestyle="-",
            symbol="o",
        )

    def testPlotCurveLogY(self):
        self._setLabels()
        self.plot.getYAxis()._setLogarithmic(True)

        self.plot.setGraphTitle("Curve X: Linear Y: Log")

        self.plot.addCurve(
            self.xData,
            self.yData,
            legend="curve",
            replace=False,
            resetzoom=True,
            color="green",
            linestyle="-",
            symbol="o",
        )

    def testPlotCurveLogXY(self):
        self._setLabels()
        self.plot.getXAxis()._setLogarithmic(True)
        self.plot.getYAxis()._setLogarithmic(True)

        self.plot.setGraphTitle("Curve X: Log Y: Log")

        self.plot.addCurve(
            self.xData,
            self.yData,
            legend="curve",
            replace=False,
            resetzoom=True,
            color="green",
            linestyle="-",
            symbol="o",
        )

    def testPlotCurveErrorLogXY(self):
        self.plot.getXAxis()._setLogarithmic(True)
        self.plot.getYAxis()._setLogarithmic(True)

        # Every second error leads to negative number
        errors = numpy.ones_like(self.xData)
        errors[::2] = self.xData[::2] + 1

        tests = [  # name, xerror, yerror
            ("xerror=3", 3, None),
            ("xerror=N array", errors, None),
            ("xerror=Nx1 array", errors.reshape(len(errors), 1), None),
            ("xerror=2xN array", numpy.array((errors, errors)), None),
            ("yerror=6", None, 6),
            ("yerror=N array", None, errors**2),
            ("yerror=Nx1 array", None, (errors**2).reshape(len(errors), 1)),
            ("yerror=2xN array", None, numpy.array((errors, errors)) ** 2),
        ]

        for name, xError, yError in tests:
            with self.subTest(name):
                self.plot.setGraphTitle(name)
                self.plot.addCurve(
                    self.xData,
                    self.yData,
                    legend=name,
                    xerror=xError,
                    yerror=yError,
                    replace=False,
                    resetzoom=True,
                    color="green",
                    linestyle="-",
                    symbol="o",
                )

                self.qapp.processEvents()

                dataMin, dataMax = numpy.min(self.xData), numpy.max(self.xData)
                if xError is not None:
                    if isinstance(xError, numpy.ndarray) and xError.shape[-1] == 1:
                        xError = numpy.ravel(xError)
                    xMinusError = self.xData - numpy.atleast_2d(xError)[0]
                    dataMin = min(dataMin, numpy.min(xMinusError[xMinusError > 0]))
                    xPlusError = self.xData + numpy.atleast_2d(xError)[-1]
                    dataMax = max(dataMax, numpy.max(xPlusError[xPlusError > 0]))
                plotMin, plotMax = self.plot.getXAxis().getLimits()
                assert numpy.allclose((dataMin, dataMax), (plotMin, plotMax))

                dataMin, dataMax = numpy.min(self.yData), numpy.max(self.yData)
                if yError is not None:
                    if isinstance(yError, numpy.ndarray) and yError.shape[-1] == 1:
                        yError = numpy.ravel(yError)

                    yMinusError = self.yData - numpy.atleast_2d(yError)[0]
                    dataMin = min(dataMin, numpy.min(yMinusError[yMinusError > 0]))
                    yPlusError = self.yData + numpy.atleast_2d(yError)[-1]
                    dataMax = max(dataMax, numpy.max(yPlusError[yPlusError > 0]))
                plotMin, plotMax = self.plot.getYAxis().getLimits()
                assert numpy.allclose((dataMin, dataMax), (plotMin, plotMax))

                self.plot.clear()
                self.plot.resetZoom()
                self.qapp.processEvents()

    def testPlotCurveToggleLog(self):
        """Add a curve with negative data and toggle log axis"""
        arange = numpy.arange(1000) + 1
        tests = [  # name, xData, yData
            ("x>0, some negative y", arange, arange - 500),
            ("x>0, y<0", arange, -arange),
            ("some negative x, y>0", arange - 500, arange),
            ("x<0, y>0", -arange, arange),
            ("some negative x and y", arange - 500, arange - 500),
            ("x<0, y<0", -arange, -arange),
        ]

        for name, xData, yData in tests:
            with self.subTest(name):
                self.plot.addCurve(xData, yData, resetzoom=True)
                self.qapp.processEvents()

                # no log axis
                xLim = self.plot.getXAxis().getLimits()
                self.assertEqual(xLim, (min(xData), max(xData)))
                yLim = self.plot.getYAxis().getLimits()
                self.assertEqual(yLim, (min(yData), max(yData)))

                # x axis log
                self.plot.setXAxisLogarithmic(True)
                self.qapp.processEvents()

                xLim = self.plot.getXAxis().getLimits()
                yLim = self.plot.getYAxis().getLimits()
                positives = xData > 0
                if numpy.any(positives):
                    self.assertTrue(
                        numpy.allclose(
                            xLim, (min(xData[positives]), max(xData[positives]))
                        )
                    )
                else:  # No positive x in the curve
                    self.assertEqual(xLim, (1.0, 100.0))
                self.assertEqual(yLim, (min(yData), max(yData)))

                # x axis and y axis log
                previousXLim = self.plot.getXAxis().getLimits()
                previousYLim = self.plot.getYAxis().getLimits()
                self.plot.getYAxis()._setLogarithmic(True)
                self.qapp.processEvents()

                xLim = self.plot.getXAxis().getLimits()
                yLim = self.plot.getYAxis().getLimits()

                self.assertEqual(xLim, previousXLim)
                positives = numpy.logical_and(xData > 0, yData > 0)
                if previousYLim[0] > 0:
                    self.assertEqual(yLim, previousYLim)
                elif numpy.any(positives):
                    expectedLimits = min(yData[positives]), max(yData[positives])
                    self.assertTrue(
                        numpy.allclose(yLim, expectedLimits),
                        f"{yLim} != {expectedLimits}",
                    )
                else:  # No positive x and y in the curve
                    self.assertEqual(yLim, (1.0, 100.0))

                # y axis log
                previousXLim = self.plot.getXAxis().getLimits()
                self.plot.getXAxis()._setLogarithmic(False)
                self.qapp.processEvents()

                xLim = self.plot.getXAxis().getLimits()
                yLim = self.plot.getYAxis().getLimits()
                self.assertEqual(xLim, previousXLim)
                positives = yData > 0
                if numpy.any(positives):
                    self.assertTrue(
                        numpy.allclose(
                            yLim, (min(yData[positives]), max(yData[positives]))
                        )
                    )
                else:  # No positive y in the curve
                    self.assertEqual(yLim, (1.0, 100.0))

                # no log axis
                previousXLim = self.plot.getXAxis().getLimits()
                previousYLim = self.plot.getYAxis().getLimits()
                self.plot.getYAxis()._setLogarithmic(False)
                self.qapp.processEvents()

                xLim = self.plot.getXAxis().getLimits()
                self.assertEqual(xLim, previousXLim)
                yLim = self.plot.getYAxis().getLimits()
                self.assertEqual(yLim, previousYLim)

                self.plot.clear()
                self.plot.resetZoom()
                self.qapp.processEvents()


class TestPlotImageLog(PlotWidgetTestCase):
    """Basic tests for addImage with log scale axes."""

    def setUp(self):
        super().setUp()

        self.plot.getXAxis().setLabel("Columns")
        self.plot.getYAxis().setLabel("Rows")

    def testPlotColormapGrayLogX(self):
        self.plot.getXAxis()._setLogarithmic(True)
        self.plot.setGraphTitle("CMap X: Log Y: Linear")

        colormap = Colormap(name="gray", normalization="linear", vmin=None, vmax=None)
        self.plot.addImage(
            DATA_2D,
            legend="image 1",
            origin=(1.0, 1.0),
            scale=(1.0, 1.0),
            resetzoom=False,
            colormap=colormap,
        )
        self.plot.resetZoom()

    def testPlotColormapGrayLogY(self):
        self.plot.getYAxis()._setLogarithmic(True)
        self.plot.setGraphTitle("CMap X: Linear Y: Log")

        colormap = Colormap(name="gray", normalization="linear", vmin=None, vmax=None)
        self.plot.addImage(
            DATA_2D,
            legend="image 1",
            origin=(1.0, 1.0),
            scale=(1.0, 1.0),
            resetzoom=False,
            colormap=colormap,
        )
        self.plot.resetZoom()

    def testPlotColormapGrayLogXY(self):
        self.plot.getXAxis()._setLogarithmic(True)
        self.plot.getYAxis()._setLogarithmic(True)
        self.plot.setGraphTitle("CMap X: Log Y: Log")

        colormap = Colormap(name="gray", normalization="linear", vmin=None, vmax=None)
        self.plot.addImage(
            DATA_2D,
            legend="image 1",
            origin=(1.0, 1.0),
            scale=(1.0, 1.0),
            resetzoom=False,
            colormap=colormap,
        )
        self.plot.resetZoom()

    def testPlotRgbRgbaLogXY(self):
        self.plot.getXAxis()._setLogarithmic(True)
        self.plot.getYAxis()._setLogarithmic(True)
        self.plot.setGraphTitle("RGB + RGBA X: Log Y: Log")

        rgb = numpy.array(
            (
                ((0, 0, 0), (128, 0, 0), (255, 0, 0)),
                ((0, 128, 0), (0, 128, 128), (0, 128, 255)),
            ),
            dtype=numpy.uint8,
        )

        self.plot.addImage(
            rgb, legend="rgb", origin=(1, 1), scale=(10, 10), resetzoom=False
        )

        rgba = numpy.array(
            (
                ((0, 0, 0, 0.5), (0.5, 0, 0, 1), (1, 0, 0, 0.5)),
                ((0, 0.5, 0, 1), (0, 0.5, 0.5, 1), (0, 1, 1, 0.5)),
            ),
            dtype=numpy.float32,
        )

        self.plot.addImage(
            rgba, legend="rgba", origin=(5.0, 5.0), scale=(10.0, 10.0), resetzoom=False
        )
        self.plot.resetZoom()


class TestPlotMarkerLog(PlotWidgetTestCase):
    """Basic tests for markers on log scales"""

    # Test marker parameters
    markers = [  # x, y, color, selectable, draggable
        (10.0, 10.0, "blue", False, False),
        (20.0, 20.0, "red", False, False),
        (40.0, 100.0, "green", True, False),
        (40.0, 500.0, "gray", True, True),
        (60.0, 800.0, "black", False, True),
    ]

    def setUp(self):
        super().setUp()

        self.plot.getYAxis().setLabel("Rows")
        self.plot.getXAxis().setLabel("Columns")
        self.plot.getXAxis().setAutoScale(False)
        self.plot.getYAxis().setAutoScale(False)
        self.plot.setKeepDataAspectRatio(False)
        self.plot.setLimits(1.0, 100.0, 1.0, 1000.0)
        self.plot.getXAxis()._setLogarithmic(True)
        self.plot.getYAxis()._setLogarithmic(True)

    def testPlotMarkerXLog(self):
        self.plot.setGraphTitle("Markers X, Log axes")

        for x, _, color, select, drag in self.markers:
            name = str(x)
            if select:
                name += " sel."
            if drag:
                name += " drag"
            self.plot.addXMarker(x, name, name, color, select, drag)
        self.plot.resetZoom()

    def testPlotMarkerYLog(self):
        self.plot.setGraphTitle("Markers Y, Log axes")

        for _, y, color, select, drag in self.markers:
            name = str(y)
            if select:
                name += " sel."
            if drag:
                name += " drag"
            self.plot.addYMarker(y, name, name, color, select, drag)
        self.plot.resetZoom()

    def testPlotMarkerPtLog(self):
        self.plot.setGraphTitle("Markers Pt, Log axes")

        for x, y, color, select, drag in self.markers:
            name = f"{x},{y}"
            if select:
                name += " sel."
            if drag:
                name += " drag"
            self.plot.addMarker(x, y, name, name, color, select, drag)
        self.plot.resetZoom()


@pytest.mark.usefixtures("test_options_class_attr")
class TestPlotWidgetSwitchBackend(PlotWidgetTestCase):
    """Test [get|set]Backend to switch backend"""

    @pytest.mark.usefixtures("test_options")
    def testSwitchBackend(self):
        """Test switching a plot with a few items"""
        backends = {"none": "BackendBase", "mpl": "BackendMatplotlibQt"}
        if self.test_options.WITH_GL_TEST:
            backends["gl"] = "BackendOpenGL"

        self.plot.addImage(numpy.arange(100).reshape(10, 10))
        self.plot.addCurve((-3, -2, -1), (1, 2, 3))
        self.plot.resetZoom()
        xlimits = self.plot.getXAxis().getLimits()
        ylimits = self.plot.getYAxis().getLimits()
        items = self.plot.getItems()
        self.assertEqual(len(items), 2)

        for backend, className in backends.items():
            with self.subTest(backend=backend):
                self.plot.setBackend(backend)
                self.plot.replot()

                retrievedBackend = self.plot.getBackend()
                self.assertEqual(type(retrievedBackend).__name__, className)
                self.assertEqual(self.plot.getXAxis().getLimits(), xlimits)
                self.assertEqual(self.plot.getYAxis().getLimits(), ylimits)
                self.assertEqual(self.plot.getItems(), items)


@pytest.mark.usefixtures("use_opengl")
class TestPlotWidget_Gl(TestPlotWidget):
    backend = "gl"


@pytest.mark.usefixtures("use_opengl")
class TestPlotImage_Gl(TestPlotImage):
    backend = "gl"


@pytest.mark.usefixtures("use_opengl")
class TestPlotCurve_Gl(TestPlotCurve):
    backend = "gl"


@pytest.mark.usefixtures("use_opengl")
class TestPlotHistogram_Gl(TestPlotHistogram):
    backend = "gl"


@pytest.mark.usefixtures("use_opengl")
class TestPlotScatter_Gl(TestPlotScatter):
    backend = "gl"


@pytest.mark.usefixtures("use_opengl")
class TestPlotMarker_Gl(TestPlotMarker):
    backend = "gl"


@pytest.mark.usefixtures("use_opengl")
class TestPlotItem_Gl(TestPlotItem):
    backend = "gl"


@pytest.mark.usefixtures("use_opengl")
class TestPlotAxes_Gl(TestPlotAxes):
    backend = "gl"


@pytest.mark.usefixtures("use_opengl")
class TestPlotEmptyLog_Gl(TestPlotEmptyLog):
    backend = "gl"


@pytest.mark.usefixtures("use_opengl")
class TestPlotCurveLog_Gl(TestPlotCurveLog):
    backend = "gl"


@pytest.mark.usefixtures("use_opengl")
class TestPlotImageLog_Gl(TestPlotImageLog):
    backend = "gl"


@pytest.mark.usefixtures("use_opengl")
class TestPlotMarkerLog_Gl(TestPlotMarkerLog):
    backend = "gl"


@pytest.mark.usefixtures("use_pygfx")
class TestPlotWidget_Pygfx(TestPlotWidget):
    backend = "pygfx"


@pytest.mark.usefixtures("use_pygfx")
class TestPlotImage_Pygfx(TestPlotImage):
    backend = "pygfx"


@pytest.mark.usefixtures("use_pygfx")
class TestPlotCurve_Pygfx(TestPlotCurve):
    backend = "pygfx"


@pytest.mark.usefixtures("use_pygfx")
class TestPlotHistogram_Pygfx(TestPlotHistogram):
    backend = "pygfx"


@pytest.mark.usefixtures("use_pygfx")
class TestPlotScatter_Pygfx(TestPlotScatter):
    backend = "pygfx"


@pytest.mark.usefixtures("use_pygfx")
class TestPlotMarker_Pygfx(TestPlotMarker):
    backend = "pygfx"


@pytest.mark.usefixtures("use_pygfx")
class TestPlotItem_Pygfx(TestPlotItem):
    backend = "pygfx"


@pytest.mark.usefixtures("use_pygfx")
class TestPlotAxes_Pygfx(TestPlotAxes):
    backend = "pygfx"


@pytest.mark.usefixtures("use_pygfx")
class TestPlotEmptyLog_Pygfx(TestPlotEmptyLog):
    backend = "pygfx"


@pytest.mark.usefixtures("use_pygfx")
class TestPlotCurveLog_Pygfx(TestPlotCurveLog):
    backend = "pygfx"


@pytest.mark.usefixtures("use_pygfx")
class TestPlotImageLog_Pygfx(TestPlotImageLog):
    backend = "pygfx"


@pytest.mark.usefixtures("use_pygfx")
class TestPlotMarkerLog_Pygfx(TestPlotMarkerLog):
    backend = "pygfx"


def _renderPlot(plot: PlotWidget) -> tuple[numpy.ndarray, float]:
    """Draw the plot now and return its RGB image and device pixel ratio"""
    buffer = io.BytesIO()
    plot.saveGraph(buffer, fileFormat="png")
    image = convertQImageToArray(qt.QImage.fromData(buffer.getvalue(), "png"))
    return image[..., :3], image.shape[0] / plot.getWidgetHandle().height()


def _imagePixels(values, ratio: float) -> tuple[int, ...]:
    """Round widget pixel values to pixels of the rendered image"""
    return tuple(round(value * ratio) for value in values)


def _rgbImage(color, size=10):
    image = numpy.zeros((size, size, 3), dtype=numpy.uint8)
    image[...] = color
    return image


_RED, _BLUE = (255, 0, 0), (0, 0, 255)


@pytest.mark.usefixtures("use_pygfx")
@pytest.mark.parametrize(
    "zFirst,zSecond,expected",
    [(0, 0, _BLUE), (5, 0, _RED)],
)
def testPygfxItemOrder(qWidgetFactory, zFirst, zSecond, expected):
    """Higher z is painted on top, then the item added last"""
    plot = qWidgetFactory(PlotWidget, backend="pygfx")
    plot.addImage(_rgbImage(_RED), legend="first", z=zFirst)
    plot.addImage(_rgbImage(_BLUE), legend="second", z=zSecond)
    plot.setLimits(0, 10, 0, 10)

    image, ratio = _renderPlot(plot)
    x, y = plot.dataToPixel(5, 5)
    assert tuple(image[int(y * ratio), int(x * ratio)]) == expected


@pytest.mark.usefixtures("use_pygfx")
@pytest.mark.parametrize(
    "first,second,expected", [("red", "blue", _RED), ("blue", "red", _BLUE)]
)
def testPygfxPointMarkerOrder(qWidgetFactory, first, second, expected):
    """Point markers are painted in their order, those of the same style too"""
    plot = qWidgetFactory(PlotWidget, backend="pygfx")
    for index, color in enumerate((first, second, first)):
        marker = plot.addMarker(5, 5, legend=str(index), color=color, symbol="s")
        marker.setSymbolSize(20)
    plot.setLimits(0, 10, 0, 10)

    image, ratio = _renderPlot(plot)
    x, y = plot.dataToPixel(5, 5)
    assert tuple(image[int(y * ratio), int(x * ratio)]) == expected


@pytest.mark.usefixtures("use_pygfx")
def testPygfxGrab(qWidgetFactory):
    """Grabbing the widget gets the rendered plot"""
    plot = qWidgetFactory(PlotWidget, backend="pygfx")
    plot.addImage(_rgbImage(_RED))
    plot.setLimits(0, 10, 0, 10)

    image = convertQImageToArray(plot.grab().toImage())[..., :3]
    ratio = image.shape[0] / plot.height()
    x, y = plot.dataToPixel(5, 5)
    assert tuple(image[int(y * ratio), int(x * ratio)]) == _RED


@pytest.mark.usefixtures("use_pygfx")
def testPygfxPanBackReusesObjects(qWidgetFactory, monkeypatch):
    """Panning back and forth draws the views again without creating objects"""
    import pygfx

    plot = qWidgetFactory(PlotWidget, backend="pygfx")
    plot.setLimits(0, 10, 0, 10)
    first = _renderPlot(plot)[0].copy()
    plot.pan("right", 0.1)  # The tick label 0 leaves the view
    _renderPlot(plot)
    plot.pan("left", 0.1)
    _renderPlot(plot)

    created = []
    init = pygfx.WorldObject.__init__

    def countedInit(self, *args, **kwargs):
        created.append(type(self).__name__)
        init(self, *args, **kwargs)

    monkeypatch.setattr(pygfx.WorldObject, "__init__", countedInit)
    for _ in range(2):
        plot.pan("right", 0.1)
        _renderPlot(plot)
        plot.pan("left", 0.1)
        image = _renderPlot(plot)[0]
    assert created == []
    assert numpy.array_equal(image, first)


@pytest.mark.usefixtures("use_pygfx")
def testPygfxCurveAddedAfterImage(qWidgetFactory):
    plot = qWidgetFactory(PlotWidget, backend="pygfx")
    plot.addImage(_rgbImage(_BLUE), legend="image")
    plot.addCurve((0, 10), (5, 5), legend="curve", color="red", linewidth=5, z=0)
    plot.setLimits(0, 10, 0, 10)

    image, ratio = _renderPlot(plot)
    x, y = plot.dataToPixel(5, 5)
    assert tuple(image[int(y * ratio), int(x * ratio)]) == _RED


@pytest.mark.usefixtures("use_pygfx")
@pytest.mark.parametrize(
    "rgba",
    [
        numpy.array((0.5, 0.0, 1.0, 1.0), dtype=numpy.float16),
        numpy.array((32768, 0, 65535, 65535), dtype=numpy.uint16),
    ],
)
def testPygfxRgbaImageDtype(qWidgetFactory, rgba):
    """RGBA images of any floating or uint16 dtype span the full color range"""
    plot = qWidgetFactory(PlotWidget, backend="pygfx")
    plot.addImage(numpy.tile(rgba, (10, 10, 1)))
    plot.setLimits(0, 10, 0, 10)

    image, ratio = _renderPlot(plot)
    x, y = plot.dataToPixel(5, 5)
    red, green, blue = image[int(y * ratio), int(x * ratio)].astype(int)
    assert abs(red - 128) <= 1 and green == 0 and blue == 255


@pytest.mark.usefixtures("use_pygfx")
def testPygfxPlotAreaLayers(qWidgetFactory):
    """Grid and data background are under items, markers are over them"""
    plot = qWidgetFactory(PlotWidget, backend="pygfx")
    plot.setGraphGrid("both")
    plot.setDataBackgroundColor("yellow")
    plot.addImage(_rgbImage(_BLUE), legend="image")
    marker = plot.addYMarker(2, legend="marker", color="red")
    marker.setLineWidth(5)
    plot.setLimits(0, 10, 0, 10)

    image, ratio = _renderPlot(plot)
    x, y = plot.dataToPixel(5, 2)
    assert tuple(image[int(y * ratio), int(x * ratio)]) == _RED

    # Center of the plot area: crosses grid lines, away from ticks and marker
    left, top, width, height = (v * ratio for v in plot.getPlotBoundsInPixels())
    center = image[
        int(top + height * 0.3) : int(top + height * 0.7),
        int(left + width * 0.3) : int(left + width * 0.7),
    ]
    assert numpy.all(center == _BLUE)


@pytest.mark.usefixtures("use_pygfx")
@pytest.mark.parametrize("scale,inverted", [("linear", True), ("log", False)])
def testPygfxOverlayShapePosition(qWidgetFactory, scale, inverted):
    plot = qWidgetFactory(PlotWidget, backend="pygfx")
    plot.setDataBackgroundColor("yellow")
    plot.getXAxis().setScale(scale)
    plot.getYAxis().setScale(scale)
    plot.getYAxis().setInverted(inverted)
    plot.addShape(
        (10, 40),
        (10, 40),
        legend="overlay",
        shape="rectangle",
        color="blue",
        fill=True,
        overlay=True,
    )
    plot.setLimits(1, 100, 1, 100)

    image, ratio = _renderPlot(plot)
    for (x, y), inside in (((20, 20), True), ((20, 70), False), ((70, 20), False)):
        px, py = plot.dataToPixel(x, y)
        px, py = int(px * ratio), int(py * ratio)
        # Wide enough to hold a line of the 20 pixels hatch
        area = image[py - 10 : py + 11, px - 10 : px + 11]
        isYellow = numpy.all(area == (255, 255, 0))
        assert isYellow != inside, (x, y)


@pytest.mark.usefixtures("use_pygfx")
@pytest.mark.parametrize("inverted", [False, True])
def testPygfxRightAxisCurve(qWidgetFactory, inverted):
    """A curve on the right Y axis uses its limits and shows that axis"""
    plot = qWidgetFactory(PlotWidget, backend="pygfx")
    plot.getYAxis().setInverted(inverted)
    plot.addCurve(
        (0, 10), (80, 80), legend="curve", color="red", linewidth=5, yaxis="right"
    )
    plot.setLimits(0, 10, 0, 10, 0, 100)

    image, ratio = _renderPlot(plot)
    assert plot.getYAxis(axis="right").isVisible()
    x, y = plot.dataToPixel(5, 80, axis="right")
    assert tuple(image[int(y * ratio), int(x * ratio)]) == _RED


@pytest.mark.usefixtures("use_pygfx")
def testPygfxImagePixelExact(qWidgetFactory):
    """An image at one texel per pixel is drawn texel for texel, not smoothed"""
    plot = qWidgetFactory(PlotWidget, backend="pygfx")
    left, top, width, height = plot.getPlotBoundsInPixels()
    checkerboard = numpy.indices((height, width)).sum(axis=0) % 2 * 255
    plot.addImage(
        checkerboard.astype(numpy.uint8),
        colormap=Colormap("gray", vmin=0, vmax=255),
    )
    plot.setLimits(0, width, 0, height)

    image, ratio = _renderPlot(plot)
    step = round(ratio)  # Image pixels per widget pixel
    area = image[
        (top + 1) * step : (top + height - 1) * step : step,
        (left + 1) * step : (left + width - 1) * step : step,
    ]
    assert numpy.all((area == 0) | (area == 255))


def _logPlot(qWidgetFactory):
    plot = qWidgetFactory(PlotWidget, backend="pygfx")
    plot.getXAxis().setScale("log")
    plot.getYAxis().setScale("log")
    return plot


@pytest.mark.usefixtures("use_pygfx")
def testPygfxLogAxesMarkers(qWidgetFactory):
    """Markers are drawn and picked at their data position on log axes"""
    plot = _logPlot(qWidgetFactory)
    plot.addYMarker(500, legend="hline", color="red").setLineWidth(5)
    plot.addXMarker(500, legend="vline", color="red").setLineWidth(5)
    plot.addMarker(
        200,
        300,
        legend="point",
        color="red",
        symbol="o",
        draggable=True,
        constraint=lambda x, y: (x, 200),
    )
    plot.setLimits(1, 1000, 1, 1000)

    image, ratio = _renderPlot(plot)
    for name, (x, y) in (
        ("hline", (5, 500)),
        ("vline", (500, 5)),
        ("point", (200, 200)),
    ):
        px, py = plot.dataToPixel(x, y)
        assert tuple(image[int(py * ratio), int(px * ratio)]) == _RED, name
        assert [r.getItem().getName() for r in plot.pickItems(px, py)] == [name]


@pytest.mark.usefixtures("use_pygfx")
def testPygfxLogAxesCurvePick(qWidgetFactory):
    plot = _logPlot(qWidgetFactory)
    plot.addCurve((10, 100), (10, 100), legend="curve", symbol="o", linestyle=" ")
    plot.setLimits(1, 1000, 1, 1000)
    _renderPlot(plot)

    px, py = plot.dataToPixel(100, 100)
    results = [
        (r.getItem().getName(), list(r.getIndices())) for r in plot.pickItems(px, py)
    ]
    assert results == [("curve", [1])]


@pytest.mark.usefixtures("use_pygfx")
@pytest.mark.parametrize(
    "linestyle,position,expected",
    # Between the points, on the second segment, or on no line
    [("-", (75, 50), [[1]]), ("-", (25, 25), []), (" ", (75, 50), [])],
)
def testPygfxCurveSegmentPick(qWidgetFactory, linestyle, position, expected):
    """A line is picked between its points by the index of the segment start,
    as in the OpenGL backend"""
    plot = qWidgetFactory(PlotWidget, backend="pygfx")
    plot.addCurve((0, 50, 100), (0, 100, 0), symbol="o", linestyle=linestyle)
    plot.setLimits(0, 100, 0, 100)
    _renderPlot(plot)

    px, py = plot.dataToPixel(*position)
    assert [list(r.getIndices()) for r in plot.pickItems(px, py)] == expected


@pytest.mark.usefixtures("use_pygfx")
@pytest.mark.parametrize(
    "symbol,linestyle,expected", [("", "-", [[0]]), ("o", " ", [[0]]), ("", " ", [])]
)
def testPygfxOnePointCurvePick(qWidgetFactory, symbol, linestyle, expected):
    """A one-point curve is picked at its point if it has a symbol or a line style"""
    plot = qWidgetFactory(PlotWidget, backend="pygfx")
    plot.addCurve((50,), (50,), symbol=symbol, linestyle=linestyle)
    plot.setLimits(0, 100, 0, 100)
    _renderPlot(plot)

    px, py = plot.dataToPixel(50, 50)
    assert [list(r.getIndices()) for r in plot.pickItems(px, py)] == expected


@pytest.mark.usefixtures("use_pygfx")
@pytest.mark.parametrize(
    "symbol,linestyle,size,expected",
    [("o", " ", 20, [[0]]), ("", "-", 20, [[0]]), ("", "-", 1, [])],
)
def testPygfxCurvePickSize(qWidgetFactory, symbol, linestyle, size, expected):
    """The pick area covers the symbols and the line width, as in the OpenGL backend"""
    plot = qWidgetFactory(PlotWidget, backend="pygfx")
    curve = plot.addCurve(
        (25, 75), (50, 50), symbol=symbol, linestyle=linestyle, linewidth=size
    )
    curve.setSymbolSize(size)
    plot.setLimits(0, 100, 0, 100)
    _renderPlot(plot)

    px, py = plot.dataToPixel(25, 50)
    assert [list(r.getIndices()) for r in plot.pickItems(px + 6, py + 6)] == expected


@pytest.mark.usefixtures("use_pygfx")
def testPygfxMarkerLabelBox(qWidgetFactory):
    """A marker label is the raster of its font in its padded background box"""
    from silx.gui.utils.matplotlib import rasterMathText

    plot = qWidgetFactory(PlotWidget, backend="pygfx")
    plot.setLimits(0, 100, 0, 100)
    font = qt.QFont("DejaVu Sans", 20)
    marker = plot.addXMarker(50, text="Label", color="black")
    marker.setFont(font)
    marker.setBackgroundColor("red")
    image, ratio = _renderPlot(plot)

    x, y = (value + 3 for value in _imagePixels(plot.dataToPixel(50, 100), ratio))
    dpi = plot.getWidgetHandle().getDotsPerInch()
    raster, _ = rasterMathText("Label", font, dpi)
    padding = int(4 * ratio)
    height, width = (size + 2 * padding for size in raster.shape)
    rows, columns = numpy.nonzero(numpy.all(image == _RED, axis=2))
    assert (rows.min(), columns.min()) == (y, x)
    assert (rows.max() + 1 - y, columns.max() + 1 - x) == (height, width)


@pytest.mark.usefixtures("use_pygfx")
@pytest.mark.parametrize("inverted", [False, True])
def testPygfxPointMarkerLabelPosition(qWidgetFactory, inverted):
    """A point marker label is below its right, above it with the Y axis inverted"""
    plot = qWidgetFactory(PlotWidget, backend="pygfx")
    plot.setLimits(0, 100, 0, 100)
    plot.getYAxis().setInverted(inverted)
    marker = plot.addMarker(50, 50, text="Label", color="black", symbol="o")
    marker.setBackgroundColor("red")
    image, ratio = _renderPlot(plot)

    px, py = _imagePixels(plot.dataToPixel(50, 50), ratio)
    rows, columns = numpy.nonzero(numpy.all(image == _RED, axis=2))
    assert columns.min() == px + 3
    if inverted:
        assert rows.max() + 1 == py - 3
    else:
        assert rows.min() == py + 3


@pytest.mark.usefixtures("use_pygfx")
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
        ("caretleft", (False, True, True, True)),
        ("caretright", (True, False, True, True)),
        ("caretup", (True, True, False, True)),
        ("caretdown", (True, True, True, False)),
        ("♥", (True, True, True, True)),
        ("", None),
    ],
)
def testPygfxSymbolShape(qWidgetFactory, kind, symbol, reaches):
    """Each symbol has the shape of the OpenGL backend one, no symbol draws nothing"""
    plot = qWidgetFactory(PlotWidget, backend="pygfx")
    plot.setLimits(0, 100, 0, 100)
    if kind == "curve":
        item = plot.addCurve((50,), (50,), color="red", symbol=symbol, linestyle=" ")
    else:
        item = plot.addMarker(50, 50, color="red", symbol=symbol)
    item.setSymbolSize(20)
    image, ratio = _renderPlot(plot)

    rows, columns = numpy.nonzero((image[..., 0] > 128) & (image[..., 1] < 128))
    if reaches is None:
        assert len(rows) == 0
        return
    x, y = _imagePixels(plot.dataToPixel(50, 50), ratio)
    distances = (x - columns.min(), columns.max() - x, y - rows.min(), rows.max() - y)
    assert tuple(d > 2 for d in distances) == reaches
    if symbol == "♥":  # Notch between the lobes
        assert x not in columns[rows == rows.min()]


@pytest.mark.usefixtures("use_pygfx")
@pytest.mark.parametrize("kind", ["curve", "marker"])
@pytest.mark.parametrize("symbol,points", [("s", 20), ("o", 20), (".", 11)])
def testPygfxSymbolSize(qWidgetFactory, monkeypatch, kind, symbol, points):
    """Symbol size is in points at the current DPI, as with the OpenGL backend"""
    plot = qWidgetFactory(PlotWidget, backend="pygfx")
    widget = plot.getWidgetHandle()
    monkeypatch.setattr(
        widget, "getDotsPerInch", lambda: 144.0 * widget.devicePixelRatioF()
    )
    plot.setLimits(0, 100, 0, 100)
    if kind == "curve":
        item = plot.addCurve((50,), (50,), color="red", symbol=symbol, linestyle=" ")
    else:
        item = plot.addMarker(50, 50, color="red", symbol=symbol)
    item.setSymbolSize(20)
    image, ratio = _renderPlot(plot)

    columns = numpy.nonzero(image[..., 0].astype(int) - image[..., 1] > 10)[1]
    width = columns.max() - columns.min() + 1
    assert abs(width - points * 2 * ratio) <= 1


@pytest.mark.usefixtures("use_pygfx")
def testPygfxSymbolEdges(qWidgetFactory, monkeypatch):
    """As OpenGL points, symbols leave out pixels centered on their right and top edges"""
    plot = qWidgetFactory(PlotWidget, backend="pygfx")
    widget = plot.getWidgetHandle()
    monkeypatch.setattr(
        widget, "getDotsPerInch", lambda: 144.0 * widget.devicePixelRatioF()
    )
    plot.setLimits(0, 100, 0, 100)
    plot.addMarker(50, 50, color="red", symbol="+").setSymbolSize(20)
    image, ratio = _renderPlot(plot)

    size = 40 * ratio // 2 * 2 + 1
    x, y = _imagePixels(plot.dataToPixel(50, 50), ratio)
    rows, columns = numpy.nonzero(image[..., 0].astype(int) - image[..., 1] > 10)
    assert (columns.min(), columns.max()) == (x - size // 2 - 1, x + size // 2 - 1)
    assert (rows.min(), rows.max()) == (y - size // 2, y + size // 2)


@pytest.mark.usefixtures("use_pygfx")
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
def testPygfxLineWidth(qWidgetFactory, monkeypatch, kind, points):
    """Line widths are in points, and at least 1 device pixel as glLineWidth
    draws them, as in the OpenGL backend"""
    plot = qWidgetFactory(PlotWidget, backend="pygfx")
    widget = plot.getWidgetHandle()
    monkeypatch.setattr(
        widget, "getDotsPerInch", lambda: 306.0 * widget.devicePixelRatioF()
    )
    plot.setLimits(0, 100, 0, 100)
    if kind == "curve":
        plot.addCurve(
            (10, 90), (50, 50), color="red", linewidth=points, resetzoom=False
        )
    elif kind == "errorbar":
        plot.addCurve(
            (50,), (50,), xerror=20, color="red", linestyle=" ", resetzoom=False
        )
    elif kind in ("shape", "overlay"):
        plot.addShape(
            (10, 90),
            (50, 50),
            shape="polylines",
            color="red",
            overlay=kind == "overlay",
            linewidth=points,
        )
    else:
        plot.addYMarker(50, color="red").setLineWidth(points)
    image, ratio = _renderPlot(plot)

    x = _imagePixels(plot.dataToPixel(45, 50), ratio)[0]
    _, top, _, height = _imagePixels(plot.getPlotBoundsInPixels(), ratio)
    # Red over white, inside the frame and off the ticks
    coverage = 1 - image[top + 1 : top + height - 1, x, 1] / 255
    width = max(points * 4.25 * ratio, 1)
    assert abs(numpy.count_nonzero(coverage > 0.5) - width) <= 1
    # Anti-aliased edges add no ink
    assert abs(coverage.sum() - width) <= 0.1


@pytest.mark.usefixtures("use_pygfx")
def testPygfxCrosshair(qapp, qWidgetFactory):
    """The crosshair covers the pixel under the mouse, as in the OpenGL backend"""
    plot = qWidgetFactory(PlotWidget, backend="pygfx")
    plot.setLimits(0, 1, 0, 1)
    plot.setGraphCursor(True, color="red", linewidth=1)
    pos = qt.QPointF(*(int(v) for v in plot.dataToPixel(0.3, 0.3)))
    event = qt.QMouseEvent(
        qt.QEvent.MouseMove, pos, pos, qt.Qt.NoButton, qt.Qt.NoButton, qt.Qt.NoModifier
    )
    qapp.sendEvent(plot.getWidgetHandle(), event)
    image, ratio = _renderPlot(plot)

    x, y = _imagePixels((pos.x(), pos.y()), ratio)
    isRed = image[..., 0].astype(int) - image[..., 1] > 100
    assert numpy.nonzero(isRed[y + 10])[0].tolist() == [x]
    assert numpy.nonzero(isRed[:, x + 10])[0].tolist() == [y]


@pytest.mark.usefixtures("use_pygfx")
@pytest.mark.parametrize("grid", [False, True])
def testPygfxFrameLineWidth(qWidgetFactory, grid):
    """Frame and grid lines are 1 device pixel wide, as in the OpenGL backend"""
    plot = qWidgetFactory(PlotWidget, backend="pygfx")
    plot.setLimits(0, 99, 0, 99)
    plot.setGraphGrid(grid)
    image, ratio = _renderPlot(plot)

    x, y = _imagePixels(plot.dataToPixel(40, 45), ratio)
    if not grid:  # Left border, on the pixel left of the plot area
        x = _imagePixels(plot.dataToPixel(0, 45), ratio)[0] - 1
    columns = numpy.nonzero(image[y, x - 5 : x + 5].min(axis=1) < 250)[0] + x - 5
    assert columns.tolist() == [x]


@pytest.mark.usefixtures("use_pygfx")
def testPygfxGridWithoutAxes(qWidgetFactory):
    """The grid is drawn with the axes hidden, as in the OpenGL backend"""
    plot = qWidgetFactory(PlotWidget, backend="pygfx")
    plot.setLimits(0, 99, 0, 99)
    plot.setGraphGrid(True)
    plot.setAxesDisplayed(False)
    image, ratio = _renderPlot(plot)

    x, y = _imagePixels(plot.dataToPixel(40, 45), ratio)
    assert image[y, x - 5 : x + 5].min() < 250


@pytest.mark.usefixtures("use_pygfx")
def testPygfxSaveGraphHidden(qapp, tmp_path):
    """saveGraph renders a plot that is not shown"""
    plot = PlotWidget(backend="pygfx")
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


@pytest.mark.usefixtures("use_pygfx")
def testPygfxTimeSeriesTickDensity(qWidgetFactory, monkeypatch):
    """Time series have 1 tick per inch, as in the OpenGL backend"""
    plot = qWidgetFactory(PlotWidget, backend="pygfx")
    widget = plot.getWidgetHandle()
    monkeypatch.setattr(
        widget, "getDotsPerInch", lambda: 101.6 * widget.devicePixelRatioF()
    )
    plot.getXAxis().setTickMode(TickMode.TIME_SERIES)
    plot.getXAxis().setTimeZone("UTC")
    plot.getXAxis().setLimits(0, 48 * 3600)
    image, ratio = _renderPlot(plot)

    left, top, width, height = _imagePixels(plot.getPlotBoundsInPixels(), ratio)
    assert round(width / ratio / 101.6) == 5
    row = image[top + height - round(3 * ratio), left + 1 : left + width - 1]
    columns = numpy.flatnonzero(row.max(axis=1) < 128) + left + 1
    hours = {round(plot.pixelToData(c / ratio, top / ratio)[0] / 3600) for c in columns}
    assert sorted(hours) == [12, 24, 36]


def _renderLineRow(qWidgetFactory, kind, linestyle):
    """Draw a 4 points wide horizontal line across the plot area.

    Return its middle row and its width, both in device pixels.
    """
    plot = qWidgetFactory(PlotWidget, backend="pygfx")
    plot.setLimits(0, 1, 0, 1)
    if kind == "curve":
        plot.addCurve((0, 1), (0.5, 0.5), linestyle=linestyle, linewidth=4)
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
    image, ratio = _renderPlot(plot)

    left, y = _imagePixels(plot.dataToPixel(0, 0.5), ratio)
    right = _imagePixels(plot.dataToPixel(1, 0.5), ratio)[0]
    row = image[y, left:right].min(axis=1)
    return row, 4 / 72 * plot.getWidgetHandle().getDotsPerInch()


@pytest.mark.usefixtures("use_pygfx")
@pytest.mark.parametrize("kind", ["curve", "gapcolor", "shape"])
def testPygfxLineEnds(qWidgetFactory, kind):
    """Lines end at their points without cap, as in the OpenGL backend"""
    plot = qWidgetFactory(PlotWidget, backend="pygfx")
    if kind == "shape":
        plot.addShape(
            (0.2, 0.8), (0.5, 0.5), shape="polylines", color="black", linewidth=8
        )
    else:
        plot.addCurve((0.2, 0.8), (0.5, 0.5), color="black", linewidth=8)
        if kind == "gapcolor":
            plot.getCurve().setLineStyle("--")
            plot.getCurve().setLineGapColor("black")
    plot.setLimits(0, 1, 0, 1)
    image, ratio = _renderPlot(plot)
    image = image.max(axis=2)

    left, row = _imagePixels(plot.dataToPixel(0.2, 0.5), ratio)
    right = _imagePixels(plot.dataToPixel(0.8, 0.5), ratio)[0]
    assert image[row, left + 2] < 128 and image[row, right - 2] < 128
    assert image[row, left - 2] > 250 and image[row, right + 2] > 250


@pytest.mark.usefixtures("use_pygfx")
def testPygfxErrorBarEnds(qWidgetFactory, monkeypatch):
    """Error bars end at their points without cap, as in the OpenGL backend"""
    plot = qWidgetFactory(PlotWidget, backend="pygfx")
    widget = plot.getWidgetHandle()
    monkeypatch.setattr(
        widget, "getDotsPerInch", lambda: 288.0 * widget.devicePixelRatioF()
    )
    plot.addCurve((50,), (50,), xerror=20, linestyle=" ", resetzoom=False)
    plot.setLimits(0, 100, 0, 100)
    image, ratio = _renderPlot(plot)
    image = image.max(axis=2)

    left, row = _imagePixels(plot.dataToPixel(30, 50), ratio)
    right = _imagePixels(plot.dataToPixel(70, 50), ratio)[0]
    assert image[row, left + 2] < 128 and image[row, right - 2] < 128
    assert image[row, left - 2] > 250 and image[row, right + 2] > 250


@pytest.mark.usefixtures("use_pygfx")
@pytest.mark.parametrize("kind", ["curve", "shape", "marker"])
def testPygfxDashEnds(qWidgetFactory, kind):
    """Dashes end square at their length, as in the OpenGL backend"""
    row = _renderLineRow(qWidgetFactory, kind, (0, (2, 2)))[0]
    runs = numpy.diff(numpy.flatnonzero(numpy.diff(row < 128)))
    # Dashes as long as the gaps
    assert runs.max() - runs.min() <= 1


@pytest.mark.usefixtures("use_pygfx")
@pytest.mark.parametrize("kind", ["curve", "shape", "marker"])
def testPygfxDashLength(qWidgetFactory, kind):
    """Dash lengths scale with the line width, as in the OpenGL backend"""
    row, width = _renderLineRow(qWidgetFactory, kind, (0, (2, 2)))
    runs = numpy.diff(numpy.flatnonzero(numpy.diff(row < 128)))
    # Dashes and gaps twice the line width
    assert numpy.abs(runs - 2 * width).max() <= 1


@pytest.mark.usefixtures("use_pygfx")
@pytest.mark.parametrize("kind", ["curve", "shape", "marker"])
def testPygfxDashOffset(qWidgetFactory, kind):
    """The dash offset moves the pattern back along the line, as in OpenGL"""
    row, width = _renderLineRow(qWidgetFactory, kind, (0, (2, 2)))
    offsetRow = _renderLineRow(qWidgetFactory, kind, (1, (2, 2)))[0]
    # An offset of 1 line width moves the dashes 1 line width to the left
    shift = round(width)
    mismatch = (offsetRow[:-shift] < 128) != (row[shift:] < 128)
    assert mismatch.mean() < 0.2


@pytest.mark.usefixtures("use_pygfx")
@pytest.mark.parametrize("kind", ["curve", "shape", "marker"])
def testPygfxNoLineStyle(qWidgetFactory, kind):
    """An empty linestyle draws no line, as in the OpenGL backend"""
    row = _renderLineRow(qWidgetFactory, kind, "")[0]
    assert row.min() >= 128


@pytest.mark.usefixtures("use_pygfx")
@pytest.mark.parametrize("kind", ["curve", "shape"])
def testPygfxGapColorBetweenDashes(qWidgetFactory, kind):
    """The gap color is drawn only between the dashes, as in the OpenGL backend"""
    plot = qWidgetFactory(PlotWidget, backend="pygfx")
    plot.setLimits(0, 1, 0, 1)
    style = dict(color=(0, 0, 1, 0.5), linestyle=(1, (2, 1, 3, 2)), linewidth=4)
    if kind == "curve":
        plot.addCurve((0, 1), (0.5, 0.5), **style)
        plot.getCurve().setLineGapColor("red")
    else:
        plot.addShape(
            (0, 1), (0.5, 0.5), shape="polylines", fill=False, gapcolor="red", **style
        )
    image, ratio = _renderPlot(plot)

    left, y = _imagePixels(plot.dataToPixel(0, 0.5), ratio)
    right = _imagePixels(plot.dataToPixel(1, 0.5), ratio)[0]
    row = image[y, left:right].astype(int)
    dash = (row[:, 1] > 64) & (row[:, 2] > 192)  # Translucent blue over white
    gap = (row[:, 0] > 192) & (row[:, 1] < 64) & (row[:, 2] < 64)
    assert dash.any() and gap.any()
    # Only the pixels where a dash meets a gap may mix them
    assert numpy.count_nonzero(~(dash | gap)) <= numpy.count_nonzero(numpy.diff(gap))


@pytest.mark.usefixtures("use_pygfx")
@pytest.mark.parametrize("vertical", [False, True])
def testPygfxMarkerDashPhase(qWidgetFactory, vertical):
    """Marker dashes start at the widget edge, as in the OpenGL backend"""
    plot = qWidgetFactory(PlotWidget, backend="pygfx")
    plot.setLimits(0, 1, 0, 1)
    marker = plot.addXMarker(0.5) if vertical else plot.addYMarker(0.5)
    marker.setLineStyle((0, (2, 2)))
    marker.setLineWidth(5)
    image, ratio = _renderPlot(plot)

    x, y = _imagePixels(plot.dataToPixel(0.5, 0.5), ratio)
    left, top, width, height = _imagePixels(plot.getPlotBoundsInPixels(), ratio)
    if vertical:
        pixels = numpy.arange(top, top + height)
        line = image[pixels, x]
    else:
        pixels = numpy.arange(left, left + width)
        line = image[y, pixels]
    width = 5 / 72 * plot.getWidgetHandle().getDotsPerInch()
    # Dashes and gaps of 2 line widths counted from the widget edge
    expected = (pixels + 0.5) / width % 4 < 2
    assert numpy.mean((line.min(axis=1) < 128) != expected) < 0.2


@pytest.mark.usefixtures("use_pygfx")
@pytest.mark.parametrize("shape", ["hline", "vline"])
@pytest.mark.parametrize("x, y", [((0.2, 0.4), (0.3, 0.6)), (0.4, 0.6)])
def testPygfxShapeAxisLine(qWidgetFactory, shape, x, y):
    """hline and vline shapes cross the plot area at their last point"""
    plot = qWidgetFactory(PlotWidget, backend="pygfx")
    plot.setLimits(0, 1, 0, 1)
    plot.addShape(x, y, shape=shape, fill=False, linewidth=3)
    image, ratio = _renderPlot(plot)

    col, row = _imagePixels(plot.dataToPixel(0.4, 0.6), ratio)
    left, top, width, height = _imagePixels(plot.getPlotBoundsInPixels(), ratio)
    if shape == "vline":
        line = image[top : top + height, col]
    else:
        line = image[row, left : left + width]
    assert line.max() < 128


@pytest.mark.usefixtures("use_pygfx")
def testPygfxAlphaBlending(qWidgetFactory):
    """Colors are blended in sRGB as in the OpenGL backend, not in linear light"""
    plot = qWidgetFactory(PlotWidget, backend="pygfx")
    green = numpy.zeros((10, 10, 4), dtype=numpy.uint8)
    green[..., 1], green[..., 3] = 255, 128
    plot.addImage(_rgbImage(_RED), legend="red", z=0)
    plot.addImage(green, legend="green", z=1)
    plot.setLimits(0, 10, 0, 10)
    image, ratio = _renderPlot(plot)

    px, py = _imagePixels(plot.dataToPixel(5, 5), ratio)
    pixel = image[py, px].astype(int)
    assert numpy.abs(pixel - (127, 128, 0)).max() <= 2, pixel


@pytest.mark.usefixtures("use_pygfx")
def testPygfxTrianglesVertexColors(qWidgetFactory):
    """Vertex colors are sRGB, interpolated as in the OpenGL backend"""
    plot = qWidgetFactory(PlotWidget, backend="pygfx")
    plot.addScatter(
        (0, 1, 0, 1),
        (0, 0, 1, 1),
        (0, 1, 0, 1),
        colormap=Colormap("gray", vmin=0, vmax=1),
    )
    plot.getScatter().setVisualization("solid")
    plot.setLimits(0, 1, 0, 1)
    image, ratio = _renderPlot(plot)

    for x in (0.25, 0.5, 0.75):
        px, py = _imagePixels(plot.dataToPixel(x, 0.5), ratio)
        pixel = image[py, px].astype(int)
        assert numpy.abs(pixel - 255 * x).max() <= 3, (x, pixel)


@pytest.mark.usefixtures("use_pygfx")
def testPygfxShapeSubShapes(qWidgetFactory):
    """Not finite points split a shape in sub-shapes, each closed"""
    plot = qWidgetFactory(PlotWidget, backend="pygfx")
    plot.setLimits(0, 1, 0, 1)
    x = (0.1, 0.3, 0.2, numpy.nan, 0.6, 0.9, 0.75)
    y = (0.1, 0.1, 0.3, numpy.nan, 0.6, 0.6, 0.9)
    plot.addShape(x, y, shape="polygon", color="black", fill=False, linewidth=2)
    image, ratio = _renderPlot(plot)
    image = image.max(axis=2)
    for x, y, drawn in ((0.15, 0.2, True), (0.675, 0.75, True), (0.425, 0.5, False)):
        px, py = _imagePixels(plot.dataToPixel(x, y), ratio)
        darkest = image[py - 2 : py + 3, px - 2 : px + 3].min()
        assert (darkest < 128) == drawn, (x, y)


@pytest.mark.usefixtures("use_pygfx")
def testPygfxShapeFillHatch(qWidgetFactory):
    """Shapes are filled with the hatch of OpenGL, a line every 20 pixels"""
    plot = qWidgetFactory(PlotWidget, backend="pygfx")
    plot.setLimits(0, 1, 0, 1)
    plot.addShape((0.2, 0.8), (0.2, 0.8), shape="rectangle", color="black", fill=True)
    image, ratio = _renderPlot(plot)
    image = image.max(axis=2)

    left, top = _imagePixels(plot.dataToPixel(0.2, 0.8), ratio)
    right, bottom = _imagePixels(plot.dataToPixel(0.8, 0.2), ratio)
    rows, columns = numpy.mgrid[top + 3 : bottom - 3, left + 3 : right - 3]
    hatch = (columns + rows + 1 - image.shape[0]) % 20 == 0
    inside = image[rows, columns]
    assert inside[hatch].max() < 128
    assert inside[~hatch].min() > 250


@pytest.mark.usefixtures("use_pygfx")
def testPygfxShapeFillZoomed(qWidgetFactory):
    """The hatch of a shape far larger than the plot area is drawn in it"""
    plot = qWidgetFactory(PlotWidget, backend="pygfx")
    plot.setLimits(0, 1, 0, 1)
    plot.addShape((-1e9, 1e9), (-1e9, 1e9), shape="rectangle", color="black", fill=True)
    image, ratio = _renderPlot(plot)
    image = image.max(axis=2)

    left, top = _imagePixels(plot.dataToPixel(0.1, 0.9), ratio)
    right, bottom = _imagePixels(plot.dataToPixel(0.9, 0.1), ratio)
    rows, columns = numpy.mgrid[top:bottom, left:right]
    hatch = (columns + rows + 1 - image.shape[0]) % 20 == 0
    inside = image[rows, columns]
    assert inside[hatch].max() < 128
    assert inside[~hatch].min() > 250


@pytest.mark.usefixtures("use_pygfx")
def testPygfxShapeFillConcave(qWidgetFactory):
    """Concave polygons are filled inside only"""
    plot = qWidgetFactory(PlotWidget, backend="pygfx")
    plot.setLimits(0, 1, 0, 1)
    x = (0.1, 0.9, 0.9, 0.5, 0.1)
    y = (0.1, 0.1, 0.9, 0.3, 0.9)
    plot.addShape(x, y, shape="polygon", color="black", fill=True)
    image, ratio = _renderPlot(plot)
    image = image.max(axis=2)

    for x, y, filled in ((0.5, 0.2, True), (0.5, 0.7, False)):
        px, py = _imagePixels(plot.dataToPixel(x, y), ratio)
        darkest = image[py - 20 : py + 21, px - 20 : px + 21].min()
        assert (darkest < 128) if filled else (darkest > 250), (x, y)


@pytest.mark.usefixtures("use_pygfx")
def testPygfxErrorBarTicks(qWidgetFactory):
    """Error bars have 7 points ticks at their ends and at the data point"""
    plot = qWidgetFactory(PlotWidget, backend="pygfx")
    plot.addCurve((0.5,), (0.5,), xerror=0.2, yerror=0.2, color="black", linestyle=" ")
    plot.setLimits(0, 1, 0, 1)
    image, ratio = _renderPlot(plot)

    half = int(7 / 72 * plot.getWidgetHandle().getDotsPerInch()) // 2 - 1
    for x, y, vertical in (
        (0.3, 0.5, True),
        (0.5, 0.5, True),
        (0.7, 0.5, True),
        (0.5, 0.3, False),
        (0.5, 0.5, False),
        (0.5, 0.7, False),
    ):
        px, py = _imagePixels(plot.dataToPixel(x, y), ratio)
        if vertical:
            tick = image[py - half : py + half + 1, px]
        else:
            tick = image[py, px - half : px + half + 1]
        assert tick.max() < 128, (x, y)


@pytest.mark.usefixtures("use_pygfx")
def testPygfxOnePointAsymmetricErrorBar(qWidgetFactory):
    """A 2x1 error of one point holds its lower and upper errors"""
    plot = qWidgetFactory(PlotWidget, backend="pygfx")
    plot.addCurve(
        (0.5,),
        (0.5,),
        yerror=numpy.array(((0.1,), (0.3,))),
        color="black",
        linestyle=" ",
    )
    plot.setLimits(0, 1, 0, 1)
    image, ratio = _renderPlot(plot)

    half = int(7 / 72 * plot.getWidgetHandle().getDotsPerInch()) // 2 - 1
    for y, drawn in ((0.4, True), (0.8, True), (0.2, False)):
        px, py = _imagePixels(plot.dataToPixel(0.5, y), ratio)
        tick = image[py, px - half : px + half + 1]
        assert (tick.max() < 128) if drawn else (tick.min() > 250), y


@pytest.mark.usefixtures("use_pygfx")
@pytest.mark.parametrize("color", ["red", numpy.array(((1.0, 0.0, 0.0, 1.0),))])
def testPygfxErrorBarColor(qWidgetFactory, color):
    """Error bars are black whatever the curve color"""
    plot = qWidgetFactory(PlotWidget, backend="pygfx")
    plot.addCurve((0.5,), (0.5,), xerror=0.2, yerror=0.2, color=color)
    plot.setLimits(0, 1, 0, 1)
    image, ratio = _renderPlot(plot)
    px, py = _imagePixels(plot.dataToPixel(0.5, 0.4), ratio)
    assert image[py, px - 2 : px + 3].max(axis=1).min() < 128
    px, py = _imagePixels(plot.dataToPixel(0.4, 0.5), ratio)
    assert image[py - 2 : py + 3, px].max(axis=1).min() < 128


@pytest.mark.usefixtures("use_pygfx")
@pytest.mark.parametrize(
    "color, expected",
    [("red", (255, 0, 0)), (numpy.array(((0.0, 0.0, 1.0, 1.0),) * 2), (0, 0, 0))],
)
def testPygfxCurveFillColor(qWidgetFactory, color, expected):
    """Curve fill has the curve color, and per vertex colors have no fill"""
    plot = qWidgetFactory(PlotWidget, backend="pygfx")
    plot.setDataBackgroundColor("black")
    plot.addCurve((0, 1), (0.5, 0.5), color=color, fill=True)
    plot.setLimits(0, 1, 0, 1)
    image, ratio = _renderPlot(plot)
    px, py = _imagePixels(plot.dataToPixel(0.5, 0.25), ratio)
    assert numpy.abs(image[py, px].astype(int) - expected).max() <= 2, image[py, px]


@pytest.mark.usefixtures("use_pygfx")
@pytest.mark.parametrize("baseline", [None, 0])
def testPygfxCurveFillLogBaseline(qWidgetFactory, baseline):
    """On a log Y axis, a fill to 0 goes down to the bottom of the plot"""
    plot = qWidgetFactory(PlotWidget, backend="pygfx")
    plot.getYAxis().setScale("log")
    plot.addCurve((0, 1), (10, 10), color="red", fill=True, baseline=baseline)
    plot.setLimits(0, 1, 0.1, 100)
    image, ratio = _renderPlot(plot)
    for y in (0.2, 5):
        px, py = _imagePixels(plot.dataToPixel(0.5, y), ratio)
        assert tuple(image[py, px]) == (255, 0, 0), y


@pytest.mark.usefixtures("use_pygfx")
@pytest.mark.parametrize("x, y", [((0, 1), (1, -1)), ((1, 0), (-1, 1))])
def testPygfxCurveFillCrossing(qWidgetFactory, x, y):
    """A fill crossing its baseline covers each side between curve and baseline"""
    plot = qWidgetFactory(PlotWidget, backend="pygfx")
    plot.addCurve(x, y, color="red", fill=True, baseline=0, linestyle=" ")
    plot.setLimits(0, 1, -1, 1)
    image, ratio = _renderPlot(plot)
    points = (
        (0.25, 0.1, True),
        (0.25, -0.1, False),
        (0.75, -0.1, True),
        (0.75, 0.1, False),
    )
    for x, y, filled in points:
        px, py = _imagePixels(plot.dataToPixel(x, y), ratio)
        assert (tuple(image[py, px]) == (255, 0, 0)) == filled, (x, y)


@pytest.mark.usefixtures("use_pygfx")
@pytest.mark.parametrize("x, filled", [((0, 1, 0.5), False), ((0, 1, 0.5, 1), True)])
def testPygfxCurveFillEvenOdd(qWidgetFactory, x, filled):
    """Where the curve goes back along x, the fill follows the even-odd rule"""
    plot = qWidgetFactory(PlotWidget, backend="pygfx")
    plot.setDataBackgroundColor("black")
    y = numpy.ones(len(x))
    plot.addCurve(x, y, color=(1, 0, 0, 0.5), fill=True, baseline=0, linestyle=" ")
    plot.setLimits(0, 1, 0, 2)
    image, ratio = _renderPlot(plot)
    for xPos, expected in ((0.25, (128, 0, 0)), (0.75, (128, 0, 0) if filled else 0)):
        px, py = _imagePixels(plot.dataToPixel(xPos, 0.5), ratio)
        pixel = image[py, px].astype(int)
        assert numpy.abs(pixel - expected).max() <= 2, (xPos, pixel)


def _inkCrop(coverage):
    """coverage cropped to its pixels with ink"""
    rows, columns = numpy.nonzero(coverage > 0.1)
    return coverage[rows.min() : rows.max() + 1, columns.min() : columns.max() + 1]


def _titleCoverage(plot: PlotWidget, text: str) -> numpy.ndarray:
    """Set the plot title and return its cropped ink coverage"""
    plot.setGraphTitle(text)
    image, ratio = _renderPlot(plot)
    top = _imagePixels(plot.getPlotBoundsInPixels(), ratio)[1] - 2  # Above the frame
    width = image.shape[1]
    value = image[:top, width // 4 : 3 * width // 4].min(axis=2) / 255
    return _inkCrop(1 - value)


@pytest.mark.usefixtures("use_opengl", "use_pygfx")
@pytest.mark.parametrize("text", ["HHHH", "\u22121.5", r"$2\theta^2$"])
def testPygfxTextRaster(qWidgetFactory, text):
    """The title is the OpenGL backend raster of the text, pixel for pixel"""
    coverage = _titleCoverage(qWidgetFactory(PlotWidget, backend="pygfx"), text)
    glCoverage = _titleCoverage(qWidgetFactory(PlotWidget, backend="gl"), text)
    assert coverage.shape == glCoverage.shape
    assert numpy.allclose(coverage, glCoverage, atol=0.02)


@pytest.mark.usefixtures("use_pygfx")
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


@pytest.mark.usefixtures("use_opengl", "use_pygfx")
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


_LARGE = 1.79e9


@pytest.mark.usefixtures("use_pygfx")
@pytest.mark.parametrize("kind", ["curve", "scatter", "errorbars", "fill", "solid"])
def testPygfxLargeCoordinates(qWidgetFactory, kind):
    """Items at large coordinates are drawn as precisely as near 0"""
    plot = qWidgetFactory(PlotWidget, backend="pygfx")
    redColormap = Colormap(colors=((1.0, 0.0, 0.0),), vmin=0, vmax=1)
    center = _LARGE + 0.5
    if kind == "curve":
        plot.addCurve((center, center), (_LARGE, _LARGE + 1), color="red", linewidth=5)
    elif kind == "scatter":
        plot.addScatter(
            (center,), (_LARGE + 0.45,), (0,), colormap=redColormap, symbol="s"
        )
        plot.getScatter().setSymbolSize(20)
    elif kind == "errorbars":  # Black, crossing from points out of the plot
        plot.addCurve(
            (_LARGE - 1,), (_LARGE + 0.45,), legend="x", xerror=1.75, linestyle=" "
        )
        plot.addCurve((center,), (_LARGE - 1,), legend="y", yerror=1.75, linestyle=" ")
    elif kind == "fill":
        plot.addCurve(
            (_LARGE, center, _LARGE + 1),
            (_LARGE, center, _LARGE),
            baseline=_LARGE,
            fill=True,
            color="red",
            linestyle=" ",
        )
    else:
        corners = numpy.array(((0.25, 0.75, 0.25, 0.75), (0.25, 0.25, 0.75, 0.75)))
        plot.addScatter(
            _LARGE + corners[0], _LARGE + corners[1], (0,) * 4, colormap=redColormap
        )
        plot.getScatter().setVisualization("solid")
    plot.setLimits(_LARGE, _LARGE + 1, _LARGE, _LARGE + 1)
    image, ratio = _renderPlot(plot)

    def isDrawn(x, y):
        """Whether a line of 1 pixel or more covers that data point"""
        x, y = plot.dataToPixel(x, y)
        col, row = int(x * ratio), int(y * ratio)
        area = image[row - 1 : row + 2, col - 1 : col + 2].astype(int)
        if kind == "errorbars":
            return numpy.all(area < 64, axis=2).any()
        return numpy.all(area == _RED, axis=2).any()

    assert isDrawn(center, _LARGE + 0.45)
    assert not isDrawn(center - 0.4, _LARGE + 0.85)
    assert not isDrawn(center + 0.4, _LARGE + 0.85)


@pytest.mark.usefixtures("use_pygfx")
@pytest.mark.parametrize(
    "visualization,position",
    # On the point, or inside the triangle holding it
    [("points", (0.75, 0.25)), ("solid", (0.7, 0.3))],
)
def testPygfxLargeCoordinatesPick(qWidgetFactory, visualization, position):
    """Items at large coordinates are picked as precisely as near 0"""
    plot = qWidgetFactory(PlotWidget, backend="pygfx")
    offsets = numpy.array(((0.25, 0.75, 0.25, 0.75), (0.25, 0.25, 0.75, 0.75)))
    plot.addScatter(_LARGE + offsets[0], _LARGE + offsets[1], (0, 1, 2, 3))
    plot.getScatter().setVisualization(visualization)
    plot.setLimits(_LARGE, _LARGE + 1, _LARGE, _LARGE + 1)
    _renderPlot(plot)

    def pick(x, y):
        px, py = plot.dataToPixel(_LARGE + x, _LARGE + y)
        return [list(r.getIndices()) for r in plot.pickItems(px, py)]

    results = pick(*position)
    assert len(results) == 1 and 1 in results[0], results
    assert pick(0.1, 0.9) == []


class TestSpecial_ExplicitMplBackend(TestSpecialBackend):
    backend = "mpl"


@pytest.mark.filterwarnings("ignore:All-NaN slice encountered:RuntimeWarning")
@pytest.mark.filterwarnings("ignore:.* converting a masked element to nan.:UserWarning")
@pytest.mark.filterwarnings("ignore:All-NaN axis encountered:RuntimeWarning")
@pytest.mark.parametrize("plotWidget", ("mpl", "gl", "pygfx"), indirect=True)
@pytest.mark.parametrize(
    "xerror,yerror",
    [
        (2, 2),  # Single value
        ((1, 2, 3), (3, 2, 1)),  # Flat array
        (([1], [2], [3]), ([3], [2], [1])),  # Nx1 array
        ([(1, 2, 3), (3, 2, 1)], [(3, 2, 1), (1, 2, 3)]),  # 2xN array
        (-1, -1),  # Negative values
        ((-1, 0, 1), (1, 0, -1)),  # Flat array with negative values
        (-numpy.inf, numpy.inf),  # Infinity error
        (numpy.nan, numpy.nan),  # All NaN
        ((1, numpy.nan, 2), (numpy.nan, 3, 2)),  # Some NaN
    ],
)
def testCurveErrors(qapp, plotWidget, xerror, yerror):
    """Test display of curves with different errors"""
    item = plotWidget.addCurve(x=(1, 2, 3), y=(3, 2, 1), xerror=xerror, yerror=yerror)

    if Version(numpy.version.version) >= Version("1.19.0"):  # Use equal_nan argument
        assert numpy.array_equal(xerror, item.getXErrorData(), equal_nan=True)
        assert numpy.array_equal(yerror, item.getYErrorData(), equal_nan=True)

    plotWidget.resetZoom()
    qapp.processEvents()
    plotWidget.getXAxis().setScale("log")
    plotWidget.getYAxis().setScale("log")


@pytest.mark.parametrize("plotWidget", ("mpl", "gl", "pygfx"), indirect=True)
def testDataToPixelOutsideValidRange(qapp, plotWidget: PlotWidget):
    plotWidget.addCurve(x=(0, 1, 2, 3), y=(0, 1, 4, 9))

    assert plotWidget.dataToPixel(0, 0) is not None

    plotWidget.getXAxis().setScale("log")
    assert plotWidget.dataToPixel(0, 0) is None


@pytest.mark.parametrize("direction", ("left", "right", "up", "down"))
def test_pan_keeps_limits_constraints(qapp, plotWidget: PlotWidget, direction: str):
    plotWidget.getXAxis().setLimitsConstraints(0, 10)
    plotWidget.getYAxis().setLimitsConstraints(0, 10)
    plotWidget.setLimits(0, 10, 0, 10)

    plotWidget.pan(direction, factor=0.5)

    assert plotWidget.getXAxis().getLimits() == (0, 10)
    assert plotWidget.getYAxis().getLimits() == (0, 10)


def test_mpl_replot_with_widget_deleted_during_draw(qapp: qt.QApplication) -> None:
    parents = [qt.QWidget()]
    plotWidget = PlotWidget(parent=parents[0], backend="mpl")
    plotWidget.addCurve(x=(0, 1, 2), y=(0, 1, 2))

    def deleteParent(event: object) -> None:
        # Delete the parent (and with it the plot widget) in the middle of the draw,
        # like the garbage collector can do.
        parents.clear()
        gc.collect()

    plotWidget.getWidgetHandle().mpl_connect("draw_event", deleteParent)

    # This is the actual test: matplotlib calls `self.update()` on the deleted widget
    # at the end of its draw. Without the fix, this raises
    # `RuntimeError: wrapped C/C++ object of type BackendMatplotlibQt has been deleted`.
    plotWidget.replot()
    qapp.processEvents()

    # Make sure the widget was really deleted during the draw
    assert not isValid(plotWidget)


def test_data_range_ignores_added_hidden_item(qapp: qt.QApplication) -> None:
    """Adding a hidden item does not change the data range."""
    plot = PlotWidget(backend="none")
    plot.addCurve((0, 1), (0, 1), legend="visible")
    # The data range is now cached
    assert plot.getDataRange().x == (0, 1)

    hidden = Curve()
    hidden.setData((0, 100), (0, 100))
    hidden.setVisible(False)
    plot.addItem(hidden)

    # The hidden curve does not extend the cached data range
    assert plot.getDataRange() == plot._computeDataRange()
    assert plot.getDataRange().x == (0, 1)
    plot.setAttribute(qt.Qt.WA_DeleteOnClose)
    plot.close()


def _renderGl(plot: PlotWidget) -> tuple[numpy.ndarray, float]:
    """Draw the plot now and return its RGB image and device pixel ratio"""
    pixmap = plot.grab()
    return convertQImageToArray(pixmap.toImage())[..., :3], pixmap.devicePixelRatio()


def _devicePixels(values, ratio: float) -> tuple[int, ...]:
    """Round widget pixel values to device pixels"""
    return tuple(round(value * ratio) for value in values)


@pytest.mark.usefixtures("use_opengl")
@pytest.mark.parametrize("shape", ["hline", "vline"])
@pytest.mark.parametrize("x, y", [((0.2, 0.4), (0.3, 0.6)), (0.4, 0.6)])
def testGlShapeAxisLine(qWidgetFactory, shape, x, y):
    """hline and vline shapes cross the plot area at their last point"""
    plot = qWidgetFactory(PlotWidget, backend="gl")
    plot.setLimits(0, 1, 0, 1)
    plot.addShape(x, y, shape=shape, fill=False, linewidth=3)
    image, ratio = _renderGl(plot)

    col, row = _devicePixels(plot.dataToPixel(0.4, 0.6), ratio)
    left, top, width, height = _devicePixels(plot.getPlotBoundsInPixels(), ratio)
    if shape == "hline":
        line = image[row, left : left + width]
    else:
        line = image[top : top + height, col]
    assert line.max() < 255


@pytest.mark.usefixtures("use_opengl")
def testGlShapeNotFinite(qWidgetFactory):
    """Shapes are drawn as the sub-shapes between their not finite points"""
    plot = qWidgetFactory(PlotWidget, backend="gl")
    plot.setLimits(0, 10, 0, 10)
    x, y = (1, 9, numpy.nan, 1, 9), (2, 2, numpy.nan, 8, 8)
    plot.addShape(x, y, legend="polylines", shape="polylines", fill=False)
    # Not drawn, as its last point is not finite
    plot.addShape((1, 9), (5, numpy.nan), legend="hline", shape="hline", fill=False)
    image, ratio = _renderGl(plot)

    for y in (2, 8):
        col, row = _devicePixels(plot.dataToPixel(5, y), ratio)
        assert image[row - 1 : row + 2, col].min() < 255
    col, row = _devicePixels(plot.dataToPixel(5, 5), ratio)
    assert image[row - 1 : row + 2, col].min() == 255


@pytest.mark.usefixtures("use_opengl")
def testGlTrianglesLargeCoordinates(qWidgetFactory):
    """Triangles at large coordinates are drawn and picked as precisely as near 0"""
    large = 1.79e9
    plot = qWidgetFactory(PlotWidget, backend="gl")
    corners = numpy.array(((0.25, 0.75, 0.25, 0.75), (0.25, 0.25, 0.75, 0.75)))
    plot.addScatter(
        large + corners[0],
        large + corners[1],
        (0,) * 4,
        colormap=Colormap(colors=((1.0, 0.0, 0.0),), vmin=0, vmax=1),
    )
    plot.getScatter().setVisualization("solid")
    plot.setLimits(large, large + 1, large, large + 1)
    image, ratio = _renderGl(plot)

    for x, y, inside in ((0.5, 0.5, True), (0.1, 0.9, False), (0.9, 0.1, False)):
        col, row = _devicePixels(plot.dataToPixel(large + x, large + y), ratio)
        assert numpy.array_equal(image[row, col], (255, 0, 0)) == inside, (x, y)

    px, py = plot.dataToPixel(large + 0.7, large + 0.3)
    results = [list(r.getIndices()) for r in plot.pickItems(px, py)]
    assert len(results) == 1 and 1 in results[0], results
