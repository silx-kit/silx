# /*##########################################################################
#
# Copyright (c) 2004-2025 European Synchrotron Radiation Facility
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
"""Matplotlib Plot backend."""

__authors__ = ["V.A. Sole", "T. Vincent, H. Payno"]
__license__ = "MIT"
__date__ = "21/12/2018"


from typing import Literal
import logging
import datetime as dt
import numbers
import numpy

from .utils import Range, ensureAspectRatio, findDimToKeep
from ... import qt

# First of all init matplotlib and set its backend
from ...utils.matplotlib import (
    DefaultTickFormatter,
    FigureCanvasQTAgg,
    qFontToFontProperties,
)
from matplotlib.container import Container
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle, Polygon
from matplotlib.image import AxesImage
from matplotlib.backend_bases import MouseEvent
from matplotlib.lines import Line2D
from matplotlib.text import Text
from matplotlib.transforms import Bbox
from matplotlib.collections import PathCollection, LineCollection
from matplotlib.ticker import Formatter, Locator
from matplotlib.tri import Triangulation
from matplotlib.collections import TriMesh
from matplotlib import path as mpath
from matplotlib.transforms import Affine2D

from . import BackendBase
from .. import items
from ..items.types import AxisScaleType
from .._utils import FLOAT32_MINPOS
from .._utils.dtime_ticklayout import (
    calcTicks,
    formatDatetimes,
)
from ...qt import inspect as qt_inspect
from .... import config
from silx.gui.colors import RGBAColorType

_logger = logging.getLogger(__name__)


_PATCH_LINESTYLE = {
    "-": "solid",
    "--": "dashed",
    "-.": "dashdot",
    ":": "dotted",
    "": "solid",
    None: "solid",
}
"""Patches do not uses the same matplotlib syntax"""

_MARKER_PATHS = {}
"""Store cached extra marker paths"""

_SPECIAL_MARKERS = {
    "tickleft": 0,
    "tickright": 1,
    "tickup": 2,
    "tickdown": 3,
    "caretleft": 4,
    "caretright": 5,
    "caretup": 6,
    "caretdown": 7,
}


def normalize_linestyle(linestyle):
    """Normalize known old-style linestyle, else return the provided value."""
    return _PATCH_LINESTYLE.get(linestyle, linestyle)


def get_path_from_symbol(symbol):
    """Get the path representation of a symbol, else None if
    it is not provided.

    :param str symbol: Symbol description used by silx
    :rtype: Union[None,matplotlib.path.Path]
    """
    if symbol == "\u2665":
        path = _MARKER_PATHS.get(symbol, None)
        if path is not None:
            return path
        vertices = numpy.array(
            [
                [0, -99],
                [31, -73],
                [47, -55],
                [55, -46],
                [63, -37],
                [94, -2],
                [94, 33],
                [94, 69],
                [71, 89],
                [47, 89],
                [24, 89],
                [8, 74],
                [0, 58],
                [-8, 74],
                [-24, 89],
                [-47, 89],
                [-71, 89],
                [-94, 69],
                [-94, 33],
                [-94, -2],
                [-63, -37],
                [-55, -46],
                [-47, -55],
                [-31, -73],
                [0, -99],
                [0, -99],
            ]
        )
        codes = [mpath.Path.CURVE4] * len(vertices)
        codes[0] = mpath.Path.MOVETO
        codes[-1] = mpath.Path.CLOSEPOLY
        path = mpath.Path(vertices, codes)
        _MARKER_PATHS[symbol] = path
        return path
    return None


class NiceDateLocator(Locator):
    """
    Matplotlib Locator that uses Nice Numbers algorithm (adapted to dates)
    to find the tick locations. This results in the same number behaviour
    as when using the silx Open GL backend.

    Expects the data to be posix timestampes (i.e. seconds since 1970)
    """

    def __init__(self, numTicks=5, tz=None):
        """
        :param numTicks: target number of ticks
        :param datetime.tzinfo tz: optional time zone. None is local time.
        """
        super().__init__()
        self.numTicks = numTicks

        self._spacing = None
        self._unit = None
        self.tz = tz

    @property
    def spacing(self):
        """The current spacing. Will be updated when new tick value are made"""
        return self._spacing

    @property
    def unit(self):
        """The current DtUnit. Will be updated when new tick value are made"""
        return self._unit

    def __call__(self):
        """Return the locations of the ticks"""
        vmin, vmax = self.axis.get_view_interval()
        return self.tick_values(vmin, vmax)

    def tick_values(self, vmin, vmax):
        """Calculates tick values"""
        if vmax < vmin:
            vmin, vmax = vmax, vmin

        # vmin and vmax should be timestamps (i.e. seconds since 1 Jan 1970)
        try:
            dtMin = dt.datetime.fromtimestamp(vmin, tz=self.tz)
            dtMax = dt.datetime.fromtimestamp(vmax, tz=self.tz)
        except ValueError:
            _logger.warning("Data range cannot be displayed with time axis")
            return []

        dtTicks, self._spacing, self._unit = calcTicks(dtMin, dtMax, self.numTicks)

        # Convert datetime back to time stamps.
        ticks = [dtTick.timestamp() for dtTick in dtTicks]
        return ticks


class NiceAutoDateFormatter(Formatter):
    """
    Matplotlib FuncFormatter that is linked to a NiceDateLocator and gives the
    best possible formats given the locators current spacing an date unit.
    """

    def __init__(self, locator, tz=None):
        """
        :param niceDateLocator: a NiceDateLocator object
        :param datetime.tzinfo tz: optional time zone. None is local time.
        """
        super().__init__()
        self.locator = locator
        self.tz = tz

    def __call__(self, x, pos=None):
        """Return the format for tick val *x* at position *pos*
        Expects x to be a POSIX timestamp (seconds since 1 Jan 1970)
        """
        datetime = dt.datetime.fromtimestamp(x, tz=self.tz)
        return formatDatetimes(
            [datetime],
            self.locator.spacing,
            self.locator.unit,
        )[datetime]

    def format_ticks(self, values):
        return tuple(
            formatDatetimes(
                [dt.datetime.fromtimestamp(value, tz=self.tz) for value in values],
                self.locator.spacing,
                self.locator.unit,
            ).values()
        )


class _PickableContainer(Container):
    """Artists container with a :meth:`contains` method"""

    def __init__(self, *args, **kwargs):
        Container.__init__(self, *args, **kwargs)
        self.__zorder = None
        self.__unitsWarningLogged = False

    @property
    def axes(self):
        """Mimin Artist.axes"""
        for child in self.get_children():
            if hasattr(child, "axes"):
                return child.axes
        return None

    def draw(self, *args, **kwargs):
        """artist-like draw to broadcast draw to children"""
        for child in self.get_children():
            child.draw(*args, **kwargs)

    def get_zorder(self):
        """Mimic Artist.get_zorder"""
        return self.__zorder

    def set_zorder(self, z):
        """Mimic Artist.set_zorder to broadcast to children"""
        if z != self.__zorder:
            self.__zorder = z
            for child in self.get_children():
                child.set_zorder(z)

    def contains(self, mouseevent):
        """Mimic Artist.contains, and call it on all children.

        :param mouseevent:
        :return: Picking status and associated information as a dict
        :rtype: (bool,dict)
        """
        # Goes through children from front to back and return first picked one.
        for child in reversed(self.get_children()):
            if isinstance(child, PathCollection):
                picked, info = self._markersContain(child, mouseevent)
            else:
                picked, info = child.contains(mouseevent)
            if picked:
                return picked, info
        return False, {}

    def _markersContain(self, markers, mouseevent):
        """Same as PathCollection.contains, which tests each marker and is
        slow for many markers: only the markers around the mouse are tested.
        """
        paths = markers.get_paths()
        transforms = markers.get_transforms()
        sizes = markers.get_sizes()
        if len(paths) != 1 or len(transforms) != 1 or len(sizes) != 1:
            return markers.contains(mouseevent)

        # Same checks as PathCollection.contains
        figure = markers.figure
        canvas = getattr(mouseevent, "canvas", None)
        if figure is not None and canvas is not None and canvas is not figure.canvas:
            return False, {}  # Mouse event from another canvas
        if not markers.get_visible():
            return False, {}
        if markers.axes is not None:
            _ = markers.axes.viewLim  # Getting viewLim updates it if needed

        if markers.have_units():
            if not self.__unitsWarningLogged:
                self.__unitsWarningLogged = True
                _logger.warning(
                    "Unexpected matplotlib units: using slow picking of markers"
                )
            return markers.contains(mouseevent)
        if len(paths[0].vertices) == 0:
            return False, {}  # No marker, e.g., marker=""

        # Same pick radius as PathCollection.contains
        picker = markers.get_picker()
        if isinstance(picker, numbers.Number) and picker is not True:
            pickradius = float(picker)
        else:
            pickradius = markers.get_pickradius()

        offsets = markers.get_offsets()
        centers = markers.get_offset_transform().transform(offsets)
        # Marker size in pixels, with the pick radius around it,
        # which goes further at sharp corners
        markerTransform = Affine2D(transforms[0]) + markers.get_transform()
        vertices = markerTransform.transform(paths[0].vertices)
        reach = numpy.nanmax(numpy.abs(vertices)) + 5 * max(pickradius, 0) + 1
        with numpy.errstate(invalid="ignore"):
            around = numpy.flatnonzero(
                (numpy.abs(centers[:, 0] - mouseevent.x) <= reach)
                & (numpy.abs(centers[:, 1] - mouseevent.y) <= reach)
            )
        if len(around) == 0:
            return False, {}

        aroundMarkers = PathCollection(
            paths,
            offsets=offsets[around],
            offset_transform=markers.get_offset_transform(),
            pickradius=pickradius,
        )
        aroundMarkers.set_transform(markers.get_transform())
        # Use the same marker size as the last draw (which is used for reach),
        # dpi can have changed since then: retrieve dpi from transforms
        scale = transforms[0][0, 0]
        dpi = 72 * scale / numpy.sqrt(sizes[0]) if sizes[0] > 0 else 72
        aroundMarkers.set_sizes(sizes, dpi)
        if not numpy.allclose(aroundMarkers.get_transforms(), transforms):
            return markers.contains(mouseevent)  # Not the expected transforms
        picked, info = aroundMarkers.contains(mouseevent)
        if not picked:
            return False, {}
        return True, {"ind": around[info["ind"]]}


class _TextWithOffset(Text):
    """Text object which can be displayed at a specific position
    of the plot, but with a pixel offset"""

    def __init__(self, *args, **kwargs):
        Text.__init__(self, *args, **kwargs)
        self.pixel_offset = (0, 0)
        self.__cache = None

    def draw(self, renderer):
        self.__cache = None
        return Text.draw(self, renderer)

    def get_window_extent(self, renderer=None, dpi: float | None = None) -> Bbox:
        self.__cache = None
        return Text.get_window_extent(self, renderer, dpi)

    def __get_xy(self):
        if self.__cache is not None:
            return self.__cache

        align = self.get_horizontalalignment()
        if align == "left":
            xoffset = self.pixel_offset[0]
        elif align == "right":
            xoffset = -self.pixel_offset[0]
        else:
            xoffset = 0

        align = self.get_verticalalignment()
        if align == "top":
            yoffset = -self.pixel_offset[1]
        elif align == "bottom":
            yoffset = self.pixel_offset[1]
        else:
            yoffset = 0

        trans = self.get_transform()
        x = super().convert_xunits(self._x)
        y = super().convert_xunits(self._y)
        pos = x, y

        try:
            invtrans = trans.inverted()
        except numpy.linalg.LinAlgError:
            # Cannot inverse transform, fallback: pos without offset
            self.__cache = None
            return pos

        proj = trans.transform_point(pos)
        proj = proj + numpy.array((xoffset, yoffset))
        pos = invtrans.transform_point(proj)
        self.__cache = pos
        return pos

    def convert_xunits(self, x):
        """Return the pixel position of the annotated point."""
        return self.__get_xy()[0]

    def convert_yunits(self, y):
        """Return the pixel position of the annotated point."""
        return self.__get_xy()[1]


class _MarkerContainer(_PickableContainer):
    """Marker artists container supporting draw/remove and text position update

    :param artists:
        Iterable with either one Line2D or a Line2D and a Text.
        The use of an iterable if enforced by Container being
        a subclass of tuple that defines a specific __new__.
    :param x: X coordinate of the marker (None for horizontal lines)
    :param y: Y coordinate of the marker (None for vertical lines)
    """

    def __init__(self, artists, symbol, x, y, yAxis):
        self.line = artists[0]
        self.text = artists[1] if len(artists) > 1 else None
        self.symbol = symbol
        self.x = x
        self.y = y
        self.yAxis = yAxis

        _PickableContainer.__init__(self, artists)

    def draw(self, *args, **kwargs):
        """artist-like draw to broadcast draw to line and text"""
        self.line.draw(*args, **kwargs)
        if self.text is not None:
            self.text.draw(*args, **kwargs)

    def updateMarkerText(
        self,
        xmin: float,
        xmax: float,
        ymin: float,
        ymax: float,
        yinverted: bool,
    ):
        """Update marker text position and visibility according to plot limits

        :param xmin: X axis lower limit
        :param xmax: X axis upper limit
        :param ymin: Y axis lower limit
        :param ymax: Y axis upper limit
        :param yinverted: True if the y axis is inverted
        """
        if self.text is not None:
            xInView = self.x is None or xmin <= self.x <= xmax
            yInView = self.y is None or ymin <= self.y <= ymax
            markerInView = xInView and yInView

            if self.x is not None and self.y is not None:
                if self.symbol is None:
                    valign = "baseline"
                else:
                    valign = "bottom" if yinverted else "top"
                self.text.set_verticalalignment(valign)

            elif self.y is None:  # vertical line
                # Always display it on top
                center = (ymax + ymin) * 0.5
                pos = (ymax - ymin) * 0.5 * 0.99
                if yinverted:
                    pos = -pos
                self.text.set_y(center + pos)

            elif self.x is None:  # Horizontal line
                delta = abs(xmax - xmin)
                if xmin > xmax:
                    xmax = xmin
                xmax -= 0.005 * delta
                self.text.set_x(xmax)

            # The extent of a hidden text is empty: show the text before the test.
            self.text.set_visible(True)
            if not markerInView:
                textExtent = self.text.get_window_extent()
                textInView = textExtent.overlaps(self.text.axes.bbox)
                self.text.set_visible(textInView)

    def contains(self, mouseevent):
        """Mimic Artist.contains, and call it on the line Artist.

        :param mouseevent:
        :return: Picking status and associated information as a dict
        :rtype: (bool,dict)
        """
        return self.line.contains(mouseevent)


class SecondEdgeColorPatchMixIn:
    """Mix-in class to add a second color for patches with dashed lines"""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._second_edgecolor = None

    def set_second_edgecolor(self, color):
        """Set the second color used to fill dashed edges"""
        self._second_edgecolor = color

    def get_second_edgecolor(self):
        """Returns the second color used to fill dashed edges"""
        return self._second_edgecolor

    def draw(self, renderer):
        linestyle = self.get_linestyle()
        if linestyle == "solid" or self.get_second_edgecolor() is None:
            super().draw(renderer)
            return

        edgecolor = self.get_edgecolor()
        hatch = self.get_hatch()

        self.set_linestyle("solid")
        self.set_edgecolor(self.get_second_edgecolor())
        self.set_hatch(None)
        super().draw(renderer)

        self.set_linestyle(linestyle)
        self.set_edgecolor(edgecolor)
        self.set_hatch(hatch)
        super().draw(renderer)


class Rectangle2EdgeColor(SecondEdgeColorPatchMixIn, Rectangle):
    """Rectangle patch with a second edge color for dashed line"""


class Polygon2EdgeColor(SecondEdgeColorPatchMixIn, Polygon):
    """Polygon patch with a second edge color for dashed line"""


class Image(AxesImage):
    """An AxesImage with a fast path for uint8 RGBA images.

    :param List[float] silx_origin: (ox, oy) Offset of the image.
    :param List[float] silx_scale: (sx, sy) Scale of the image.
    """

    def __init__(self, *args, silx_origin=(0.0, 0.0), silx_scale=(1.0, 1.0), **kwargs):
        super().__init__(*args, **kwargs)
        self.__silx_origin = silx_origin
        self.__silx_scale = silx_scale

    def contains(self, mouseevent):
        """Overridden to fill 'ind' with row and column"""
        inside, info = super().contains(mouseevent)
        if inside:
            x, y = mouseevent.xdata, mouseevent.ydata
            ox, oy = self.__silx_origin
            sx, sy = self.__silx_scale
            height, width = self.get_size()
            column = numpy.clip(int((x - ox) / sx), 0, width - 1)
            row = numpy.clip(int((y - oy) / sy), 0, height - 1)
            info["ind"] = (row,), (column,)
        return inside, info

    def set_data(self, A):
        """Overridden to add a fast path for RGBA unit8 images"""
        A = numpy.asarray(A)
        if A.ndim != 3 or A.shape[2] != 4 or A.dtype != numpy.uint8:
            super().set_data(A)
        else:
            # Call AxesImage.set_data with small data to set attributes
            super().set_data(numpy.zeros((2, 2, 4), dtype=A.dtype))
            self._A = A  # Override stored data


class BackendMatplotlib(BackendBase.BackendBase):
    """Base class for Matplotlib backend without a FigureCanvas.

    For interactive on screen plot, see :class:`BackendMatplotlibQt`.

    See :class:`BackendBase.BackendBase` for public API documentation.
    """

    def __init__(self, plot, parent=None):
        super().__init__(plot, parent)

        self._axesDisplayed = True

        self.fig = Figure(
            layout="tight" if config._MPL_TIGHT_LAYOUT else None,
        )
        self.fig.set_facecolor("w")

        if config._MPL_TIGHT_LAYOUT:
            self.ax = self.fig.add_subplot(label="left")
        else:
            self.ax = self.fig.add_axes([0.15, 0.15, 0.75, 0.75], label="left")
        self.ax2 = self.ax.twinx()
        self.ax2.set_label("right")

        xOffsetText = self.ax.xaxis.get_offset_text()
        xOffsetText.set_weight("heavy")
        xOffsetText.set_fontsize(1.1 * xOffsetText.get_fontsize())

        self.ax.yaxis.OFFSETTEXTPAD = 10
        yOffsetText = self.ax.yaxis.get_offset_text()
        yOffsetText.set_weight("heavy")
        yOffsetText.set_fontsize(1.1 * yOffsetText.get_fontsize())
        yOffsetText.set_ha("right")

        self.ax2.yaxis.OFFSETTEXTPAD = 10
        y2OffsetText = self.ax2.yaxis.get_offset_text()
        y2OffsetText.set_weight("heavy")
        y2OffsetText.set_fontsize(1.1 * y2OffsetText.get_fontsize())
        y2OffsetText.set_ha("left")

        # Make sure background of Axes is displayed
        self.ax2.patch.set_visible(False)
        self.ax.patch.set_visible(True)

        # Set axis zorder=0.5 so grid is displayed at 0.5
        self.ax.set_axisbelow(True)

        # Configure axes tick label formatter
        for axis in (self.ax.yaxis, self.ax.xaxis, self.ax2.yaxis, self.ax2.xaxis):
            axis.set_major_formatter(DefaultTickFormatter())

        # Autoscale is handled manually by the backend
        self.ax.autoscale(enable=False)
        self.ax2.autoscale(enable=False)

        # this works but the figure color is left
        self.ax.set_facecolor("none")
        self.fig.sca(self.ax)

        self._background = None

        self._colormaps = {}

        self._graphCursor = tuple()

        self._enableAxis("right", False)
        self._isXAxisTimeSeries = False

    def getItemsFromBackToFront(self, condition=None):
        """Order as BackendBase + take into account matplotlib Axes structure"""

        def axesOrder(item):
            if item.isOverlay():
                return 2
            elif isinstance(item, items.YAxisMixIn) and item.getYAxis() == "right":
                return 1
            else:
                return 0

        return sorted(
            BackendBase.BackendBase.getItemsFromBackToFront(self, condition=condition),
            key=axesOrder,
        )

    def _overlayItems(self):
        """Generator of backend renderer for overlay items"""
        for item in self._plot.getItems():
            if (
                item.isOverlay()
                and item.isVisible()
                and item._backendRenderer is not None
            ):
                yield item._backendRenderer

    def _hasOverlays(self):
        """Returns whether there is an overlay layer or not.

        The overlay layers contains overlay items and the crosshair.

        :rtype: bool
        """
        if self._graphCursor:
            return True  # There is the crosshair

        for item in self._overlayItems():
            return True  # There is at least one overlay item
        return False

    # Add methods

    def _getMarkerFromSymbol(self, symbol):
        """Returns a marker that can be displayed by matplotlib.

        :param str symbol: A symbol description used by silx
        :rtype: Union[str,int,matplotlib.path.Path]
        """
        path = get_path_from_symbol(symbol)
        if path is not None:
            return path
        num = _SPECIAL_MARKERS.get(symbol, None)
        if num is not None:
            return num
        # This symbol must be supported by matplotlib
        return symbol

    def addCurve(
        self,
        x,
        y,
        color,
        gapcolor,
        symbol,
        linewidth,
        linestyle,
        yaxis,
        xerror,
        yerror,
        fill,
        alpha,
        symbolsize,
        baseline,
    ):
        for parameter in (
            x,
            y,
            color,
            symbol,
            linewidth,
            linestyle,
            yaxis,
            fill,
            alpha,
            symbolsize,
        ):
            assert parameter is not None
        assert yaxis in ("left", "right")

        if len(color) == 4 and type(color[3]) in [int, numpy.uint8, numpy.int8]:
            color = numpy.array(color, dtype=numpy.float64) / 255.0

        if yaxis == "right":
            axes = self.ax2
            self._enableAxis("right", True)
        else:
            axes = self.ax

        pickradius = 3

        artists = []  # All the artists composing the curve

        # First add errorbars if any so they are behind the curve
        if xerror is not None or yerror is not None:
            if hasattr(color, "dtype") and len(color) == len(x):
                errorbarColor = "k"
            else:
                errorbarColor = color

            # Convert error from Nx1 array to 1D array
            if (
                isinstance(xerror, numpy.ndarray)
                and xerror.ndim == 2
                and xerror.shape[1] == 1
            ):
                xerror = numpy.ravel(xerror)
            if (
                isinstance(yerror, numpy.ndarray)
                and yerror.ndim == 2
                and yerror.shape[1] == 1
            ):
                yerror = numpy.ravel(yerror)

            errorbars = axes.errorbar(
                x, y, xerr=xerror, yerr=yerror, linestyle=" ", color=errorbarColor
            )
            artists += list(errorbars.get_children())

        if hasattr(color, "dtype") and len(color) == len(x):
            # scatter plot
            if color.dtype not in [numpy.float32, numpy.float64]:
                actualColor = color / 255.0
            else:
                actualColor = color

            if linestyle not in ["", " ", None]:
                # scatter plot with an actual line ...
                # we need to assign a color ...
                curveList = axes.plot(
                    x,
                    y,
                    linestyle=linestyle,
                    color=actualColor[0],
                    linewidth=linewidth,
                    picker=True,
                    pickradius=pickradius,
                    marker=None,
                )
                artists += list(curveList)

            marker = self._getMarkerFromSymbol(symbol)
            scatter = axes.scatter(
                x,
                y,
                color=actualColor,
                marker=marker,
                picker=True,
                pickradius=pickradius,
                s=symbolsize**2,
            )
            artists.append(scatter)

            if fill:
                if baseline is None:
                    _baseline = FLOAT32_MINPOS
                else:
                    _baseline = baseline
                artists.append(
                    axes.fill_between(
                        x, _baseline, y, facecolor=actualColor[0], linestyle=""
                    )
                )

        else:  # Curve
            curveList = axes.plot(
                x,
                y,
                linestyle=linestyle,
                color=color,
                linewidth=linewidth,
                marker=symbol,
                picker=True,
                pickradius=pickradius,
                markersize=symbolsize,
            )

            if gapcolor is not None:
                for line2d in curveList:
                    line2d.set_gapcolor(gapcolor)
            artists += list(curveList)

            if fill:
                if baseline is None:
                    _baseline = FLOAT32_MINPOS
                else:
                    _baseline = baseline
                artists.append(axes.fill_between(x, _baseline, y, facecolor=color))

        for artist in artists:
            if alpha < 1:
                artist.set_alpha(alpha)

        return _PickableContainer(artists)

    def addImage(self, data, origin, scale, colormap, alpha):
        # Non-uniform image
        # http://wiki.scipy.org/Cookbook/Histograms
        # Non-linear axes
        # http://stackoverflow.com/questions/11488800/non-linear-axes-for-imshow-in-matplotlib
        for parameter in (data, origin, scale):
            assert parameter is not None

        origin = float(origin[0]), float(origin[1])
        scale = float(scale[0]), float(scale[1])
        height, width = data.shape[0:2]

        # All image are shown as RGBA image
        image = Image(
            self.ax,
            interpolation="nearest",
            picker=True,
            origin="lower",
            silx_origin=origin,
            silx_scale=scale,
        )

        if alpha < 1:
            image.set_alpha(alpha)

        # Set image extent
        xmin = origin[0]
        xmax = xmin + scale[0] * width
        if scale[0] < 0.0:
            xmin, xmax = xmax, xmin

        ymin = origin[1]
        ymax = ymin + scale[1] * height
        if scale[1] < 0.0:
            ymin, ymax = ymax, ymin

        image.set_extent((xmin, xmax, ymin, ymax))

        # Set image data
        if scale[0] < 0.0 or scale[1] < 0.0:
            # For negative scale, step by -1
            xstep = 1 if scale[0] >= 0.0 else -1
            ystep = 1 if scale[1] >= 0.0 else -1
            data = data[::ystep, ::xstep]

        if data.ndim == 2:  # Data image, convert to RGBA image
            data = colormap.applyToData(data)
        elif data.dtype == numpy.uint16:
            # Normalize uint16 data to have a similar behavior as opengl backend
            data = data.astype(numpy.float32)
            data /= 65535

        image.set_data(data)
        self.ax.add_artist(image)
        return image

    def addTriangles(self, x, y, triangles, color, alpha):
        for parameter in (x, y, triangles, color, alpha):
            assert parameter is not None

        color = numpy.asarray(color)
        assert color.ndim == 2 and len(color) == len(x)

        if color.dtype not in [numpy.float32, numpy.float64]:
            color = color.astype(numpy.float32) / 255.0

        collection = TriMesh(
            Triangulation(x, y, triangles), alpha=alpha, pickradius=0
        )  # 0 enables picking on filled triangle
        collection.set_color(color)
        self.ax.add_collection(collection)

        return collection

    def addShape(
        self, x, y, shape, color, fill, overlay, linestyle, linewidth, gapcolor
    ):
        if gapcolor is not None and shape not in (
            "rectangle",
            "polygon",
            "polylines",
        ):
            _logger.warning(
                "gapcolor not implemented for %s with matplotlib backend", shape
            )
        xView = numpy.asarray(x)
        yView = numpy.asarray(y)

        linestyle = normalize_linestyle(linestyle)

        if shape == "line":
            item = self.ax.plot(
                x, y, color=color, linestyle=linestyle, linewidth=linewidth, marker=None
            )[0]

        elif shape == "hline":
            if hasattr(y, "__len__"):
                y = y[-1]
            item = self.ax.axhline(
                y, color=color, linestyle=linestyle, linewidth=linewidth
            )

        elif shape == "vline":
            if hasattr(x, "__len__"):
                x = x[-1]
            item = self.ax.axvline(
                x, color=color, linestyle=linestyle, linewidth=linewidth
            )

        elif shape == "rectangle":
            xMin = numpy.nanmin(xView)
            xMax = numpy.nanmax(xView)
            yMin = numpy.nanmin(yView)
            yMax = numpy.nanmax(yView)
            w = xMax - xMin
            h = yMax - yMin
            item = Rectangle2EdgeColor(
                xy=(xMin, yMin),
                width=w,
                height=h,
                fill=False,
                color=color,
                linestyle=linestyle,
                linewidth=linewidth,
            )
            item.set_second_edgecolor(gapcolor)

            if fill:
                item.set_hatch(".")

            self.ax.add_patch(item)

        elif shape in ("polygon", "polylines"):
            points = numpy.array((xView, yView)).T
            if shape == "polygon":
                closed = True
            else:  # shape == 'polylines'
                closed = numpy.all(numpy.equal(points[0], points[-1]))
            item = Polygon2EdgeColor(
                points,
                closed=closed,
                fill=False,
                color=color,
                linestyle=linestyle,
                linewidth=linewidth,
            )
            item.set_second_edgecolor(gapcolor)

            if fill and shape == "polygon":
                item.set_hatch("/")

            self.ax.add_patch(item)

        else:
            raise NotImplementedError("Unsupported item shape %s" % shape)

        if overlay:
            item.set_animated(True)

        return item

    def addMarker(
        self,
        x,
        y,
        text,
        color,
        symbol,
        symbolsize: float,
        linestyle,
        linewidth,
        constraint,
        yaxis,
        font,
        bgcolor: RGBAColorType | None,
    ):
        textArtist = None
        fontProperties = None if font is None else qFontToFontProperties(font)

        xmin, xmax = self.getGraphXLimits()
        ymin, ymax = self.getGraphYLimits(axis=yaxis)

        if yaxis == "left":
            ax = self.ax
        elif yaxis == "right":
            ax = self.ax2
        else:
            assert False

        if bgcolor is None:
            bgcolor = "none"

        marker = self._getMarkerFromSymbol(symbol)
        if x is not None and y is not None:
            line = ax.plot(
                x, y, linestyle=" ", color=color, marker=marker, markersize=symbolsize
            )[-1]

            if text is not None:
                textArtist = _TextWithOffset(
                    x,
                    y,
                    text,
                    color=color,
                    backgroundcolor=bgcolor,
                    horizontalalignment="left",
                    fontproperties=fontProperties,
                )
                if symbol is not None:
                    textArtist.pixel_offset = 10, 3
        elif x is not None:
            line = ax.axvline(x, color=color, linewidth=linewidth, linestyle=linestyle)
            if text is not None:
                # Y position will be updated in updateMarkerText call
                textArtist = _TextWithOffset(
                    x,
                    1.0,
                    text,
                    color=color,
                    backgroundcolor=bgcolor,
                    horizontalalignment="left",
                    verticalalignment="top",
                    fontproperties=fontProperties,
                )
                textArtist.pixel_offset = 5, 3
        elif y is not None:
            line = ax.axhline(y, color=color, linewidth=linewidth, linestyle=linestyle)

            if text is not None:
                # X position will be updated in updateMarkerText call
                textArtist = _TextWithOffset(
                    1.0,
                    y,
                    text,
                    color=color,
                    backgroundcolor=bgcolor,
                    horizontalalignment="right",
                    verticalalignment="top",
                    fontproperties=fontProperties,
                )
                textArtist.pixel_offset = 5, 3
        else:
            raise RuntimeError("A marker must at least have one coordinate")

        line.set_picker(True)
        line.set_pickradius(5)

        # All markers are overlays
        line.set_animated(True)
        if textArtist is not None:
            ax.add_artist(textArtist)
            textArtist.set_animated(True)

        artists = [line] if textArtist is None else [line, textArtist]
        container = _MarkerContainer(artists, symbol, x, y, yaxis)
        container.updateMarkerText(xmin, xmax, ymin, ymax, self.isYAxisInverted())

        return container

    def _updateMarkers(self):
        xmin, xmax = self.ax.get_xbound()
        ymin1, ymax1 = self.ax.get_ybound()
        ymin2, ymax2 = self.ax2.get_ybound()
        yinverted = self.isYAxisInverted()
        for item in self._overlayItems():
            if isinstance(item, _MarkerContainer):
                if item.yAxis == "left":
                    item.updateMarkerText(xmin, xmax, ymin1, ymax1, yinverted)
                else:
                    item.updateMarkerText(xmin, xmax, ymin2, ymax2, yinverted)

    # Remove methods

    def remove(self, item):
        try:
            item.remove()
        except ValueError:
            pass  # Already removed e.g., in set[X|Y]AxisLogarithmic

    # Interaction methods

    def setGraphCursor(self, flag, color, linewidth, linestyle):
        if flag:
            lineh = self.ax.axhline(
                self.ax.get_ybound()[0],
                visible=False,
                color=color,
                linewidth=linewidth,
                linestyle=linestyle,
            )
            lineh.set_animated(True)

            linev = self.ax.axvline(
                self.ax.get_xbound()[0],
                visible=False,
                color=color,
                linewidth=linewidth,
                linestyle=linestyle,
            )
            linev.set_animated(True)

            self._graphCursor = lineh, linev
        else:
            if self._graphCursor:
                lineh, linev = self._graphCursor
                lineh.remove()
                linev.remove()
                self._graphCursor = tuple()

    # Active curve

    def setCurveColor(self, curve, color):
        # Store Line2D and PathCollection
        for artist in curve.get_children():
            if isinstance(artist, (Line2D, LineCollection)):
                artist.set_color(color)
            elif isinstance(artist, PathCollection):
                artist.set_facecolors(color)
                artist.set_edgecolors(color)
            else:
                _logger.warning("setActiveCurve ignoring artist %s", str(artist))

    # Misc.

    def getWidgetHandle(self):
        return self.fig.canvas

    def _enableAxis(self, axis, flag=True):
        """Show/hide Y axis

        :param str axis: Axis name: 'left' or 'right'
        :param bool flag: Default, True
        """
        assert axis in ("right", "left")
        axes = self.ax2 if axis == "right" else self.ax
        axes.get_yaxis().set_visible(flag)

    def replot(self):
        """Do not perform rendering.

        Override in subclass to actually draw something.
        """
        with self._plot._paintContext():
            self._replot()

    def _replot(self):
        """Call from subclass :meth:`replot` to handle updates"""
        # TODO images, markers? scatter plot? move in remove?
        # Right Y axis only support curve for now
        # Hide right Y axis if no line is present
        if not self.ax2.lines:
            self._enableAxis("right", False)

    def _drawOverlays(self):
        """Draw overlays if any."""

        def condition(item):
            return (
                item.isVisible()
                and item._backendRenderer is not None
                and item.isOverlay()
            )

        for item in self.getItemsFromBackToFront(condition=condition):
            if isinstance(item, items.YAxisMixIn) and item.getYAxis() == "right":
                axes = self.ax2
            else:
                axes = self.ax
            axes.draw_artist(item._backendRenderer)

        for item in self._graphCursor:
            self.ax.draw_artist(item)

    def updateZOrder(self):
        """Reorder all items with z order from 0 to 1"""
        items = self.getItemsFromBackToFront(
            lambda item: item.isVisible() and item._backendRenderer is not None
        )
        count = len(items)
        for index, item in enumerate(items):
            if item.getZValue() < 0.5:
                # Make sure matplotlib z order is below the grid (with z=0.5)
                zorder = 0.5 * index / count
            else:  # Make sure matplotlib z order is above the grid (> 0.5)
                zorder = 1.0 + index / count
            if zorder != item._backendRenderer.get_zorder():
                item._backendRenderer.set_zorder(zorder)

    def saveGraph(self, fileName, fileFormat, dpi):
        self.updateZOrder()

        # fileName can be also a StringIO or file instance
        if dpi is not None:
            self.fig.savefig(fileName, format=fileFormat, dpi=dpi)
        else:
            self.fig.savefig(fileName, format=fileFormat)
        self._plot._setDirtyPlot()

    # Graph labels

    def setGraphTitle(self, title):
        self.ax.set_title(title)

    def setGraphXLabel(self, label):
        self.ax.set_xlabel(label)

    def setGraphYLabel(self, label, axis):
        axes = self.ax if axis == "left" else self.ax2
        axes.set_ylabel(label)

    # Graph limits

    def setLimits(
        self,
        xmin: float,
        xmax: float,
        ymin: float,
        ymax: float,
        y2min: float | None = None,
        y2max: float | None = None,
    ):
        if y2min is None or y2max is None:
            y2Range = None
        else:
            y2Range = (y2min, y2max)
        self._setPlotBounds(xRange=(xmin, xmax), yRange=(ymin, ymax), y2Range=y2Range)

    def getGraphXLimits(self) -> Range:
        return self.ax.get_xbound()

    def setGraphXLimits(self, xmin: float, xmax: float):
        self._setPlotBounds(xRange=(xmin, xmax), keepDim="x")

    def getGraphYLimits(self, axis: Literal["left", "right"]) -> Range | None:
        assert axis in ("left", "right")
        ax = self.ax2 if axis == "right" else self.ax

        if not ax.get_visible():
            return None

        return ax.get_ybound()

    def setGraphYLimits(self, ymin: float, ymax: float, axis: Literal["left", "right"]):
        if axis == "right":
            self._setPlotBounds(y2Range=(ymin, ymax), keepDim="y")
        else:
            self._setPlotBounds(yRange=(ymin, ymax), keepDim="y")

    def _setPlotBounds(
        self,
        xRange: Range | None = None,
        yRange: Range | None = None,
        y2Range: Range | None = None,
        keepDim: Literal["x", "y"] | None = None,
    ):
        # Keep data aspect ratio
        if xRange is None:
            xRange = self.ax.get_xbound()
        if yRange is None:
            yRange = self.ax.get_ybound()
        if y2Range is None:
            y2Range = self.ax2.get_ybound()

        if not self.isKeepDataAspectRatio():
            newXRange, newYRange, newY2Range = xRange, yRange, y2Range
        else:
            plotWidth, plotHeight = self.getPlotBoundsInPixels()[2:]
            if keepDim is None:
                xDataRange, yDataRange, _ = self._plot.getDataRange()
                keepDim = findDimToKeep(plotWidth, plotHeight, xDataRange, yDataRange)
            newXRange, newYRange, newY2Range = ensureAspectRatio(
                plotWidth,
                plotHeight,
                xRange,
                yRange,
                y2Range,
                keepDim=keepDim,
            )
        self.ax.set_xbound(*newXRange)
        self.ax.set_ybound(*newYRange)
        self.ax2.set_ybound(*newY2Range)
        # If plot range has changed, then emit signal
        if xRange != newXRange:
            self._plot.getXAxis()._emitLimitsChanged()
        if yRange != newYRange:
            self._plot.getYAxis(axis="left")._emitLimitsChanged()
        if y2Range != newY2Range:
            self._plot.getYAxis(axis="right")._emitLimitsChanged()

        self._updateMarkers()

    # Graph axes

    def __initXAxisFormatterAndLocator(self):
        if self.ax.xaxis.get_scale() != "linear":
            return  # Do not override formatter and locator

        if not self.isXAxisTimeSeries():
            self.ax.xaxis.set_major_formatter(DefaultTickFormatter())
            return

        # We can't use a matplotlib.dates.DateFormatter because it expects
        # the data to be in datetimes. Silx works internally with
        # timestamps (floats).
        locator = NiceDateLocator(tz=self.getXAxisTimeZone())
        self.ax.xaxis.set_major_locator(locator)
        self.ax.xaxis.set_major_formatter(
            NiceAutoDateFormatter(locator, tz=self.getXAxisTimeZone())
        )

    def setXAxisTimeZone(self, tz):
        super().setXAxisTimeZone(tz)

        # Make new formatter and locator with the time zone.
        self.setXAxisTimeSeries(self.isXAxisTimeSeries())

    def isXAxisTimeSeries(self):
        return self._isXAxisTimeSeries

    def setXAxisTimeSeries(self, isTimeSeries):
        self._isXAxisTimeSeries = isTimeSeries
        self.__initXAxisFormatterAndLocator()

    def setXAxisScale(self, scale: AxisScaleType):
        if scale == "log":
            # Workaround for matplotlib 2.1.0 when one tries to set an axis
            # to log scale with both limits <= 0
            # In this case a draw with positive limits is needed first
            xlim = self.ax.get_xbound()
            if xlim[0] <= 0 and xlim[1] <= 0:
                self._setPlotBounds(xRange=(1, 10))
                self.draw()
        self.ax2.set_xscale(scale)
        self.ax.set_xscale(scale)
        self.__initXAxisFormatterAndLocator()

    def setYAxisScale(self, scale: AxisScaleType):
        if scale == "log":
            # Workaround for matplotlib 2.0 issue with negative bounds
            # before switching to log scale
            redraw = False
            for axis, dataRangeIndex in ((self.ax, 1), (self.ax2, 2)):
                ylim = axis.get_ylim()
                if ylim[0] <= 0 or ylim[1] <= 0:
                    dataRange = self._plot.getDataRange()[dataRangeIndex]
                    if dataRange is None:
                        dataRange = 1, 100  # Fallback
                    axis.set_ybound(*dataRange)
                    redraw = True
            if redraw:
                self.draw()
            self.ax2.set_yscale("log")
            self.ax.set_yscale("log")
            return
        self.ax2.set_yscale(scale)
        self.ax.set_yscale(scale)
        if scale == "linear":
            self.ax2.yaxis.set_major_formatter(DefaultTickFormatter())
            self.ax.yaxis.set_major_formatter(DefaultTickFormatter())

    def setYAxisInverted(self, flag: bool):
        if self.ax.yaxis_inverted() != bool(flag):
            self.ax.invert_yaxis()
            self._updateMarkers()

    def isYAxisInverted(self) -> bool:
        return self.ax.yaxis_inverted()

    def setXAxisInverted(self, flag: bool):
        if self.ax.xaxis_inverted() != bool(flag):
            self.ax.invert_xaxis()
            self._updateMarkers()

    def isXAxisInverted(self) -> bool:
        return self.ax.xaxis_inverted()

    def isYRightAxisVisible(self):
        return self.ax2.yaxis.get_visible()

    def setGraphGrid(self, which):
        self.ax.grid(False, which="both")  # Disable all grid first
        if which is not None:
            self.ax.grid(True, which=which)

    # Data <-> Pixel coordinates conversion

    def _getDevicePixelRatio(self) -> float:
        """Compatibility wrapper for devicePixelRatioF"""
        return 1.0

    def _mplToQtPosition(
        self, x: float | numpy.ndarray, y: float | numpy.ndarray
    ) -> tuple[float | numpy.ndarray, float | numpy.ndarray]:
        """Convert matplotlib "display" space coord to Qt widget logical pixel"""
        ratio = self._getDevicePixelRatio()
        # Convert from matplotlib origin (bottom) to Qt origin (top)
        # and apply device pixel ratio
        return x / ratio, (self.fig.get_window_extent().height - y) / ratio

    def _qtToMplPosition(self, x: float, y: float) -> tuple[float, float]:
        """Convert Qt widget logical pixel to matplotlib "display" space coord"""
        ratio = self._getDevicePixelRatio()
        # Apply device pixel ration and
        # convert from Qt origin (top) to matplotlib origin (bottom)
        return x * ratio, self.fig.get_window_extent().height - (y * ratio)

    def dataToPixel(self, x, y, axis):
        ax = self.ax2 if axis == "right" else self.ax
        points = numpy.transpose((x, y))
        displayPos = ax.transData.transform(points).transpose()
        return self._mplToQtPosition(*displayPos)

    def pixelToData(self, x, y, axis):
        ax = self.ax2 if axis == "right" else self.ax
        displayPos = self._qtToMplPosition(x, y)
        return tuple(ax.transData.inverted().transform_point(displayPos))

    def getPlotBoundsInPixels(self):
        bbox = self.ax.get_window_extent()
        # Warning this is not returning int...
        ratio = self._getDevicePixelRatio()
        return tuple(
            int(value / ratio)
            for value in (
                bbox.xmin,
                self.fig.get_window_extent().height - bbox.ymax,
                bbox.width,
                bbox.height,
            )
        )

    def setAxesMargins(self, left: float, top: float, right: float, bottom: float):
        width, height = 1.0 - left - right, 1.0 - top - bottom
        position = left, bottom, width, height

        istight = config._MPL_TIGHT_LAYOUT and (left, top, right, bottom) != (
            0,
            0,
            0,
            0,
        )
        self.fig.set_layout_engine("tight" if istight else None)

        # Toggle display of axes and viewbox rect
        isFrameOn = position != (0.0, 0.0, 1.0, 1.0)
        self.ax.set_frame_on(isFrameOn)
        self.ax2.set_frame_on(isFrameOn)

        self.ax.set_position(position)
        self.ax2.set_position(position)

        self._synchronizeBackgroundColors()
        self._synchronizeForegroundColors()
        self._plot._setDirtyPlot()

    def _synchronizeBackgroundColors(self):
        backgroundColor = self._plot.getBackgroundColor().getRgbF()

        dataBackgroundColor = self._plot.getDataBackgroundColor()
        if dataBackgroundColor.isValid():
            dataBackgroundColor = dataBackgroundColor.getRgbF()
        else:
            dataBackgroundColor = backgroundColor

        if self.ax.get_frame_on():
            self.fig.patch.set_facecolor(backgroundColor)
            self.ax.set_facecolor(dataBackgroundColor)
        else:
            self.fig.patch.set_facecolor(dataBackgroundColor)

    def _synchronizeForegroundColors(self):
        foregroundColor = self._plot.getForegroundColor().getRgbF()

        gridColor = self._plot.getGridColor()
        if gridColor.isValid():
            gridColor = gridColor.getRgbF()
        else:
            gridColor = foregroundColor

        for axes in (self.ax, self.ax2):
            if axes.get_frame_on():
                axes.spines["bottom"].set_color(foregroundColor)
                axes.spines["top"].set_color(foregroundColor)
                axes.spines["right"].set_color(foregroundColor)
                axes.spines["left"].set_color(foregroundColor)
                axes.tick_params(axis="x", colors=foregroundColor)
                axes.tick_params(axis="y", colors=foregroundColor)
                axes.yaxis.label.set_color(foregroundColor)
                axes.xaxis.label.set_color(foregroundColor)
                axes.title.set_color(foregroundColor)

                for line in axes.get_xgridlines():
                    line.set_color(gridColor)

                for line in axes.get_ygridlines():
                    line.set_color(gridColor)
                # axes.grid().set_markeredgecolor(gridColor)

    def setBackgroundColors(self, backgroundColor, dataBackgroundColor):
        self._synchronizeBackgroundColors()

    def setForegroundColors(self, foregroundColor, gridColor):
        self._synchronizeForegroundColors()


class BackendMatplotlibQt(BackendMatplotlib, FigureCanvasQTAgg):
    """QWidget matplotlib backend using a QtAgg canvas.

    It adds fast overlay drawing and mouse event management.
    """

    _sigPostRedisplay = qt.Signal()
    """Signal handling automatic asynchronous replot"""

    def __init__(self, plot, parent=None):
        BackendMatplotlib.__init__(self, plot, parent)
        FigureCanvasQTAgg.__init__(self, self.fig)
        self.setParent(parent)

        FigureCanvasQTAgg.setSizePolicy(
            self, qt.QSizePolicy.Expanding, qt.QSizePolicy.Expanding
        )
        FigureCanvasQTAgg.updateGeometry(self)

        # Make postRedisplay asynchronous using Qt signal
        self._sigPostRedisplay.connect(self.__deferredReplot, qt.Qt.QueuedConnection)

        self._picked = None

        self.mpl_connect("button_press_event", self._onMousePress)
        self.mpl_connect("button_release_event", self._onMouseRelease)
        self.mpl_connect("motion_notify_event", self._onMouseMove)
        self.mpl_connect("scroll_event", self._onMouseWheel)

    def postRedisplay(self):
        self._sigPostRedisplay.emit()

    def __deferredReplot(self):
        # Since this is deferred, makes sure it is still needed
        plot = self._plotRef()
        if plot is not None and plot._getDirtyPlot() and plot.getBackend() is self:
            self.replot()

    def _getDevicePixelRatio(self) -> float:
        """Compatibility wrapper for devicePixelRatioF"""
        if hasattr(self, "devicePixelRatioF"):
            ratio = self.devicePixelRatioF()
        else:  # Qt < 5.6 compatibility
            ratio = float(self.devicePixelRatio())
        # Safety net: avoid returning 0
        return ratio if ratio != 0.0 else 1.0

    # Mouse event forwarding

    _MPL_TO_PLOT_BUTTONS = {1: "left", 2: "middle", 3: "right"}

    def _onMousePress(self, event):
        button = self._MPL_TO_PLOT_BUTTONS.get(event.button, None)
        if button is not None:
            x, y = self._mplToQtPosition(event.x, event.y)
            self._plot.onMousePress(int(x), int(y), button)

    def _onMouseMove(self, event):
        x, y = self._mplToQtPosition(event.x, event.y)
        if self._graphCursor:
            position = self._plot.pixelToData(x, y, axis="left", check=True)
            lineh, linev = self._graphCursor
            if position is not None:
                linev.set_visible(True)
                linev.set_xdata((position[0], position[0]))
                lineh.set_visible(True)
                lineh.set_ydata((position[1], position[1]))
                self._plot._setDirtyPlot(overlayOnly=True)
            elif lineh.get_visible():
                lineh.set_visible(False)
                linev.set_visible(False)
                self._plot._setDirtyPlot(overlayOnly=True)
            # onMouseMove must trigger replot if dirty flag is raised

        self._plot.onMouseMove(int(x), int(y))

    def _onMouseRelease(self, event):
        button = self._MPL_TO_PLOT_BUTTONS.get(event.button, None)
        if button is not None:
            x, y = self._mplToQtPosition(event.x, event.y)
            self._plot.onMouseRelease(int(x), int(y), button)

    def _onMouseWheel(self, event):
        x, y = self._mplToQtPosition(event.x, event.y)
        self._plot.onMouseWheel(int(x), int(y), event.step)

    def leaveEvent(self, event):
        """QWidget event handler"""
        try:
            plot = self._plot
        except RuntimeError:
            pass
        else:
            plot.onMouseLeaveWidget()

    # picking

    def pickItem(self, x, y, item):
        xDisplay, yDisplay = self._qtToMplPosition(x, y)
        mouseEvent = MouseEvent(
            "button_press_event", self, int(xDisplay), int(yDisplay)
        )
        # Override axes and data position with the axes
        mouseEvent.inaxes = item.axes
        mouseEvent.xdata, mouseEvent.ydata = self.pixelToData(
            x, y, axis="left" if item.axes is self.ax else "right"
        )
        if isinstance(item, TriMesh):
            return self._pickTriMesh(item, mouseEvent)

        picked, info = item.contains(mouseEvent)
        if not picked:
            return None
        return info.get("ind", ())  # Returns indices if any

    def _pickTriMesh(self, item, mouseEvent):
        """Returns the indices of the points of the triangle under the mouse.

        This does the same test as TriMesh.contains, which tests the path of
        each triangle and is slow for large meshes.

        :returns: Indices of the triangle points sorted from furthest to
            closest to the mouse, or None if no triangle is picked
        """
        triangulation = item._triangulation
        triangles = triangulation.get_masked_triangles()
        transform = item.get_transform()
        x, y = mouseEvent.x, mouseEvent.y

        if transform.is_separable:
            # Only keep the triangles whose bounding box contains the mouse
            with numpy.errstate(invalid="ignore", divide="ignore"):
                xData, yData = transform.inverted().transform((x, y))
            # Flag on which sides of the mouse each point is with one bit per
            # side, the bounding box contains the mouse if corners cover all sides
            pointSides = numpy.zeros(len(triangulation.x), dtype=numpy.uint8)
            for bit, isOnSide in enumerate(
                (
                    triangulation.x <= xData,
                    triangulation.x >= xData,
                    triangulation.y <= yData,
                    triangulation.y >= yData,
                )
            ):
                pointSides |= isOnSide.view(numpy.uint8) << bit
            cornerSides = pointSides[triangles]
            # Faster than numpy.bitwise_or.reduce(cornerSides, axis=1)
            triangleSides = cornerSides[:, 0] | cornerSides[:, 1] | cornerSides[:, 2]
            candidates = numpy.flatnonzero(triangleSides == 0b1111)
            if len(candidates) == 0:
                return None
        else:
            candidates = numpy.arange(len(triangles))

        # Test in display coordinates, where triangle edges are straight lines
        # (they are not in data coordinates with log or asinh axes)
        candidateTriangles = triangles[candidates]
        with numpy.errstate(invalid="ignore", divide="ignore"):
            corners = transform.transform(
                numpy.column_stack(
                    (
                        triangulation.x[candidateTriangles].ravel(),
                        triangulation.y[candidateTriangles].ravel(),
                    )
                )
            )
        xCorners = corners[:, 0].reshape(-1, 3)
        yCorners = corners[:, 1].reshape(-1, 3)

        # Inside a triangle, the point is on the same side of its 3 edges
        noneNegative = numpy.ones(len(candidates), dtype=bool)
        nonePositive = numpy.ones(len(candidates), dtype=bool)
        for first, second in ((0, 1), (1, 2), (2, 0)):
            side = (xCorners[:, second] - xCorners[:, first]) * (
                y - yCorners[:, first]
            ) - (yCorners[:, second] - yCorners[:, first]) * (x - xCorners[:, first])
            noneNegative &= side >= 0
            nonePositive &= side <= 0
        pickedTriangles = candidates[noneNegative | nonePositive]
        if len(pickedTriangles) == 0:
            return None

        # Convert selected triangle to data point indices
        indices = triangles[pickedTriangles[0]]

        # Sort picked triangle points by distance to mouse
        # from furthest to closest to put closest point last
        # This is to be somewhat consistent with last scatter point
        # being the top one.
        dists = (triangulation.x[indices] - mouseEvent.xdata) ** 2 + (
            triangulation.y[indices] - mouseEvent.ydata
        ) ** 2
        return indices[numpy.flip(numpy.argsort(dists), axis=0)]

    # replot control

    def resizeEvent(self, event):
        FigureCanvasQTAgg.resizeEvent(self, event)
        self._setPlotBounds(
            self.ax.get_xbound(), self.ax.get_ybound(), self.ax2.get_ybound()
        )

    def draw(self):
        """Overload draw

        It performs a full redraw (including overlays) of the plot.
        It also resets background and emit limits changed signal.

        This is directly called by matplotlib for widget resize.
        """
        if self.size().isEmpty():
            return  # Skip rendering of 0-sized canvas

        self.updateZOrder()

        if not qt_inspect.isValid(self):
            _logger.info("draw requested but widget no longer exists")
            return

        # Starting with mpl 2.1.0, toggling autoscale raises a ValueError
        # in some situations. See #1081, #1136, #1163,
        try:
            FigureCanvasQTAgg.draw(self)
        except ValueError as err:
            _logger.debug(
                "ValueError caught while calling FigureCanvasQTAgg.draw: '%s'",
                err,
            )
        except RuntimeError:
            # The garbage collector can delete the widget during the draw
            if qt_inspect.isValid(self):
                raise
            _logger.info("%s widget deleted during draw", type(self).__name__)
            return

        if self._hasOverlays():
            # Save background
            self._background = self.copy_from_bbox(self.fig.bbox)
        else:
            self._background = None  # Reset background

        self._drawOverlays()

    def replot(self):
        if not qt_inspect.isValid(self):
            _logger.info("replot requested but widget no longer exists")
            return

        with self._plot._paintContext():
            BackendMatplotlib._replot(self)

            dirtyFlag = self._plot._getDirtyPlot()

            if dirtyFlag == "overlay":
                # Only redraw overlays using fast rendering path
                if self._background is None:
                    self._background = self.copy_from_bbox(self.fig.bbox)
                self.restore_region(self._background)
                self._drawOverlays()
                self.blit(self.fig.bbox)

            elif dirtyFlag:  # Need full redraw
                self.draw()

    # cursor

    _QT_CURSORS = {
        BackendBase.CURSOR_DEFAULT: qt.Qt.ArrowCursor,
        BackendBase.CURSOR_POINTING: qt.Qt.PointingHandCursor,
        BackendBase.CURSOR_SIZE_HOR: qt.Qt.SizeHorCursor,
        BackendBase.CURSOR_SIZE_VER: qt.Qt.SizeVerCursor,
        BackendBase.CURSOR_SIZE_ALL: qt.Qt.SizeAllCursor,
    }

    def setGraphCursorShape(self, cursor):
        if cursor is None:
            FigureCanvasQTAgg.unsetCursor(self)
        else:
            cursor = self._QT_CURSORS[cursor]
            FigureCanvasQTAgg.setCursor(self, qt.QCursor(cursor))

    def wheelEvent(self, event):
        #  https://github.com/qt/qtbase/blob/120883a028a59864dc7691dd1efa318bd602755d/src/plugins/platforms/xcb/qxcbwindow.cpp#L1955-L1956
        # qt xcb plugin put angleDelta in x rather than in y when alt modifier is pressed.
        # matplotlib/matplotlib#25671 marked as 'won't fix'
        # Fix here as we want to be able to use alt modifier in silx plot.
        # https://github.com/silx-kit/silx/pull/4631
        if event.angleDelta().y() == 0:
            if qt.BINDING == "PyQt5":
                event = qt.QWheelEvent(
                    event.position(),
                    event.globalPosition(),
                    event.pixelDelta(),
                    qt.QPoint(0, event.angleDelta().x()),
                    event.buttons(),
                    event.modifiers(),
                    event.phase(),
                    event.inverted(),
                    qt.Qt.MouseEventSynthesizedByApplication,
                )
            else:
                event = qt.QWheelEvent(
                    event.position(),
                    event.globalPosition(),
                    event.pixelDelta(),
                    qt.QPoint(0, event.angleDelta().x()),
                    event.buttons(),
                    event.modifiers(),
                    event.phase(),
                    event.inverted(),
                    qt.Qt.MouseEventSynthesizedByApplication,
                    event.pointingDevice(),
                )
            super().wheelEvent(event)
            return

        super().wheelEvent(event)
