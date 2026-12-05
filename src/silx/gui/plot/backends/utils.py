from typing import Literal

import numpy


Range = tuple[float, float]


def findDimToKeep(
    width: float, height: float, xRange: Range | None, yRange: Range | None
) -> Literal["x"] | Literal["y"]:
    if xRange is None or yRange is None or (yRange[1] - yRange[0]) == 0 or height == 0:
        return "x"
    dataRatio = (xRange[1] - xRange[0]) / float(yRange[1] - yRange[0])
    plotRatio = width / float(height)

    return "x" if dataRatio > plotRatio else "y"


def ensureAspectRatio(
    plotWidth: float,
    plotHeight: float,
    xRange: Range,
    yRange: Range,
    y2Range: Range,
    keepDim: Literal["x", "y"],
) -> tuple[Range, Range, Range]:
    """Update plot bounds in order to keep aspect ratio.

    Warning: keepDim on right Y axis is not implemented !

    :param keepDim: The dimension to maintain: 'x' or 'y'
    """
    if plotWidth <= 2 or plotHeight <= 2:
        return xRange, yRange, y2Range

    (xMin, xMax), (yMin, yMax), (y2Min, y2Max) = xRange, yRange, y2Range
    if keepDim == "y":
        dataW = (yMax - yMin) * plotWidth / float(plotHeight)
        xCenter = 0.5 * (xMin + xMax)
        xMin = xCenter - 0.5 * dataW
        xMax = xCenter + 0.5 * dataW
        return (xMin, xMax), yRange, y2Range

    if keepDim == "x":
        dataH = (xMax - xMin) * plotHeight / float(plotWidth)
        yCenter = 0.5 * (yMin + yMax)
        yMin = yCenter - 0.5 * dataH
        yMax = yCenter + 0.5 * dataH
        y2Center = 0.5 * (y2Min + y2Max)
        y2Min = y2Center - 0.5 * dataH
        y2Max = y2Center + 0.5 * dataH
        return xRange, (yMin, yMax), (y2Min, y2Max)
    raise RuntimeError("Unsupported dimension to keep: %s" % keepDim)


def pickCurveIndices(
    xData: numpy.ndarray,
    yData: numpy.ndarray,
    xPickMin: float,
    yPickMin: float,
    xPickMax: float,
    yPickMax: float,
    segments: bool,
) -> tuple[int, ...] | None:
    """Indices of the points of a curve in the picking area
    [xPickMin, xPickMax], [yPickMin, yPickMax], and with segments, of the
    segments crossing it.

    In case a segment between 2 points with indices i, i+1 is picked,
    only its lower index end point (i.e., i) is added to the result.
    In case an end point with index i is picked it is added to the result,
    and the segment [i-1, i] is not tested for picking.
    """
    if segments:
        # Using Cohen-Sutherland algorithm for line clipping
        with numpy.errstate(invalid="ignore"):  # Ignore NaN comparison warnings
            codes = (
                ((yData > yPickMax) << 3)
                | ((yData < yPickMin) << 2)
                | ((xData > xPickMax) << 1)
                | (xData < xPickMin)
            )

        notNaN = numpy.logical_not(
            numpy.logical_or(numpy.isnan(xData), numpy.isnan(yData))
        )

        # Add all points that are inside the picking area
        indices = numpy.nonzero(numpy.logical_and(codes == 0, notNaN))[0].tolist()

        # Segment that might cross the area with no end point inside it
        segToTestIdx = numpy.nonzero(
            (codes[:-1] != 0) & (codes[1:] != 0) & ((codes[:-1] & codes[1:]) == 0)
        )[0]

        TOP, BOTTOM, RIGHT, LEFT = (1 << 3), (1 << 2), (1 << 1), (1 << 0)

        for index in segToTestIdx:
            if index not in indices:
                x0, y0 = xData[index], yData[index]
                x1, y1 = xData[index + 1], yData[index + 1]
                code1 = codes[index + 1]

                # check for crossing with horizontal bounds
                # y0 == y1 is a never event:
                # => pt0 and pt1 in same vertical area are not in segToTest
                if code1 & TOP:
                    x = x0 + (x1 - x0) * (yPickMax - y0) / (y1 - y0)
                elif code1 & BOTTOM:
                    x = x0 + (x1 - x0) * (yPickMin - y0) / (y1 - y0)
                else:
                    x = None  # No horizontal bounds intersection test

                if x is not None and xPickMin <= x <= xPickMax:
                    # Intersection
                    indices.append(index)

                else:
                    # check for crossing with vertical bounds
                    # x0 == x1 is a never event (see remark for y)
                    if code1 & RIGHT:
                        y = y0 + (y1 - y0) * (xPickMax - x0) / (x1 - x0)
                    elif code1 & LEFT:
                        y = y0 + (y1 - y0) * (xPickMin - x0) / (x1 - x0)
                    else:
                        y = None  # No vertical bounds intersection test

                    if y is not None and yPickMin <= y <= yPickMax:
                        # Intersection
                        indices.append(index)

        indices.sort()

    else:
        with numpy.errstate(invalid="ignore"):  # Ignore NaN comparison warnings
            indices = numpy.nonzero(
                (xData >= xPickMin)
                & (xData <= xPickMax)
                & (yData >= yPickMin)
                & (yData <= yPickMax)
            )[0].tolist()

    return tuple(indices) if len(indices) > 0 else None
