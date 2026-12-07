# /*##########################################################################
#
# Copyright (c) 2018-2019 European Synchrotron Radiation Facility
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
# ###########################################################################*/
"""Test SceneWidget picking feature"""

__authors__ = ["T. Vincent"]
__license__ = "MIT"
__date__ = "03/10/2018"


import pytest

import numpy

from silx.utils.testutils import ParametricTestCase
from silx.gui.utils.testutils import TestCaseQt
from silx.gui import qt
from silx.gui.utils.image import convertQImageToArray

from silx.gui.plot3d.SceneWidget import SceneWidget, items
from silx.gui.plot3d.scene import primitives


@pytest.mark.usefixtures("use_opengl")
class TestSceneWidgetPicking(TestCaseQt, ParametricTestCase):
    """Tests SceneWidget picking feature"""

    def setUp(self):
        super().setUp()
        self.widget = SceneWidget()
        self.widget.resize(300, 300)
        self.widget.show()
        # self.qWaitForWindowExposed(self.widget)

    def tearDown(self):
        self.qapp.processEvents()
        self.widget.setAttribute(qt.Qt.WA_DeleteOnClose)
        self.widget.close()
        del self.widget
        super().tearDown()

    def _widgetCenter(self):
        """Returns widget center"""
        size = self.widget.size()
        return size.width() // 2, size.height() // 2

    def testClipPlaneClipsScatterSymbol(self):
        """A clip plane clips a scatter symbol per-fragment, like other items"""
        self.widget.resize(400, 400)

        # Keep x >= 0.5 (the plane projects to a vertical line on screen)
        clip = items.ClipPlane()
        clip.setNormal((1, 0, 0))
        clip.setPoint((0.5, 0, 0))
        self.widget.addItem(clip)

        # One symbol on the kept side, large enough to straddle the plane
        scatter = self.widget.add3DScatter(
            numpy.array([0.55]),
            numpy.array([0.5]),
            numpy.array([0.5]),
            numpy.array([1.0]),
        )
        scatter.setSymbol("o")
        scatter.setSymbolSize(60)
        self.qapp.processEvents()

        # Screen x of the clip plane at the symbol's row
        planeNdc = clip._getScenePrimitive().objectToNDCTransform.transformPoint(
            (0.5, 0.5, 0.5), perspectiveDivide=True
        )
        planeX = self.widget.viewport.ndcToWindow(planeNdc[0], planeNdc[1])[0]

        # Dark pixels are the symbol (black on a gray background)
        image = convertQImageToArray(self.widget.grab().toImage())
        symbolXs = numpy.nonzero(numpy.all(image[..., :3] < 20, axis=-1))[1]

        # Symbol is visible on the kept side
        self.assertGreater(len(symbolXs), 0)
        # It is clipped at the plane: nothing is drawn to its left. Before the
        # fix the sprite was drawn whole, so it overhung the plane to the left.
        self.assertGreaterEqual(min(symbolXs), planeX - 2)

    def testClipPlaneClipsSpheres(self):
        """A clip plane clips a sphere per-fragment, like other items"""
        self.widget.resize(400, 400)

        # Keep x >= 0.5 (the plane projects to a vertical line on screen)
        clip = items.ClipPlane()
        clip.setNormal((1, 0, 0))
        clip.setPoint((0.5, 0, 0))
        self.widget.addItem(clip)

        # One black sphere on the kept side, large enough to straddle the plane.
        # The scene group renders it after the clip plane, so it is clipped.
        spheres = primitives.Spheres(
            numpy.array([[0.55, 0.5, 0.5]], dtype=numpy.float32),
            radius=0.2,
            colors=(0.0, 0.0, 0.0, 1.0),
        )
        self.widget.getSceneGroup()._getGroupPrimitive().children.append(spheres)
        self.qapp.processEvents()

        # Screen x of the clip plane at the sphere's row
        planeNdc = clip._getScenePrimitive().objectToNDCTransform.transformPoint(
            (0.5, 0.5, 0.5), perspectiveDivide=True
        )
        planeX = self.widget.viewport.ndcToWindow(planeNdc[0], planeNdc[1])[0]

        # Dark pixels are the sphere (black on a gray background)
        image = convertQImageToArray(self.widget.grab().toImage())
        sphereXs = numpy.nonzero(numpy.all(image[..., :3] < 20, axis=-1))[1]

        # Sphere is visible on the kept side
        self.assertGreater(len(sphereXs), 0)
        # It is clipped at the plane: nothing is drawn to its left. Before the
        # fix the sphere was clipped by its center, so it overhung the plane.
        self.assertGreaterEqual(min(sphereXs), planeX - 2)

    def testPickImage(self):
        """Test picking of ImageData and ImageRgba items"""
        imageData = items.ImageData()
        imageData.setData(numpy.arange(100).reshape(10, 10))

        imageRgba = items.ImageRgba()
        imageRgba.setData(numpy.arange(300, dtype=numpy.uint8).reshape(10, 10, 3))

        for item in (imageData, imageRgba):
            with self.subTest(item=item.__class__.__name__):
                # Add item
                self.widget.clearItems()
                self.widget.addItem(item)
                self.widget.resetZoom("front")
                self.qapp.processEvents()

                # Picking on data (at widget center)
                picking = list(self.widget.pickItems(*self._widgetCenter()))

                self.assertEqual(len(picking), 1)
                self.assertIs(picking[0].getItem(), item)
                self.assertEqual(picking[0].getPositions("ndc").shape, (1, 3))
                data = picking[0].getData()
                self.assertEqual(len(data), 1)
                self.assertTrue(
                    numpy.array_equal(data, item.getData()[picking[0].getIndices()])
                )

                # Picking outside data
                picking = list(self.widget.pickItems(1, 1))
                self.assertEqual(len(picking), 0)

    def testPickScatter(self):
        """Test picking of Scatter2D and Scatter3D items"""
        data = numpy.arange(100)

        scatter2d = items.Scatter2D()
        scatter2d.setData(x=data, y=data, value=data)

        scatter3d = items.Scatter3D()
        scatter3d.setData(x=data, y=data, z=data, value=data)

        for item in (scatter2d, scatter3d):
            with self.subTest(item=item.__class__.__name__):
                # Add item
                self.widget.clearItems()
                self.widget.addItem(item)
                self.widget.resetZoom("front")
                self.qapp.processEvents()

                # Picking on data (at widget center)
                picking = list(self.widget.pickItems(*self._widgetCenter()))

                self.assertEqual(len(picking), 1)
                self.assertIs(picking[0].getItem(), item)
                nbPos = len(picking[0].getPositions("ndc"))
                data = picking[0].getData()
                self.assertEqual(nbPos, len(data))
                self.assertTrue(
                    numpy.array_equal(
                        data, item.getValueData()[picking[0].getIndices()]
                    )
                )

                # Picking outside data
                picking = list(self.widget.pickItems(1, 1))
                self.assertEqual(len(picking), 0)

    def testPickScatterDistance(self):
        """Test scatter points are picked up to half their symbol size"""
        # The picked point at the center, inside the data bounds
        scatter2d = items.Scatter2D()
        scatter2d.setData(x=(-10, 0, 10), y=(-10, 0, 10), value=(0, 1, 2))

        scatter3d = items.Scatter3D()
        scatter3d.setData(x=(-10, 0, 10), y=(-10, 0, 10), z=(0, 0, 0), value=(0, 1, 2))

        devicePixelRatio = self.widget.getDevicePixelRatio()
        for item in (scatter2d, scatter3d):
            with self.subTest(item=item.__class__.__name__):
                item.setSymbolSize(20)  # Picking distance: 10 device pixels
                self.widget.clearItems()
                self.widget.addItem(item)
                self.widget.resetZoom("front")
                self.qapp.processEvents()

                primitive = item._getScenePrimitive()
                ndc = primitive.objectToNDCTransform.transformPoints(
                    numpy.array(((0.0, 0.0, 0.0, 1.0),)), perspectiveDivide=True
                )
                x, y = primitive.viewport.ndcToWindow(ndc[0, 0], ndc[0, 1])

                for offset, nbPicked in ((8.0, 1), (12.0, 0)):
                    picking = list(
                        self.widget.pickItems(
                            (x + offset) / devicePixelRatio, y / devicePixelRatio
                        )
                    )
                    self.assertEqual(len(picking), nbPicked, f"offset {offset}")

    def testPickVolume(self):
        """Test picking of volume CutPlane and Isosurface items"""
        for dtype in (numpy.float32, numpy.complex64):
            with self.subTest(dtype=dtype):
                refData = numpy.arange(10**3, dtype=dtype).reshape(10, 10, 10)
                volume = self.widget.addVolume(refData)
                if dtype == numpy.complex64:
                    volume.setComplexMode(volume.ComplexMode.REAL)
                    refData = numpy.real(refData)
                self.widget.resetZoom("front")

                cutplane = volume.getCutPlanes()[0]
                if dtype == numpy.complex64:
                    cutplane.setComplexMode(volume.ComplexMode.REAL)
                cutplane.getColormap().setVRange(0, 100)
                cutplane.setNormal((0, 0, 1))

                # Picking on data without anything displayed
                cutplane.setVisible(False)
                picking = list(self.widget.pickItems(*self._widgetCenter()))
                self.assertEqual(len(picking), 0)

                # Picking on data with the cut plane
                cutplane.setVisible(True)
                picking = list(self.widget.pickItems(*self._widgetCenter()))

                self.assertEqual(len(picking), 1)
                self.assertIs(picking[0].getItem(), cutplane)
                data = picking[0].getData()
                self.assertEqual(len(data), 1)
                self.assertEqual(picking[0].getPositions().shape, (1, 3))
                self.assertTrue(
                    numpy.array_equal(data, refData[picking[0].getIndices()])
                )

                # Picking on data with an isosurface
                isosurface = volume.addIsosurface(level=500, color=(1.0, 0.0, 0.0, 0.5))
                picking = list(self.widget.pickItems(*self._widgetCenter()))
                self.assertEqual(len(picking), 2)
                self.assertIs(picking[0].getItem(), cutplane)
                self.assertIs(picking[1].getItem(), isosurface)
                self.assertEqual(picking[1].getPositions().shape, (1, 3))
                data = picking[1].getData()
                self.assertEqual(len(data), 1)
                self.assertTrue(
                    numpy.array_equal(data, refData[picking[1].getIndices()])
                )

                # Picking outside data
                picking = list(self.widget.pickItems(1, 1))
                self.assertEqual(len(picking), 0)

                self.widget.clearItems()

    def testPickMesh(self):
        """Test picking of Mesh items"""

        triangles = items.Mesh()
        triangles.setData(
            position=((0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 0, 0), (1, 1, 0), (0, 1, 0)),
            color=(1, 0, 0, 1),
            mode="triangles",
        )
        triangleStrip = items.Mesh()
        triangleStrip.setData(
            position=(((1, 0, 0), (0, 0, 0), (1, 1, 0), (0, 1, 0))),
            color=(0, 1, 0, 1),
            mode="triangle_strip",
        )
        triangleFan = items.Mesh()
        triangleFan.setData(
            position=((0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)),
            color=(0, 0, 1, 1),
            mode="fan",
        )

        for item in (triangles, triangleStrip, triangleFan):
            with self.subTest(mode=item.getDrawMode()):
                # Add item
                self.widget.clearItems()
                self.widget.addItem(item)
                self.widget.resetZoom("front")
                self.qapp.processEvents()

                # Picking on data (at widget center)
                picking = list(self.widget.pickItems(*self._widgetCenter()))

                self.assertEqual(len(picking), 1)
                self.assertIs(picking[0].getItem(), item)
                nbPos = len(picking[0].getPositions())
                data = picking[0].getData()
                self.assertEqual(nbPos, len(data))
                self.assertTrue(
                    numpy.array_equal(
                        data, item.getPositionData()[picking[0].getIndices()]
                    )
                )

                # Picking outside data
                picking = list(self.widget.pickItems(1, 1))
                self.assertEqual(len(picking), 0)

    def testPickMeshWithIndices(self):
        """Test picking of Mesh items defined by indices"""

        triangles = items.Mesh()
        triangles.setData(
            position=((0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0)),
            color=(1, 0, 0, 1),
            indices=numpy.array(  # dummy triangles and square
                (0, 0, 1, 0, 1, 2, 1, 2, 3), dtype=numpy.uint8
            ),
            mode="triangles",
        )
        triangleStrip = items.Mesh()
        triangleStrip.setData(
            position=((0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0)),
            color=(0, 1, 0, 1),
            indices=numpy.array(  # dummy triangles and square
                (1, 0, 0, 1, 2, 3), dtype=numpy.uint8
            ),
            mode="triangle_strip",
        )
        triangleFan = items.Mesh()
        triangleFan.setData(
            position=((0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0)),
            color=(0, 0, 1, 1),
            indices=numpy.array(  # dummy triangle, square, dummy
                (1, 1, 0, 2, 3, 3), dtype=numpy.uint8
            ),
            mode="fan",
        )

        for item in (triangles, triangleStrip, triangleFan):
            with self.subTest(mode=item.getDrawMode()):
                # Add item
                self.widget.clearItems()
                self.widget.addItem(item)
                self.widget.resetZoom("front")
                self.qapp.processEvents()

                # Picking on data (at widget center)
                picking = list(self.widget.pickItems(*self._widgetCenter()))

                self.assertEqual(len(picking), 1)
                self.assertIs(picking[0].getItem(), item)
                nbPos = len(picking[0].getPositions())
                data = picking[0].getData()
                self.assertEqual(nbPos, len(data))
                self.assertTrue(
                    numpy.array_equal(
                        data, item.getPositionData()[picking[0].getIndices()]
                    )
                )

                # Picking outside data
                picking = list(self.widget.pickItems(1, 1))
                self.assertEqual(len(picking), 0)

    def testPickCylindricalMesh(self):
        """Test picking of Box, Cylinder and Hexagon items"""

        positions = numpy.array(((0.0, 0.0, 0.0), (1.0, 1.0, 0.0), (2.0, 2.0, 0.0)))
        box = items.Box()
        box.setData(position=positions)
        cylinder = items.Cylinder()
        cylinder.setData(position=positions)
        hexagon = items.Hexagon()
        hexagon.setData(position=positions)

        for item in (box, cylinder, hexagon):
            with self.subTest(item=item.__class__.__name__):
                # Add item
                self.widget.clearItems()
                self.widget.addItem(item)
                self.widget.resetZoom("front")
                self.qapp.processEvents()

                # Picking on data (at widget center)
                picking = list(self.widget.pickItems(*self._widgetCenter()))

                self.assertEqual(len(picking), 1)
                self.assertIs(picking[0].getItem(), item)
                nbPos = len(picking[0].getPositions())
                data = picking[0].getData()
                print(item.__class__.__name__, [positions[1]], data)
                self.assertTrue(numpy.all(numpy.equal(positions[1], data)))
                self.assertEqual(nbPos, len(data))
                self.assertTrue(
                    numpy.array_equal(data, item.getPosition()[picking[0].getIndices()])
                )

                # Picking outside data
                picking = list(self.widget.pickItems(1, 1))
                self.assertEqual(len(picking), 0)


_INDICATOR_POSITIONS = {
    "axes": (-50, 50),  # Center of the indicator disc, where the axes start
    "disc": (-85, 85),  # On the disc, away from the axes
}
"""Positions in the orientation indicator, relative to the top-right corner"""


@pytest.fixture
def filled_scene_widget(use_opengl, qWidgetFactory) -> SceneWidget:
    """SceneWidget with a scatter that fills the widget, also under the orientation indicator"""
    widget = qWidgetFactory(SceneWidget)
    widget.resize(300, 300)

    x, y = numpy.meshgrid(numpy.linspace(0, 1, 40), numpy.linspace(0, 1, 40))
    scatter = widget.add3DScatter(
        x.ravel(), y.ravel(), numpy.zeros(x.size), numpy.ones(x.size)
    )
    scatter.setSymbol("s")
    scatter.setSymbolSize(12)
    qt.QApplication.processEvents()

    camera = widget.viewport.camera.extrinsic
    camera.position = camera.position * (1, 1, 0.5)  # Zoom in
    qt.QApplication.processEvents()
    return widget


@pytest.mark.parametrize("location", _INDICATOR_POSITIONS)
def test_indicator_keeps_scene_depth(
    filled_scene_widget: SceneWidget, location: str
) -> None:
    position = _indicator_position(filled_scene_widget, location)

    filled_scene_widget.setOrientationIndicatorVisible(False)
    scene_depth = _depth_at(filled_scene_widget, position)
    assert scene_depth < 1.0  # An object is behind the indicator

    filled_scene_widget.setOrientationIndicatorVisible(True)
    assert _depth_at(filled_scene_widget, position) == scene_depth


@pytest.mark.parametrize("location", _INDICATOR_POSITIONS)
def test_click_under_indicator_is_detected(
    filled_scene_widget: SceneWidget, qapp_utils: TestCaseQt, location: str
) -> None:
    position = _indicator_position(filled_scene_widget, location)
    clicked: list[tuple[float, float]] = []
    filled_scene_widget.sigSceneClicked.connect(lambda x, y: clicked.append((x, y)))

    qapp_utils.mouseClick(filled_scene_widget, qt.Qt.LeftButton, pos=position)

    assert clicked


def test_indicator_axes_are_drawn_on_top_of_scene(
    filled_scene_widget: SceneWidget,
) -> None:
    image = convertQImageToArray(filled_scene_widget.grab().toImage())
    indicator = image[:100, -100:, :3]

    assert _contains_color(indicator, (255, 0, 0))  # X axis
    assert _contains_color(indicator, (0, 255, 0))  # Y axis


@pytest.mark.usefixtures("use_opengl")
@pytest.mark.parametrize(
    "direction, front, back",
    [
        ((-1, 1, 0), (255, 0, 0), (0, 255, 0)),  # X axis nearer to the camera
        ((1, -1, 0), (0, 255, 0), (255, 0, 0)),  # Y axis nearer to the camera
    ],
)
def test_indicator_axis_nearer_to_camera_is_in_front(
    qWidgetFactory,
    direction: tuple[int, int, int],
    front: tuple[int, int, int],
    back: tuple[int, int, int],
) -> None:
    """The X and Y axes cover the same segment on the screen"""
    widget = qWidgetFactory(SceneWidget)
    widget.resize(300, 300)
    direction = numpy.array(direction) / numpy.sqrt(2)
    camera = widget.viewport.camera.extrinsic
    camera.setOrientation(direction, (0, 0, 1))
    camera.position = -5 * direction
    qt.QApplication.processEvents()

    image = convertQImageToArray(widget.grab().toImage())
    indicator = image[:100, -100:, :3]

    assert _contains_color(indicator, front)
    assert not _contains_color(indicator, back)


def _indicator_position(widget: SceneWidget, location: str) -> tuple[int, int]:
    """Widget position of a location in the orientation indicator"""
    dx, y = _INDICATOR_POSITIONS[location]
    return widget.width() + dx, y


def _depth_at(widget: SceneWidget, position: tuple[int, int]) -> float:
    """Rendered depth at a widget position: 1 when no object is there"""
    widget.grab()  # Render the scene
    widget.makeCurrent()
    return widget.viewport._pickNdcZGL(*position)


def _contains_color(image: numpy.ndarray, color: tuple[int, int, int]) -> bool:
    """True if one pixel of an RGB image is close to the color"""
    difference = numpy.abs(image.astype(int) - color).max(axis=-1)
    return bool((difference < 60).any())
