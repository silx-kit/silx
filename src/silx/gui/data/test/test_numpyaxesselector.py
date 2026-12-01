# /*##########################################################################
#
# Copyright (c) 2016-2019 European Synchrotron Radiation Facility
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
__authors__ = ["V. Valls"]
__license__ = "MIT"
__date__ = "29/01/2018"

import h5py
import numpy
import pytest

from silx.gui.data.NumpyAxesSelector import NumpyAxesSelector
from silx.gui.utils.testutils import SignalListener


@pytest.fixture
def selector(qapp):
    widget = NumpyAxesSelector()
    yield widget
    widget.close()
    widget.deleteLater()
    qapp.processEvents()


def test_creation(selector):
    selector.setVisible(True)


def test_none(selector):
    selector.setData(numpy.arange(3 * 3 * 3))
    selector.setData(None)
    assert selector.selectedData() is None


def test_output_samedim(selector):
    data = numpy.arange(3 * 3 * 3).reshape(3, 3, 3)

    selector.setAxisNames(["x", "y", "z"])
    selector.setData(data)
    assert numpy.array_equal(selector.selectedData(), data)


def test_output_moredim(selector):
    data = numpy.arange(3 * 3 * 3 * 3).reshape(3, 3, 3, 3)

    selector.setAxisNames(["x", "y", "z", "boum"])
    selector.setData(data[0])
    assert selector.selectedData() is None
    selector.setData(data)
    assert numpy.array_equal(selector.selectedData(), data)


def test_output_lessdim(selector):
    data = numpy.arange(3 * 3 * 3).reshape(3, 3, 3)

    selector.setAxisNames(["y", "x"])
    selector.setData(data)
    assert numpy.array_equal(selector.selectedData(), data[0])


def test_output_1dim(selector):
    data = numpy.arange(3 * 3 * 3).reshape(3, 3, 3)

    selector.setData(data)
    assert numpy.array_equal(selector.selectedData(), data[0, 0, 0])


def test_h5py_dataset(selector, tmp_path):
    data = numpy.arange(3 * 3 * 3).reshape(3, 3, 3)
    with h5py.File(tmp_path / "data.h5", "w") as h5file:
        h5file["data"] = data
        selector.setData(h5file["data"])
        selector.setAxisNames(["y", "x"])
        assert numpy.array_equal(selector.selectedData(), data[0])


def test_data_event(selector):
    listener = SignalListener()
    selector.dataChanged.connect(listener)
    selector.setData(numpy.arange(3 * 3 * 3))
    selector.setData(None)
    assert listener.callCount() == 2


def test_selected_data_event(selector):
    data = numpy.arange(3 * 3 * 3).reshape(3, 3, 3)
    listener = SignalListener()
    selector.selectionChanged.connect(listener)
    selector.setData(data)
    selector.setAxisNames(["x"])
    selector.setData(None)
    assert listener.callCount() == 3


def test_selection_read_failure_discards_previous_data(tmp_path):
    """A selection whose data cannot be read shows a blank instead of stale data.

    Frame 0 is stored uncompressed and can be read; frame 2 needs the HDF5
    filter 32033 which is not installed, so reading it raises OSError.
    """
    from h5py import h5d, h5p, h5s, h5t, h5z

    filename = str(tmp_path / "missing_filter.h5")
    dcpl = h5p.create(h5p.DATASET_CREATE)
    dcpl.set_chunk((1, 4, 4))
    dcpl.set_filter(32033, h5z.FLAG_OPTIONAL)
    with h5py.File(filename, "w") as h5file:
        h5d.create(
            h5file.id,
            b"data",
            h5t.NATIVE_UINT16,
            h5s.create_simple((3, 4, 4)),
            dcpl,
        )
        raw = numpy.ones((4, 4), numpy.uint16).tobytes()
        dataset = h5file["data"]
        dataset.id.write_direct_chunk((0, 0, 0), raw, filter_mask=1)
        dataset.id.write_direct_chunk((2, 0, 0), b"\0" * 100, filter_mask=0)

    with h5py.File(filename, "r") as h5file:
        widget = NumpyAxesSelector()
        widget.setAxisNames(["x", "y"])
        widget.setData(h5file["data"])

        # Frame 0 can be read.
        widget.setSelection((0, slice(None), slice(None)))
        assert widget.selectedData().sum() == 16

        # Frame 2 needs the missing filter: the read raises. The widget must
        # not keep the previous selection nor let the exception escape.
        widget.setSelection((2, slice(None), slice(None)))
        selected = widget.selectedData()
        assert selected is not None
        assert selected.shape == (4, 4)
        assert selected.sum() == 0


def test_apply_selection_matches_selected_data(selector):
    data = numpy.arange(3 * 4 * 5).reshape(3, 4, 5)
    selector.setData(data)
    selector.setAxisNames(["y", "x"])
    selector.setSelection((1, slice(None), slice(None)), permutation=(1, 0))
    result = selector.applySelection(data)
    assert numpy.array_equal(result, selector.selectedData())
    assert numpy.array_equal(result, data[1].T)


def test_apply_selection_other_array(selector):
    data = numpy.arange(3 * 4 * 5).reshape(3, 4, 5)
    errors = data.astype(numpy.float32) / 2
    selector.setData(data)
    selector.setAxisNames(["y", "x"])
    selector.setSelection((2, slice(None), slice(None)), permutation=(1, 0))
    result = selector.applySelection(errors)
    assert result.dtype == errors.dtype
    assert numpy.array_equal(result, errors[2].T)


def test_apply_selection_none(selector):
    # No data in the selector: no permutation can be computed
    assert selector.applySelection(numpy.arange(3)) is None
    selector.setData(numpy.arange(3 * 3).reshape(3, 3))
    selector.setAxisNames(["y"])
    assert selector.applySelection(None) is None


def test_apply_selection_does_not_emit(selector):
    data = numpy.arange(3 * 3).reshape(3, 3)
    selector.setData(data)
    selector.setAxisNames(["x"])
    listener = SignalListener()
    selector.selectionChanged.connect(listener)
    selector.applySelection(data)
    assert listener.callCount() == 0


def test_apply_selection_read_failure(selector, caplog):
    """A failing read gives a blank array with the dtype of the given data"""

    class _Unreadable:
        shape = (3, 4)
        dtype = numpy.dtype("float32")

        def __getitem__(self, key):
            raise OSError("cannot read")

    selector.setData(numpy.zeros((3, 4), dtype=numpy.uint8))
    selector.setAxisNames(["x"])
    selector.setSelection((1, slice(None)))
    result = selector.applySelection(_Unreadable())
    assert "Failed to read the selected data" in caplog.text
    assert result.shape == (4,)
    assert result.dtype == numpy.dtype("float32")
    assert result.sum() == 0
