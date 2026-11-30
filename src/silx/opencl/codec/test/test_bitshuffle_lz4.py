#!/usr/bin/env python
#
#    Project: Bitshuffle-LZ4 decompression in OpenCL
#             https://github.com/silx-kit/silx
#
#    Copyright (C) 2022-2023  European Synchrotron Radiation Facility,
#                             Grenoble, France
# Permission is hereby granted, free of charge, to any person
# obtaining a copy of this software and associated documentation
# files (the "Software"), to deal in the Software without
# restriction, including without limitation the rights to use,
# copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the
# Software is furnished to do so, subject to the following
# conditions:
#
# The above copyright notice and this permission notice shall be
# included in all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
# EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES
# OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
# NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT
# HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY,
# WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
# FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR
# OTHER DEALINGS IN THE SOFTWARE.

"""
Test suite for byte-offset decompression
"""

__authors__ = ["Jérôme Kieffer"]
__contact__ = "jerome.kieffer@esrf.eu"
__license__ = "MIT"
__copyright__ = "2022 European Synchrotron Radiation Facility, Grenoble, France"
__date__ = "12/11/2026"

import struct
import numpy
import pytest

try:
    import bitshuffle
except ImportError:
    bitshuffle = None
from ...common import ocl, pyopencl
from ...codec.bitshuffle_lz4 import BitshuffleLz4
from ...codec._unblock_bslz4 import unblock_bslz4

TESTCASES = (  # dtype, shape
    ("uint64", (103, 503)),
    ("int64", (101, 509)),
    ("uint32", (229, 659)),
    ("int32", (233, 653)),
    ("uint16", (743, 647)),
    ("int16", (751, 643)),
    ("uint8", (157, 1373)),
    ("int8", (163, 1367)),
)


def _create_test_data(shape, lam=100, dtype="uint32"):
    """Create test (image, compressed stream) pair.

    :param shape: Shape of test image
    :param lam: Expectation of interval argument for numpy.random.poisson
    :return: (reference image array, compressed stream)
    """
    ref = numpy.random.poisson(lam, size=shape).astype(dtype)
    raw = (
        struct.pack(">Q", ref.nbytes)
        + b"\x00" * 4
        + bitshuffle.compress_lz4(ref).tobytes()
    )
    return ref, raw


@pytest.mark.skipif(bitshuffle is None, reason="bitshuffle is missing")
def test_unblock_bslz4_input_types():
    """unblock_bslz4 accepts any contiguous buffer, not only bytes (#4777)"""
    ref, raw = _create_test_data(shape=(101, 509), dtype="uint32")
    expected = unblock_bslz4(raw, ref.itemsize)
    assert expected.size == (ref.nbytes + 8191) // 8192
    for src in (
        bytearray(raw),
        memoryview(raw),
        numpy.frombuffer(raw, dtype=numpy.uint8),
        numpy.frombuffer(raw, dtype=numpy.int8),
        numpy.frombuffer(raw, dtype=numpy.uint8).reshape(-1, 1),
    ):
        assert numpy.array_equal(unblock_bslz4(src, ref.itemsize), expected), type(src)


@pytest.mark.skipif(
    not ocl or not pyopencl or bitshuffle is None,
    reason="PyOpenCl or bitshuffle is missing",
)
class TestBitshuffleLz4:
    """Test pyopencl bishuffle+LZ4 decompression"""

    _create_test_data = staticmethod(_create_test_data)

    @pytest.mark.parametrize("dtype", ["float64", "int64", "uint64"])
    def test_decompress_high_bits(self, dtype):
        """Decompression preserves the high bits of 64-bit data."""
        # Data that sets bits above the 32-bit int range (float64 sign and
        # exponent, large integers).
        rng = numpy.random.default_rng(0)
        shape = (100, 500)
        if dtype == "float64":
            ref = rng.random(shape)
        else:
            ref = rng.integers(0, 2**62, shape, dtype=dtype)
        # Build the bitshuffle-LZ4 stream that `BitshuffleLz4.decompress`
        # expects.
        raw = (
            struct.pack(">Q", ref.nbytes)
            + b"\x00" * 4
            + bitshuffle.compress_lz4(ref).tobytes()
        )
        bs = BitshuffleLz4(len(raw), ref.size, dtype=dtype)
        res = bs.decompress(raw).get()
        assert numpy.array_equal(res, ref.ravel())

    @pytest.mark.parametrize("dtype,shape", TESTCASES)
    def test_decompress(self, dtype, shape):
        """
        Tests the byte offset decompression on GPU with various configuration
        """
        ref, raw = self._create_test_data(shape=shape, dtype=dtype)
        bs = BitshuffleLz4(len(raw), numpy.prod(shape), dtype=dtype)
        res = bs.decompress(raw).get()
        assert numpy.array_equal(res, ref.ravel()), "Checks decompression works"

    @pytest.mark.parametrize("dtype,shape", TESTCASES)
    def test_decompress_from_numpy(self, dtype, shape):
        """Test decompression of a chunk given as a numpy array (#4777)"""
        ref, raw = self._create_test_data(shape=shape, dtype=dtype)
        raw = numpy.frombuffer(raw, dtype=numpy.uint8)
        bs = BitshuffleLz4(len(raw), numpy.prod(shape), dtype=dtype)
        res = bs.decompress(raw).get()
        assert numpy.array_equal(res, ref.ravel()), "Checks decompression works"

    @pytest.mark.parametrize("unblock_on_device", (False, True))
    @pytest.mark.parametrize("dec_size_factor", (0.5, 2))
    def test_decompress_other_size(self, dec_size_factor, unblock_on_device):
        """Test decompression of a chunk whose size differs from `dec_size` (#4777)"""
        ref, raw = self._create_test_data(shape=(101, 509), dtype="uint32")

        bs = BitshuffleLz4(len(raw), int(ref.size * dec_size_factor), dtype=ref.dtype)
        res = bs.decompress(raw, force_unblock_on_device=unblock_on_device).get()
        assert numpy.array_equal(res[: ref.size], ref.ravel()), (
            "Checks decompression works"
        )

    @pytest.mark.parametrize("on_device", (False, True))
    @pytest.mark.parametrize("dtype,shape", TESTCASES[::3])
    def test_decompress_block_position(self, dtype, shape, on_device):
        """Test decompression with block positions computed on the host (#4777)"""
        ref, raw = self._create_test_data(shape=shape, dtype=dtype)
        bs = BitshuffleLz4(len(raw), numpy.prod(shape), dtype=dtype)
        block_position = unblock_bslz4(raw, ref.itemsize)
        if on_device:
            block_position = pyopencl.array.to_device(bs.queue, block_position)
        raw_np = numpy.frombuffer(raw, dtype=numpy.uint8)
        raw_array = pyopencl.array.to_device(bs.queue, raw_np)
        raw_buffer = pyopencl.Buffer(
            bs.ctx,
            flags=pyopencl.mem_flags.COPY_HOST_PTR | pyopencl.mem_flags.READ_ONLY,
            hostbuf=raw,
        )
        for data in (raw, raw_np, raw_array, raw_buffer):
            bs.set_profiling(True)
            bs.reset_log()
            res = bs.decompress(data, block_position=block_position).get()
            assert numpy.array_equal(res, ref.ravel()), f"decompression of {type(data)}"
            assert not any(e.name == "LZ4 unblock" for e in bs.events), (
                "unblock kernel skipped"
            )

        # a decompressor allocated for a smaller chunk grows its buffers
        bs = BitshuffleLz4(len(raw), numpy.prod(shape) // 2, dtype=dtype)
        res = bs.decompress(raw_array, block_position=block_position).get()
        assert numpy.array_equal(res[: ref.size], ref.ravel())

    @pytest.mark.parametrize("dtype,shape", TESTCASES)
    def test_decompress_from_buffer(self, dtype, shape):
        """Test reading compressed data from pyopencl Buffer"""
        ref, raw = self._create_test_data(shape=shape, dtype=dtype)

        bs = BitshuffleLz4(0, numpy.prod(shape), dtype=dtype)

        buffer = pyopencl.Buffer(
            bs.ctx,
            flags=pyopencl.mem_flags.COPY_HOST_PTR | pyopencl.mem_flags.READ_ONLY,
            hostbuf=raw,
        )

        res = bs.decompress(buffer).get()
        assert numpy.array_equal(res, ref.ravel()), "Checks decompression works"

    @pytest.mark.parametrize("dtype,shape", TESTCASES)
    def test_decompress_from_array(self, dtype, shape):
        """Test reading compressed data from pyopencl Array"""
        ref, raw = self._create_test_data(shape=shape, dtype=dtype)

        bs = BitshuffleLz4(0, numpy.prod(shape), dtype=dtype)

        array = pyopencl.array.to_device(
            bs.queue,
            numpy.frombuffer(raw, dtype=numpy.uint8),
            array_queue=bs.queue,
        )

        res = bs.decompress(array).get()
        assert numpy.array_equal(res, ref.ravel()), "Checks decompression works"

        # test cython accelerator:
        ref_dev = bs.decompress(array, force_unblock_on_device=True).get()
        res_cyt = bs.decompress(array, force_unblock_on_device=False).get()
        assert numpy.array_equal(ref_dev, res_cyt), "Checks cython accelerator works"
