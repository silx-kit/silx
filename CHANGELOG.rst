Release Notes
=============

Unreleased
----------

* `silx.gui.utils.glutils.isOpenGLAvailable`: Fixed when running with silx installed in development mode (`PR #4921 <https://github.com/silx-kit/silx/pull/4921>`_).
* `silx.gui.plot.PlotWidget`: Fixed OpenGL display over ssh with PyQt5 (`PR #4921 <https://github.com/silx-kit/silx/pull/4921>`_).

3.2.0rc1: 2026/12/15
--------------------

Main changes:

* `silx.gui.plot`: New pygfx (WebGPU) rendering backend, using Vulkan, Metal or DirectX 12 (`pygfx` extra requirement)
* `silx view`:

  * The axes can be changed when viewing NXdata as volumes, RGBA images or complex images
  * Support of the NXdata `@default_slice` attribute
  * Option to set the colormap range from the data around the mouse cursor
  * Support of `blissdata:///path/to/dataset_file.h5` input

* `silx view`, `silx compare`: Light/dark color scheme support
* `silx.opencl`: Context and queue sharing between processings, and faster bitshuffle-LZ4 decompression of data already on the GPU

Detailed changes:

* `silx view`, `silx compare`: Added color scheme support (`Issue #4486 <https://github.com/silx-kit/silx/issues/4486>`_, `PR #4900 <https://github.com/silx-kit/silx/pull/4900>`_)

* `silx view`:

  * Added extension hooks for applications derived from `silx.app.view.Viewer` (`Issue #4805 <https://github.com/silx-kit/silx/issues/4805>`_, `PR #4806 <https://github.com/silx-kit/silx/pull/4806>`_)
  * Added the `W` shortcut to set the colormap range from the data around the mouse cursor in image views (`Issue #4263 <https://github.com/silx-kit/silx/issues/4263>`_, `PR #4875 <https://github.com/silx-kit/silx/pull/4875>`_)

* `silx.gui`: Fixed `qtawesome` icons not being updated when the application color scheme changes (`Issue #4486 <https://github.com/silx-kit/silx/issues/4486>`_, `PR #4895 <https://github.com/silx-kit/silx/pull/4895>`_)

* `silx.gui.console`: Fixed `IPythonWidget` modifying the host Python interpreter (`Issue #538 <https://github.com/silx-kit/silx/issues/538>`_, `PR #4820 <https://github.com/silx-kit/silx/pull/4820>`_)

* `silx.gui.data`:

  * Added the possibility to change the axes when viewing NXdata as a volume (`Issue #4428 <https://github.com/silx-kit/silx/issues/4428>`_, `PR #4705 <https://github.com/silx-kit/silx/pull/4705>`_)
  * Added the possibility to change the axes when viewing RGBA images (`Issue #4428 <https://github.com/silx-kit/silx/issues/4428>`_, `PR #4792 <https://github.com/silx-kit/silx/pull/4792>`_)
  * Added the possibility to change the axes when viewing complex images (`Issue #4428 <https://github.com/silx-kit/silx/issues/4428>`_, `PR #4795 <https://github.com/silx-kit/silx/pull/4795>`_, `PR #4796 <https://github.com/silx-kit/silx/pull/4796>`_)
  * Added support of the NXdata `@default_slice` attribute in the image, curve, complex image and volume views (`Issue #4771 <https://github.com/silx-kit/silx/issues/4771>`_, `PR #4787 <https://github.com/silx-kit/silx/pull/4787>`_, `PR #4817 <https://github.com/silx-kit/silx/pull/4817>`_)
  * Added `DataViewPriority` enum for the priorities of the data views; deprecated `DataView.UNSUPPORTED` in favor of `DataViewPriority.UNSUPPORTED` (`PR #4789 <https://github.com/silx-kit/silx/pull/4789>`_)
  * Fixed the axis scales chosen by the user being reset when another NXdata is displayed (`Issue #4739 <https://github.com/silx-kit/silx/issues/4739>`_, `PR #4867 <https://github.com/silx-kit/silx/pull/4867>`_)
  * Fixed the "keep aspect ratio" setting being reset when changing the axes of an image (`Issue #4782 <https://github.com/silx-kit/silx/issues/4782>`_, `PR #4784 <https://github.com/silx-kit/silx/pull/4784>`_)
  * Fixed wrong axis values after changing the displayed dimensions of an NXdata image (`Issue #4770 <https://github.com/silx-kit/silx/issues/4770>`_, `PR #4783 <https://github.com/silx-kit/silx/pull/4783>`_)
  * Fixed changing the axes of images with NXdata axes using `first_good` / `last_good` (`PR #4843 <https://github.com/silx-kit/silx/pull/4843>`_)
  * Fixed an error when displaying NXdata scatters with errors and units (`PR #4890 <https://github.com/silx-kit/silx/pull/4890>`_)
  * Fixed a frame showing stale data when it needs an unavailable HDF5 filter (`Issue #4720 <https://github.com/silx-kit/silx/issues/4720>`_, `PR #4866 <https://github.com/silx-kit/silx/pull/4866>`_)
  * Fixed `RuntimeError` "Signal source has been deleted" when closing a widget with PySide6 (`Issue #4740 <https://github.com/silx-kit/silx/issues/4740>`_, `PR #4870 <https://github.com/silx-kit/silx/pull/4870>`_)
  * Fixed `DataView` creating orphan widgets (`Issue #4748 <https://github.com/silx-kit/silx/issues/4748>`_, `PR #4752 <https://github.com/silx-kit/silx/pull/4752>`_)

  * `DataViewer`: Added accessors for the data view controls and a `dataDisplayed` signal (`Issue #4805 <https://github.com/silx-kit/silx/issues/4805>`_, `PR #4807 <https://github.com/silx-kit/silx/pull/4807>`_)
  * `NXdataWidgets`: Deprecated all module members (`Issue #4428 <https://github.com/silx-kit/silx/issues/4428>`_, `PR #4850 <https://github.com/silx-kit/silx/pull/4850>`_)
  * `NumpyAxesSelector`: Added type hints (`Issue #4794 <https://github.com/silx-kit/silx/issues/4794>`_, `PR #4891 <https://github.com/silx-kit/silx/pull/4891>`_)

* `silx.gui.dialog`:

  * `ColormapDialog`:

    * Added a button to reverse the colormap (`Issue #2765 <https://github.com/silx-kit/silx/issues/2765>`_, `PR #4851 <https://github.com/silx-kit/silx/pull/4851>`_)
    * Added a button to dynamically set the colormap range from the data around the mouse cursor (`Issue #4263 <https://github.com/silx-kit/silx/issues/4263>`_, `PR #4874 <https://github.com/silx-kit/silx/pull/4874>`_)

  * `DataFileDialog`: Deprecated `fileMode` in favor of `filterMode` (`PR #4736 <https://github.com/silx-kit/silx/pull/4736>`_)

  * `DataFileDialog`, `ImageFileDialog`:

    * Fixed `hasPendingEvents` returning `False` while a directory loads, and `True` after selecting the current directory (`Issue #4846 <https://github.com/silx-kit/silx/issues/4846>`_, `PR #4847 <https://github.com/silx-kit/silx/pull/4847>`_)
    * Fixed `hasPendingEvents` returning `False` while the directory of an HDF5 file loads after going to its parent directory (`Issue #4884 <https://github.com/silx-kit/silx/issues/4884>`_, `PR #4896 <https://github.com/silx-kit/silx/pull/4896>`_)

* `silx.gui.hdf5`:

  * Fixed `scheme://` being dropped from file names and errors when children are added to a group while it is listed (`PR #4830 <https://github.com/silx-kit/silx/pull/4830>`_)
  * Fixed exceptions raised for tree items with no accessible HDF5 object (for example a malformed SPEC file with an empty-named counter) (`Issue #4395 <https://github.com/silx-kit/silx/issues/4395>`_, `PR #4863 <https://github.com/silx-kit/silx/pull/4863>`_)
  * `Hdf5TreeModel.insertFileAsync`: Added support of URLs with a scheme (e.g., `http(s)://` for h5pyd) (`PR #4849 <https://github.com/silx-kit/silx/pull/4849>`_)

* `silx.gui.icons`: Fixed crash with PySide6 when an SVG icon is freed or a copy of it is modified (`Issue #4852 <https://github.com/silx-kit/silx/issues/4852>`_, `PR #4853 <https://github.com/silx-kit/silx/pull/4853>`_)

* `silx.gui.plot`:

  * Added a pygfx (WebGPU) rendering backend, available with `backend="pygfx"` and the `pygfx` extra (`PR #4665 <https://github.com/silx-kit/silx/pull/4665>`_, `PR #4774 <https://github.com/silx-kit/silx/pull/4774>`_, `PR #4775 <https://github.com/silx-kit/silx/pull/4775>`_, `PR #4887 <https://github.com/silx-kit/silx/pull/4887>`_)
  * Fixed the copy to clipboard action (`Issue #4759 <https://github.com/silx-kit/silx/issues/4759>`_, `PR #4761 <https://github.com/silx-kit/silx/pull/4761>`_)
  * Fixed the mask pencil preview size with a scaled image (`Issue #1797 <https://github.com/silx-kit/silx/issues/1797>`_, `PR #4856 <https://github.com/silx-kit/silx/pull/4856>`_)

  * `ImageView`:

    * Added `getSideHistogramPlotWidget` to access and customize the side histogram plots (`PR #4765 <https://github.com/silx-kit/silx/pull/4765>`_)
    * Fixed the background colors not being applied to the side histograms (`Issue #4762 <https://github.com/silx-kit/silx/issues/4762>`_, `PR #4764 <https://github.com/silx-kit/silx/pull/4764>`_)

  * `items.Curve`, `items.Scatter`: Fixed exceptions with error arrays for scatters with non-finite points, and for Nx1 errors when resetting the zoom with a fixed axis (`PR #4911 <https://github.com/silx-kit/silx/pull/4911>`_)
  * `items.ImageData`, `items.ImageDataAggregated`: Fixed `setData` copying the data twice with `copy=True` and once with `copy=False` (`PR #4902 <https://github.com/silx-kit/silx/pull/4902>`_)
  * `items.Scatter`: Fixed missing scatter profiles when several profiles are computed at the same time (`Issue #4838 <https://github.com/silx-kit/silx/issues/4838>`_, `PR #4839 <https://github.com/silx-kit/silx/pull/4839>`_)
  * `Plot2D`: Added an action to the toolbar to show/hide the axes, also available in `silx view` (`Issue #4793 <https://github.com/silx-kit/silx/issues/4793>`_, `PR #4797 <https://github.com/silx-kit/silx/pull/4797>`_)

  * `PlotWidget`:

    * Added panning with the middle mouse button in draw modes (e.g., ruler and mask drawing) (`Issue #4029 <https://github.com/silx-kit/silx/issues/4029>`_, `PR #4821 <https://github.com/silx-kit/silx/pull/4821>`_)
    * Improved the speed of scatter and triangle picking with the matplotlib backend (`Issue #4747 <https://github.com/silx-kit/silx/issues/4747>`_, `PR #4905 <https://github.com/silx-kit/silx/pull/4905>`_, `PR #4906 <https://github.com/silx-kit/silx/pull/4906>`_)
    * Fixed resetting the zoom being slow when adding many curves (`Issue #4673 <https://github.com/silx-kit/silx/issues/4673>`_, `PR #4872 <https://github.com/silx-kit/silx/pull/4872>`_)
    * Fixed marker text not displayed when the marker point is outside the view but its text overlaps the view (`Issue #3914 <https://github.com/silx-kit/silx/issues/3914>`_, `PR #4871 <https://github.com/silx-kit/silx/pull/4871>`_)
    * Fixed `pan` and the arrow keys ignoring the axes limits constraints (`Issue #1298 <https://github.com/silx-kit/silx/issues/1298>`_, `PR #4833 <https://github.com/silx-kit/silx/pull/4833>`_)
    * Fixed picking of the filled area of curves (`Issue #3406 <https://github.com/silx-kit/silx/issues/3406>`_, `PR #4868 <https://github.com/silx-kit/silx/pull/4868>`_)
    * Fixed `RuntimeError` of the matplotlib backend when the widget is deleted during a redraw (`Issue #4836 <https://github.com/silx-kit/silx/issues/4836>`_, `PR #4837 <https://github.com/silx-kit/silx/pull/4837>`_)

    * OpenGL backend:

      * Fixed the handling of plot limits when the axes have different scales (`Issue #4763 <https://github.com/silx-kit/silx/issues/4763>`_, `PR #4767 <https://github.com/silx-kit/silx/pull/4767>`_)
      * Fixed the tick computation, including time axes (`PR #4773 <https://github.com/silx-kit/silx/pull/4773>`_)
      * Fixed drawing of `hline` and `vline` shapes, of shapes with NaN points and of solid scatters with large coordinates (`PR #4886 <https://github.com/silx-kit/silx/pull/4886>`_)
      * Fixed the crosshair, zoom and drawing being offset from the mouse pointer at a device pixel ratio of 2 (also affects `silx.gui.plot3d`) (`PR #4888 <https://github.com/silx-kit/silx/pull/4888>`_)
      * Fixed a crash when a closed plot is garbage collected while another one is painting (also affects `silx.gui.plot3d`) (`PR #4885 <https://github.com/silx-kit/silx/pull/4885>`_)
      * Fixed a segfault with the NVIDIA driver when changing the visualization of a scatter (also affects `silx.gui.plot3d`) (`PR #4901 <https://github.com/silx-kit/silx/pull/4901>`_)

  * `PrintPreviewToolButton`:

    * Fixed "Print preview" failing with PySide6 (`Issue #4827 <https://github.com/silx-kit/silx/issues/4827>`_, `PR #4828 <https://github.com/silx-kit/silx/pull/4828>`_)
    * Changed: Print sizes larger than the page are refused in the print geometry dialog (`Issue #1229 <https://github.com/silx-kit/silx/issues/1229>`_, `PR #4825 <https://github.com/silx-kit/silx/pull/4825>`_)

  * `ScatterMaskToolsWidget`: Improved the speed of the mask display (`Issue #4747 <https://github.com/silx-kit/silx/issues/4747>`_, `PR #4907 <https://github.com/silx-kit/silx/pull/4907>`_)
  * `ScatterView`: Fixed the mask being displayed as data after it is cleared (`PR #4746 <https://github.com/silx-kit/silx/pull/4746>`_)
  * `stats`: Deprecated setting the stats context `data` and the context attributes `xData`, `yData`, `origin` and `scale` (`Issue #2367 <https://github.com/silx-kit/silx/issues/2367>`_, `PR #4819 <https://github.com/silx-kit/silx/pull/4819>`_)
  * `StatsWidget`: Fixed the statistics table being slow to fill for plots with many curves (`Issue #4673 <https://github.com/silx-kit/silx/issues/4673>`_, `PR #4872 <https://github.com/silx-kit/silx/pull/4872>`_)

  * `tools.profile`:

    * Changed: Profile windows use the backend of the profiled plot instead of the default backend (`PR #4899 <https://github.com/silx-kit/silx/pull/4899>`_)
    * Fixed an outdated profile replacing the current profile (`Issue #4844 <https://github.com/silx-kit/silx/issues/4844>`_, `PR #4845 <https://github.com/silx-kit/silx/pull/4845>`_)
    * Fixed a closed profile window reopening when a profile computation finishes after it was closed (`PR #4893 <https://github.com/silx-kit/silx/pull/4893>`_)
    * Fixed image profiles being recomputed on every pan and zoom (`PR #4898 <https://github.com/silx-kit/silx/pull/4898>`_)

* `silx.gui.plot3d`:

  * Added a warning when displaying a large volume (`Issue #4190 <https://github.com/silx-kit/silx/issues/4190>`_, `PR #4781 <https://github.com/silx-kit/silx/pull/4781>`_)
  * Fixed zoom with the mouse wheel jumping when the wheel turns fast (`Issue #1556 <https://github.com/silx-kit/silx/issues/1556>`_, `PR #4855 <https://github.com/silx-kit/silx/pull/4855>`_, `PR #4880 <https://github.com/silx-kit/silx/pull/4880>`_)
  * Fixed the camera reset not being applied on the first display of a scene (`Issue #2650 <https://github.com/silx-kit/silx/issues/2650>`_, `PR #4860 <https://github.com/silx-kit/silx/pull/4860>`_)
  * Fixed scatter symbols not being clipped by a clip plane (`Issue #2137 <https://github.com/silx-kit/silx/issues/2137>`_, `PR #4857 <https://github.com/silx-kit/silx/pull/4857>`_, `PR #4883 <https://github.com/silx-kit/silx/pull/4883>`_)
  * Fixed mouse click not detected on an object under the orientation indicator (`Issue #2361 <https://github.com/silx-kit/silx/issues/2361>`_, `PR #4858 <https://github.com/silx-kit/silx/pull/4858>`_, `PR #4904 <https://github.com/silx-kit/silx/pull/4904>`_)
  * Fixed `FutureWarning` with numpy >= 2.6 (`Issue #4914 <https://github.com/silx-kit/silx/issues/4914>`_, `PR #4915 <https://github.com/silx-kit/silx/pull/4915>`_)
  * `items.Scatter2D`: Fixed picking only within half the symbol size (`PR #4889 <https://github.com/silx-kit/silx/pull/4889>`_)
  * `SFViewParamTree`: Fixed locale support of the iso-level value (`Issue #2413 <https://github.com/silx-kit/silx/issues/2413>`_, `PR #4799 <https://github.com/silx-kit/silx/pull/4799>`_)

* `silx.gui.utils.testutils`:

  * Changed: `TestCaseQt.mouseMove` sends the move event to the widget without moving the system cursor (`Issue #4840 <https://github.com/silx-kit/silx/issues/4840>`_, `PR #4848 <https://github.com/silx-kit/silx/pull/4848>`_)
  * Added `TestCaseQt.mouseMoveWithSystemCursor` (`Issue #4840 <https://github.com/silx-kit/silx/issues/4840>`_, `PR #4848 <https://github.com/silx-kit/silx/pull/4848>`_)

* `silx.gui.widgets`:

  * Added `ColorSchemeMenu` (`Issue #4486 <https://github.com/silx-kit/silx/issues/4486>`_, `PR #4900 <https://github.com/silx-kit/silx/pull/4900>`_)
  * `ThreadPoolPushButton`: Fixed crash with PySide6 when the button is deleted (`Issue #4831 <https://github.com/silx-kit/silx/issues/4831>`_, `PR #4832 <https://github.com/silx-kit/silx/pull/4832>`_)

* `silx.io`:

  * `silx.io.open`: Added support of `blissdata://` URLs with blissdata's `redis_hdf5` (also affects `silx view`) (`PR #4444 <https://github.com/silx-kit/silx/pull/4444>`_)
  * `silx.io.nxdata.parse.NXdata`: Added `axes_errors` property to get all axes errors (`None` if there is none) (`PR #4890 <https://github.com/silx-kit/silx/pull/4890>`_)
  * `silx.io.specfile`: Fixed file header containing the first scan header for files without `#F` line (`Issue #3211 <https://github.com/silx-kit/silx/issues/3211>`_, `PR #4822 <https://github.com/silx-kit/silx/pull/4822>`_)

* `silx.math`:

  * Fixed index overflow for arrays with more than 2^31-1 elements (also affects `silx.image`) (`Issue #4829 <https://github.com/silx-kit/silx/issues/4829>`_, `PR #4910 <https://github.com/silx-kit/silx/pull/4910>`_)
  * `silx.math.colormap`: Improved the speed of the "minmax" autoscale for large data (`PR #4903 <https://github.com/silx-kit/silx/pull/4903>`_)
  * `silx.math.fit.FitManager`: Fixed `ValueError` with NaN or inf in the data for the "Strip" and "Snip" backgrounds and for weighted fits (`Issue #4228 <https://github.com/silx-kit/silx/issues/4228>`_, `PR #4854 <https://github.com/silx-kit/silx/pull/4854>`_)
  * `silx.math.fit.bgtheories`: Fixed stale Strip and Snip backgrounds being returned after changing `StripThresholdFactor`, the smoothing or anchors settings, or the data in place (`Issue #4609 <https://github.com/silx-kit/silx/issues/4609>`_, `PR #4751 <https://github.com/silx-kit/silx/pull/4751>`_, `PR #4864 <https://github.com/silx-kit/silx/pull/4864>`_)

* `silx.opencl`:

  * Added sharing of the context, queue, device and profiling configuration between `OpenclProcessing` instances (`Issue #4755 <https://github.com/silx-kit/silx/issues/4755>`_, `PR #4757 <https://github.com/silx-kit/silx/pull/4757>`_)

  * `silx.opencl.codec.bitshuffle_lz4`:

    * `unblock_bslz4` and `BitshuffleLz4.decompress` accept any contiguous buffer (numpy array, pinned memory) as compressed input, not only `bytes` (`Issue #4777 <https://github.com/silx-kit/silx/issues/4777>`_, `PR #4780 <https://github.com/silx-kit/silx/pull/4780>`_)
    * Added `block_position` parameter to `BitshuffleLz4.decompress` to provide LZ4 block positions computed on the host (`unblock_bslz4`) for data already on the device, skipping the slow `lz4_unblock` kernel; fixed buffer overflow when decompressing on-device-unblocked chunks larger than the allocated size (`Issue #4777 <https://github.com/silx-kit/silx/issues/4777>`_, `PR #4780 <https://github.com/silx-kit/silx/pull/4780>`_)
    * Fixed `TypeError` in `BitshuffleLz4.decompress` for host data (`Issue #4777 <https://github.com/silx-kit/silx/issues/4777>`_, `PR #4779 <https://github.com/silx-kit/silx/pull/4779>`_)
    * Fixed `BitshuffleLz4.decompress` returning wrong values for 64-bit data that uses its high bits (e.g., `float64` and large integers) (`Issue #4661 <https://github.com/silx-kit/silx/issues/4661>`_, `PR #4865 <https://github.com/silx-kit/silx/pull/4865>`_)

* `silx.utils.ExternalResources`: Fixed unclosed socket (`Issue #4758 <https://github.com/silx-kit/silx/issues/4758>`_, `PR #4768 <https://github.com/silx-kit/silx/pull/4768>`_)

* Documentation:

  * Added installation and developer documentation of the pygfx backend (`PR #4776 <https://github.com/silx-kit/silx/pull/4776>`_)
  * Updated release guidelines (`PR #4713 <https://github.com/silx-kit/silx/pull/4713>`_)
  * Updated OpenGL through SSH troubleshooting (`Issue #4718 <https://github.com/silx-kit/silx/issues/4718>`_, `PR #4791 <https://github.com/silx-kit/silx/pull/4791>`_)
  * Updated documentation related to NeXus `@interpretation` (`Issue #3237 <https://github.com/silx-kit/silx/issues/3237>`_, `PR #4788 <https://github.com/silx-kit/silx/pull/4788>`_)
  * Improved advertisement of `silx view`'s plot selection window (`Issue #4730 <https://github.com/silx-kit/silx/issues/4730>`_, `PR #4785 <https://github.com/silx-kit/silx/pull/4785>`_)
  * Improved "Writing NXdata" page (`Issue #4546 <https://github.com/silx-kit/silx/issues/4546>`_, `PR #4826 <https://github.com/silx-kit/silx/pull/4826>`_)
  * Improved mask documentation (`PR #4818 <https://github.com/silx-kit/silx/pull/4818>`_)
  * Fixed the documentation build (`PR #4815 <https://github.com/silx-kit/silx/pull/4815>`_)

* Code quality:

  * Added skills for coding agents (`Issue #4778 <https://github.com/silx-kit/silx/issues/4778>`_, `PR #4786 <https://github.com/silx-kit/silx/pull/4786>`_)
  * Fixed formatting for ruff 0.17 (`PR #4743 <https://github.com/silx-kit/silx/pull/4743>`_)

* Tests:

  * Fixed tests with Qt 6.12 drag event constructors (`PR #4745 <https://github.com/silx-kit/silx/pull/4745>`_)
  * `silx.opencl`: Only test devices defined in `PYOPENCL_CTX` (`Issue #2658 <https://github.com/silx-kit/silx/issues/2658>`_, `PR #4816 <https://github.com/silx-kit/silx/pull/4816>`_)
  * `silx.gui.plot.tools.test.test_profile`: Replaced subtests by parametrization (`PR #4753 <https://github.com/silx-kit/silx/pull/4753>`_)
  * Fixed flaky tests (`Issue #4834 <https://github.com/silx-kit/silx/issues/4834>`_, `PR #4835 <https://github.com/silx-kit/silx/pull/4835>`_, `Issue #4841 <https://github.com/silx-kit/silx/issues/4841>`_, `PR #4842 <https://github.com/silx-kit/silx/pull/4842>`_, `Issue #4876 <https://github.com/silx-kit/silx/issues/4876>`_, `PR #4877 <https://github.com/silx-kit/silx/pull/4877>`_, `Issue #4908 <https://github.com/silx-kit/silx/issues/4908>`_, `PR #4909 <https://github.com/silx-kit/silx/pull/4909>`_)

* CI:

  * Added tests with oldest dependencies (`Issue #4729 <https://github.com/silx-kit/silx/issues/4729>`_, `PR #4772 <https://github.com/silx-kit/silx/pull/4772>`_)
  * Added dependabot configuration (`PR #4804 <https://github.com/silx-kit/silx/pull/4804>`_, `PR #4808 <https://github.com/silx-kit/silx/pull/4808>`_, `PR #4809 <https://github.com/silx-kit/silx/pull/4809>`_, `PR #4878 <https://github.com/silx-kit/silx/pull/4878>`_, `PR #4894 <https://github.com/silx-kit/silx/pull/4894>`_)
  * Updated locked packages and GitHub Actions for the emSign CA incident (`PR #4760 <https://github.com/silx-kit/silx/pull/4760>`_)

* Packaging:

  * Debian: Added `python3-qtawesome` to package dependencies (`PR #4737 <https://github.com/silx-kit/silx/pull/4737>`_)
  * Added Ubuntu packages in addition to Debian ones (`PR #4754 <https://github.com/silx-kit/silx/pull/4754>`_)

3.1.3: 2026/10/06
-----------------

* `silx.gui.plot.PlotWidget`: Fixed keep aspect ratio with matplotlib tight layout (`PR #4734 <https://github.com/silx-kit/silx/pull/4734>`_)
* `silx.gui.utils.glutils.isOpenGLAvailable`: Fixed support of `pyopengl`>=4.0.0a4 and wayland (`PR #4727 <https://github.com/silx-kit/silx/pull/4727>`_)
* Dependencies:

  * Added cython>=3.3.0 support (`PR #4731 <https://github.com/silx-kit/silx/pull/4731>`_)
  * Added Python3.15 support (`PR #4732 <https://github.com/silx-kit/silx/pull/4732>`_)
  * Fixed support of `numpy` v1 (`PR #4725 <https://github.com/silx-kit/silx/pull/4725>`_, `PR #4728 <https://github.com/silx-kit/silx/pull/4728>`_)

3.1.2: 2026/09/03
-----------------

* `silx.gui.colors`: Fixed headless usage of matplotlib being broken (`Issue #4697 <https://github.com/silx-kit/silx/issues/4697>`_)
* `silx.gui.data.NXdataWidgets.ArrayImagePlot`: Fixed `ValueError` for images with irregular axes (`Issue #4701 <https://github.com/silx-kit/silx/issues/4701>`_)
* `silx.gui.icons` / `silx view` / `silx compare`: Fixed support of Qt6 < 6.5 (`Issue #4709 <https://github.com/silx-kit/silx/issues/4709>`_)
* `silx.io`: Fixed test with h5pyd v1 (`PR #4716 <https://github.com/silx-kit/silx/pull/4716>`_)
* `silx.utils.deprecation`: Fixed double punctuation in deprecation warning messages (`Issue #4706 <https://github.com/silx-kit/silx/issues/4706>`_)

3.1.1: 2026/08/19
-----------------

* `FitWidget`:

  * Fixed loading fit function from file  (`PR #4696 <https://github.com/silx-kit/silx/pull/4696>`_)

3.1.0: 2026/08/07
-----------------

* `silx view`:

  * Fixed copy name to clipboard for objects in sidebar (`PR #4678 <https://github.com/silx-kit/silx/pull/4678>`_)
  * Fixed exception when viewing a dataset as `NXCurve` and changing dimension to an axis without data while there are axes with data (`Issue #4657 <https://github.com/silx-kit/silx/issues/4657>`_)

* `silx.gui.colors`: Added `twilight` and `twilight_shifted` colormaps from matplotlib (`Issue #2227 <https://github.com/silx-kit/silx/issues/2227>`_)

* `silx.gui.data`:

  * Added support of asinh axis scale (`PR #4682 <https://github.com/silx-kit/silx/pull/4682>`_)
  * `DataViews`: Added the possibility to change the X axis when viewing NXdata as curves and added support for auxiliary signal errors (`Issue #4428 <https://github.com/silx-kit/silx/issues/4428>`_)
  * `NXdataWidgets`: Deprecated import of `ArrayCurvePlot` from this module. It should be imported from `silx.gui.data.ArrayCurvePlot`.

* `silx.gui.dialog.AbstractDataFileDialog`: Fixed models not being released (`deleteLater`) (`pyFAI Issue #2422 <https://github.com/silx-kit/pyFAI/issues/2422>`_)

* `silx.gui.hdf5.Hdf5TreeModel`: Fixed segfault on `destroyed` signal for Python >= 3.13 (`PR #4616 <https://github.com/silx-kit/silx/pull/4616>`_)

* `silx.gui.icons`: Improved silx icons to support dark color theme (`Issue #4486 <https://github.com/silx-kit/silx/issues/4486>`_)

* `silx.gui.plot`:

  * Fixed axis scales (`PR #4643 <https://github.com/silx-kit/silx/pull/4643>`_)
  * Fixed `PlotWidget` user interaction and limits for asinh scaled axes (`Issue #4233 <https://github.com/silx-kit/silx/issues/4233>`_)
  * Fixed support of matplotlib 3.11.1 (also affects `silx.gui.plot3d`) (`PR #4677 <https://github.com/silx-kit/silx/pull/4677>`_)

  * `ImageStack`:

    * Fixed call to `setNPrefetch` (`PR #4640 <https://github.com/silx-kit/silx/pull/4640>`_)

  * `ImageView`:

    * Fixed histograms not being cleared when the image is cleared (`PR #4634 <https://github.com/silx-kit/silx/pull/4634>`_)

  * `MaskTools`:

    * Added signals when the mask file is loaded and saved (`Issue #649 <https://github.com/silx-kit/silx/issues/649>`_)

  * `PlotWidget`:

    * Added `asinh` scale for axes, including OpenGL backend support (`Issue #4233 <https://github.com/silx-kit/silx/issues/4233>`_)
    * Added directive zoom with ALT and SHIFT shortcuts, like h5web (`PR #4631 <https://github.com/silx-kit/silx/pull/4631>`_)
    * Deprecated `histogram` argument of `addCurve` in favor of new arguments on `addHistogram` (`PR #4669 <https://github.com/silx-kit/silx/pull/4669>`_)
    * Fixed zoom reset for curves/scatters to take the visible data in the X-range into account (`Issue #179 <https://github.com/silx-kit/silx/issues/179>`_)
    * Fixed matplotlib backend wheel support (`PR #4686 <https://github.com/silx-kit/silx/pull/4686>`_)

  * `StackView`:

    * Deprecated `getStack` and `getCurrentView` (`Issue #627 <https://github.com/silx-kit/silx/issues/627>`_)

  * `actions.io`:

    * Added an option to save a plot with the colorbar (`Issue #4231 <https://github.com/silx-kit/silx/issues/4231>`_)

  * `backends.BackendMatplotlib`:

    * Fixed aspect ratio handling (`Issue #4588 <https://github.com/silx-kit/silx/issues/4588>`_)

  * `glutils.GLPlotFrame`:

    * Deprecated `PlotAxis`.

  * `items.Axis`:

    * Changed: now raises `ValueError` if the scale is invalid (`PR #4684 <https://github.com/silx-kit/silx/pull/4684>`_)

  * `tools.profile`:

    * Fixed profile to properly take the mask into account (`Issue #4493 <https://github.com/silx-kit/silx/issues/4493>`_, `Issue #3920 <https://github.com/silx-kit/silx/issues/3920>`_)

* `silx.gui.plot3d`: Changed: symbol sizes now scale with array sizes (`PR #4539 <https://github.com/silx-kit/silx/pull/4539>`_)

* `silx.gui.widgets.ThreadPoolPushButton`: Fixed exception raised while closing the application (`Issue #647 <https://github.com/silx-kit/silx/issues/647>`_)

* `silx.io.nxdata`:

  * Fixed error when an attribute item is an empty array/list (`Issue #4649 <https://github.com/silx-kit/silx/issues/4649>`_)
  * `NXdata`: Added `auxiliary_signal_errors` property (`PR #4652 <https://github.com/silx-kit/silx/pull/4652>`_)
  * `NXdata`: Added support for asinh scale type in `SILX_style` (`PR #4685 <https://github.com/silx-kit/silx/pull/4685>`_)

* `silx.math.fit.FitManager`: Changed: uncertainty now triggers the use of weighted fit (`Issue #4590 <https://github.com/silx-kit/silx/issues/4590>`_)

* `silx.opencl.codec`:

  * Fixed segfault on certain image shapes (`Issue #4621 <https://github.com/silx-kit/silx/issues/4621>`_)
  * Fixed out of buffer read in bitshuffle-LZ4 (`Issue #4648 <https://github.com/silx-kit/silx/issues/4648>`_)
  * Fixed unblocking of compressed stream using Cython code when input data is on the CPU (`Issue #4598 <https://github.com/silx-kit/silx/issues/4598>`_)

* `silx.opencl.common`: Fixed `get_platform()` and `get_device()` to allow 0 (`PR #4687 <https://github.com/silx-kit/silx/pull/4687>`_)

* `silx.utils.files`: Added helper `increase_opened_files_limit` (only works on Unix-like systems) (`Issue #4608 <https://github.com/silx-kit/silx/issues/4608>`_)


3.0.1: 2026/05/07
-----------------

This is a bug fix release fixing `silx view` v3.0.0 not disabling hdf5 file locking.

* `silx view`:

  * Fixed to ensure hdf5 file locking is disabled (PR #4595)
  * Fixed Ubuntu taskbar icon by setting deskop file name (PR #4475)

* `silx.gui.hdf5.Hdf5Item`: Fixed performance issue by caching icons (PR #4592)
* `silx.gui.plot3d.scene``: Added typing to `transform` and `utils` modules (PR #4560)
* Tools: Updated tool to prepare release notes (PR #4578)

3.0.0: 2026/04/24 [yanked]
--------------------------

This version of silx requires Python >=3.10 and uses PySide6 as its default Qt binding.


* `silx view`:

  * Added support for 3D scatter (PR #4507)
  * Added copy buttons and context menu (PR #4503, #4522)
  * Updated NXdata group visualisation (PR #4534, #4278)
  * Updated: Use light color scheme (PR #4487, #4550)
  * Removed Image Stack visualization for 3D+ datasets (PR #4408)
  * Fixed display of RGB images stored in NXdata (PR #4433)
  * Fixed display of hdf5 info on Windows (PR #4523)
  * Fixed refresh HDF5 file content on NFS mounts (PR #4563)
  * Fixed selected view button display on Windows (PR #4572)

* `silx.gui`:

  * Updated default Qt binding to `Pyside6` (PR #4170)
  * `silx.gui.colors.Colormap`: Added support for user-defined percentile values for 'PERCENTILE' mode (PR #4379, #4470)

  * `silx.gui.data`:

    * Deprecated `DataViewerSelector.setFlat` (PR #4572)
    * `DataViewer`: Splitted composite ImageView into Plot2dView and ComplexImageView (PR #4453)
    * `DataViews`:

      * Changed: Make NXdata valid even if no widget can plot it in `DataInfo` (PR #4497)
      * Changed: Use first auxiliary signal as scatter sizes for 3D scatter (PR #4538)
      * Changed display of NXdata stacks to use image view (PR #4412)
      * Added specific view for RGB(A) images (PR #4517, #4525, #4537, #4584)
      * Break it down in several modules (PR #4504)
      * Fixed test (PR #4510)

    * `Hdf5TableView`:

      * Added a 'copyable' button (PR #4518, #4540)
      * Updated to use `ScrollPerPixel` mode scrolling (PR #4276)
      * Fixed uncaught exception (PR #4286)

    * `NXdataWidget`:

      * Use axis names as slider labels (when present) (PR #4427)
      * `ArrayImagePlot`: Added support of changing axes for NXdata stack of images (PR #3624)
      * `ArrayImagePlot`: Fixed error when an image has axis (PR #4544)

    * `NumpyAxesSelector`:

      * Fixed label alignment by normalizing widths (PR #4476)
      * Deprecated `customAxes` (PR #4462)

    * Fixed issue with NXdata 2D signal and "rgb-image" interpretation (PR #4506)

  * `silx.gui.dialog`:

    * `ColormapDialog`:

      * Removed miss-spelled method `getDsiplayMode` (PR #4288)
      * Fixed exception when closing the application (PR #4549)

    * `GroupDialog` & `DatasetDialog`: Added `setSelectedDataUrl` method (PR #4290)

  * `silx.gui.hdf5.Hdf5TreeModel`: Improved logging when loading files async (PR #4552)
  * `silx.gui.plot`:

    * Added `LegendsWidget` displaying legends of a `PlotWidget` item (PR #4404, #4479)
    * `CurvesROIDockWidget`:

      * Deprecated proxy methods to `CurvesROIWidget` (PR #4281)
      * Removed `sigROISignal` (PR #4280)

    * `ImageView`:

      * Removed `profile()` method (PR #4270)
      * Deprecated `setImage()`'s `reset` argument (PR #4283)

    * `ImageStack`: Improved memory usage (PR #4498)
    * `MaskToolsWidget`: Fixed warnings (PR #4248, #4399)
    * `PlotWidget`:

      * Added support of inverted X axis (PR #4394)
      * Added highlight of axes offset value (PR #4346)
      * Changed tooltips for X and Y orientation actions (PR #4512)
      * Improved item colormap cache (PR #4371)
      * Improved support of screen with erroneous resolution (PR #4562)
      * Fixed matplotlib backend issue with plot axes limits (PR #4256)
      * Fixed axis with OpenGL backend (PR #4246)
      * Fixed support of numpy 2.3 (PR #4330)
      * Fixed colormap out-of-bound color with OpenGL backend (PR #4359)
      * Fixed wrong tooltip description for ellipse mask (PR #4272)

    * `PlotWindow`: Moved the 'Options' menu to the toolbar (PR #4532, #4581)

    * `silx.gui.plot.actions`:

      * `PixelIntensitiesHistoAction`: Fixed histogram display to include max value (PR #4469)
      * `SaveAction`:

        * Fixed precision of saved values in .dat file (PR #4565)
        * Updated order of supported image formats (PR #4416)

    * `StatsWidget`:

      * Improved display (PR #4445)
      * Optimized ROI statistics (PR #4402)
      * Fixed support of `PlotWidget` items containing no data (PR #4583)

    * `silx.gui.plot.tools.toolbars`: Fixed `ImageToolBar` (PR #4443)
    * `silx.gui.plot.tools.roi`: Fixed `RegionOfInterestManager` (PR #4301)
    * Added X axis inversion action to `PlotWindow` and `ImageToolbar` (PR #4425)
    * Updated mask documentation (PR #4582)

  * `silx.gui.plot3d`:

    * Added `Plot3DWidget`'s `getLightMode` and `setLightMode` methods (PR #4492)
    * Added support for array of symbol size to `Scatter2D` and `Scatter3D` (PR #4494)
    * Fixed lighting of Spheres (PR #4491)
    * Fixed scatter items picking (PR #4573)

  * `silx.gui.utils`:

    * `silx.gui.utils.matplotlib`: Fixed the use of matplotlib backend with Qt6 (PR #4481)
    * `silx.gui.utils.glutils`: Improved `isOpenGLAvailable` (PR #4576)

  * `silx.gui.widgets`:

    * Added `OverlayMixIn` widget class to ease overlaying content on a `PlotWidget` (PR #4354, #4355)
    * Added `ButtonOverlay` and `LabelOverlay` (PR #4296)
    * Added `CollapsibleWidget` with an inner layout that can collapsed/expanded by clicking on a button (PR #4357)
    * Added `FilenameCompleter` that provides autocompletion for file paths (PR #4323)
    * Added `IntEdit` widget (PR #4502)
    * Removed `ElidedLabel`'s `getText` and `getToolTip` methods (PR #4268)

* `silx.io`:

  * `silx.io.dictdump`:

    * Added support of external data and VDS in `dictdump` link target values (PR #4313, #4414)
    * Fixed `dicttonx` (PR #4370, #4422, #4482)

  * `silx.io.fabioh5.FabioReader`:

    * Fixed scalar strings support (PR #4516)
    * Fixed attribute error when reading TIFF files (PR #4515)

  * `silx.io.h5py_utils`:

    * Removed deprecated `File`'s `enable_file_locking` argument (PR #4275)
    * Improved `is_h5py_exception` check to use inspect (PR #4566)
    * Fixed support of `libhdf5` 1.14.x (PR #4242)
    * Fixed h5py exception not recognized with h5py installed from debian (PR #4564)
    * Fixed test with `h5py` 3.16 (PR #4500, #4530)

  * `silx.io.nxdata.parse.NXdata`:

    * Added units to dataset name for signal and axes when present (PR #4282)
    * Added support for "rgb-image" NeXus interpretation (PR #4505)
    * Changed: NeXus `@interpretation=scalar` is now ignored (PR #4508)
    * Improved: Convert `scaler` interpretation to `scalar` (PR #4509)
    * Deprecated attributes related to kind of plot and `signal_is_Nd` (PR #4535)
    * Fixed test (PR #4448, #4458)

  * `silx.io.url.DataUrl`: Added `invalid_reason` property that tells why a DataUrl is not valid (PR #4403)
  * `silx.io.utils`: Fixed `h5pyd` compatibility (PR #4484)

* `silx.math`:

  * `silx.math.calibration.ArrayCalibration`: Improved `is_affine` implementation (PR #4466, #4478)
  * `silx.math.combo`: Added `mean_std` function for single pass mean+standard deviation computation (PR #4390)
  * `silx.math.fit.test.test_fitmanager`: Fixed test (PR #4557)
  * `silx.math.histogramnd`: Fixed compilation warning (PR #4318)
  * Improved cython code (PR #4400)

* `silx.opencl`:

  * `silx.opencl.processing`: Added `OpenclProcessing.arrayzeros` helper (PR #4526)
  * Improved caching (PR #4387, #4449, #4527)
  * Fixed context creation through PYOPENCL_CTX environment variable (PR #4245)

* `silx.resources`: Fixed not existing resource file access (PR #4330)

* `silx.test`:

  * `silx.test.run_tests`: Updated usage of pytest (PR #4330, #4417, #4437)
  * Changed `--low-mem` arg by `--no-high-mem` and skip high memory tests by default (PR #4319, #4332)
  * Removed testdata folder (PR #4227)

* `silx.utils`:

  * `silx.utils.ExternalResources`:

    * Removed `clean_up` method (PR #4513)
    * Improved log messages (PR #4348)

  * `silx.utils.number`: Deprecated module (PR #4519)
  * `silx.utils.testutils`: Removed deprecated `TestLogging` and `test_logging` (PR #4273)

* Dependencies:

  * Updated required version:

    * Python >= 3.10 (PR #4234)
    * `matplotlib` >= 3.6  (PR #4477)
    * `PyQt5` >= 5.14 (PR #4300, #4309)

  * Added `full_no_qt` extra requirements specifier (PR #4579)
  * Added `bitshuffle` to the test dependencies (PR #4175)

* Documentation:

  * Updated "Writing NXdata" page (PR #4541)
  * Updated "Contribution" section (PR #4326, #4426, #4435, #4533, #4553)
  * Updated documentation (#4267, #4321, #4325, #4327, #4420, #4558, #4559, #4567)
  * Added readthedocs configuration (PR #4294, #4297)

* Code quality:

  * Added black formatting (PR #4240, #4314, #4368, #4373, #4468)
  * Added flake8 compliance (PR #4287, #4311, #4316, #4375, #4377, #4376, #4378, #4380, #4381, #4383, #4385, #4386, #4389, #4391, #4396, #4401, #4430)
  * Added Python type hints (PR #4269, #4284, #4299, #4274, #4302, #4305, #4384, #4392, #4406, #4521)
  * Updated tests to use `pytest` (PR #4454, #4551, #4543)
  * Updated syntax to python 3.10 (PR #4259)

* Build:

  * Migrated build system to `meson-python` (PR #4277, #4320, #4329, #4331)
  * Updated project configuration (PR #4322, #4407)
  * Updated application generation to build a single executable (PR #4419)

* CI:

  * Added build and sign application budle for macOS (PR #4308, #4574)
  * Updated continous integration configuration (PR #4260, #4298, #4349, #4455, #4460)
  * Fixed: Ignore `pyparsing` deprecation warnings (PR #4431)

2.2.2: 2025/04/07
-----------------

* `silx.gui.plot.PlotWidget`:

  * Fixed matplotlib backend issue with plot axes limits (PR #4256)
  * Fixed OpenGL backend axes (PR #4246)

* `silx.io.h5py_utils`: Fixed support of libhdf5 1.14.x (PR #4242)
* `silx.opencl`: Fixed context creation through `PYOPENCL_CTX environment` variable (PR #4245)

2.2.1: 2025/02/27
-----------------

* `silx.io.h5py_utils`: Fixed base exceptions cannot be h5py exceptions (PR #4209)
* `silx.gui.plot.PlotWidget`:

  * Fixed deprecation warning in matplotlib backend (PR #4204)
  * Fixed `saveGraph` for OpenGL backend (PR #4218)

* Documentation: Improved Release section of CONTRIBUTING (PR #4208)

2.2.0: 2025/01/21
-----------------

* `silx view`:

  * Added a new window to plot selected datasets as curves (PR #4132, #4137, #4140, #4141, #4145, #4146)
  * Added a tool button to control the aggregation of displayed image data (PR #4174)

* `silx.gui`

  * `silx.gui.colors`: Add "percentile" mode for autoscaling (PR #4154)
  * `silx.gui.data.DataViewer.DataViewer`: Fixed issue with accessing views after using the removeView method. (PR #4131)
  * `silx.gui.dialog.ColormapDialog`: Fixed typo in method name getDisplayMode (PR #4142)
  * `silx.gui.plot.tools.profile`: Fixed profile error when plot item is None (PR #4196)
  * `silx.gui.plot.items`: Fixed Marker.setSymbolSize (PR #4181)
  * `silx.gui.plot.ImageStack`: Fixed `_urlIndexes` initialization.  (PR #4189)
  * `silx.gui.plot.tools.profile.manager`: Fixed threaded execution to avoid seg fault with PySide6.7 (PR #4169)
  * `silx.gui.plot.PlotWidget.addCurve`: Fixed progression in color, linestyle (PR #4138)
  * `silx.gui.plot.PlotWidget`: Fixed support of PySide6 (PR #4136)
  * `silx.gui.widgets.FrameBrowser`: Added a play button to `HorizontalSliderWithBrowser` (PR #4176)

* `silx.io`

  * `silx.io.fioh5`: Added tests for NaN and <no-data> in file (PR #4179)
  * `silx.io.fioh5`: Improved handling of missing data entries (PR #4156)
  * `silx.io.h5py_utils`: Fixed support of libhdf5 v1.14.4 (PR #4177)
  * `silx.io.h5py_utils`: Added `is_h5py_exception` and `retry_h5py_error` (PR #4200)
  * `silx.io.specfile`: Fixed `SpecFile` deallocation issue (PR #4129)
  * `silx.ui.specfile`: Fixed by using int instead of long in cython code (PR #4195)
  * `silx.io.url`: Added HSDS URL support (PR #4119)
  * `silx.io.utils`: Removed `print` statement (PR #4192)

* `silx.math.fit.peaks`: Fixed `-Wuse-after-free` warning (PR #4147)

* `silx.opencl`

  * Fixed deprecation warning upon texture creation (PR #4193)
  * `silx.opencl.convolution`: Fixed separable convolution on CPU that crashed in some cases (PR #4150)
  * `silx.opencl.processing`: work-around for double precision GPU on Apple-silicon  (PR #4198)

* `silx.utils`

  * `silx.utils.enum`: Deprecated `Enum.from_value` method (PR #4143)
  * `silx.utils.ExternalResources`: Allow to set data_home when instantiating the class (PR #4151)
  * `silx.utils.retry`: Fixed resetting the timeout timer when iterating (PR #4157)

* Documentation

  * Added how-to make a release (PR #4112)
  * Added missing arg in docstring of open_item (PR #4117)
  * Updated installation and contribution documentation (PR #4148)
  * Improved release instructions (PR #4163)

* Dependencies

  * Removed numpy from build dependency (PR #4114)
  * Removed `bitshuffle` from test dependencies (PR #4164)

* Tests

  * Improved tests by converting warnings to errors (PR #4113)

* Continuous Integration

  * Added build and deployment of Windows installer to the release workflow (PR #4122)
  * Added tests and wheel generation for Python 3.13 (PR #4201)
  * Removed appveyor (PR #4171)
  * Enabled OpenCL tests on Linux and OpenGL tests on Windows (PR #4172)
  * Fixed issues and updated CI configuration (PR #4126, #4149, #4164, #4126)

2.1.1: 2024/08/13
-----------------

* Bug fixes

  * `silx.io.specfile`: Fixed `SpecFile` deallocation issue (PR #4129)
  * `silx.gui.data.DataViewer.DataViewer`: Fixed issue with accessing views after using the removeView method (PR #4131)
  * `silx.opencl.convolution`: Fixed separable convolution on CPU that crashed in some cases by (PR #4150)
  * `silx.util.retry`: Fixed resetting the timeout timer when iterating (PR #4157)

* Dependencies

  * Removed numpy from build dependency (PR #4114)

2.1.0: 2024/04/19
-----------------

This version of `silx` supports Python 3.8 to 3.12.
This is the first version of `silx` supporting `numpy` v2.

* `silx.image.marchingsquare`: Fixed cython code generation warning (PR #4110)
* `silx.io`:

  * `silx.io.specfile`: Fixed compilation warnings (PR #4065)
  * `silx.io.commonh5`: Improved code to use built-in types (PR #4090)

* `silx.gui`:

  * `silx.gui.data.RecordTableView`: Fixed cell background color in dark mode (PR #4094)
  * `silx.gui.plot.PlotWidget`: Fixed support of negative error values for curves and scatter plot (PR #4079)
  * `silx.gui.widgets.LegendIconWidget`: Fixed logging: removing `print` (PR #4064)
  * `silx.gui.widgets.ElidedLabel`: Fixed deprecation warning with Qt5>=5.11 (PR #4091)

* `silx.math.marchingcubes`: Fixed compilation warnings (PR #4065)
* `silx.opencl.common`: Changed `ocl` object for lazy initialization of OpenCL devices (PR #4093)
* `silx.resources`: Changed dependency from deprecated `pkg_resources` to `importlib_resources` for Python<3.9 (PR #4078)

* Dependencies

  * Removed support of Python 3.7 (PR #4057)
  * Added support of `numpy` v2 (PR #4082, #4100, #4108)
  * Added requirement `scipy>=1.10` for the tests (PR #4104)
  * Fixed `scipy.signal.gaussian` deprecation warning (PR #4087)

* Documentation:

  * Added how to override `silx.opencl.sift` parameters (PR #4107)
  * Updated to use `sphinx-design` instead of `sphinx-panels` (PR #4063)
  * Updated the guidelines to provide changelog in PR (PR #4058)
  * Updated changelog (PR #4111)
  * Fixed some links to documentation in the README (PR #4096)

* Continuous integration:

  * Added release workflow (PR #4059)
  * Added tests with numpy v2 (PR #4102, #4108)
  * Fixed test by using PySide<6.7 (PR #4108)

* Build: Fixed Debian12 packaging by removing build of documentation (PR #4068)

2.0.1: 2024/03/18
-----------------

This is a bug fix version:

* `silx.io.open`: Reverted behavior: `open` locks HDF5 files (PR #4074, #4084)
* Dependencies: Updated to advertise that `numpy` v2 is not supported (PR #4084)

2.0.0: 2024/01/30
-----------------

This version of `silx` supports Python 3.7 to 3.12.
This is the last version of `silx` supporting Python 3.7.
The `silx.gui` package supports `PySide6`, `PyQt6` and `PyQt5` (`PySide2` is no longer supported).

**Breaking API change**: `silx.gui.plot.PlotWidget`'s add methods (i.e., `addCurve`, `addImage`, ...) returns the plot item object instance instead of its legend (https://github.com/silx-kit/silx/pull/3996).

silx applications
.................

* Added `silx compare`, a dedicated application to compare images (PR #3788, #3827, #3884, #3943, #3944)
* `silx view`:

  * Added `--slices` option (PR #3860)
  * Added supports for data URL containing "**" to match multiple sub groups (PR #3795)
  * Added keyboard shortcuts for open/close all (PR #3863)
  * Improved: Stopped displaying a message box for each error (PR #3955)
  * Improved: Use matplotlib if OpenGL is not available (PR #3905)
  * Fixed support of NXData image with 0-length axis (PR #3768)
  * Fixed setting focus at startup when opening a dataset (PR #3953)

* `silx.app.utils`: Refactored (PR #3811)

silx.io
.......

* `silx.io.dictdump`:

  * Removed `dicttoh5`'s `overwrite_data` argument (PR #3806)
  * Improved error message for `dicttoh5` with non-serializable data (PR #3937)
  * Fixed `h5todict` errors argument issue (PR #3749) and fixed-length string issue (PR #3748)

* `silx.io.h5py_utils`:

  * Fixed `retry` (PR #3775)
  * Fixed: Do not call multiprocessing module in frozen binaries (PR #3984)

* `silx.io.nxdata.parser`: Fixed `NXdata` validation (PR #3782)

* `silx.io.url`:

  * Added support of URLs with slices to `DataUrl` (PR #3821)
  * Added typings for `DataUrl` (PR #3968)
  * Fixed `DataUrl`: Allow `file_path` to be `None` (PR #4051)

* `silx.io.utils`:

  * Added support of bare file to `get_data` with `check_schemas=True` argument (PR #3859)
  * Improved: `open` do not lock the file (PR #3939)
  * Fixed small/big endian support in test (PR #3873)
  * Fixed `h5py_read_dataset` support of empty arrays (PR #4052)

silx.math
.........

* Fixed several function docstrings (PR #3774)
* `silx.math.colormap`: Added `normalize` function to normalize to `uint8` (PR #3785)
* `silx.math.fit`: Added split pseudo-voigt with split lorentzian fraction (PR #3902)

silx.opencl
...........

* Fixed regression with PoCL and order of floating point operations (PR #3935)
* Fixed: skip test on broken platform (PR #3809)
* Fixed: prevent crash at init when loading silx with PortableCL + Cuda devices (PR #3924)
* `silx.opencl.atomic`: Added new checking for atomic32 and atomic64 operation (PR #3855)
* `silx.opencl.backprojection`: Removed deprecated `fourier_filter` function (PR #3816)
* `silx.opencl.codec`:

  * Added `bitshuffle_lz4`` decompression (PR #3714)
  * Added support of pyopencl's `Buffer` and `Array` to `BitshuffleLz4.decompress` (PR #3787)

* `silx.opencl.common``:

  * Removed `OpenCL.create_context` `useFp64` argument (PR #3801)
  * Reworked initialisation of the module (PR #3903)
  * Updated: Defer to pyopencl the interpretation of `PYOPENCL_CTX` (PR #3933)

* `silx.opencl.convolution`: Removed Python 2 compatible code (PR #3818)

silx.third_party
................

* Removed copy of scipy's Delaunay from third_party (PR #3808)
* Deprecated `EdfFile` and `TiffIO` (PR #3841)

silx.gui
........

* `silx.gui`:

  * Added support for `QT_API` environment variable (PR #3981)
  * Added a warning about pyOpenGL and Qt compatibility (PR #3738)
  * Added some Python typing (PR #3957)
  * Removed support of  PySide6<6.4 (PR #3872)
  * Improved `qWidgetFactory` test fixture (PR #4009)
  * Fixed support of PySide 6.4 enums (PR #3737)
  * Fixed support of PyQt6 (PR #3960, #3966, #3989, #3999, #4003)
  * Fixed support of OpenGL with python3.12 and pyopengl <=3.1.7 (PR #3982)
  * Fixed OpenGL version parsing (PR #3733)

* `silx.gui.colors`:

  * Added indexed color names support to `rgba` (PR #3836, #3861)
  * Added typing (PR #3974)
  * `silx.gui.colors.rgba`: Changed from `AssertionError` to `ValueError` (PR #3864)
  * Improved: `Colormap.setVRange` raises an exception if the range is not finite (PR #3794)

* `silx.gui.constants`: Added: expose URI used to drag and drop `DataUrl` (PR #3796)

* `silx.gui.data`:

  * Fixed issue with hdf5 attributes string formatting (PR #3790)
  * `silx.gui.data.DataView`: Removed patch for pymca <v5.3.0 support (PR #3800)
  * `silx.gui.data.HDF5TableView`: Fixed virtual and external dataset information (PR #3717)
  * `silx.gui.data.RecordTableView`: Fixed issue with datasets with many rows failing to load due to incorrect variable type (PR #3926)

* `silx.gui.dialog`:

  * `silx.gui.dialog.ColormapDialog`:

    * Added `DisplayMode` to API by renaming `_DataInPlotMode` (PR #3964)
    * Fixed layout (PR #3792)
    * Fixed state when updating `Item` (PR #3833)
    * Fixed robustness of tools with item inheriting from `ImageBase` (PR #3858)

* `silx.gui.hdf5`:

  * Added `NXnote` to the list of describable classes (PR #3832)
  * Added tests for `H5Node` soft link to an external link issue (PR #3220)

* `silx.gui.qt`:

  * Updated PySide6 `loadUi` function (PR #3783)
  * Fixed Python>3.9 support (PR #3779)

* `silx.gui.plot`:

  * `silx.gui.plot.actions`: Added typings for `PlotAction` (PR #3941)
  * `silx.gui.plot.items`:

    * Added `Marker` item font configuration (PR #3956)
    * Added background color for markers and removed automatic background color (PR #4012)
    * Added `get|setLineGapColor` methods to `Curve` and `Histogram` (PR #3973)
    * Renamed `Shape.get|setLineBgColor` to `get|setLineGapColor` (PR #4001)
    * Deprecated `Curve` and `Image` sequence-like access (PR #3803)
    * Improved handling of data ndim and shape for image items (PR #3976)
    * Fixed: Removed `ImageDataAggregated` all-NaN warning (PR #3786)
    * Fixed `Shape` display with dashes and a background color (PR #3906)
    * `silx.gui.plot.items.roi`:

      * Added `RegionOfInterest`'s `getText` and `setText` methods (PR #3847)
      * Added `populateContextMenu` method to ROIs (PR #3891)
      * Added `ArcROI.getPositionRole` method (PR #3894)
      * Added ROIs base classes to documentation (PR #3839)
      * Removed deprecated methods `RegionOfInterest.get|setLabel` (PR #3810)
      * Improved `ArcROI``: Hide the handler instead of hidding the symbol (PR #3887)
      * Improved: highlighted RegionOfInterest takes priority for interactions (PR #3975)
      * Fixed ROI initialisation with parent (PR #4053)

  * `silx.gui.plot.ColorBar`: Fixed division by zero issue (PR #4013)
  * `silx.gui.plot.CompareImages`:

    * Added profile to compare image (PR #3845)
    * Improved consistency of autoscale (PR #3823)
    * Fixed the A-B visualization mode (PR #3856)

  * `silx.gui.plot.ImageStack`:

    * Added URL removal feature if the list is editable (PR #3913)
    * Fixed `ImageStack` handling of visible state (PR #3834)
    * Fixed issue (PR #4050)

  * `silx.gui.plot.ImageView`: Fixed histogram visibility (PR #3742)
  * `silx.gui.plot.PlotWidget`:

    * Breaking changes:

      * Changed `add*` methods return value to return the item instead of its legend (PR #3996)
      * Refactored management of items (PR #3986, #3988)

    * Added `margins` argument to `PlotWidget.setLimits` (PR #3828)
    * Added `Plotwidget.get|setDefaultColors` and updated default colors behavior (PR #3835)
    * Added `PlotWidget.sigBackendChanged` (PR #3890)
    * Added per-axis zoom (PR #3842, #3843)
    * Added support for 'other' kind of plot items (PR #3908)
    * Added support of matplotlib tight layout as an experimental feature (PR #3865)
    * Added support of line style defined as `(offset, (dash pattern))` (PR #4020)
    * Added support for indexed color names support (PR #3836)
    * Added sample script to check and compare backend features (PR #4031)
    * Changed curve default colors to matchthe one from matplotlib >=2.0 (PR #3853)
    * Changed curve highlighting to use by default a linewidth of 2 (PR #3854)
    * Changed plot axes tick labels behavior to use offsets (PR #4007)
    * Changed: use the default font from mpl (PR #4025)
    * Changed font management (PR #4047)
    * Improved rendering for OpenGL backend (PR #4002, #4015, #4023, #4034, #4038)
    * Fixed documentation (PR #3773)
    * Fixed mouse cursor update (PR #3904)
    * Fixed: do not reset zoom when changing axes scales (PR #3862, #3869)
    * Fixed: use `PlotWidget.get|setActiveScatter` instead of private method (PR #3987)
    * Fixed tick display of time series (PR #4000)
    * Fixed matplotlib marker without background (PR #4028)

  * `silx.gui.plot.PlotWindow`: Fixed display of zoom in/out actions (PR #3837)
  * `silx.gui.plot.RulerToolButton`: Added interactive plot measurement tool (PR #3959, #4005)
  * `silx.gui.plot.StackView`: Removed `setColormap` `autoscale` argument (PR #3805)

  * `silx.gui.plot.tools`:

    * `silx.gui.plot.tools.PositionInfo`: Fixed support of dark theme (PR #3965)
    * `silx.gui.plot.tools.profile`: Fixed concurrency issue with RGB profiles (PR #3846)
    * `silx.gui.plot.tools.roi.RegionOfInterestManager`:

      * Changed interaction mode for ROI creation (PR #3978)
      * Fixed display glitch (PR #3954)

* `silx.gui.plot3d`:

  * Updated font management (PR #4047)
  * Fixed deprecation warning (PR #4046)
  * `silx.gui.plot3d.ParamTreeView`:

    * Added typing and code cleanup (PR #3972)
    * Fixed Qt6 support (PR #3971)

* `silx.gui.utils.image`: Added support of `QImage.Format_Grayscale8` to `convertQImageToArray` (PR #3958)

* `silx.gui.widgets`:

  * `silx.gui.widgets.FloatEdit`:

    * Added `widgetResizable` feature (PR #4006)
    * Added typing and code cleanup (PR #3972)

  * `silx.gui.widgets.StackedProgressBar`: Added widget displaying more complex information progress information (PR #4008)
  * `silx.gui.plot.widgets.UrlList`: Added `UrlList` widget (PR #3913)
  * `silx.gui.widget.UrlSelectionTable`:

    * Improved look&feel and enabled drag&drop from `silx view` (PR #3797)
    * Updated: Split the URL column in 3 columns (PR #3822)
    * Fixed exception with interaction, renamed `get|setSelection` to `get|setUrlSelection` (PR #3791)

  * `silx.gui.widgets.WaiterOverlay`: Added a widget to display processing wheel on top of another widget (PR #3876)

* `silx.utils`:

  * `silx.utils.launcher`: Improved error message (PR #3793)
  * `silx.utils.retry`: Fixed: Lazy-loading of multiprocessing module (PR #3979)

Miscellaneous
.............

* Dependencies:

  * Removed support of Python 3.6 (PR #3712), `PySide2` (PR #3784) and `fabio` <0.9 (PR #3829)
  * Replaced `setuptools`'s `pkg_resources` with `packaging` as runtime dependency (PR #3910)
  * Fixed support of `pint` >= 0.20 (PR #3725), `cython` (PR #3770, #4033) and `PyInstaller` v6 (PR #4041)
  * Fixed deprecation warnings from `numpy`, `scipy`, `matplotlib` and `h5py` (PR #3741, #3777, #4045, #3980)

* Clean-up:

  * Removed features deprecated since <1.0.0 (PR #3798, #3799, #3802, #3804)
  * Removed remaining Python2 support (PR #3815, #3840, #3952)
  * Removed unused imports (PR #3814)
  * Replaced `OrderedDict` by `dict` (PR #3830)
  * Updated: Using `black` to format the code (PR #3991)
  * Fixed typo: 4 `"` quotes instead of 3. (PR #3838)

* Build:

  * Removed `setup.py` commands and options (PR #3831)
  * Removed constraint on `setuptools` version (PR #3909)
  * Updated build dependencies (PR #4035)
  * Fixed Windows fat binary filename and links (PR #4048)
  * Bump to 2.0.dev (PR #4014)

* Debian packaging:

  * Removed Debian 10 and 11 packaging (PR #4017)
  * Added Debian 12 packaging (PR #3812)
  * Added `pytest-mock` to Debian build dependencies (PR #3740)
  * Updated `build-deb.sh` (PR #4022, #3772) and `rules` (PR #3732)

* Updated documentation (PR #3765, #3899, #3970, #3994, #4037, #4036, #4039, #4042, #4055)
* Updated continuous integration (PR #3727, #3967, #3983)
* Fixed tests (PR #3722, #3723, #4043, #4044)

1.1.2: 2022/12/16
-----------------

This is a bug fix version:

* `silx.gui`:

  * Fixed support of `PySide` 6.4 enums (PR #3737, #3738)
  * Fixed OpenGL version parsing (PR #3733, #3738)

  * `silx.gui.plot`:

    * Fixed issue when `PlotWidget` has a size of 0 (PR #3736, #3738)
    * Fixed reset of interaction when closing mask tool (PR #3735, #3738)

* Miscellaneous: Updated Debian packaging (PR #3732, #3738)

1.1.1: 2022/11/30
-----------------

This is a bug fix version:

* Fixed support of `pint` >= 0.20 (PR #3725, #3728)
* Fixed continuous integration (PR #3727, #3728)
* Updated changelog (PR #3729)

1.1.0: 2022/10/27
-----------------

This is the last version of `silx` supporting Python 3.6 and `PySide2`.
Next version will require Python >= 3.7

This is the first version of `silx` supporting `PyQt6` (for `Qt6`).
Please note that `PyQt6` >= v6.3.0 is required.

* `silx view`:

  * Improved wildcard support in filename and data path (PR #3663)
  * Enabled plot grid by default for curve plots (PR #3667)
  * Fixed refresh for content opened as `file.h5::/path` (PR #3665)

* `silx.gui`:

  * Added support of `PyQt6` >= 6.3.0 (PR #3655)
  * Fixed `matplotlib`>=3.6.0 and `PySide6` support (PR #3639)
  * Fixed `PySide6` >=6.2.2 support (PR #3581)
  * Fixed Python 3.10 with `PyQt5` support (PR #3591)
  * Fixed crashes on exit when deriving `QApplication` (PR #3588)
  * Deprecated `PySide2` support (PR #3648)
  * Fixed: raise exception early when using a version of `PyQt5` incompatible with Python 3.10 (PR #3694)

  * `silx.gui.data`:

    * Updated: Do not keep aspect ratio in `NXdata` image views when axes `@units` are different (PR #3660)
    * `silx.gui.data.ArrayTableWidget`: Updated to edit without clearing previous data (PR #3686)
    * `silx.gui.data.DataViewer`: Added `selectionChanged` signal (PR #3646)
    * `silx.gui.data.Hdf5TableView`: Fixed for virtual datasets in the same file (PR #3572)

  * `silx.gui.dialog.ColormapDialog`: Updated layout and presentation of the features (PR #3671, #3609)

  * `silx.gui.hdf5`: Fixed issue with unsupported hdf5 entity (e.g. datatype) (PR #3643)

  * `silx.gui.plot`:

    * `silx.gui.plot.items`:

      * Added `BandROI` item (PR #3680, #3702, #3707)
      * Updated to take errorbars into account for item bounds (PR #3647)
      * Fixed `ArcROI` display (PR #3617)
      * Fixed error logs for scatter triangle visualisation with aligned points (PR #3644)

    * `silx.gui.plot.MaskToolsWidget`: Changed mask load/save default directory (PR #3704)

    * `silx.gui.plot.PlotWidget`:

      * Fixed time axis with values outside of supported range ]0, 10000[ years (PR 3597)
      * Fixed matplotlib backend replot failure under specific conditions (PR #3590)

      * `silx.gui.PlotWidget`'s OpenGL backend:

        * Added support of LaTex-like math syntax to text display (PR #3600)
        * Updated text label background to be less transparent (PR #3593)
        * Fixed dashed curve rendering (PR #3596)
        * Fixed image rendering of arcsinh colormap for uint8 and uint16 data (PR #3604)
        * Fixed rendering on some GPU (PR #3695)
        * Fixed empty text support (PR #3701)
	* Fixed: Avoid rendering when OpenGL version/extension check fails (PR #3707)

    * `silx.gui.plot.PlotWindow`: Fixed management of DockWidgets when showing/hiding the `PlotWindow` (PR #3631)
    * `silx.gui.plot.PositionInfo`: Improved picking (PR #3640)
    * `silx.gui.plot.StackView`: Updated toolbar implementation (PR #3697)

    * `silx.gui.plot.stats`: Fixed warnings when all data is outside the selected stats region (PR #3659)
    * `silx.gui.plot.tools`:

      * Added snapping to profile curve (PR #3640)
      * Fixed handling of `disconnect` exception (PR #3692)
      * Fixed label formatting for 2D profile tool (PR #3698)
      * Fixed computation of the slice profile (PR #3708)

  * `silx.gui.utils.glutils.isOpenGLAvailable`: Added possibility to check `AA_ShareOpenGLContexts` (PR #3688)
  * `silx.gui.widgets.ElidedLabel`: Fixed API inherited from `QLabel` (PR #3650, #3707)

* `silx.io`:

  * `silx.io.dictdump`:

    * Added "info" logs when an entity is not copied to the output HDF5 file `dicttoh5` (PR #3664)
    * Added support of `pint` in `dicttoh5` and `dicttonx` (PR #3683)

  * `silx.io.nxdata`:

    * Updated `get_default` to be more permissive and follow `@default` recursively (PR #3662)
    * Updated error dataset retrieval (PR #3657, #3672)

  * `silx.io.specfile`:

    * Fixed buffer overflow for too long motor or label (PR #3622)
    * Fixed missing data if there is a trailing space in the mca array (PR #3612)

  * `silx.io.utils.retry`: Added retry for generator functions (PR #3679)

* `silx.math`:

  * `silx.math.histogram`:

    * Added support of `uint16` weights for LUT histogram (PR #3670)
    * Fixed `Histogramnd` computation on arrays with more than 2**31-1 samples (PR #3599)

  * `silx.math.fft`:

    * Added `export_wisdom()` and `import_wisdom()` (PR #3623)
    * Fixed normalization modes, notably account for regression in `pyfftw` normalization (PR #3625)
    * Fixed avoid creating OpenCL/Cuda contexts when not needed (PR #3587)

  * `silx.math.fit`: Updated documentation (PR #3582)

* `silx.opencl`: Updated OpenCL profiling, fixed memory leak (PR #3690)

* `silx.utils.ExternalResources`: Stored downloaded data checksum (PR #3580)

* Miscellaneous:

  * Added `SILX_INSTALL_REQUIRES_STRIP` build configuration environment variable (PR #3602)
  * Added optional use of `sphinx_autodoc_typehints` to generate the documentation (PR #3668)
  * Updated build and development tools to remove dependency to `distutils` and `numpy.distutils` (PR #3583, #3585, #3613, #3649, #3651, #3653, #3658, #3661, #3678)
  * Updated Windows installer (PR #3642)
  * Updated documentation (PR #3699, #3709)
  * Updated after 1.0.0 release (PR #3560, #3569)
  * Fixed tests and continuous integration (PR #3632, #3637, #3639, #3685)
  * Fixed Debian/Ubuntu packaging (PR #3693)
  * Cleaned-up Python 2 compatibility code (PR #3673)

1.0.0: 2021/12/06
-----------------

This is the first version of `silx` supporting `PySide6` (for `Qt6`) and using `pytest` to run the tests.

* `silx view`:

  * Added Windows installer generation (PR #3548)
  * Updated 'About' dialog (#3547, #3475)
  * Fixed: Keep curve legend selection with changing dimensions (PR #3529)
  * Fixed: Increase max number of opened file at start-up (PR #3545)

* `silx.gui`:

  * Added PySide6 support (PR #3486, #3528, #3479, #3542, #3549, #3478, #3481):
  * Removed support of PyQt4 / Pyside (PR #3423, #3424, #3480, #3482)
  * `silx.gui.colors`:

    * Fixed duplicated logs when colormap vmin/vmax are not valid (PR #3471)

  * `silx.gui.plot`:

    * `silx.gui.plot.actions`:

      * `silx.gui.plot.actions.fit`:

        * Updated behaviour of fitted item auto update (PR #3532)

      * `silx.gui.plot.actions.histogram`:

        * Enhanced: Allow user to change histogram nbins and range (PR #3514, #3514)
        * Updated `PixelIntensitiesHistoAction` to use `PlotWidget.selection` (PR #3408)
        * Fixed issue when the whole image is masked (PR #3544)
        * Fixed error on macOS 11 with 3D display in `silx view` (PR #3544)

      * `silx.gui.plot.CompareImages`:

        * Fixed `colormap`: avoid forcing vmin and vmax when not in 'HORIZONTAL_LINE' or 'VERTICAL_LINE' mode (PR #3510)
		
      * `silx.gui.plot.items`:
		
        * Added 'image_aggregated.ImageDataAggregated': item allowing to aggregate image data before display (PR #3503)
        * Fixed `ArcROI.setGeometry` (fix #3492)

      * `silx.gui.plot.ImageStack`:

        * Enhanced management of the `animation thread` (PR #3440, PR #3441)

      * `silx.gui.plot.ImageView`:

        * Added action to show/hide the side histogram (PR #3488)
        * Added 'resetzoom' parameter to 'ImageView.setImage' (PR #3488)
        * Added empty array support to 'ImageView.setImage' (PR #3530)
        * Added aggregation mode action (PR #3536)
        * Added support of RGB and RGBA images (PR #3487)
        * Updated 'imageview' example with a '--live' option (PR #3488)
        * Fixed profile window, added `setProfileWindowBehavior` method (PR #3457)
        * Fixed issue with profile window size (PR #3455)

      * `silx.gui.plot.PlotWidget`:

        * Fixed update of `Scatter` item binned statistics visualization (PR #3452)
        * Fixed OpenGL backend memory leak (PR #3453)
        * Enhanced: Optimized scatter when rendered as regular grid with the OpenGL backend (PR #3447)
        * Enhanced axis limits management by the OpenGL backend (PR #3504)
        * Enhanced control of repaint (PR #3449)
	* Enhanced text label background rendering with OpenGL backend (PR #3565)

      * `silx.gui.plot.PlotWindow`:

        * Fixed returned action from 'getKeepDataAspectRatioAction' (PR #3500)

    * `silx.gui.plot3d`:

      * Fixed picking on highdpi screen (PR #3550)
      * Fixed issue in parameter tree (PR #3550)

* `silx.io`:

  * Added read support for FIO files (PR #3539) thanks to tifuchs contribution
  * `silx.io.dictdump`:

    * Fixed missing conversion of the key (PR #3505) thanks to rnwatanabe contribution
    * Extract update modes list to a constant global variable (PR #3460) thanks to jpcbertoldo
	
  * `silx.io.convert`:
	
    * Enhanced `write_to_h5`: `infile` parameter can now also be a HDF5 file as input (PR #3511)
	
  * `silx.io.h5py_utils`:

    * Added support of `locking` argument from the h5py.File when possible (PR #3554)
    * Added log a critical message for unsupported versions of libhdf5 (PR #3533)

  * `silx.io.spech5`:
	
    * Enhanced: Improve robustness (PR #3507, #3463)
	
  * `silx.io.url`:

    * Fixed `is_absolute` in the case the `file_path()` returns None (PR #3437)

  * `silx.io.utils`:

    * Added 'silx.io.utils.visitall': provides a visitor of all items including links that works for both `commonh5` and `h5py` (PR #3511)

* `silx.math`:

  * `silx.math.colormap`:

    * Added `apply_colormap` function (PR #3525)
    * Enhanced `cmap` error messages (PR #3522)

* `silx.opencl`:

  * Added description of compute capabilities for Ampere generation GPU from Nvidia (PR #3535)
  * Added doubleword OpenCL library (PR #3466, PR #3472)

* Miscellaneous:

  * Enhanced: Setup the project to use `pytest` (PR #3431, #3516, #3526)
  * Enhanced: Minor test clean up (PR #3515, #3508)
  * Updated project structure: move `silx` sources in `src/silx` (PR #3412)
  * Fixed 'run_test.py --qt-binding' option (PR #3527)
  * Fixed support of numpy 1.21rc1 (PR ##3476)
  * Removed `six` dependency (PR #3483)


0.15.2: 2021/06/21
------------------

Minor release:

* `silx.io`:

  * `silx.io.spech5`: Enhanced robustness for missing positioner values (PR #3477)
  * `silx.io.url`: Fixed `DataUrl.is_absolute` (PR #3467)

* `silx.gui`:

  * Fixed naming of some loggers (PR #3477)
  * Fixed assert on `ImageStack` when length of urls > 0 (PR #3491)
  * `silx.gui.plot`: Fixed `ArcROI.setGeometry` (PR #3493)

* `silx.opencl`: Expose the double-word library and include it in tests (PR #3466)
* Misc: Fixed support of `numpy` 1.21rc1 (PR #3477)

0.15.1: 2021/05/17
------------------

Minor release:

* silx.gui.plot.PlotWidget: Fixed `PlotWidget` OpenGL backend memory leak (PR #3448)
* silx.gui.plot.ImageView:

  * Fixed profile window default behavior (PR #3458)
  * Added `setProfileWindowBehavior` method (PR #3458)

0.15.0: 2021/03/18
------------------

Main new features are the `silx.io.h5py_utils` module which provides `h5py` concurrency helpers and image mask support by `silx.gui.plot.PlotWidget`'s tools.

* `silx view`:

  * Fixed zoom reseting when scrolling a NXdata 3D stack (PR #3351)
  * Fixed support of very large 1D datasets in "Raw" table view (PR #3418)

* `silx.io`:

  * Added `h5py_utils` helper module for concurrent HDF5 reading and writing without SWMR (PR #3368, #3426)
  * Enhanced `dictdump` module functions regarding overwriting existing files (PR #3376)

* `silx.gui`:

  * Added scale to visible or selected area buttons options to `silx.gui.dialog.ColormapDialog` (PR #3365)
  * Fixed and enhanced`silx.gui.utils.glutils.isOpenGLAvailable` (PR #3356, #3385)
  * Fixed `silx.gui.widgets.FlowLayout` (PR #3389)
  * Enhanced `silx.gui.data.ArrayTableWidget`: Added support of array clipping if data is too large (PR #3419)

  * `silx.gui.plot`:

    * Added mask support to Image items and use it in plot tools (histogram, profile, colormap) (PR #3369, #3381)
    * Added `ImageStack` methods to configure automatic reset zoom (PR #3373)
    * Added some statistic indicators in `PixelIntensitiesHistoAction` action (PR #3391)
    * Enhanced `silx.gui.plot.ImageView` integration of ROI profiles in side plots (PR #3380)
    * Enhanced `PositionInfo`: snapping to histogram (PR #3405) and information labels layout (PR #3399)
    * Fixed `LegendSelector` blinking when updated (PR #3346)
    * Fixed profile tool issue when closing profile window after attaced PlotWidget (PR #3375)
    * Fixed histogram action (PR #3396)
    * Fixed support of histogram plot items in `stats` module (PR #3398, #3407)
    * Fixed `ColorBar` when deleting attached PlotWidget (PR #3403)

    * `silx.gui.plot.PlotWidget`:

      * Added `getValueData` method to image items (PR #3378)
      * Added `discardItem` method (PR #3400)
      * Added unified `selection()` handler compatible with active item management (PR #3401)
      * Fixed `addCurve` documentation (PR #3371)
      * Fixed complex image first displayed mode (PR #3364)
      * Fixed curve and scatter items support of complex data input (PR #3384)
      * Fixed histogram picking (PR #3405)
      * Fixed rendering (PR #3416)

  * `silx.gui.plot3d`:

    * Added `HeightMapData` and `HeightMapRGBA` items (PR #3386, #3397)
    * Fixed support for RGB colored points in internal scene graph (PR #3374)
    * Fixed `ImageRgba` alpha channel display (PR #3414)

* `silx.image`:

  * Added mask support to `bilinear` interpolator (PR #3286)

* `silx.opencl`:

  * Added print statics of OpenCL kernel execution time (PR #3395)

* Miscellaneous:

  * Removed debian 9 packaging (PR #3383)
  * Enhanced test functions: `silx.test.run_tests` (PR #3331), `silx.utils.testutils.TestLogging` (PR #3393)
  * Continuous integration: Added github actions and removed travis-ci (PR #3353, #3359), fixed (PR #3361, #3366)
  * Updated documentation (PR #3383, #3387, #3409, #3416, #3427)
  * Fixed debian packaging (PR #3362)
  * Fixed `silx test` application on Windows (PR #3411)

0.14.1: 2021/04/30
------------------

This is a bug-fix version of silx.

* silx.gui.plot: Fixed `PlotWidget` OpenGL backend memory leak (PR #3445)
* silx.gui.utils.glutils: Fixed `isOpenGLAvailable` (PR #3356)

0.14.0: 2020/12/11
------------------

This is the first version of `silx` supporting `h5py` >= v3.0.

This is the last version of `silx` officially supporting Python 3.5.

* `silx.gui`:

  * Added support for HDF5 external data (virtual and raw) (PR #3222)
  * Added lazy update handling of OpenGL textures (PR #3205)
  * Deprecated `silx.gui.plot.matplotlib` module (use `silx.gui.utils.matplotlib` instead) (PR #3158)
  * Improved memory allocation by using already defined `fontMetrics` instread of creating a new one (PR #3239)
  * Make `TextFormatter` compatible with `h5py`>=3 (PR #3253)
  * Fixed `matplotlib` 3.3.0rc1 deprecation warnings (PR #3145)

  * `silx.gui.colors.Colormap`:

    * Added `Colormap.get|setNaNColor` to change color used for NaN, fix different NaN displays for matplotlib/openGL backends (PR #3143)
    * Refactored PlotWidget OpenGL backend to enable extensions (PR #3147)
    * Fixed use of `QThreadPool.tryTake` to be Qt5.7 compliant (PR #3250)

  * `silx.gui.plot`:

    * Added the feature to compute statistics inside a specific region of interest (PR #3056)
    * Added an action to switch on/off OpenGL rendering on a plot (PR #3261)
    * Added test for ROI interaction mode (PR #3283)
    * Added saving of error bars when saving a plot (PR #3199)
    * Added `ImageStack.clear` (PR #3167)
    * Improved image profile tool to support `PlotWidget` item extension (PR #3150)
    * Improved `Stackview`: replaced `setColormap` `autoscale` argument by `scaleColormapRangeToStack` method (PR #3279)
    * Updated `3 stddev` autoscale algorithm, clamp it with the minmax data in order to improve the contrast (PR #3284)
    * Updated ROI module: splitted into 3 modules base/common/arc_roi (PR #3283)
    * Fixed `ColormapDialog` custom range input (PR #3153)
    * Fixed issue when changing ROI mode while a ROI is being created (PR #3186)
    * Fixed `RegionOfInterest` refresh when highlighted (PR #3197)
    * Fixed arc roi shape: make sure start and end points are part of the shape (PR #3257)
    * Fixed issue in `Colormap` `3 stdev` autoscale mode and avoided warnings (PR #3295)

    * Major improvements of `PlotWidget`:

      * Added `get|setAxesMargins` methods to control margin ratios around plot area (PR #3196)
      * Added `PlotWidget.[get|set]Backend` enabling switching backend (PR #3255)
      * Added multi interaction mode for ROIs (can be switched with a single click on an handle, or the context menu) (PR #3260)
      * Added polar interaction mode for arc ROI (PR #3260)
      * Added `PlotWidget.sigDefaultContextMenu` to allow to feed the default context menu (PR #3260)
      * Added context menu to the selected ROI to remove it (PR #3260)
      * Added pan interaction to ROI authoring (`select-draw`) interaction mode (PR #3291)
      * Added support of right axis label with OpenGL backend (PR #3293)
      * Added item visible bounds feature to PlotWidget items (PR #3223)
      * Added a `DataItem` base class for items having a "data extent" in the plot (PR #3212)
      * Added support for float16 texture in OpenGL backend (PR #3194)
      * Improved support of high-DPI screen in OpenGL backend (PR #3203)
      * Updated: Use points rather than pixels for marker size and line width with OpenGL backend (PR #3203)
      * Updated: Expose `PlotWidget` colors as Qt properties (PR #3269)
      * Fixed time serie axis for range < 2.5 microseconds (PR #3195)
      * Fixed initial size of OpenGL backend (PR #3209)
      * Fixed `PlotWidget` image items displayed below the grid by default (PR #3235)
      * Fixed OpenGL backend image display with sqrt colormap normalization (PR #3248)
      * Fixed support of shapes with multiple polygons in the OpenGL backend (PR #3259)
      * Fixes duplicated callback on ROIs (there was one for each ROI managed created on the plot) (PR #3260)
      * Fixed RegionOfInterest `contains` methods (PR #3336)

  * `silx.gui.colors.plot3d`:

    * Improved scene rendering (PR #3149)
    * Fixed handling of transparency of cut plane (PR #3204)

* `silx.image`:

  * Fixed slow `image.tomography.get_next_power()` (PR #3168)

* `silx.io`:

  * Added support for HDF5 link preservation in `dictdump` (PR #3224)
  * Added support for numpy arrays of `numbers` (PR #3251)
  * Make `h5todict` resilient to issues in the HDF5 file (PR #3162)

* `silx.math`:

  * Improved colormap performances for small datasets (PR #3282)

* `silx.opencl`:

  * Added textures availability check (PR #3273)
  * Added a warning when there is an issue in the Ocl destruction (PR #3280)
  * Fixed Sift test on modern GPU (PR #3262)

* Miscellaneous:

  * Added HDF5 strings: handle `h5py` 2.x and 3.x (PR #3240)
  * Fixed `cython` 3 compatibility and deprecation warning (PR #3164, #3189)


0.13.2: 2020/09/15
------------------

Minor release:

* silx view application: Prevent collapsing browsing panel, Added `-f` command line option (PR #3176)

* `silx.gui`:

  * `silx.gui.data`: Fixed `DataViews.titleForSelection` method (PR #3171).
  * `silx.gui.plot.items`: Added `DATA_BOUNDS` visualization parameter for `Scatter` item histogram bounds (PR #3180)
  * `silx.gui.plot.PlotWidget`: Fixed support of curves with infinite data (PR #3175)
  * `silx.gui.utils.glutils`: Fixed `isOpenGLAvailable` function (PR #3184)

* Documentation:

  * Update silx view command line options documentation (PR #3173)
  * Update version number and changelog (PR #3190)


0.13.1: 2020/07/22
------------------

Bug fix release:

* `silx.gui.plot.dialog`: Fixed `ColormapDialog` custom range input (PR #3155)
* Build: Fixed cython 3 compatibility (PR #3163).
* Documentation: Update version number and changelog (PR #3156)


0.13.0: 2020/06/23
------------------

This version drops the support of Python 2.7 and Python <= 3.4.

* silx view application:

  * Added support of compound data (PR #2948)
  * Added `Close All` menu (PR #2963)
  * Added default title to plots (PR #2979, #2999)
  * Added a button to enable/disable file content sorting (PR #3132)
  * Added support of a `SILX_style` HDF5 attribute to provide axes and colormap scale (PR #3092)
  * Improved `HDF5TableView` information table to make text selectable and ease copy (PR #2903)
  * Fixes (PR #2881, #2902, #3083)

* `silx.gui`:

  * `silx.gui.colors.Colormap`:

    * Added mean+/-3std autoscale mode (PR #2877, #2900)
    * Added sqrt, arcsinh and gamma correction colormap normalizations (PR #3010, #3054, #3057, #3066, #3070, #3133)
    * Limit number of threads used for computing the colormap (PR #3073)
    * Reordered colormaps (PR #3137)

  * `silx.gui.dialog.ColormapDialog`: Improved widget (PR #2874, #2915, #2924, #2954, #3136)
  * `silx.gui.plot`:

    * Major rework/extension of the regions of interest (ROI) (PR #3007, #3008, #3018, #3020, #3022, #3026, #3029, #3044, #3045, #3055, #3059, #3074, #3076, #3078, #3079, #3081, #3131)
    * Major rework/extension of the profile tools (PR #2933, #2980, #2988, #3004, #3011, #3037, #3048, #3058, #3084, #3088, #3095, #3097)
    * Added `silx.gui.plot.ImageStack` widget (PR #2480)
    * Added support of scatter in `PixelIntensitiesHistoAction` (PR #3089, #3107)
    * Added auto update of `FitAction` fitted data and range (PR #2960, #2961, #2969, #2981)
    * Improved mask tools (PR #2986)
    * Fixed `PlotWindow` (PR #2965) and `MaskToolsWidget` (PR #3125)

    * `silx.gui.plot.PlotWidget`:

      * Changed behaviour of `PlotWidget.addItem` and `PlotWidget.removeItem` to handle object items (previous behavior deprecated, not removed) and added `PlotWidget.addShape` method to add `Shape` items (PR #2873, #2904, #2919, #2925, #3120)
      * Added support of uint16 RGBA images (PR #2889)
      * Improved interaction (PR #2909, #3014, #3033)
      * Fixed `PlotWidget` (PR #2884, #2901, #2970, #3002)
      * Fixed and cleaned-up backends (PR #2887, #2910, #2913, #2957, #2964, #2984, #2991, #3023, #3064, #3135)

    * `silx.gui.plot.items`:

      * Added `sigDragStarted` and `sigDragFinished` signals to marker items and `sigEditingStarted` and `sigEditingFinished` signals to region of interest items (PR #2754)
      * Added `XAxisExtent` and `YAxisExtent` items in `silx.gui.plot.items` to control the plot data extent (PR #2932)
      * Added `ImageStack` item (PR #2994)
      * Added `Scatter` item histogram visualization mode (PR #2912, #2923)
      * Added `isDragged` method to marker items (PR #3000)
      * Improved performance of colormapped items by caching data min/max (PR #2876, #2886)
      * Improved `Scatter` item regular grid (PR #2918) and irregular grid (PR #3108) visualizations

  * `silx.gui.qt`:

    * Changed behavior of `QObject` multiple-inheritance (PR #3052)
    * Limit `silxGlobalThreadPool` function to use 4 threads maximum (PR #3072)

  * `silx.gui.utils.glutils`: Added `isOpenGLAvailable` to check the availability of OpenGL (PR #2878)
  * `silx.gui.widgets`:

    * Added `ElidedLabel` widget (PR #3110, #3111)
    * Fixed `LegendIconWidget` (PR #3112)

* `silx.io`:

  * Added support of signal dataset name-based errors to NXdata (PR #2976)
  * Added `dicttonx` function and support of HDF5 attibutes in `dicttoh5` function (PR #3013, #3017, #3031, #3093)
  * Fixed `url.DataUrl.path` (PR #2973)

* `silx.opencl`:

  * Fixed issue with Python 3.8 (PR #3036)
  * Disable textures for Nvidia Fermi GPUs for `convolution` (PR #3101)

* Miscellaneous:

  * Requires fabio >= 0.9 (PR #2937)
  * Fixed compatibility with h5py<v2.9 (PR #3024), cython 3 (PR #3034)
  * Avoid deprecation warnings (PR #3104) from Python 3.7 (PR #3012), Python 3.8 (PR #2891, #2934, #2989, #2993, #3127), h5py (PR #2854, #2893), matplotlib (PR #2890), fabio (PR #2930) and numpy (PR #3129)
  * Use `numpy.errstate` to ignore warnings rather than the `warnings` module (PR #2920)

* Build, documentation and tests:

  * Dropped Python2 support (PR #3119, #3140) and removed Python 2 tests and packaging (PR #2838, #2917)
  * Added debian 11/Ubuntu 20.04 packaging (PR #2875)
  * Improved test environment (PR #2870, #2949, #2995, #3009, #3061, #3086, #3087, #3122), documentation (PR #2872, #2894, #2937, #2987, #3042, #3053, #3068, #3091, #3103, #3115) and sample code (PR #2978, #3130, #3138)
  * Fixed Windows "fat binary" build (PR #2971)


0.12.0: 2020/01/09
------------------

Python 2.7 is no longer officially supported (even if tests pass and most of the library should work).

* silx view application:

  * Added: keep the same axes selection when changing dataset except for the stack view (PR #2701, #2780)
  * Added a Description column in the browsing tree to display NeXus title or name (PR #2804)
  * Added support of URL as filename (PR #2750)
  * Behavior changed: no longer lock HDF5 files by default, can be changed with `--hdf5-file-locking` option (PR #2861)

* `silx.gui`:

  * `silx.gui.plot`:

    * Added scatter plot regular and irregular grid visualization mode (PR #2810, #2815, #2820, #2824, #2831)
    * Added `baseline` argument to `PlotWidget` `addCurve` and `addHistogram` methods (PR #2715)
    * Added right axis support to `PlotWidget` marker items (PR #2744)
    * Added `BoundingRect` `PlotWidget` item (PR #2823)
    * Added more markers to `PlotWidget` items using symbols (PR #2792)
    * Improved and fixed `PlotWidget` and backends rendering and picking to guarantee rendering order of items (PR #2602, #2694, #2726, #2728, #2730, #2731, #2732, #2734, #2746, #2800, #2822, #2829, #2851, #2853)
    * Improved `RegionOfInterest`: Added `sigItemChanged` signal, renamed `get|setLabel` to `get|setName` (PR #2684, #2729, #2794, #2803, #2860)
    * Improved `StackView`: Allow to save dataset to HDF5 (PR #2813)

  * `silx.gui.plot3d`:

    * Added colormapped isosurface display to `ComplexField3D` (PR #2675)

  * Miscellaneous:

    * Added `cividis` colormap (PR #2763)
    * Added `silx.gui.widgets.ColormapNameComboBox` widget (PR #2814)
    * Added `silx.gui.widgets.LegendIconWidget` widget (PR #2783)
    * Added `silx.gui.utils.blockSignals` context manager (PR #2697, #2702)
    * Added `silx.gui.utils.qtutils.getQEventName` function (PR #2725)
    * Added `silx.gui.colors.asQColor` function (PR #2753)
    * Minor fixes (PR #2662, #2667, #2674, #2719, #2724, #2747, #2757, #2760, #2766, #2789, #2798, #2799, #2805, #2811, #2832, #2834, #2839, #2849, #2852, #2857, #2864, #2867)

* `silx.opencl`:

  * Added `silx.opencl.sparse.CSR` with support of different data types (PR #2671)
  * Improved support of different platforms like PoCL (PR #2669, #2698, #2806)
  * Moved non-OpenCL related utilities to `silx.opencl.utils` module (PR #2782)
  * Fixed `silx.opencl.sinofilter.SinoFilter` to avoid importing scikit-cuda (PR #2721)
  * Fixed kernel garbage collection (PR #2708)
  * Fixed `silx.opencl.convolution.Convolution` (PR #2781)

* `silx.math`/`silx.image`:

  * Added trilinear interpolator: `silx.math.interpolate.interp3d` (PR #2678)
  * Added `silx.image.utils.gaussian_kernel` function (PR #2782)
  * Improved `silx.image.shapes.Polygon` argument check (PR #2761)
  * Fixed and improved `silx.math.fft` with FFTW backend (PR #2751)
  * Fixed support of not finite data in fit manager (PR #2868)

* `silx.io`:

  * Added `asarray=True` argument to `silx.io.dictdump.h5todict` function (PR #2692, #2767)
  * Improved `silx.io.utils.DataUrl` (PR #2790)
  * Increased max number of motors in `specfile` (PR #2817)
  * Fixed data conversion when reading images with `fabio` (PR #2735)

* Build, documentation and tests:

  * Added `Cython` as a build dependency (PR #2795, #2807, #2808)
  * Added Debian 10 packaging (PR #2670, #2672, #2666, #2686, #2706)
  * Improved documentation (PR #2673, #2680, #2679, #2772, #2759, #2779, #2801, #2802, #2833, #2857, #2869)
  * Improved testing tools (PR #2704, #2796, #2818)
  * Improved `bootstrap.py` script (PR #2727, #2733)


0.11.0: 2019/07/03
------------------

 * Graphical user interface:

   * Plot:

     * Add sample code on how to update a plot3d widget from a thread
     * ScatterPlot: add the possibility to plot as a surface using Delaunay triangulation
     * ScatterView: add a tool button to change scatter visualization mode (ex. Solid)
     * (OpenGL backend) Fix memory leak when creating/deleting widgets in a loop


   * Plot3D:

     * Add an action to toggle plot3d's `PositionInfoWidget` picking.
     * Add a 3D complex field visualization: Complex3DField (also available from silx view)
     * Add a PositionInfoWidget and a tool button to toggle the picking mode to SceneWindow
     * Add the possibility to render the scene with linear fog.

   * `silx.gui.widgets`:

     * Fix ImageFileDialog selection for a cube with shape like `1,y,x`.

 * Miscellaneous:

    * Requires numpy version >= 1.12
    * HDF5 creator script
    * Support of Python 3.4 is dropped. Please upgrade to at least Python 3.5.
    * This is the last version to officially support Python 2.7.
    * The source code is Python 3.8 ready.
    * Improve PySide2 support. PyQt4 and PySide are deprecated.



0.10.0: 2019/02/19
------------------

 * Graphical user interface:

   * Plot:

    * Add support of foreground color
    * Fix plot background colors
    * Add tool to mask ellipse
    * StatsWidget:

     * Add support for plot3D widgets
     * Add a PyMca like widget

    * `Colormap`: Phase colormap is now editable
    * `ImageView`: Add ColorBarWidget
    * `PrintPreview`:

     * Add API to define 'comment' and 'title'
     * Fix resizing in PyQt5

    * Selection: Allow style definition
    * `ColormapDialog`: display 'values' plot in log if colormap uses log
    * Synchronize ColorBar with plot background colors
    * `CurvesROIWidget`: ROI is now an object.

   * Plot3D:

    * `SceneWidget`: add ColormapMesh item
    * Add compatibility with the StatsWidget to display statistic on 3D volumes.
    * Add `ScalarFieldView.get|setOuterScale`
    * Fix label update in param tree
    * Add `ColormapMesh` item to the `SceneWidget`

   * HDF5 tree:

    * Allow URI drop
    * Robustness of hdf5 tree with corrupted files

   * `silx.gui.widgets`:

    * Add URL selection table

 * Input/output:

   * Support compressed Fabio extensions
   * Add a function to create external dataset for .vol file

 * `silx view`:

    * Support 2D view for 3D NXData
    * Add a NXdata for complex images
    * Add a 3d scalar field view to the NXdata views zoo
    * Improve shortcuts, view loading
    * Improve silx view loading, shortcuts and sliders ergonomy
    * Support default attribute pointing to an NXdata at any group level

 * `silx convert`

    * Allow to use a filter id for compression

 * Math:

    * fft: multibackend fft

 * OpenCL:

    * Compute statistics on a numpy.ndarray
    * Backprojection:

     * Add sinogram filters (SinoFilter)
     * Input and/or output can be device arrays.

 * Miscellaneous:

    * End of PySide support (use PyQt5)
    * Last version supporting numpy 1.8.0. Next version will drop support for numpy < 1.12
    * Python 2.7 support will be dropped before end 2019. From version 0.11, a deprecation warning will be issued.
    * Remove some old deprecated methods/arguments
    * Set Cython language_level to 3


0.9.0: 2018/10/23
-----------------

 * Graphical user interface:

   * `silx.gui.widgets`:

     * Adds `RangeSlider` widget, a slider with 2 thumbs
     * Adds `CurveLegendsWidget` widget to display PlotWidget curve legends
       (as an alternative to `LegendSelector` widget)
     * Adds `FlowLayout` QWidget layout

   * Plot:

     * Adds `CompareImages` widget providing tools to compare 2 images
     * `ScatterView`: Adds alpha channel support
     * `MaskToolsWidget`: Adds load/save masks from/to HDF5 files

     * `PlotWidget`:

       * Adds `getItems` method, `sigItemAdded` and `sigItemAboutToBeRemoved` signals
       * Adds more options for active curve highlighting (see `get|setActiveCurveStyle` method)
       * Deprecates `get|setActiveCurveColor` methods
       * Adds `get|setActiveCurveSelectionMode` methods to change the behavior of active curve selection
       * Adds configurable line style and width to line markers
       * Fixes texture cache size in OpenGL backend

   * Plot3D:

     * Adds `SceneWidget.pickItems` method to retrieve the item and data at a given mouse position
     * Adds `PositionInfoWidget` widget to display data value at a given mouse position

   * `silx.gui.utils`:

     * Adds `image` module for QImage/numpy array conversion functions
     * Adds `testutils` helper module for writing Qt tests
       (previously available internally as `silx.gui.test.utils`)

   * Adds `silx.gui.qt.inspect` module to inspect Qt objects

 * Math:

   * Updates median filter with support for Not-a-Number and a 'constant' padding mode

 * `silx view`:

    * Fixes file synchronization
    * Adds a refresh button to synchronize file content

 * Dependencies:

   * Deprecates support of PySide Qt4 binding
     (We intend to drop official support of PySide in silx 0.10.0)
   * Deprecates support of PyQt4
   * Adds `h5py` and `fabio` as strong dependencies

 * Miscellaneous:

   * Adds `silx.examples` package to ship the example with the library

0.8.0: 2018/07/04
-----------------

 * Graphical user interface:

   * Plot:

     * Adds support of x-axis date/time ticks for time series display (see `silx.gui.plot.items.XAxis.setTickMode`)
     * Adds support of interactive authoring of regions of interest (see `silx.gui.plot.items.roi` and `silx.gui.plot.tools.roi`)
     * Adds `StatsWidget` widget for displaying statistics on data displayed in a `PlotWidget`
     * Adds `ScatterView` widget for displaying scatter plot with tools such as line profile and mask
     * Overcomes the limitation to float32 precision with the OpenGL backend
     * Splits plot toolbar is several reusable thematic toolbars

   * Plot3D: Adds `SceneWidget` items to display many cubes, cylinders or hexagonal prisms at once
   * Adds `silx.gui.utils` package with `submitToQtMainThread` for asynchronous execution of Qt-related functions
   * Adds Qt signals to `Hdf5TreeView` to manage HDF5 file life-cycle
   * Adds `GroupDialog` dialog to select a group in a HDF5 file
   * Improves colormap computation with a Cython/OpenMP implementation

   * Main API changes:

     * `Colormap` is now part of `silx.gui.colors`
     * `ColormapDialog` is now part of `silx.gui.dialogs`
     * `MaskToolsWidget.getSelectionMask` method now returns `None` if no image is selected
     * Clean-up `FrameBrowser` API

 * Image

   * Adds an optimized marching squares algorithm to compute many iso contours from the same image

 * Input/output:

   * Improves handling of empty Spec scans
   * Add an API to `NXdata` parser to get messages about malformed input data

 * `silx.sx`

   * Allows to use `silx.sx` in script as in Python interpreter
   * `sx.imshow` supports custom y-axis orientation using argument `origin=upper|lower`
   * Adds `sx.enable_gui()` to enable silx widgets in IPython notebooks

 * `silx convert`

   * Improves conversion from EDF file series to HDF5

 * `silx view`

   * Adds user preferences to restore colormap, plot backend, y-axis of plot image,...
   * Adds `--fresh` option to clean up user preferences at startup
   * Adds a widget to create custom viewable `NXdata` by combining different datasets
   * Supports `CTRL+C` shortcut in the terminal to close the application
   * Adds buttons to collapse/expand tree items
   * NXdata view now uses the `ScatterView` widget for scatters

 * Miscellaneous

   * Drops official support of Debian 7
   * Drops versions of IPython console widget before the `qtconsole` package
   * Fixes EDF file size written by `EdfFile` module with Python 3

0.7.0: 2018/02/27
-----------------

 * Input/output:

   * Priovides `silx.io.url.DataUrl` to parse supported links identifying
     group or dataset from files.
   * `silx.io.open` now supports h5pyd and silx custom URLs.
   * `silx.io.get_data` is provided to allow to reach a numpy array from silx.

 * OpenCL:

   * Provides an API to share memory between OpenCL tasks within the same device.
   * Provides CBF compression and decompression.
   * Simple processing on images (normalization, histogram).
   * Sift upgrade using memory sharing.

 * `silx.sx`:

   * Added `contour3d` function for displaying 3D isosurfaces.
   * Added `points3d` function for displaying  2D/3D scatter plots.
   * Added `ginput` function for interactive input of points on 1D/2D plots.

 * Graphic user interface:

   * Provides a file dialog to pick a dataset or a group from HDF5 files.
   * Provides a file dialog to pick an image from HDF5 files or multiframes formats.
   * The colormap dialog can now be used as non-modal.
   * `PlotWidget` can save the displayed data as a new `NXentry` of a HDF5 file.
   * `PlotWidget` exports displayed data as spec files using more digits.
   * Added new OpenGL-based 3D visualization widgets:

     * Supports 3D scalar field view 2D/3D scatter plots and images.
     * Provides an object oriented API similar to that of the 1D/2D plot.
     * Features a tree of parameters to edit visualized item's properties
       (e.g., transforms, colormap...)
     * Provides interactive panning of cut and clip planes.

   * Updates of `ScalarFieldView` widget:

     * Added support for a 3x3 transform matrix (to support non orthogonal axes)
     * Added support of an alternative interaction when `ctrl` is pressed
       (e.g., rotate by default and pan when ctrl/command key is pressed).
     * Added 2 sliders to control light direction in associated parameter tree view.

 * `silx view`:

   * Uses a single colormap to show any datasets.
   * The colormap dialog can stay opened while browsing the data.
   * The application is associated with some file types to be used to load files
     on Debian.
   * Provides a square amplitude display mode to visualize complex images.
   * Browsing an `NXentry` can display a default `NXdata`.
   * Added explanation when an `NXdata` is not displayable.
   * `NXdata` visualization can now show multiple curves (see `@auxiliary_signals`).
   * Supports older `NXdata` specification.

 * `silx convert`:

   * Added handling of file series as a single multiframe
   * Default behavior changes to avoid to add an extra group at the root,
     unless explicitly requested (see `--add-root-group`).
   * Writer uses now utf-8 text as default (NeXus specification).
   * EDF files containing MCA data are now interpreted as spectrum.

 * Miscellaneous:

   * Added `silx.utils.testutils` to share useful unittest functions with other
     projects.
   * Python 2 on Mac OS X is no longer tested.
   * Experimental support to PySide2.
   * If fabio is used, a version >= 0.6 is mandatory.

0.6.0: 2017/10/02
-----------------

 * OpenCl. Tomography. Implement a filtered back projection.
 * Add a *PrintPreview* widget and a *PrintPreviewToolButton* for *PlotWidget*.
 * Plot:

   * Add a context menu on right click.
   * Add a *ComplexImageView* widget.
   * Merged abstract *Plot* class with *PlotWidget* class.
   * Make colormap an object with signals (*sigChanged*)
   * Add a colorbar widget *silx.gui.plot.ColorBar*.
   * Make axis an object, allow axis synchronization between plots,
     allow adding constraints on axes limits.
   * Refactor plot actions, new sub-package *silx.gui.plot.actions*.
   * Add signals on *PlotWidget* items notifying updates.
   * Mask. Support loading of TIFF images.

 * Plot3d:

   * Rework toolbar and interaction to use only the left mouse button.
   * Support any colormap.

 * Hdf5TreeView:

   * Add an API to select a single tree node item (*setSelectedH5Node*)
   * Better support and display of types.
   * New column for displaying the kind of links.
   * Broken nodes are now selectable.

 * StackView. Add a *setTitleCallback* method.
 * Median filter. Add new modes (*reflect, mirror, shrink*) in addition to *nearest*.

 * IO:

   * Rename module *spectoh5* to *convert*. Add support for conversion of *fabio* formats.
   * Support NPZ format.
   * Support opening an URI (*silx.io.open(filename::path)*).
   * *Group* methods *.keys*, *.value* and *.items* now return lists in Python 2
     and iterators in Python 3.

 * Image. Add tomography utils: *phantomgenerator* to produce Shepp-Logan phantom, function to compute center of rotation (*calc_center_corr*, *calc_center_centroid*) and rescale the intensity of an image (*rescale_intensity*).

 * Commands:

   * *silx view*:

     * Add command line option *--use-opengl-plot*.
     * Add command line option *--debug*, to print dataset reading errors.
     * Support opening URI (*silx view filename::path*).

   * *silx convert*. New command line application to convert supported data files to HDF5.

 * Enable usage of *silx.resources* for other projects.
 * The *silx* license is now fully MIT.


0.5.0: 2017/05/12
-----------------

 * Adds OpenGL backend to 1D and 2D graphics
 * Adds Object Oriented plot API with Curve, Histogram, Image, ImageRgba and Scatter items.
 * Implements generic launcher (``silx view``)
 * NXdataViewer. Module providing NeXus NXdata support
 * Math/OpenCL. Implementation of median filter.
 * Plot. Implementation of ColorBar widget.
 * Plot. Visualization of complex data type.
 * Plot. Implementation of Scatter Plot Item supporting colormaps and masks.
 * Plot. StackView now supports axes calibration.
 * I/O. Supports SPEC files not having #F or #S as first line character.
 * I/O. Correctly exposes UB matrix when found in file.
 * ROIs. Simplification of API: setRois, getRois, calculateRois.
 * ROIs. Correction of calculation bug when the X-axis values were not ordered.
 * Sift. Moves package from ``silx.image`` to ``silx.opencl``.


0.4.0: 2017/02/01
-----------------

 * Adds plot3D package (include visualization of 3-dimensional scalar fields)
 * Adds data viewer (it can handle n-dimensional data)
 * Adds StackView (ex. Visualization of stack of images)
 * Adds depth profile calculation (ex. extract profile of a stack of images)
 * Adds periodic table widget
 * Adds ArrayTableWidget
 * Adds pixel intensity histogram action
 * Adds histogram parameter to addCurve
 * Refactoring. Create silx.gui.data (include widgets for data)
 * Refactoring. Rename utils.load as silx.io.open
 * Changes active curve behavior in Plot. No default active curve is set by default
 * Fit Action. Add polynomial functions and background customization
 * PlotWindow. Provide API to access toolbar actions
 * Handle SPEC, HDF5 and image formats through an unified API
 * hdf5widget example. Inspect and visualize any datasets
 * Improves mask tool
 * Deprecates PlotWindow dock widgets attributes in favor of getter methods


0.3.0: 2016/10/12
-----------------

 * Adds OpenCL management
 * Adds isosurface marching cubes
 * Adds sift algorithm for image alignement
 * Adds octaveh5 module to insure communication between octave and python using HDF5 file
 * Adds silx.utils module containing weakref and html-escape
 * Adds silx.sx for flat import (helper for interactive shell)
 * Adds HDF5 load API (supporting Spec files) to silx.io.utils module
 * Adds SpecFile support for multiple MCA headers
 * Adds HDF5 TreeView
 * Adds FitManager to silx.math.fit and FitWidget to silx.gui.fit
 * Adds ThreadPoolPushButton to silx.gui.widgets
 * Adds getDataRange function to plot widget
 * Adds loadUi, Slot and Property to qt.py
 * Adds SVG icons and support
 * Adds examples for plot actions, HDF5 widget, helper widgets, converter from Spec to HDF5
 * Adds tutorials for plot actions, spech5, spectoh5, sift and fitmanager
 * Improves right axis support for plot widget
 * Improves mask tool
 * Refactors widgets constructor: first argument is now the parent widget
 * Changes plot documentation and add missing module to the documentation


0.2.0: 2016/07/12
-----------------

 * Adds bilinear interpolator and line-profile for images to silx.image
 * Adds Levenberg-Marquardt least-square fitting algorithm to silx.math.fit
 * Histogramnd changed to become a class rather than a function, API and return values changed
 * Adds HistogramndLut, using a lookup table to bin data onto a regular grid for several sets of
   data sharing the same coordinates
 * Adds legend widget and bottom toolbar to PlotWindow
 * Adds a line-profile toolbar to PlotWindow
 * Adds ImageView widget with side histograms and profile toolbar
 * Adds IPython console widget, to be started from PlotWindow toolbar
 * Adds Plot1D widget for curves and Plot2D widget for images
 * Adds ROI widget for curves in PlotWindow
 * Adds a mask widget and toolbar to plot (2D)
 * Renames silx.io.dicttoh5 to silx.io.dictdump
 * Adds configuration dictionary dumping/loading to/from JSON and INI files in silx.io.configdict
 * Adds specfile wrapper API compatible with legacy wrapper: silx.io.specfilewrapper
 * Transposes scan data in specfile module to have detector as first index
 * Set up nigthly build for sources package, debian packages (http://www.silx.org/pub/debian/)
   and documentation (https://silx.readthedocs.io/en/stable/)


0.1.0: 2016/04/14
-----------------

 * Adds project build, documentation and test structure
 * Adds continuous integration set-up for Travis-CI and Appveyor
 * Adds Debian packaging support
 * Adds SPEC file reader, SPEC file conversion to HDF5 in silx.io
 * Adds histogramnd function in silx.math
 * Adds 1D, 2D plot widget with a toolbar, refactored from PyMca PlotWindow in silx.gui.plot
