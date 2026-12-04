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

import numpy
import pytest

from silx.gui._glutils import Context, OpenGLWidget, Program, gl


_VALUE_VERTEX_SHADER = """
#version 120

attribute vec2 position;
attribute float value;
varying float vValue;

void main(void) {
    gl_Position = vec4(position, 0.0, 1.0);
    vValue = value;
}
"""

_VALUE_FRAGMENT_SHADER = """
#version 120

varying float vValue;

void main(void) {
    gl_FragColor = vec4(vValue, 0.0, 0.0, 1.0);
}
"""

_POSITION_VERTEX_SHADER = """
#version 120

attribute vec2 position;

void main(void) {
    gl_Position = vec4(position, 0.0, 1.0);
}
"""

_POSITION_FRAGMENT_SHADER = """
#version 120

void main(void) {
    gl_FragColor = vec4(1.0, 1.0, 1.0, 1.0);
}
"""


class _SizedWidget(OpenGLWidget):
    """OpenGLWidget large enough to get an OpenGL context once shown"""

    def __init__(self):
        super().__init__()
        self.resize(100, 100)


def _enabledAttributeArrays() -> list[int]:
    """Locations of the enabled vertex attribute arrays"""
    enabled = numpy.zeros(4, dtype=numpy.int32)
    locations = []
    for location in range(gl.glGetIntegerv(gl.GL_MAX_VERTEX_ATTRIBS)):
        gl.glGetVertexAttribiv(location, gl.GL_VERTEX_ATTRIB_ARRAY_ENABLED, enabled)
        if enabled[0] != gl.GL_FALSE:
            locations.append(location)
    return locations


@pytest.mark.usefixtures("use_opengl")
def test_use_disables_attribute_arrays(qWidgetFactory):
    """Using a program leaves no vertex attribute array of an earlier draw enabled"""
    widget = qWidgetFactory(_SizedWidget)
    valueProgram = Program(_VALUE_VERTEX_SHADER, _VALUE_FRAGMENT_SHADER)
    positionProgram = Program(_POSITION_VERTEX_SHADER, _POSITION_FRAGMENT_SHADER)

    widget.makeCurrent()
    with Context.current(widget.context()):
        valueProgram.use()
        locations = sorted(valueProgram.attributes.values())
        for location in locations:
            gl.glEnableVertexAttribArray(location)
        assert _enabledAttributeArrays() == locations

        positionProgram.use()
        assert _enabledAttributeArrays() == []
