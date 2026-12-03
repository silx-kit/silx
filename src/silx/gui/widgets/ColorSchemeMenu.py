from silx.gui import _qtawesome
from silx.gui import qt


class ColorSchemeMenu(qt.QMenu):
    """Menu allowing to change the application color scheme"""

    def __init__(self, parent: qt.QWidget | None = None) -> None:
        super().__init__(parent)
        self.setTitle("Color scheme")

        if qt.BINDING == "PyQt5":
            self.setEnabled(False)

        self._actionGroup = qt.QActionGroup(self)
        self._actionGroup.setExclusive(True)

        action = qt.QAction("Dark", self._actionGroup)
        action.setIcon(_qtawesome.icon("fa5s.moon", parent=action))
        action.setData("dark")
        action.setCheckable(True)
        action.toggled.connect(self.__darkColorSchemeActionToggled)

        action = qt.QAction("Light", self._actionGroup)
        action.setIcon(_qtawesome.icon("fa5s.sun", parent=action))
        action.setData("light")
        action.setCheckable(True)
        action.toggled.connect(self.__lightColorSchemeActionToggled)

        action = qt.QAction("Automatic", self._actionGroup)
        action.setIcon(_qtawesome.icon("mdi.circle-half-full", parent=action))
        action.setData("default")
        action.setCheckable(True)
        action.setChecked(True)
        action.toggled.connect(self.__defaultColorSchemeActionToggled)

        for action in self._actionGroup.actions():
            self.addAction(action)

    def __darkColorSchemeActionToggled(self, checked: bool = True):
        if checked:
            qt.QApplication.instance().styleHints().setColorScheme(
                qt.Qt.ColorScheme.Dark
            )

    def __lightColorSchemeActionToggled(self, checked: bool = True):
        if checked:
            qt.QApplication.instance().styleHints().setColorScheme(
                qt.Qt.ColorScheme.Light
            )

    def __defaultColorSchemeActionToggled(self, checked: bool = True):
        if checked:
            qt.QApplication.instance().styleHints().unsetColorScheme()
