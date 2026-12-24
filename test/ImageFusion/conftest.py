"""Guards for the GUI end-to-end tests (marker gui_e2e).

A modal QMessageBox shown by the code under test waits for a click that never comes, so an offscreen run hangs with
no output until something outside kills it. On 24 Dec 2026 one sat for over two hours in AddOnOptions' "Config file
error" box. Under gui_e2e, every QMessageBox static dialog and QMessageBox.exec therefore fails the test at once,
naming the dialog and its text. A test that expects a dialog patches it itself (for example
``patch("src.Controller.GUIController.QMessageBox.information", ...)``); its patch sits on top of this one.
"""

import pytest
from PySide6.QtWidgets import QMessageBox

_STATIC_DIALOGS = ("critical", "warning", "information", "question", "about")


class UnexpectedModalDialogError(AssertionError):
    """The code under test opened a modal dialog that the test did not expect."""

    def __init__(self, kind: str, args: tuple) -> None:
        texts = [str(a) for a in args if isinstance(a, str)]
        super().__init__(f"unexpected modal QMessageBox.{kind}: {' | '.join(texts) or '(no text)'}")


def _refuse(kind: str):
    def refuse(*args, **kwargs):
        if kind == "exec" and args and isinstance(args[0], QMessageBox):
            box = args[0]
            raise UnexpectedModalDialogError("exec", (box.windowTitle(), box.text()))
        raise UnexpectedModalDialogError(kind, args + tuple(kwargs.values()))

    return refuse


@pytest.fixture(autouse=True)
def no_unexpected_modal_dialogs(request, monkeypatch):
    """Under gui_e2e, turn an unexpected modal QMessageBox into an immediate failure instead of a hang."""
    if request.node.get_closest_marker("gui_e2e") is None:
        yield
        return
    for kind in _STATIC_DIALOGS:
        monkeypatch.setattr(QMessageBox, kind, staticmethod(_refuse(kind)))
    monkeypatch.setattr(QMessageBox, "exec", _refuse("exec"))
    yield
