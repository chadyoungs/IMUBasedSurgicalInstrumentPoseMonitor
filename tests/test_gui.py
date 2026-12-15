"""Headless GUI tests: runtime model switching via the selector combo."""

from __future__ import annotations

from pathlib import Path

from instrument_monitor.config import AppConfig
from instrument_monitor.gui import MainWindow

RES = Path(__file__).resolve().parents[1] / "src" / "instrument_monitor" / "resources"


def _index_of(win, text: str) -> int:
    return next(i for i in range(win.model_combo.count()) if text in win.model_combo.itemText(i))


def test_model_combo_discovers_and_switches(qapp):
    win = MainWindow(AppConfig(simulate=True))
    assert win.model_combo.count() == 2  # scalpel.stl + surgical_instrument.STL
    assert {"scalpel", "surgical instrument"} == {
        win.model_combo.itemText(i) for i in range(win.model_combo.count())
    }

    win.model_combo.setCurrentIndex(_index_of(win, "surgical instrument"))
    assert win.attitude._mesh.triangle_count == 1182

    win.model_combo.setCurrentIndex(_index_of(win, "scalpel"))
    assert win.attitude._mesh.triangle_count == 5438
    win.close()


def test_custom_model_path_adds_entry(qapp):
    custom = RES / "scalpel" / "Scalpel.stl"
    win = MainWindow(AppConfig(simulate=True, model_path=custom))
    assert win.model_combo.count() == 3
    assert win.model_combo.currentIndex() == 2
    assert win.attitude._mesh.triangle_count == 5438
    win.close()