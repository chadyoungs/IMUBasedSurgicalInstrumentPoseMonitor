"""Headless GUI tests: runtime model switching and recording controls."""

from __future__ import annotations

from pathlib import Path

from PyQt5.QtWidgets import QMessageBox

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


def test_recording_disabled_by_default(qapp):
    win = MainWindow(AppConfig(simulate=True))
    assert not win.record_check.isChecked()
    assert win.record_path_edit.text().strip()  # timestamped default path
    assert win._resolve_record_path() is None
    win.close()


def test_recording_path_prefilled_from_cli(qapp, tmp_path):
    path = tmp_path / "session.txt"
    win = MainWindow(AppConfig(simulate=True, record_path=path))
    assert win.record_check.isChecked()
    assert win.record_path_edit.text() == str(path)
    assert win._resolve_record_path() == path
    win.close()


def test_start_aborts_on_empty_record_path(qapp, monkeypatch):
    win = MainWindow(AppConfig(simulate=True))
    win.record_check.setChecked(True)
    win.record_path_edit.clear()
    warnings = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: warnings.append(a))

    win.start_acquisition()

    assert win._worker is None
    assert len(warnings) == 1
    win.close()


def test_record_path_passed_to_worker(qapp, tmp_path):
    win = MainWindow(AppConfig(simulate=True))
    win.record_check.setChecked(True)
    win.record_path_edit.setText(str(tmp_path / "run.txt"))

    win.start_acquisition()

    assert win._worker is not None
    assert win._worker._record_path == tmp_path / "run.txt"
    win.stop_acquisition()
    if win._thread is not None:
        win._thread.wait(1000)
    win.close()