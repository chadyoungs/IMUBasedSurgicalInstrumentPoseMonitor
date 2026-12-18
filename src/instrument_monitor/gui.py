"""PyQt5 GUI: trajectory canvas, OpenGL attitude view and the main window.
"""

from __future__ import annotations

import logging
from collections import deque
from dataclasses import replace
from datetime import datetime
from importlib import resources
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from OpenGL import GL, GLU
from PyQt5.QtCore import Qt, QThread, pyqtSlot
from PyQt5.QtGui import QIcon
from PyQt5.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QOpenGLWidget,
    QPushButton,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from .config import AppConfig
from .imu import create_imu_source
from .mesh import Mesh, load_stl
from .processing import create_tracker
from .worker import AcquisitionWorker

logger = logging.getLogger(__name__)


class TrajectoryCanvas(FigureCanvasQTAgg):
    """Embedded matplotlib canvas showing the instrument trajectory in 3D."""

    def __init__(self, max_points: int = 5000) -> None:
        fig = Figure(figsize=(5, 4), dpi=100, tight_layout=True)
        super().__init__(fig)
        self._axes = fig.add_subplot(111, projection="3d")
        self._axes.set(xlabel="x [m]", ylabel="y [m]", zlabel="z [m]")
        self._axes.invert_xaxis()  # legacy view convention
        (self._line,) = self._axes.plot([], [], [], "r-", lw=1.0)
        (self._tip,) = self._axes.plot([], [], [], "bo", ms=4)
        self._xs: deque[float] = deque(maxlen=max_points)
        self._ys: deque[float] = deque(maxlen=max_points)
        self._zs: deque[float] = deque(maxlen=max_points)

    @pyqtSlot(float, float, float)
    def append_point(self, x: float, y: float, z: float) -> None:
        """Append one position sample and repaint efficiently."""
        self._xs.append(x)
        self._ys.append(y)
        self._zs.append(z)
        self._line.set_data_3d(self._xs, self._ys, self._zs)
        self._tip.set_data_3d([x], [y], [z])
        self._rescale()
        self.draw_idle()

    def clear(self) -> None:
        self._xs.clear()
        self._ys.clear()
        self._zs.clear()
        self._line.set_data_3d([], [], [])
        self._tip.set_data_3d([], [], [])
        self.draw_idle()

    def _rescale(self, margin: float = 0.05) -> None:
        points = np.column_stack([self._xs, self._ys, self._zs])
        lo, hi = points.min(axis=0), points.max(axis=0)
        span = np.maximum(hi - lo, 0.1)
        center = (hi + lo) / 2
        half = span.max() / 2 + margin
        self._axes.set_xlim(center[0] - half, center[0] + half)
        self._axes.set_ylim(center[1] - half, center[1] + half)
        self._axes.set_zlim(center[2] - half, center[2] + half)


# Fallback box proxy (used only when no STL model is available):
# (face color, four corner vertices).
_BOX_FACES: list[tuple[tuple[float, float, float], tuple[tuple[float, ...], ...]]] = [
    ((0.0, 1.0, 0.0), ((0.5, 0.05, -0.5), (-0.5, 0.05, -0.5), (-0.5, 0.05, 0.5), (0.5, 0.05, 0.5))),
    ((1.0, 0.5, 0.0), ((0.5, -0.05, 0.5), (-0.5, -0.05, 0.5), (-0.5, -0.05, -0.5), (0.5, -0.05, -0.5))),
    ((1.0, 0.0, 0.0), ((0.5, 0.05, 0.5), (-0.5, 0.05, 0.5), (-0.5, -0.05, 0.5), (0.5, -0.05, 0.5))),
    ((1.0, 1.0, 0.0), ((0.5, -0.05, -0.5), (-0.5, -0.05, -0.5), (-0.5, 0.05, -0.5), (0.5, 0.05, -0.5))),
    ((0.0, 0.0, 1.0), ((-0.5, 0.05, 0.5), (-0.5, 0.05, -0.5), (-0.5, -0.05, -0.5), (-0.5, -0.05, 0.5))),
    ((1.0, 0.0, 1.0), ((0.5, 0.05, -0.5), (0.5, 0.05, 0.5), (0.5, -0.05, 0.5), (0.5, -0.05, -0.5))),
]


class AttitudeWidget(QOpenGLWidget):
    """Real-time 3D attitude view driven by axis-angle updates.

    Renders the instrument STL mesh with fixed-function lighting when a mesh
    is provided; otherwise falls back to the legacy coloured box proxy.
    """

    def __init__(self, parent: QWidget | None = None, mesh: Mesh | None = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(480, 360)
        self._mesh = mesh
        self._angle = 0.0
        self._axis = (1.0, 0.0, 0.0)

    def set_mesh(self, mesh: Mesh | None) -> None:
        """Swap the displayed instrument model at runtime."""
        self._mesh = mesh
        self.update()

    @pyqtSlot(float, float, float, float)
    def set_attitude(self, angle: float, ax: float, ay: float, az: float) -> None:
        self._angle = angle
        self._axis = (ax, ay, az)
        self.update()

    def initializeGL(self) -> None:
        GL.glClearDepth(1.0)
        GL.glDepthFunc(GL.GL_LESS)
        GL.glEnable(GL.GL_DEPTH_TEST)
        GL.glShadeModel(GL.GL_SMOOTH)
        GL.glClearColor(0.12, 0.12, 0.14, 1.0)
        self._setup_lighting()

    @staticmethod
    def _setup_lighting() -> None:
        """One directional key light plus ambient, steel-like material."""
        GL.glEnable(GL.GL_LIGHTING)
        GL.glEnable(GL.GL_LIGHT0)
        GL.glLightfv(GL.GL_LIGHT0, GL.GL_POSITION, (0.5, 1.0, 1.0, 0.0))
        GL.glLightfv(GL.GL_LIGHT0, GL.GL_AMBIENT, (0.3, 0.3, 0.3, 1.0))
        GL.glLightfv(GL.GL_LIGHT0, GL.GL_DIFFUSE, (0.9, 0.9, 0.9, 1.0))
        GL.glLightfv(GL.GL_LIGHT0, GL.GL_SPECULAR, (0.5, 0.5, 0.5, 1.0))
        GL.glEnable(GL.GL_COLOR_MATERIAL)
        GL.glColorMaterial(GL.GL_FRONT_AND_BACK, GL.GL_AMBIENT_AND_DIFFUSE)
        GL.glMaterialfv(GL.GL_FRONT_AND_BACK, GL.GL_SPECULAR, (0.7, 0.7, 0.7, 1.0))
        GL.glMaterialf(GL.GL_FRONT_AND_BACK, GL.GL_SHININESS, 48.0)
        GL.glEnable(GL.GL_NORMALIZE)

    def resizeGL(self, width: int, height: int) -> None:
        GL.glViewport(0, 0, width, max(height, 1))
        GL.glMatrixMode(GL.GL_PROJECTION)
        GL.glLoadIdentity()
        GLU.gluPerspective(45.0, width / max(height, 1), 0.1, 100.0)
        GL.glMatrixMode(GL.GL_MODELVIEW)

    def paintGL(self) -> None:
        GL.glClear(GL.GL_COLOR_BUFFER_BIT | GL.GL_DEPTH_BUFFER_BIT)
        GL.glLoadIdentity()
        GL.glTranslatef(0.0, 0.0, -2.5)
        # Gentle fixed view tilt: keeps the instrument's long axis (X) mostly
        # horizontal on screen while giving the mesh depth cues.
        GL.glRotatef(-18.0, 1.0, 0.0, 0.0)
        GL.glRotatef(-25.0, 0.0, 1.0, 0.0)
        GL.glRotatef(self._angle, *self._axis)
        if self._mesh is not None:
            self._draw_mesh()
        else:
            self._draw_box()

    def _draw_mesh(self) -> None:
        """Draw the STL triangle soup through client-side vertex arrays."""
        GL.glColor3f(0.72, 0.75, 0.80)  # surgical steel
        GL.glEnableClientState(GL.GL_VERTEX_ARRAY)
        GL.glEnableClientState(GL.GL_NORMAL_ARRAY)
        GL.glVertexPointer(3, GL.GL_FLOAT, 0, self._mesh.vertices)
        GL.glNormalPointer(GL.GL_FLOAT, 0, self._mesh.normals)
        GL.glDrawArrays(GL.GL_TRIANGLES, 0, len(self._mesh.vertices))
        GL.glDisableClientState(GL.GL_NORMAL_ARRAY)
        GL.glDisableClientState(GL.GL_VERTEX_ARRAY)

    @staticmethod
    def _draw_box() -> None:
        GL.glBegin(GL.GL_QUADS)
        for color, vertices in _BOX_FACES:
            GL.glColor3f(*color)
            for vertex in vertices:
                GL.glVertex3f(*vertex)
        GL.glEnd()


class MainWindow(QMainWindow):
    """Top-level window wiring the acquisition worker to the two views."""

    def __init__(self, config: AppConfig) -> None:
        super().__init__()
        self._config = config
        self._thread: QThread | None = None
        self._worker: AcquisitionWorker | None = None

        self.setWindowTitle("Surgical Instrument Monitor")
        self.resize(1250, 520)
        icon = resources.files("instrument_monitor.resources").joinpath("icon.jpg")
        if icon.is_file():
            self.setWindowIcon(QIcon(str(icon)))

        self.trajectory = TrajectoryCanvas()
        self._model_paths = self._bundled_models()
        if config.model_path is not None:
            self._model_paths.append((f"Custom: {config.model_path.name}", config.model_path))
        self.attitude = AttitudeWidget(mesh=self._load_model(config))

        self.model_combo = QComboBox()
        for label, _ in self._model_paths:
            self.model_combo.addItem(label)
        initial = len(self._model_paths) - 1 if config.model_path is not None else 0
        self.model_combo.setCurrentIndex(initial)
        self.model_combo.currentIndexChanged.connect(self._on_model_changed)

        self.port_edit = QLineEdit(config.port)
        self.port_edit.setPlaceholderText("Serial port, e.g. COM3 or /dev/tty.usbserial-*")
        self.simulate_check = QCheckBox("Simulate")
        self.simulate_check.setChecked(config.simulate)
        self.connect_btn = QPushButton("Connect")
        self.disconnect_btn = QPushButton("Disconnect")
        self.disconnect_btn.setEnabled(False)
        self.connect_btn.clicked.connect(self.start_acquisition)
        self.disconnect_btn.clicked.connect(self.stop_acquisition)

        self.record_check = QCheckBox("Record to file")
        self.record_path_edit = QLineEdit()
        self.record_browse_btn = QPushButton("Browse...")
        self.record_browse_btn.clicked.connect(self._browse_record_file)
        if config.record_path is not None:
            self.record_check.setChecked(True)
            self.record_path_edit.setText(str(config.record_path))
        else:
            self.record_path_edit.setText(str(self._default_record_path()))

        controls = QHBoxLayout()
        controls.addWidget(QLabel("Port:"))
        controls.addWidget(self.port_edit, stretch=1)
        controls.addWidget(self.simulate_check)
        controls.addWidget(QLabel("Model:"))
        controls.addWidget(self.model_combo)
        controls.addWidget(self.connect_btn)
        controls.addWidget(self.disconnect_btn)

        record_layout = QHBoxLayout()
        record_layout.addWidget(self.record_check)
        record_layout.addWidget(self.record_path_edit, stretch=1)
        record_layout.addWidget(self.record_browse_btn)

        splitter = QSplitter(Qt.Horizontal)
        splitter.addWidget(self.trajectory)
        splitter.addWidget(self.attitude)
        splitter.setSizes([600, 600])

        central = QWidget()
        layout = QVBoxLayout(central)
        layout.addLayout(controls)
        layout.addLayout(record_layout)
        layout.addWidget(splitter, stretch=1)
        self.setCentralWidget(central)
        self.statusBar().showMessage("Idle")

    # ------------------------------------------------------------------ #
    # Model loading
    # ------------------------------------------------------------------ #

    @staticmethod
    def _bundled_models() -> list[tuple[str, Path | None]]:
        """Auto-discover every STL shipped in the package resources directory.

        Discovery is name-agnostic: renaming or adding STL files there shows
        up in the selector without code changes. Labels derive from the file
        stem (underscores become spaces).
        """
        res_dir = resources.files("instrument_monitor.resources")
        models: list[tuple[str, Path | None]] = []
        for entry in sorted(res_dir.iterdir(), key=lambda e: e.name.lower()):
            if entry.is_file() and entry.name.lower().endswith(".stl"):
                label = Path(entry.name).stem.replace("_", " ")
                models.append((label, Path(str(entry))))
        return models

    @staticmethod
    def _load_mesh(path: Path | None) -> Mesh | None:
        if path is None:
            return None
        try:
            return load_stl(path)
        except (OSError, ValueError):
            logger.warning("Cannot load STL %s; using box proxy instead", path, exc_info=True)
            return None

    def _load_model(self, config: AppConfig) -> Mesh | None:
        path = config.model_path if config.model_path is not None else self._model_paths[0][1]
        return self._load_mesh(path)

    @pyqtSlot(int)
    def _on_model_changed(self, index: int) -> None:
        _, path = self._model_paths[index]
        self.attitude.set_mesh(self._load_mesh(path))

    # ------------------------------------------------------------------ #
    # Recording path selection
    # ------------------------------------------------------------------ #

    @staticmethod
    def _default_record_path() -> Path:
        """Timestamped file under data/ so sessions do not overwrite each other."""
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        return Path("data") / f"run_{stamp}.txt"

    def _browse_record_file(self) -> None:
        start = self.record_path_edit.text().strip() or str(self._default_record_path())
        path, _ = QFileDialog.getSaveFileName(
            self, "Recording file", start, "Text files (*.txt);;All files (*.*)"
        )
        if path:
            self.record_path_edit.setText(path)
            self.record_check.setChecked(True)

    def _resolve_record_path(self) -> Path | None:
        """Recording file selected in the UI, or None when recording is off."""
        if not self.record_check.isChecked():
            return None
        raw = self.record_path_edit.text().strip()
        return Path(raw) if raw else None

    # ------------------------------------------------------------------ #
    # Acquisition lifecycle
    # ------------------------------------------------------------------ #

    def start_acquisition(self) -> None:
        record_path = self._resolve_record_path()
        if self.record_check.isChecked() and record_path is None:
            QMessageBox.warning(self, "Recording", "Enter a recording file or uncheck Record to file.")
            return
        config = replace(
            self._config,
            port=self.port_edit.text().strip() or self._config.port,
            simulate=self.simulate_check.isChecked(),
            record_path=record_path,
        )
        tracker = create_tracker(config)
        try:
            source = create_imu_source(config)
        except Exception as exc:  # noqa: BLE001 - surface configuration errors
            logger.exception("Cannot create IMU source")
            QMessageBox.critical(self, "Sensor error", str(exc))
            return

        self._worker = AcquisitionWorker(source, tracker, config.trajectory_period, config.record_path)
        self._thread = QThread(self)
        self._worker.moveToThread(self._thread)

        self._thread.started.connect(self._worker.run)
        self._worker.attitude_updated.connect(self.attitude.set_attitude)
        self._worker.position_updated.connect(self.trajectory.append_point)
        self._worker.error_occurred.connect(self._on_error)
        self._worker.finished.connect(self._thread.quit)
        self._worker.finished.connect(self._on_finished)
        self._thread.finished.connect(self._worker.deleteLater)

        self.trajectory.clear()
        self._set_running(True)
        recording = f" — recording to {config.record_path.name}" if config.record_path else ""
        self.statusBar().showMessage(
            f"Streaming ({'simulated' if config.simulate else config.port}){recording} — "
            "hold the instrument still for ~2 s (bias calibration)"
        )
        self._thread.start()

    def stop_acquisition(self) -> None:
        if self._worker is not None:
            self._worker.request_stop()
            self.disconnect_btn.setEnabled(False)
            self.statusBar().showMessage("Stopping...")

    @pyqtSlot(str)
    def _on_error(self, message: str) -> None:
        self.statusBar().showMessage(f"Error: {message}")
        QMessageBox.warning(self, "Acquisition error", message)

    @pyqtSlot()
    def _on_finished(self) -> None:
        self._set_running(False)
        self.statusBar().showMessage("Idle")

    def _set_running(self, running: bool) -> None:
        self.connect_btn.setEnabled(not running)
        self.disconnect_btn.setEnabled(running)
        self.port_edit.setEnabled(not running)
        self.simulate_check.setEnabled(not running)
        self.record_check.setEnabled(not running)
        self.record_path_edit.setEnabled(not running)
        self.record_browse_btn.setEnabled(not running)

    def closeEvent(self, event) -> None:  # noqa: N802 - Qt naming
        self.stop_acquisition()
        if self._thread is not None:
            self._thread.quit()
            if not self._thread.wait(3000):
                logger.warning("Acquisition thread did not stop within 3 s")
        event.accept()