import math
import os
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from importlib.util import find_spec
from pathlib import Path

if __name__ == "__main__":
    dependencies = ("cv2", "imageio_ffmpeg", "numpy", "PySide6")
    missing = [name for name in dependencies if find_spec(name) is None]
    if missing:
        script = Path(__file__).resolve()
        runtime = script.parent.parent / "work" / "stabilizer-venv" / "Scripts" / "python.exe"
        if runtime.is_file() and runtime.resolve() != Path(sys.executable).resolve():
            raise SystemExit(subprocess.call([str(runtime), str(script), *sys.argv[1:]]))
        raise SystemExit("Missing Python dependencies: " + ", ".join(missing)
                         + ". Double-click launch_stabilizer.cmd in the same folder to install the dependencies and start the app.")

from PySide6.QtCore import QFileSystemWatcher, QLocale, QProcess, QRectF, QSize, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QColor, QDesktopServices, QIcon, QImage, QImageReader, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QApplication, QFileDialog, QGridLayout, QHBoxLayout, QLabel,
    QListView, QListWidget, QListWidgetItem, QMenu, QMessageBox,
    QProgressBar, QPushButton, QSizePolicy, QSpinBox, QVBoxLayout, QWidget,
)

import cv2
import imageio_ffmpeg
import numpy as np


def open_video(path):
    video = cv2.VideoCapture(str(path))
    if not video.isOpened():
        video.release()
        raise ValueError("Could not open the video. Try an MP4 file.")
    return video


def bounds(center, size, frame_size):
    return tuple(max(0, min(round(p - s / 2), limit - s))
                 for p, s, limit in zip(center, size, frame_size))


def crop_size(frame_size, output_size, percent):
    factor = min(source / dest for source, dest in zip(frame_size, output_size))
    factor *= percent / 100
    return tuple(max(1, round(dest * factor)) for dest in output_size)


def cut(frame, center, size):
    x, y = bounds(center, size, frame.shape[1::-1])
    w, h = size
    return frame[y:y + h, x:x + w]


class TargetTracker:
    def __init__(self, gray, box, references, interval):
        x, y, self.width, self.height = box
        self.center = np.array([x + self.width / 2, y + self.height / 2])
        first = gray[y:y + self.height, x:x + self.width]
        templates = [first, *(cv2.resize(ref, (self.width, self.height))
                              for ref in references)]
        self.templates = []
        for template in templates:
            for scale in (1.0, 0.85, 1.18):
                size = (max(8, round(self.width * scale)),
                        max(8, round(self.height * scale)))
                resized = template if size == template.shape[::-1] else cv2.resize(template, size)
                if resized.std() >= 5:
                    self.templates.append(resized)
        self.interval = interval
        self.correction_limit = max(4, 0.35 * max(self.width, self.height))
        self.keyframe = self.center.copy()
        self.recovery_center = None
        self.recovery_count = 0
        self.previous = gray
        self.points = self.features(gray)
        self.missed = 0
        if not self.templates and self.points is None:
            raise ValueError("The selected area has too little detail to track. Select the target again or add a clear reference image.")

    def features(self, gray):
        x, y = bounds(self.center, (self.width, self.height), gray.shape[1::-1])
        patch = gray[y:y + self.height, x:x + self.width]
        points = cv2.goodFeaturesToTrack(patch, 60, 0.015, 4)
        if points is not None:
            points += np.array([x, y], dtype=np.float32)
        return points

    def flow(self, gray):
        if self.points is None or len(self.points) < 4:
            return None, None
        next_points, status, _ = cv2.calcOpticalFlowPyrLK(
            self.previous, gray, self.points, None)
        if next_points is None:
            return None, None
        back, back_status, _ = cv2.calcOpticalFlowPyrLK(
            gray, self.previous, next_points, None)
        if back is None:
            return None, None
        old = self.points.reshape(-1, 2)
        new = next_points.reshape(-1, 2)
        valid = (status.ravel() == 1) & (back_status.ravel() == 1)
        valid &= np.linalg.norm(back.reshape(-1, 2) - old, axis=1) < 1.5
        valid &= np.isfinite(new).all(axis=1)
        delta = new[valid] - old[valid]
        if len(delta) < 4:
            return None, None
        shift = np.median(delta, axis=0)
        inliers = np.linalg.norm(delta - shift, axis=1) < 4
        if inliers.sum() < 4 or np.linalg.norm(shift) > max(self.width, self.height):
            return None, None
        return self.center + np.median(delta[inliers], axis=0), new[valid][inliers, None, :]

    def recognize(self, gray, predicted):
        height, width = gray.shape
        radius = max(self.width, self.height) * (1.4 + min(self.missed, 8) * 0.25)
        if self.missed >= max(12, self.interval * 2):
            x, y, right, bottom = 0, 0, width, height
            threshold = 0.72
        else:
            x, y = np.maximum(0, np.floor(predicted - radius)).astype(int)
            right, bottom = np.minimum((width, height), np.ceil(predicted + radius)).astype(int)
            threshold = 0.60
        search = gray[y:bottom, x:right]
        peaks = []
        for template in self.templates:
            th, tw = template.shape
            if tw > search.shape[1] or th > search.shape[0]:
                continue
            scores = cv2.matchTemplate(search, template, cv2.TM_CCOEFF_NORMED)
            for _ in range(2):
                _, score, _, (px, py) = cv2.minMaxLoc(scores)
                if score < threshold:
                    break
                center = np.array([x + px + tw / 2, y + py + th / 2])
                distance = np.linalg.norm(center - predicted)
                rank = score - 0.12 * min(1, distance / radius)
                peaks.append((rank, center))
                dx, dy = max(1, tw // 2), max(1, th // 2)
                scores[max(0, py - dy):py + dy + 1, max(0, px - dx):px + dx + 1] = -1
        if not peaks:
            return None
        peaks.sort(key=lambda peak: peak[0], reverse=True)
        score, center = peaks[0]
        for other_score, other in peaks[1:]:
            if score - other_score > 0.045:
                break
            if np.linalg.norm((other - center) / [self.width, self.height]) > 0.6:
                return None
        return center

    def update(self, gray, index):
        self.keyframe = None
        sample = index % self.interval == 0
        predicted, points = self.flow(gray)
        if predicted is not None:
            self.recovery_center = None
            self.recovery_count = 0
            self.center = predicted
            self.points = points
            if sample:
                matched = self.recognize(gray, predicted)
                if matched is not None:
                    correction = matched - predicted
                    if np.linalg.norm(correction) <= self.correction_limit:
                        self.center = self.keyframe = matched
                        if len(points) < 12:
                            refreshed = self.features(gray)
                            if refreshed is not None and len(refreshed) > len(points):
                                self.points = refreshed
            self.center = np.clip(self.center, 0, np.array(gray.shape[1::-1]) - 1)
            reliable = True
        elif sample:
            reliable = self.recover(gray)
            if reliable:
                self.keyframe = self.center.copy()
        else:
            self.points = None
            reliable = False
        self.missed = 0 if reliable else self.missed + 1
        self.previous = gray
        return self.center.copy(), reliable

    def recover(self, gray):
        self.points = None
        hint = self.center if self.recovery_center is None else self.recovery_center
        matched = self.recognize(gray, hint)
        if matched is None:
            self.recovery_center = None
            self.recovery_count = 0
            return False
        if (self.recovery_center is None
                or np.linalg.norm(matched - self.recovery_center) > self.correction_limit):
            self.recovery_count = 0
        self.recovery_center = matched
        self.recovery_count += 1
        if self.recovery_count < 3:
            return False
        self.center = matched
        self.points = self.features(gray)
        self.recovery_center = None
        self.recovery_count = 0
        return True


def interpolate_track(frame_count, keyframes):
    if len(keyframes) == 1:
        return np.repeat(keyframes[0][1][None, :], frame_count, axis=0)
    indices, centers = zip(*keyframes)
    frames = np.arange(frame_count)
    return np.column_stack([
        np.interp(frames, indices, axis) for axis in np.asarray(centers).T
    ])


def background_motion(previous, current, center, crop, target_center, target):
    x, y = bounds(center, crop, previous.shape[1::-1])
    w, h = crop
    if min(w, h) < 8:
        return None
    region = previous[y:y + h, x:x + w]
    mask = np.full(region.shape, 255, dtype=np.uint8)
    exclusion = tuple(round(length * 1.5) for length in target)
    left, top = np.floor(target_center - np.array(exclusion) / 2).astype(int)
    right, bottom = left + exclusion[0], top + exclusion[1]
    mask[max(0, top - y):max(0, bottom - y), max(0, left - x):max(0, right - x)] = 0
    points = cv2.goodFeaturesToTrack(region, 90, 0.015, 6, mask=mask)
    if points is None or len(points) < 8:
        return None
    points += np.array([x, y], dtype=np.float32)
    moved, status, _ = cv2.calcOpticalFlowPyrLK(previous, current, points, None)
    if moved is None:
        return None
    back, back_status, _ = cv2.calcOpticalFlowPyrLK(current, previous, moved, None)
    if back is None:
        return None
    valid = (status.ravel() == 1) & (back_status.ravel() == 1)
    valid &= (np.linalg.norm((back - points)[:, 0], axis=1) < 1.5)
    source = points[valid, 0]
    destination = moved[valid, 0]
    if len(source) < 8:
        return None
    transform, mask = cv2.estimateAffinePartial2D(source, destination, method=cv2.RANSAC,
                                                  ransacReprojThreshold=2.5)
    if transform is not None and mask is not None:
        inliers = mask.ravel().astype(bool)
        angle = math.atan2(transform[1, 0], transform[0, 0])
        if inliers.sum() >= 8 and inliers.mean() >= 0.6 and abs(angle) <= math.radians(12):
            cos, sin = math.cos(angle), math.sin(angle)
            rotation = np.array([[cos, -sin], [sin, cos]])
            translation = np.median(destination[inliers] - source[inliers] @ rotation.T, axis=0)
            return rotation, translation, angle

    delta = destination - source
    median = np.median(delta, axis=0)
    inliers = np.linalg.norm(delta - median, axis=1) <= 2.5
    if inliers.sum() >= 8 and inliers.mean() >= 0.6:
        return np.eye(2), np.median(delta[inliers], axis=0), 0.0
    return None


def render_crop(frame, center, size, output, angle):
    if abs(angle) < 1e-6:
        cropped = cut(frame, center, size)
        return cropped if size == output else cv2.resize(cropped, output)
    origin = np.array(bounds(center, size, frame.shape[1::-1]))
    source_center = origin + (np.asarray(size) - 1) / 2
    target_center = (np.asarray(output) - 1) / 2
    transform = cv2.getRotationMatrix2D(tuple(source_center), math.degrees(angle), 1)
    transform[:, :2] *= (np.asarray(output) / size)[:, None]
    transform[:, 2] = target_center - transform[:, :2] @ source_center
    return cv2.warpAffine(frame, transform, output, flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REPLICATE)



class Cancelled(Exception):
    pass


def check_cancel(cancel):
    if cancel.is_set():
        raise Cancelled()


def read_reference(path, mode):
    try:
        frame = cv2.imdecode(np.fromfile(path, dtype=np.uint8), mode)
    except (OSError, cv2.error) as error:
        raise ValueError(f"Could not read reference image: {path}") from error
    if frame is None:
        raise ValueError(f"Could not read reference image: {path}")
    return frame


def export_video(source, destination, box, reference_paths, output, percent, interval,
                 events, cancel, background_weight=0.3):
    uses_background = background_weight != 0
    uses_target_path = background_weight != 1
    references = [read_reference(path, cv2.IMREAD_GRAYSCALE) for path in reference_paths]

    capture = open_video(source)
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("Could not read the source frame rate.")
        total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        ok, frame = capture.read()
        if not ok:
            raise ValueError("Could not read the first frame.")
        frame_size = frame.shape[1::-1]
        size = crop_size(frame_size, output, percent)
        if any(s < b for s, b in zip(size, box[2:])):
            raise ValueError("The crop is smaller than the selected target. Increase the crop size or change the output aspect ratio.")
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        tracker = TargetTracker(gray, box, references, interval)
        keyframes = [(0, tracker.keyframe)] if uses_target_path else None
        frame_count = 1
        missed_samples = 0
        if uses_background:
            blue_path = [tracker.center.copy()]
            angles = [0.0]
            scale = min(1.0, 640 / max(frame_size))
            motion_size = tuple(max(1, round(n * scale)) for n in frame_size)
            motion_crop = tuple(max(1, round(n * scale)) for n in size)
            motion_target = tuple(max(1, round(n * scale)) for n in box[2:])
            previous_motion = (gray if scale == 1 else
                               cv2.resize(gray, motion_size, interpolation=cv2.INTER_AREA))
            target_center = tracker.center * scale
            motion_center = target_center.copy()
            motion_angle = 0.0
        last_update = 0
        while True:
            check_cancel(cancel)
            ok, frame = capture.read()
            if not ok:
                break
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            # Background tracking also needs the target location for its exclusion mask.
            center, _ = tracker.update(gray, frame_count)
            if tracker.keyframe is not None:
                if keyframes is not None:
                    keyframes.append((frame_count, tracker.keyframe))
            elif frame_count % interval == 0:
                missed_samples += 1
            if uses_background:
                current_motion = (gray if scale == 1 else
                                  cv2.resize(gray, motion_size, interpolation=cv2.INTER_AREA))
                motion = background_motion(previous_motion, current_motion, motion_center,
                                           motion_crop, target_center, motion_target)
                if motion is not None:
                    rotation, translation, angle = motion
                    motion_center = rotation @ motion_center + translation
                    motion_angle += angle
                blue_path.append(motion_center / scale)
                angles.append(background_weight * motion_angle)
                previous_motion = current_motion
                target_center = center * scale
            frame_count += 1
            if time.monotonic() - last_update > 0.2:
                last_update = time.monotonic()
                progress = min(49, 50 * frame_count / max(1, total)) if total > 0 else 0
                events.put(("progress", progress, f"Analyzing target and background · frame {frame_count}"))
    finally:
        capture.release()

    if not uses_target_path:
        path = np.asarray(blue_path)
    else:
        path = interpolate_track(frame_count, keyframes)
        if uses_background:
            path = (1 - background_weight) * path + background_weight * np.asarray(blue_path)
    destination = Path(destination)
    with tempfile.TemporaryDirectory(prefix="stabilizer-", dir=destination.parent) as temp:
        encoded = Path(temp) / "video.mp4"
        final = Path(temp) / "final.mp4"
        writer = cv2.VideoWriter(str(encoded), cv2.VideoWriter_fourcc(*"mp4v"), fps, output)
        capture = None
        try:
            if not writer.isOpened():
                raise ValueError("Could not initialize the MP4 encoder.")
            capture = open_video(source)
            last_update = 0
            for index, center in enumerate(path):
                check_cancel(cancel)
                ok, frame = capture.read()
                if not ok:
                    raise ValueError(f"Could not read frame {index + 1} during export.")
                angle = angles[index] if uses_background else 0.0
                result = render_crop(frame, center, size, output, angle)
                writer.write(result)
                if time.monotonic() - last_update > 0.2 or index + 1 == len(path):
                    last_update = time.monotonic()
                    events.put(("preview", fit_image(result, 720, 480)))
                    events.put(("progress", 50 + 45 * (index + 1) / len(path),
                                f"Exporting video · frame {index + 1} of {len(path)}"))
        finally:
            writer.release()
            if capture is not None:
                capture.release()
        check_cancel(cancel)
        events.put(("progress", 97, "Adding audio"))
        command = [imageio_ffmpeg.get_ffmpeg_exe(), "-nostdin", "-hide_banner",
                   "-loglevel", "error", "-i", str(encoded), "-i", str(source),
                   "-map", "0:v:0", "-map", "1:a:0?", "-c:v", "copy",
                   "-c:a", "aac", "-af", "apad", "-shortest",
                   "-movflags", "+faststart", str(final)]
        with tempfile.TemporaryFile() as errors:
            flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
            with subprocess.Popen(command, stderr=errors, creationflags=flags) as process:
                while process.poll() is None:
                    if cancel.wait(0.1):
                        process.terminate()
                        raise Cancelled()
                if process.returncode:
                    errors.seek(0)
                    raise ValueError("Could not combine video and audio: " + errors.read().decode(errors="replace").strip())
        check_cancel(cancel)
        os.replace(final, destination)
    return missed_samples


def fit_image(frame, width, height):
    h, w = frame.shape[:2]
    scale = min(width / w, height / h)
    return cv2.resize(frame, (max(1, round(w * scale)), max(1, round(h * scale))),
                      interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)


def pixmap(frame):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    height, width = rgb.shape[:2]
    return QPixmap.fromImage(QImage(rgb.data, width, height, rgb.strides[0],
                                    QImage.Format.Format_RGB888))


class VideoView(QWidget):
    selected = Signal(object)

    def __init__(self, placeholder):
        super().__init__()
        self.placeholder = placeholder
        self.image = QPixmap()
        self.target = self.crop = self.drag = self.drag_end = None
        self.allow_selection = False
        self.setMinimumSize(220, 170)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def set_frame(self, frame):
        self.image = pixmap(frame) if frame is not None else QPixmap()
        self.update()

    def image_rect(self):
        if self.image.isNull():
            return QRectF()
        w, h = self.image.width(), self.image.height()
        scale = min(self.width() / w, self.height() / h)
        return QRectF((self.width() - w * scale) / 2, (self.height() - h * scale) / 2,
                      w * scale, h * scale)

    def to_source(self, point):
        rect = self.image_rect()
        w, h = self.image.width(), self.image.height()
        return (max(0, min(w, round((point.x() - rect.x()) * w / rect.width()))),
                max(0, min(h, round((point.y() - rect.y()) * h / rect.height()))))

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#171c24"))
        if self.image.isNull():
            painter.setPen(QColor("#d7e2ef"))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, self.placeholder)
            return
        rect = self.image_rect()
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        painter.drawPixmap(rect, self.image, QRectF(self.image.rect()))
        sx = rect.width() / self.image.width()
        sy = rect.height() / self.image.height()
        highlight = self.target
        if self.drag is not None:
            highlight = self.drag_box()
        for box, color in ((self.crop, "#53b9ff"), (highlight, "#f8bb55")):
            if box is not None:
                x, y, w, h = box
                painter.setPen(QPen(QColor(color), 2))
                painter.drawRect(QRectF(rect.x() + x * sx, rect.y() + y * sy, w * sx, h * sy))

    def drag_box(self):
        x, y = self.drag
        end_x, end_y = self.drag_end
        return min(x, end_x), min(y, end_y), abs(end_x - x), abs(end_y - y)

    def mousePressEvent(self, event):
        if (self.allow_selection and event.button() == Qt.MouseButton.LeftButton
                and self.image_rect().contains(event.position())):
            self.drag = self.drag_end = self.to_source(event.position())

    def mouseMoveEvent(self, event):
        if self.drag is not None:
            self.drag_end = self.to_source(event.position())
            self.update()

    def mouseReleaseEvent(self, event):
        if self.drag is not None and event.button() == Qt.MouseButton.LeftButton:
            self.drag_end = self.to_source(event.position())
            box = self.drag_box()
            self.drag = self.drag_end = None
            self.selected.emit(box)
            self.update()


class App(QWidget):
    file_dialog_options = (QFileDialog.Option(0) if os.name == "nt"
                           else QFileDialog.Option.DontUseNativeDialog)

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Target Video Stabilizer")
        self.resize(1120, 680)
        self.setMinimumSize(780, 480)
        self.source = self.first = self.box = self.destination = None
        self.references = ()
        self.reference_previews = []
        self.edited_references = {}
        self.editor = shutil.which("mspaint.exe") if os.name == "nt" else None
        self.edit_directory = None
        self.reference_watcher = QFileSystemWatcher(self)
        self.reference_watcher.fileChanged.connect(self.schedule_reference_refresh)
        self.reference_watcher.directoryChanged.connect(self.schedule_reference_refresh)
        self.reference_refresh = QTimer(self)
        self.reference_refresh.setSingleShot(True)
        self.reference_refresh.setInterval(350)
        self.reference_refresh.timeout.connect(self.refresh_edited_references)
        self.worker = None
        self.close_after_cancel = False
        self.cancel = threading.Event()
        self.events = queue.Queue()

        body = QVBoxLayout(self)
        body.setContentsMargins(18, 16, 18, 16)
        toolbar = QHBoxLayout()
        body.addLayout(toolbar)
        self.open_button = self.button(toolbar, "Open Video", self.open_video)
        self.ref_button = self.button(toolbar, "Select Reference Images", self.choose_refs)
        self.clear_refs = self.button(toolbar, "Clear", self.reset_refs)
        self.clear_refs.setEnabled(False)
        self.reference_label = QLabel("Reference images · 0")
        toolbar.addWidget(self.reference_label)
        toolbar.addStretch()
        self.info = QLabel("No video selected")
        toolbar.addWidget(self.info)

        settings = QHBoxLayout()
        body.addLayout(settings)
        self.width = self.spin(settings, "Width", 16, 4096, 1280, 2)
        self.height = self.spin(settings, "Height", 16, 4096, 720, 2)
        self.percent = self.spin(settings, "Crop Size %", 5, 100, 70)
        self.interval = self.spin(settings, "Match Interval (frames)", 1, 1000, 10)
        settings.addStretch()
        motion = QHBoxLayout()
        body.addLayout(motion)
        self.background = self.spin(motion, "Background Stabilization %", 0, 100, 30, 5)
        self.background.setToolTip(
            "Controls how strongly the crop follows background motion and compensates for rotation. The remaining position weight follows the target.")
        motion.addStretch()

        panes = QGridLayout()
        body.addLayout(panes, 1)
        panes.setColumnStretch(0, 1)
        panes.setColumnStretch(1, 1)
        panes.setRowStretch(1, 1)
        panes.addWidget(QLabel("First Frame · Drag to Select Target"), 0, 0)
        panes.addWidget(QLabel("Crop Preview"), 0, 1)
        self.original = VideoView("Open a video to view its first frame")
        self.preview = VideoView("Select a target to preview the crop")
        self.original.selected.connect(self.select_target)
        panes.addWidget(self.original, 1, 0)
        panes.addWidget(self.preview, 1, 1)

        body.addWidget(QLabel("Selected Templates"))
        self.template_list = QListWidget()
        self.template_list.setViewMode(QListView.ViewMode.IconMode)
        self.template_list.setFlow(QListView.Flow.LeftToRight)
        self.template_list.setWrapping(False)
        self.template_list.setMovement(QListView.Movement.Static)
        self.template_list.setSelectionMode(QListWidget.SelectionMode.ExtendedSelection)
        self.template_list.setResizeMode(QListView.ResizeMode.Adjust)
        self.template_list.setIconSize(QSize(96, 64))
        self.template_list.setGridSize(QSize(118, 91))
        self.template_list.setWordWrap(False)
        self.template_list.setHorizontalScrollMode(QListView.ScrollMode.ScrollPerPixel)
        self.template_list.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.template_list.setFixedHeight(111)
        self.template_list.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.template_list.customContextMenuRequested.connect(self.reference_menu)
        body.addWidget(self.template_list)
        self.update_templates()

        actions = QHBoxLayout()
        body.addLayout(actions)
        self.export_button = self.button(actions, "Export MP4", self.start_export)
        self.cancel_button = self.button(actions, "Cancel", self.cancel.set)
        self.play_button = self.button(actions, "Play Export", self.play)
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        actions.addWidget(self.progress, 1)
        self.status = QLabel("Open a video, then drag a box around the target in the left preview.")
        self.status.setWordWrap(True)
        body.addWidget(self.status)
        self.set_busy(False)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.poll)
        self.timer.start(75)

    @staticmethod
    def button(layout, text, slot):
        button = QPushButton(text)
        button.clicked.connect(slot)
        layout.addWidget(button)
        return button

    def spin(self, layout, label, lower, upper, default, step=1):
        layout.addWidget(QLabel(label))
        field = QSpinBox()
        field.setRange(lower, upper)
        field.setSingleStep(step)
        field.setValue(default)
        field.valueChanged.connect(self.update_crop_preview)
        layout.addWidget(field)
        return field

    def settings(self):
        w, h = self.width.value(), self.height.value()
        if w % 2 or h % 2:
            raise ValueError("Output width and height must both be even.")
        return (w, h), self.percent.value(), self.interval.value()

    def open_video(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Open Video", "", "Videos (*.mp4 *.mov *.avi *.mkv *.webm);;All files (*)",
            options=self.file_dialog_options)
        if not path:
            return
        try:
            capture = open_video(path)
            try:
                ok, frame = capture.read()
            finally:
                capture.release()
            if not ok:
                raise ValueError("Could not read the first frame.")
        except (ValueError, cv2.error) as error:
            QMessageBox.critical(self, "Could Not Open Video", str(error))
            return
        self.source, self.first, self.box = Path(path), frame, None
        self.original.target = self.original.crop = None
        self.original.allow_selection = True
        self.original.set_frame(frame)
        self.preview.set_frame(None)
        self.update_templates()
        self.info.setText(f"{self.source.name} · {frame.shape[1]} × {frame.shape[0]}")
        self.status.setText("Drag a box that fits the target closely in the left preview.")
        self.set_busy(False)

    def choose_refs(self):
        # The Windows picker provides Explorer's image thumbnails.
        paths, _ = QFileDialog.getOpenFileNames(
            self, "Select Reference Images of the Same Target", "",
            "Images (*.png *.jpg *.jpeg *.bmp *.webp)", options=self.file_dialog_options)
        if paths:
            icons = dict(zip(self.references, self.reference_previews))
            self.stop_watching_references(set(self.references) - set(paths))
            self.references = tuple(paths)
            self.reference_previews = [icons[path] if path in icons else self.reference_icon(path)
                                       for path in paths]
            self.reference_label.setText(f"Reference images · {len(paths)}")
            self.clear_refs.setEnabled(True)
            self.update_templates()

    def reset_refs(self):
        self.stop_watching_references(self.references)
        self.references = ()
        self.reference_previews = []
        self.reference_label.setText("Reference images · 0")
        self.clear_refs.setEnabled(False)
        self.update_templates()

    @staticmethod
    def reference_icon(path):
        reader = QImageReader(path)
        size = reader.size()
        if size.isValid():
            reader.setScaledSize(size.scaled(QSize(96, 64), Qt.AspectRatioMode.KeepAspectRatio))
        image = reader.read()
        return QIcon(QPixmap.fromImage(image)) if not image.isNull() else QIcon()

    def update_templates(self):
        self.template_list.clear()
        if self.box is not None:
            x, y, w, h = self.box
            frame = self.first[y:y + h, x:x + w]
            icon = QIcon(pixmap(fit_image(frame, 96, 64)))
            item = QListWidgetItem(icon, "First-frame target")
            item.setToolTip("Template from the selected region of the first frame")
            item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsSelectable)
            self.template_list.addItem(item)
        for index, (path, icon) in enumerate(zip(self.references, self.reference_previews)):
            name = Path(path).name
            item = QListWidgetItem(icon, name if not icon.isNull() else "Preview unavailable")
            item.setToolTip(f"{path}\nUse Ctrl or Shift to select multiple images. Right-click to edit or remove them.")
            item.setData(Qt.ItemDataRole.UserRole, index)
            self.template_list.addItem(item)
        if self.template_list.count() == 0:
            item = QListWidgetItem("No templates selected")
            item.setToolTip("Select a target in the first frame or add reference images.")
            item.setFlags(Qt.ItemFlag.NoItemFlags)
            self.template_list.addItem(item)

    def reference_menu(self, position):
        item = self.template_list.itemAt(position)
        if self.worker is not None or item is None:
            return
        index = item.data(Qt.ItemDataRole.UserRole)
        if index is None:
            return
        if not item.isSelected():
            self.template_list.clearSelection()
            item.setSelected(True)
        indices = sorted(selected.data(Qt.ItemDataRole.UserRole)
                         for selected in self.template_list.selectedItems())
        menu = QMenu()
        edit = menu.addAction("Open in External Editor")
        change = menu.addAction("Choose External Editor…")
        refresh = menu.addAction("Reload Edited Images")
        refresh.setEnabled(any(self.references[i] in self.edited_references for i in indices))
        remove = menu.addAction(f"Remove Selected ({len(indices)})")
        action = menu.exec(self.template_list.viewport().mapToGlobal(position))
        if action == edit:
            self.open_references_in_editor(indices)
        elif action == change:
            self.choose_editor()
        elif action == refresh:
            self.refresh_edited_references()
        elif action == remove:
            self.delete_references(indices)

    def choose_editor(self):
        file_filter = "Programs (*.exe);;All files (*)" if os.name == "nt" else "All files (*)"
        path, _ = QFileDialog.getOpenFileName(self, "Choose an External Image Editor",
                                              self.editor or "", file_filter,
                                              options=self.file_dialog_options)
        if path:
            self.editor = path
        return bool(path)

    def open_references_in_editor(self, indices):
        if not self.editor and not self.choose_editor():
            return
        errors = []
        opened = 0
        for index in indices:
            source = self.references[index]
            try:
                editable = self.edited_references.get(source)
                if editable is None:
                    if self.edit_directory is None:
                        self.edit_directory = tempfile.TemporaryDirectory(
                            prefix="stabilizer-templates-", ignore_cleanup_errors=True)
                    directory = Path(tempfile.mkdtemp(dir=self.edit_directory.name))
                    editable = str(directory / (Path(source).stem[:80] + ".png"))
                    frame = read_reference(source, cv2.IMREAD_COLOR)
                    ok, encoded = cv2.imencode(".png", frame)
                    if not ok:
                        raise ValueError("Could not create a copy of the reference image.")
                    Path(editable).write_bytes(encoded.tobytes())
                ok, _ = QProcess.startDetached(self.editor, [editable])
                if not ok:
                    raise ValueError("Could not start the editor. Choose a different application.")
                self.edited_references[source] = editable
                self.watch_reference(editable)
                opened += 1
            except (OSError, ValueError, cv2.error) as error:
                errors.append(f"{Path(source).name}：{error}")
        if opened:
            self.status.setText("Save to the open PNG copy in your editor. The app will reload it automatically.")
        if errors:
            QMessageBox.warning(self, "Could Not Open Reference Images", "\n".join(errors))

    def watch_reference(self, path):
        folder = str(Path(path).parent)
        if folder not in self.reference_watcher.directories():
            self.reference_watcher.addPath(folder)
        if Path(path).is_file() and path not in self.reference_watcher.files():
            self.reference_watcher.addPath(path)

    def schedule_reference_refresh(self, _):
        self.reference_refresh.start()

    def refresh_edited_references(self):
        for row in range(self.template_list.count()):
            item = self.template_list.item(row)
            index = item.data(Qt.ItemDataRole.UserRole)
            if index is None:
                continue
            edited = self.edited_references.get(self.references[index])
            if edited is not None:
                self.watch_reference(edited)
                icon = self.reference_icon(edited)
                if not icon.isNull():
                    self.reference_previews[index] = icon
                    item.setIcon(icon)

    def stop_watching_references(self, sources):
        for source in sources:
            edited = self.edited_references.pop(source, None)
            if edited is not None:
                for path in (edited, str(Path(edited).parent)):
                    if path in self.reference_watcher.files() or path in self.reference_watcher.directories():
                        self.reference_watcher.removePath(path)

    def delete_references(self, indices):
        removed = set(indices)
        self.stop_watching_references(self.references[index] for index in removed)
        self.references = tuple(path for index, path in enumerate(self.references) if index not in removed)
        self.reference_previews = [icon for index, icon in enumerate(self.reference_previews)
                                   if index not in removed]
        self.reference_label.setText(f"Reference images · {len(self.references)}")
        self.clear_refs.setEnabled(bool(self.references))
        self.update_templates()

    def select_target(self, box):
        if min(box[2:]) < 8:
            self.status.setText("The target box must be at least 8 × 8 source pixels.")
            return
        self.box = box
        self.original.target = box
        self.update_templates()
        self.status.setText("The yellow box marks the target. The blue box shows the first-frame crop.")
        self.update_crop_preview()
        self.set_busy(False)

    def update_crop_preview(self, *_):
        if self.box is None or self.worker is not None:
            return
        try:
            output, percent, _ = self.settings()
        except ValueError:
            self.original.crop = None
            self.original.update()
            self.preview.set_frame(None)
            return
        x, y, w, h = self.box
        center = x + w / 2, y + h / 2
        size = crop_size(self.first.shape[1::-1], output, percent)
        origin = bounds(center, size, self.first.shape[1::-1])
        self.original.crop = (*origin, *size)
        self.original.update()
        self.preview.set_frame(fit_image(cut(self.first, center, size), 720, 480))

    def start_export(self):
        try:
            output, percent, interval = self.settings()
        except ValueError as error:
            QMessageBox.critical(self, "Invalid Export Settings", str(error))
            return
        initial = self.source.with_name(self.source.stem + "_stable.mp4")
        path, _ = QFileDialog.getSaveFileName(
            self, "Save Stabilized Video", str(initial), "MP4 (*.mp4)",
            options=self.file_dialog_options)
        if not path:
            return
        destination = Path(path)
        if destination.suffix.lower() != ".mp4":
            destination = destination.with_suffix(".mp4")
            if destination.exists() and QMessageBox.question(
                    self, "Replace File", f"Replace {destination.name}?") != QMessageBox.StandardButton.Yes:
                return
        if destination.resolve() == self.source.resolve() or (
                destination.exists() and destination.samefile(self.source)):
            QMessageBox.critical(self, "Invalid Output Path", "Choose an output file different from the source video.")
            return
        self.cancel.clear()
        self.progress.setValue(0)
        self.status.setText("Reading video and reference images…")
        self.set_busy(True)
        references = tuple(self.edited_references.get(path, path) for path in self.references)
        args = (self.source, destination, self.box, references, output,
                percent, interval, self.events, self.cancel)
        self.worker = threading.Thread(
            target=self.run_export, args=args, daemon=True,
            kwargs={"background_weight": self.background.value() / 100})
        self.worker.start()

    def run_export(self, *args, **kwargs):
        try:
            missed = export_video(*args, **kwargs)
            self.events.put(("done", args[1], missed))
        except Cancelled:
            self.events.put(("cancelled",))
        except Exception as error:
            self.events.put(("error", str(error)))

    def set_busy(self, busy):
        for control in (self.open_button, self.ref_button, self.width, self.height,
                        self.percent, self.interval, self.background):
            control.setEnabled(not busy)
        self.clear_refs.setEnabled(bool(self.references) and not busy)
        self.export_button.setEnabled(self.box is not None and not busy)
        self.original.allow_selection = self.first is not None and not busy
        self.cancel_button.setEnabled(busy)
        self.play_button.setEnabled(self.destination is not None and not busy)

    def poll(self):
        while True:
            try:
                kind, *payload = self.events.get_nowait()
            except queue.Empty:
                return
            if kind == "preview":
                self.preview.set_frame(payload[0])
            elif kind == "progress":
                progress, status = payload
                self.progress.setValue(round(progress))
                self.status.setText(status)
            else:
                self.worker = None
                self.set_busy(False)
                if self.close_after_cancel:
                    self.close()
                    return
                if kind == "done":
                    self.destination, missed = payload
                    self.progress.setValue(100)
                    note = f" · {missed} template samples did not match" if missed else ""
                    self.status.setText(f"Exported {self.destination.name}{note}")
                    self.play_button.setEnabled(True)
                else:
                    self.progress.setValue(0)
                    self.status.setText("Export canceled." if kind == "cancelled" else "Export failed.")
                    if kind == "error":
                        QMessageBox.critical(self, "Export Failed", payload[0])

    def play(self):
        if not QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.destination))):
            QMessageBox.critical(self, "Could Not Play Video", str(self.destination))

    def closeEvent(self, event):
        if self.worker is None:
            event.accept()
            return
        event.ignore()
        if not self.close_after_cancel and QMessageBox.question(
                self, "Cancel Export", "Cancel the export and close the window?") == QMessageBox.StandardButton.Yes:
            self.close_after_cancel = True
            self.cancel.set()


if __name__ == "__main__":
    QLocale.setDefault(QLocale("en_US"))
    app = QApplication([])
    window = App()
    window.show()
    raise SystemExit(app.exec())
