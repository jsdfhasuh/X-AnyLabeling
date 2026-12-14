"""Prepare ordinary-session image loads without waiting on storage in Qt slots."""

import os
from dataclasses import dataclass
from types import SimpleNamespace

from PyQt5 import QtCore

from .. import utils
from ..label_file import LabelFile
from .auto_labeling_commit import resolve_existing_label
from .auto_labeling_commit_bridge import AnnotationCommitBridgeV1
from .interaction_performance import get_diagnostics as _diagnostics


# A dialog can be deleted while a cancelled read finishes. Keep QThreads alive
# independently until they have released their leases and emitted finished.
_workers = set()


@dataclass
class PreparedLoad:
    filename: str
    label_path: str
    label_file: object
    image_data: bytes
    image: object
    pil_image: object
    current: object
    target: dict
    draft: object = None
    display: object = None


def load_display(context, target, current):
    """Use inheritance and review information only for this exact image version."""
    image_id = target["image_id"]

    def matches(snapshot):
        return (
            snapshot is not None
            and snapshot["image_id"] == image_id
            and snapshot["revision"] == target["item_revision"]
            and snapshot["document_digest"] == current.document_digest
            and snapshot["semantic_digest"] == current.semantic_digest
        )

    display = getattr(context, "_initial_display_snapshots", {}).get(image_id)
    if matches(display):
        return display
    reader = getattr(context, "read_annotation_display_snapshot", None)
    if current.presence == "VALID_EMPTY" and callable(reader):
        display = reader(image_id)
        if matches(display):
            return display
    return None


def prepare_load(filename, output_dir, context, draft=None):
    label_path = os.path.splitext(filename)[0] + LabelFile.suffix
    if output_dir:
        label_path = os.path.join(output_dir, os.path.basename(label_path))
    if draft is not None:
        image_data = draft["image_data"]
        image = utils.decode_image_for_labeling(image_data)
        pil_image = utils.img_data_to_pil(image_data)
        pil_image.load()
        label = LabelFile()
        label.filename = label_path
        label.shapes = draft["payload"]["shapes"]
        label.other_data = draft["payload"]["other_data"]
        label.flags = draft["payload"]["flags"]
        return PreparedLoad(
            filename, label_path, label, image_data, image, pil_image,
            SimpleNamespace(document_digest=draft["loaded_digest"]),
            draft["target"], draft,
        )
    for _attempt in range(2):
        before = resolve_existing_label(label_path)
        label = None
        if os.path.isfile(label_path):
            label = LabelFile(
                label_path, os.path.dirname(filename) if output_dir else None,
                capture_audit=True,
            )
            image_data = label.image_data
        else:
            image_data = LabelFile.load_image_file(filename)
        image = utils.decode_image_for_labeling(image_data)
        pil_image = utils.img_data_to_pil(image_data)
        pil_image.load()
        owner = SimpleNamespace(
            filename=filename, auto_labeling_host_context=context,
            annotation_save_pending=False,
        )
        baseline = getattr(context, "annotation_load_baseline", None)
        target = baseline(filename) if callable(baseline) else None
        # Reuse only a frozen, observed document/revision pair. This hint is
        # never save authority: prepare validates the item revision and disk.
        # Confirming an existing empty label can change only its revision.
        if (target is None or before.presence == "VALID_EMPTY"
                or target["document_digest"] != before.document_digest
                or target["semantic_digest"] != before.semantic_digest):
            target = AnnotationCommitBridgeV1(owner)._target(filename)
        current = resolve_existing_label(label_path)
        if before.document_digest != current.document_digest:
            continue
        if (target["document_digest"] != current.document_digest
                or target["semantic_digest"] != current.semantic_digest):
            raise ValueError("标注文件与会话版本不一致，请检查外部修改")
        if label is not None:
            if (label.semantic_digest is not None
                    and label.semantic_digest != current.semantic_digest):
                continue
            # Only dictionaries, bytes and independently owned images cross
            # the boundary. Shape/QPoint instances are rebuilt by the GUI.
            label.shapes = [shape.to_dict() for shape in label.shapes]
        display = load_display(context, target, current)
        return PreparedLoad(
            filename, label_path, label, image_data, image, pil_image,
            current, target, display=display,
        )
    raise ValueError("标注在加载过程中发生变化，请重试")


class _LoadThread(QtCore.QThread):
    def __init__(self, filename, output_dir, context, token, trace, draft=None):
        super().__init__()
        self.filename, self.output_dir = filename, output_dir
        self.context, self.token, self.trace = context, token, trace
        self.draft = draft
        self.result = self.error = None

    def run(self):
        diagnostics = _diagnostics()
        try:
            if diagnostics is None:
                self.result = prepare_load(
                    self.filename, self.output_dir, self.context, self.draft
                )
            else:
                with diagnostics.request_scope(self.trace):
                    diagnostics.milestone("annotation.load.worker_started")
                    with diagnostics.span("annotation.load.prepare"):
                        self.result = prepare_load(
                            self.filename, self.output_dir, self.context, self.draft
                        )
                    diagnostics.milestone("annotation.load.worker_finished")
        except Exception as exc:
            self.error = exc


class AnnotationLoadController(QtCore.QObject):
    finished = QtCore.pyqtSignal(bool)
    idle = QtCore.pyqtSignal()

    def __init__(self, widget):
        super().__init__(widget)
        self.widget = widget
        self.thread = None
        self.serial = 0
        self.target = None
        self._request = None

    def available(self):
        widget = self.widget
        context = getattr(widget, "auto_labeling_host_context", None)
        return bool(
            getattr(context, "background_annotation_save_enabled", False)
            and getattr(context, "session_purpose", None) == "labeling"
            and not getattr(widget, "auto_labeling_audit_active", False)
            and not getattr(widget, "_sequence_presentation_session", None)
        )

    @property
    def pending(self):
        return self.thread is not None

    def invalidate(self):
        self.serial += 1
        self.target = self._request = None

    def _identity(self):
        context = self.widget.auto_labeling_host_context
        return (id(context), getattr(context, "project_id", None),
                getattr(context, "active_session_id", None))

    def request(self, filename):
        if not self.available():
            return None
        filename = str(filename)
        saver = self.widget.annotation_save_controller
        if not saver.can_navigate(filename):
            return None
        self.serial += 1
        self.target = filename
        diagnostics = _diagnostics()
        trace = diagnostics.new_request(
            "load", identity=self._identity() + (filename,)
        ) if diagnostics else {}
        if diagnostics:
            diagnostics.milestone("annotation.load.requested", trace)
        self._request = (filename, self.serial, self._identity(), trace)
        self.widget.status("正在加载图片...")
        self._start()
        return self.serial

    def _start(self):
        if self.thread is not None or self._request is None:
            return
        filename, token, identity, trace = self._request
        self._request = None
        thread = _LoadThread(
            filename, self.widget.output_dir,
            self.widget.auto_labeling_host_context, (token, identity), trace,
            self.widget.annotation_save_controller.load_draft(filename),
        )
        self.thread = thread
        _workers.add(thread)
        thread.finished.connect(self._ready)
        thread.finished.connect(lambda: _workers.discard(thread))
        thread.finished.connect(thread.deleteLater)
        thread.start()

    def _ready(self):
        thread, self.thread = self.thread, None
        token, identity = thread.token
        if token == self.serial and identity == self._identity():
            success = False
            try:
                if thread.error is not None:
                    raise thread.error
                # Capture the latest generation after preparation, so edits
                # made while decoding are included in the departing draft.
                if self.widget.annotation_save_controller.leave_current(
                        thread.filename):
                    self.widget.canvas._annotation_load_trace = thread.trace
                    success = bool(self.widget.load_file(
                        thread.filename, _prepared=thread.result
                    ))
                    diagnostics = _diagnostics()
                    if diagnostics:
                        diagnostics.milestone(
                            "annotation.load.canvas_available", thread.trace,
                            success=success,
                        )
                    self.widget.status("图片已加载")
            except Exception as exc:
                self.widget.status("无法加载图片：" + str(exc))
                self.widget._restore_annotation_file_selection()
            finally:
                self.target = None
                self.finished.emit(success)
        self._start()
        if self.thread is None:
            self.idle.emit()
