"""Single-flight background persistence for image-centric manual sessions."""

import copy
import os
from dataclasses import dataclass
from types import SimpleNamespace

from PyQt5 import QtCore, QtWidgets

from ..label_file import LabelFile
from ..logger import logger
from .auto_labeling_commit_bridge import (
    AnnotationCommitBridgeError,
    AnnotationCommitBridgeV1,
    _canonical,
)


@dataclass(frozen=True)
class SaveSnapshot:
    generation: int
    context_id: int
    project_id: str
    session_id: str
    image_path: str
    label_path: str
    writer_kind: str
    payload: dict
    target: dict
    loaded_path: str
    loaded_digest: str
    pending_commit: object
    blocked: bool


class _SnapshotBridge(AnnotationCommitBridgeV1):
    """Reuse the commit protocol with plain data, never a live Qt widget."""

    def __init__(self, snapshot):
        super().__init__(
            SimpleNamespace(
                filename=snapshot.image_path,
                _loaded_label_path=snapshot.loaded_path,
                _loaded_label_document_digest=snapshot.loaded_digest,
                auto_labeling_commit_blocked=snapshot.blocked,
                auto_labeling_commit_error=None,
            )
        )
        self.loaded_save_target = dict(snapshot.target)
        self._pending_commit = copy.deepcopy(snapshot.pending_commit)
        self.checkpoint = None

    def _target(self, image_path):
        if _canonical(image_path) != _canonical(self.widget.filename):
            raise AnnotationCommitBridgeError("manual_save_image_mismatch")
        return self.loaded_save_target

    def _display_checkpoint(self, image_path, result, current):
        super()._display_checkpoint(image_path, result, current)
        self.checkpoint = (image_path, result, current)

    def recover(self):
        if not self.widget.auto_labeling_commit_blocked:
            return
        self.integrity_refresh()
        # Only our explicit recovery may rebase an old snapshot revision.
        target = self.loaded_save_target
        item = target["item_store"].read_item(target["image_id"])
        self.loaded_save_target = dict(
            target,
            item_revision=item["revision"],
            document_digest=item["staged_document_digest"],
            semantic_digest=item["staged_semantic_digest"],
        )


class _SaveThread(QtCore.QThread):
    def __init__(self, snapshot):
        super().__init__()
        self.snapshot = snapshot
        self.bridge = _SnapshotBridge(snapshot)
        self.label_file = None
        self.error = None

    def run(self):
        snapshot, bridge = self.snapshot, self.bridge
        try:
            store = snapshot.target["item_store"]
            # Acquire and release leases and SQLite connections on this thread.
            # Keep intent and checkpoint independent; do not pool transactions.
            with store.operation_scope("write", "manual_annotation_save"):
                bridge.recover()
                os.makedirs(
                    os.path.dirname(snapshot.label_path), exist_ok=True
                )
                label_file = LabelFile()
                label_file.save(
                    **snapshot.payload,
                    pre_document_digest=bridge.pre_document_digest(
                        snapshot.label_path
                    ),
                    before_write=lambda document, current: (
                        bridge.prepare_saved_label(
                            snapshot.writer_kind,
                            snapshot.image_path,
                            snapshot.label_path,
                            document,
                            current,
                        )
                    ),
                )
                bridge.publish_saved_label(
                    snapshot.writer_kind,
                    snapshot.image_path,
                    snapshot.label_path,
                )
                self.label_file = label_file
        except Exception as exc:
            self.error = exc
            bridge.mark_write_failure(
                exc, snapshot.image_path, snapshot.label_path
            )
            logger.exception("Background annotation persistence failed")


class AnnotationSaveController(QtCore.QObject):
    """Hold one detached save until its worker has released all resources."""

    finished = QtCore.pyqtSignal(bool)

    def __init__(self, widget):
        super().__init__(widget)
        self.widget = widget
        self.thread = None
        self.last_failed_snapshot = None
        self.last_failed_outcome = None

    @property
    def pending(self):
        return self.thread is not None

    def available(self):
        widget = self.widget
        context = getattr(widget, "auto_labeling_host_context", None)
        return bool(
            getattr(context, "background_annotation_save_enabled", False)
            and getattr(context, "session_purpose", None) == "labeling"
            and isinstance(
                widget.annotation_commit_bridge, AnnotationCommitBridgeV1
            )
            and not getattr(widget, "auto_labeling_audit_active", False)
            and not getattr(widget, "_sequence_presentation_session", None)
        )

    def request(self, filename, writer_kind):
        if self.pending:
            return False
        self.widget.dirty = True
        self.widget.actions.save.setEnabled(True)
        try:
            return self._request(filename, writer_kind)
        except Exception as exc:
            logger.exception("Cannot create annotation save snapshot")
            self.widget.status("无法开始保存标注：" + str(exc))
            return False

    def _request(self, filename, writer_kind):
        widget = self.widget
        context = widget.auto_labeling_host_context
        manager = getattr(widget.auto_labeling_widget, "model_manager", None)
        lease = getattr(manager, "inference_lease", None)
        if getattr(lease, "is_active", False) and not getattr(
            widget, "_applying_auto_labeling_result", False
        ):
            widget.status("推理正在运行，请等待结果返回后保存")
            return False
        bridge = widget.annotation_commit_bridge
        target = bridge.loaded_save_target
        if (
            not target
            or target["label_path"] != _canonical(filename)
            or target["project_id"] != context.project_id
            or target["session_id"] != context.active_session_id
            or target["sink"] is not context.annotation_commit_sink
            or target["item_store"] is not context.annotation_item_store
        ):
            widget.status("保存上下文已变化，请重新加载当前图片")
            return False
        record = context.image_records_by_path.get(_canonical(widget.filename))
        if (
            record is None
            or record.image_id != target["image_id"]
            or getattr(context.annotation_session_lease, "released", True)
        ):
            widget.status("标注会话权限已失效，未开始保存")
            return False
        snapshot = SaveSnapshot(
            widget._annotation_edit_generation,
            id(context),
            context.project_id,
            context.active_session_id,
            widget.filename,
            _canonical(filename),
            writer_kind,
            copy.deepcopy(widget.annotation_save_payload(filename)),
            dict(target),
            widget._loaded_label_path,
            widget._loaded_label_document_digest,
            bridge.pending_commit,
            widget.auto_labeling_commit_blocked,
        )
        self._was_enabled = widget.isEnabled()
        self._actions = [
            (action, action.isEnabled())
            for action in widget.findChildren(QtWidgets.QAction)
        ]
        self.thread = _SaveThread(snapshot)
        self.thread.finished.connect(self._finished)
        try:
            widget.setEnabled(False)
            for action, _enabled in self._actions:
                action.setEnabled(False)
            controller = widget.empty_annotation_controller
            controller.invalidate_status()
            controller.set_row_status(widget.filename, "saving")
            widget.status("正在保存标注，请等待写入完成...")
            self.thread.start()
        except Exception as exc:
            self.thread.error = exc
            self._finished()
        return True

    @QtCore.pyqtSlot()
    def _finished(self):
        thread, self.thread = self.thread, None
        snapshot = thread.snapshot
        widget = self.widget
        context = widget.auto_labeling_host_context
        same_identity = (
            id(context) == snapshot.context_id
            and getattr(context, "project_id", None) == snapshot.project_id
            and getattr(context, "active_session_id", None)
            == snapshot.session_id
            and widget.filename == snapshot.image_path
        )
        same_generation = (
            widget._annotation_edit_generation == snapshot.generation
        )
        success = thread.error is None and same_identity and same_generation
        widget.setEnabled(self._was_enabled)
        for action, enabled in self._actions:
            action.setEnabled(enabled)
        self._actions = []
        try:
            self._apply_outcome(thread, same_identity, success)
        except Exception:
            logger.exception("Cannot display annotation save result")
            if same_identity:
                widget.dirty = True
                widget.actions.save.setEnabled(True)
            success = False
        finally:
            self.last_failed_snapshot = None if success else snapshot
            self.last_failed_outcome = None if success else thread.bridge
            thread.deleteLater()
            if not success:
                logger.warning("Annotation save incomplete: %s", thread.error)
            widget.empty_annotation_controller.refresh_action()
            self.finished.emit(success)

    def _apply_outcome(self, thread, same_identity, success):
        widget = self.widget
        snapshot, outcome = thread.snapshot, thread.bridge
        if same_identity:
            bridge = widget.annotation_commit_bridge
            bridge._pending_commit = outcome.pending_commit
            bridge.loaded_save_target = outcome.loaded_save_target
            widget._loaded_label_path = outcome.widget._loaded_label_path
            widget._loaded_label_document_digest = (
                outcome.widget._loaded_label_document_digest
            )
            widget.auto_labeling_commit_blocked = (
                outcome.widget.auto_labeling_commit_blocked
            )
            widget.auto_labeling_commit_error = (
                outcome.widget.auto_labeling_commit_error
            )
            if thread.label_file is not None:
                widget.label_file = thread.label_file
            if success:
                widget.add_recent_file(snapshot.label_path)
                items = widget.file_list_widget.findItems(
                    snapshot.image_path, QtCore.Qt.MatchExactly
                )
                for item in items:
                    item.setCheckState(QtCore.Qt.Checked)
                if outcome.checkpoint is not None:
                    bridge._display_checkpoint(*outcome.checkpoint)
                widget.set_clean()
                widget.status("标注已保存")
            else:
                widget.dirty = True
                widget.actions.save.setEnabled(True)
                widget.empty_annotation_controller.set_row_status(
                    snapshot.image_path, "save_failed"
                )
                widget.status(
                    "标注未保存，请重试："
                    + str(thread.error or "保存期间标注已变化")
                )
