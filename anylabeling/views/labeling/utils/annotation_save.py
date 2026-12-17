"""Ordered, bounded persistence for image-centric manual sessions."""

import copy
import os
import sys
from collections import deque
from dataclasses import dataclass, field, replace
from types import SimpleNamespace

from PyQt5 import QtCore, QtWidgets

from ..label_file import LabelFile
from ..logger import logger
from ..shape import Shape
from .auto_labeling_commit_bridge import (
    AnnotationCommitBridgeError,
    AnnotationCommitBridgeV1,
    _canonical,
)
from .annotation_pause import SavePauseBar
from .interaction_performance import get_diagnostics
from .auto_labeling_commit import resolve_existing_label


def _content_conflict(error):
    while error is not None:
        if getattr(error, "code", None) in {
            "conflict_pre_document_digest", "manual_commit_pre_digest_conflict",
            "manual_commit_pending_disk_mismatch",
            "post_write_document_digest_mismatch",
            "post_write_semantic_digest_mismatch",
        }:
            return True
        error = getattr(error, "__cause__", None)
    return False


def format_save_failure(image_path, error):
    """Include the underlying write error when the commit protocol wraps it."""
    name = os.path.basename(image_path) if image_path else "未知图片"
    prefix = f"保存失败：{name} — "
    if isinstance(error, str):
        return prefix + error
    details = []
    seen = set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        cause = error.__cause__ or (
            None if error.__suppress_context__ else error.__context__
        )
        description = str(error)
        if getattr(error, "winerror", None) is not None:
            if "WinError" not in description:
                description = f"[WinError {error.winerror}] {description}"
            for note in getattr(error, "__notes__", ()):
                description += f"（{note}）"
        if cause is None or description != str(cause) or id(cause) in seen:
            if (isinstance(error, AnnotationCommitBridgeError)
                    and cause is not None and error.detail == str(cause)):
                description = error.code
            kind = type(error).__name__
            details.append(f"{kind}: {description}" if description else kind)
        error = cause
    return prefix + "；".join(reversed(details))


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
    trace: dict = field(default_factory=dict)
    task_id: int = 0
    predecessor: int = 0
    size_bytes: int = 0
    recovery_checkpoint: object = None
    display_signature_reader: object = None
    source_image_path: str = ""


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
        self.snapshot_checkpoint = snapshot.recovery_checkpoint

    def _target(self, image_path):
        if _canonical(image_path) != _canonical(self.widget.filename):
            raise AnnotationCommitBridgeError("manual_save_image_mismatch")
        return self.loaded_save_target

    def _display_checkpoint(self, image_path, result, current):
        super()._display_checkpoint(image_path, result, current)
        self.checkpoint = (image_path, result, current)

    def recover(self):
        if self.snapshot_checkpoint is not None:
            image_path, result, expected = self.snapshot_checkpoint
            current = resolve_existing_label(self.loaded_save_target["label_path"])
            item = self.loaded_save_target["item_store"].read_item(
                self.loaded_save_target["image_id"]
            )
            if (current.document_digest != expected.document_digest
                    or current.semantic_digest != expected.semantic_digest):
                raise AnnotationCommitBridgeError("manual_commit_pending_disk_mismatch")
            if (item["revision"] != result[1]["revision"]
                    or item.get("commit_receipt") != result[1].get("commit_receipt")):
                raise AnnotationCommitBridgeError("manual_commit_recovery_failed")
            self._display_checkpoint(image_path, result, current)
            return True
        if not self.widget.auto_labeling_commit_blocked:
            return False
        result = self.integrity_refresh()
        # Only our explicit recovery may rebase an old snapshot revision.
        target = self.loaded_save_target
        item = target["item_store"].read_item(target["image_id"])
        self.loaded_save_target = dict(
            target,
            item_revision=item["revision"],
            document_digest=item["staged_document_digest"],
            semantic_digest=item["staged_semantic_digest"],
        )
        if isinstance(result, tuple):
            current = resolve_existing_label(target["label_path"])
            self._display_checkpoint(self.widget.filename, result, current)
            return True
        return False


class _SaveThread(QtCore.QThread):
    def __init__(self, snapshot):
        super().__init__()
        self.snapshot = snapshot
        self.bridge = _SnapshotBridge(snapshot)
        self.label_file = None
        self.error = None
        self.display_signature = None

    def run(self):
        diagnostics = get_diagnostics()
        if diagnostics is None:
            self._persist()
            self._capture_display_signature()
            return
        with diagnostics.request_scope(self.snapshot.trace):
            diagnostics.milestone("annotation.save.worker_started")
            with diagnostics.span("annotation.save.worker"):
                self._persist()
                self._capture_display_signature()
            diagnostics.milestone(
                "annotation.save.worker_finished", success=self.error is None
            )

    def _capture_display_signature(self):
        reader = self.snapshot.display_signature_reader
        if self.error is not None or not callable(reader) or self.bridge.checkpoint is None:
            return
        try:
            before = reader(self.snapshot.target["image_id"])
            current = resolve_existing_label(self.snapshot.label_path)
            after = reader(self.snapshot.target["image_id"])
            expected = self.bridge.checkpoint[2]
            if (before == after and current.document_digest == expected.document_digest
                    and current.semantic_digest == expected.semantic_digest):
                self.display_signature = after
        except (OSError, ValueError):
            # A presentation hint cannot revoke a durable save.
            pass

    def _persist(self):
        snapshot, bridge = self.snapshot, self.bridge
        try:
            store = snapshot.target["item_store"]
            # Acquire and release leases and SQLite connections on this thread.
            # Keep intent and checkpoint independent; do not pool transactions.
            with store.operation_scope("write", "manual_annotation_save"):
                if bridge.recover():
                    self.label_file = LabelFile(
                        snapshot.label_path, os.path.dirname(snapshot.image_path)
                    )
                    return
                os.makedirs(
                    os.path.dirname(snapshot.label_path), exist_ok=True
                )
                label_file = LabelFile()
                label_file.save(
                    **snapshot.payload,
                    retry_busy=True,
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
            logger.exception("Background annotation persistence failed for %s",
                             snapshot.source_image_path or snapshot.image_path)


def _snapshot_size(value):
    """Conservative accounting including containers and embedded image bytes."""
    size = sys.getsizeof(value)
    if isinstance(value, dict):
        size += sum(_snapshot_size(k) + _snapshot_size(v) for k, v in value.items())
    elif isinstance(value, (tuple, list)):
        size += sum(_snapshot_size(v) for v in value)
    return size


class AnnotationSaveController(QtCore.QObject):
    """Keep editing independent of ordered, versioned durable completions."""

    # This signal means the queue drained, or stopped on a retained failure.
    finished = QtCore.pyqtSignal(bool)
    task_finished = QtCore.pyqtSignal(str, int, bool)
    save_failed_detail = QtCore.pyqtSignal(str)
    MAX_TASKS = 32
    MAX_BYTES = 64 * 1024 * 1024
    MAX_DRAFTS = 16
    MAX_BASELINES = 64

    def __init__(self, widget):
        super().__init__(widget)
        self.widget = widget
        self.thread = None
        self.queue = deque()
        self.queued_bytes = 0
        self.paused = False
        self._backpressure = False
        self.closing = False
        self._serial = 0
        self._latest = {}
        self._durable = {}
        self.drafts = {}
        self.draft_bytes = 0
        self.last_failed_snapshot = None
        self.last_failed_outcome = None
        self.failure_message = ""
        self.last_request_error = ""
        self.conflict = False
        self.pause_bar = SavePauseBar(self)

    def report_request_failure(self, error):
        path = self.widget.filename
        context = getattr(self.widget, "auto_labeling_host_context", None)
        records = getattr(context, "image_records_by_path", {})
        record = records.get(_canonical(path)) if path else None
        message = format_save_failure(getattr(record, "source_image_path", "") or path, error)
        self.last_request_error = message
        self.save_failed_detail.emit(message)
        self.widget.status(message, 0)
        return message

    def _queue_status(self, message):
        if self.paused and self.failure_message:
            detail = self.failure_message
            if message != detail:
                detail = f"{message}。{detail}"
            self.widget.status(detail, 0)
        else:
            self.widget.status(message)

    @property
    def pending(self):
        return self.thread is not None or (bool(self.queue) and not self.paused)

    @property
    def has_work(self):
        return self.thread is not None or bool(self.queue)

    @property
    def full(self):
        return (self._backpressure
                or len(self.queue) + int(self.thread is not None) >= self.MAX_TASKS
                or self.queued_bytes + self.draft_bytes >= self.MAX_BYTES)

    @property
    def current_is_durable(self):
        filename = _canonical(self.widget.filename or "")
        return any(key[:3] == self._identity() and key[-1] == filename
                   and value[2] == self.widget._annotation_edit_generation
                   for key, value in self._durable.items())

    @property
    def edit_allowed(self):
        return not (self.closing or self.full)

    def _draft_key(self, filename):
        return self._identity() + (_canonical(filename),)

    def _prune_baselines(self):
        active = {self._key(s) for s in self.queue}
        if self.thread is not None:
            active.add(self._key(self.thread.snapshot))
        paths = {key[-1] for key in self.drafts}
        paths.add(_canonical(self.widget.filename or ""))
        loader = getattr(self.widget, "annotation_load_controller", None)
        if getattr(loader, "target", None):
            paths.add(_canonical(loader.target))
        for key in list(self._durable):
            if len(self._durable) <= self.MAX_BASELINES:
                break
            if key not in active and key[-1] not in paths:
                self._durable.pop(key)
                self._latest.pop(key, None)

    def can_navigate(self, filename):
        if self.closing:
            self._queue_status("正在关闭，请等待保存完成")
            return False
        if self.full and self._draft_key(filename) not in self.drafts:
            self._queue_status("保存队列已满，完成保存后可继续切图")
            return False
        return True

    def load_draft(self, filename):
        draft = self.drafts.get(self._draft_key(filename))
        if draft is None:
            return None
        # Services retain identity; all editable data is detached.
        return dict(draft, payload=copy.deepcopy(draft["payload"]),
                    undo=copy.deepcopy(draft["undo"]),
                    target=dict(draft["target"]))

    def _generation_queued(self):
        tasks = list(self.queue)
        if self.thread is not None:
            tasks.append(self.thread.snapshot)
        return any(self._current(s)
                   and s.generation == self.widget._annotation_edit_generation
                   for s in tasks)

    def leave_current(self, filename):
        widget = self.widget
        if not self.can_navigate(filename):
            return False
        if not widget.filename or not widget.dirty:
            return True
        if _canonical(filename) == _canonical(widget.filename):
            # Reloading a dirty image must restore its own draft too.
            return False
        key = self._draft_key(widget.filename)
        if key not in self.drafts and len(self.drafts) >= self.MAX_DRAFTS:
            self._queue_status("待保存图片已达上限，请等待保存后再切图")
            return False
        bridge = widget.annotation_commit_bridge
        try:
            payload = copy.deepcopy(widget.annotation_save_payload(widget.get_label_file()))
        except Exception as exc:
            self.report_request_failure(exc)
            return False
        draft = dict(
            payload=payload,
            image_data=widget.image_data,
            undo=[[s.to_dict() for s in entry] for entry in widget.canvas.shapes_backups],
            selected=[widget.canvas.shapes.index(s) for s in widget.canvas.selected_shapes
                      if s in widget.canvas.shapes],
            zoom=(widget.zoom_mode, widget.zoom_widget.value()),
            scroll={o: bar.value() for o, bar in widget.scroll_bars.items()},
            generation=widget._annotation_edit_generation,
            target=dict(bridge.loaded_save_target),
            loaded_path=widget._loaded_label_path,
            loaded_digest=widget._loaded_label_document_digest,
            **self._recovery_state(),
        )
        size = _snapshot_size(draft["payload"]) + _snapshot_size(draft["undo"])
        size += _snapshot_size(draft["image_data"]) + _snapshot_size(draft["selected"])
        old_draft = self.drafts.get(key)
        old_size = (old_draft or {}).get("size_bytes", 0)
        # Reserve the draft before enqueue, so both allocations count toward
        # one limit; refusal leaves the visible image and graph untouched.
        if self.queued_bytes + self.draft_bytes - old_size + size > self.MAX_BYTES:
            self._queue_status("待保存草稿达到内存上限，当前图已保留，请等待保存")
            return False
        self.draft_bytes += size - old_size
        draft["size_bytes"] = size
        self.drafts[key] = draft
        if not self._generation_queued() and not self.current_is_durable:
            if not self.request(widget.get_label_file(), "MANUAL_SAVE", retry=False):
                self.draft_bytes -= size - old_size
                self.drafts.pop(key)
                if old_draft is not None:
                    self.drafts[key] = old_draft
                return False
        return True

    def restore_loaded(self, draft=None):
        widget = self.widget
        self._prune_baselines()
        bridge = widget.annotation_commit_bridge
        if draft is None:
            widget.auto_labeling_commit_blocked = False
            widget.auto_labeling_commit_error = None
            bridge._pending_commit = None
            widget.actions.save.setEnabled(widget.dirty)
            return
        widget._annotation_edit_generation = draft["generation"]
        widget.canvas.shapes_backups = [
            [Shape().load_from_dict(s) for s in entry] for entry in draft["undo"]
        ]
        widget.shape_selection_changed([
            widget.canvas.shapes[i] for i in draft["selected"]
            if i < len(widget.canvas.shapes)
        ])
        widget.zoom_mode = draft["zoom"][0]
        widget.set_zoom(draft["zoom"][1])
        for orientation, value in draft["scroll"].items():
            widget.set_scroll(orientation, value)
        bridge._pending_commit = copy.deepcopy(draft["pending_commit"])
        widget.auto_labeling_commit_blocked = draft["blocked"]
        widget.auto_labeling_commit_error = copy.deepcopy(draft["error"])
        durable = next((value for key, value in self._durable.items()
                        if key[:3] == self._identity()
                        and key[-1] == _canonical(widget.filename)), None)
        if durable is not None:
            outcome = durable[1]
            bridge.loaded_save_target = dict(outcome.loaded_save_target)
            widget._loaded_label_path = outcome.widget._loaded_label_path
            widget._loaded_label_document_digest = outcome.widget._loaded_label_document_digest
        failed = self.last_failed_snapshot
        if failed is not None and self._current(failed):
            outcome = self.last_failed_outcome
            bridge._pending_commit = copy.deepcopy(outcome.pending_commit)
            widget.auto_labeling_commit_blocked = outcome.widget.auto_labeling_commit_blocked
            widget.auto_labeling_commit_error = outcome.widget.auto_labeling_commit_error
        widget.dirty = not self.current_is_durable
        widget.actions.save.setEnabled(widget.dirty)
        widget.actions.undo.setEnabled(widget.canvas.is_shape_restorable)
        widget.paint_canvas()

    def eventFilter(self, owner, event):
        window = getattr(owner, "window", None)
        try:
            relevant = callable(window) and window() is self.widget.window()
        except RuntimeError:
            # Qt can deliver final child events during parent destruction.
            return False
        if not relevant:
            return False
        if (event.type() == QtCore.QEvent.KeyPress
                and event.key() == QtCore.Qt.Key_Escape
                and self.has_work and not self.widget.canvas.current):
            self.widget.window().close()
            return True
        if self.edit_allowed or not self.available():
            return False
        if event.type() in (QtCore.QEvent.KeyPress, QtCore.QEvent.ShortcutOverride):
            view_keys = {QtCore.Qt.Key_Escape, QtCore.Qt.Key_Control,
                         QtCore.Qt.Key_Shift, QtCore.Qt.Key_Alt}
            if event.modifiers() & QtCore.Qt.ControlModifier and event.key() in (
                    QtCore.Qt.Key_C, QtCore.Qt.Key_S, QtCore.Qt.Key_Plus,
                    QtCore.Qt.Key_Minus, QtCore.Qt.Key_Equal):
                return False
            if event.key() not in view_keys:
                event.accept()
                self._queue_status("保存队列已满或正在关闭，请等待保存；仍可滚轮查看")
                return True
        if event.type() in (QtCore.QEvent.MouseButtonPress,
                            QtCore.QEvent.MouseButtonDblClick):
            if (owner is self.widget.canvas
                    and event.button() == QtCore.Qt.LeftButton):
                self._queue_status("保存队列已满或正在关闭，请等待保存")
                return True
        editors = (self.widget.flag_widget,
                   getattr(self.widget, "scroll_area", None))
        if event.type() in (QtCore.QEvent.MouseButtonPress,
                            QtCore.QEvent.MouseButtonDblClick,
                            QtCore.QEvent.Wheel):
            if any(panel is not None and (owner is panel or panel.isAncestorOf(owner))
                   for panel in editors if isinstance(owner, QtWidgets.QWidget)):
                return True
        if (event.type() == QtCore.QEvent.Drop
                and isinstance(owner, QtWidgets.QWidget)
                and self.widget.label_list.isAncestorOf(owner)):
            return True
        if owner is self.widget.shape_text_edit and event.type() in (
                QtCore.QEvent.InputMethod, QtCore.QEvent.Drop):
            return True
        return False

    def available(self):
        widget = self.widget
        context = getattr(widget, "auto_labeling_host_context", None)
        return bool(
            getattr(context, "background_annotation_save_enabled", False)
            and getattr(context, "session_purpose", None) == "labeling"
            and isinstance(widget.annotation_commit_bridge, AnnotationCommitBridgeV1)
            and not getattr(widget, "auto_labeling_audit_active", False)
            and not getattr(widget, "_sequence_presentation_session", None)
        )

    def _identity(self):
        context = self.widget.auto_labeling_host_context
        return (id(context), getattr(context, "project_id", None),
                getattr(context, "active_session_id", None))

    @staticmethod
    def _key(snapshot):
        return (snapshot.context_id, snapshot.project_id, snapshot.session_id,
                snapshot.target["image_id"], _canonical(snapshot.image_path))

    def _current(self, snapshot):
        return (self._identity() == (snapshot.context_id, snapshot.project_id,
                                    snapshot.session_id)
                and _canonical(self.widget.filename or "")
                == _canonical(snapshot.image_path))

    def _duplicate(self, filename, generation, writer_kind):
        tasks = list(self.queue)
        if self.thread is not None:
            tasks.append(self.thread.snapshot)
        return any(self._current(s) and s.label_path == _canonical(filename)
                   and s.generation == generation and s.writer_kind == writer_kind
                   for s in tasks)

    def _recovery_state(self):
        widget = self.widget
        pending = widget.annotation_commit_bridge.pending_commit
        failed = self.last_failed_snapshot
        # The head owns its recovery receipt until the retry completes.
        # Never copy it into a new version or its navigation draft.
        if (failed is not None and self._current(failed)
                and failed.pending_commit == pending
                and failed.blocked == widget.auto_labeling_commit_blocked):
            return dict(pending_commit=None, blocked=False, error=None)
        return dict(
            pending_commit=pending,
            blocked=widget.auto_labeling_commit_blocked,
            error=copy.deepcopy(widget.auto_labeling_commit_error),
        )

    def _check_conflict(self, head):
        widget = self.widget
        context = widget.auto_labeling_host_context
        if (
            not self.paused or not self.conflict or not self.queue
            or self.queue[0] is not head or self.thread is not None
            or widget.annotation_load_controller.pending
            or self._identity() != self._key(head)[:3]
            or head.target["item_store"] is not context.annotation_item_store
            or getattr(context.annotation_session_lease, "released", True)
        ):
            raise ValueError("当前会话或待保存任务已变化，请重新核对")
        record = context.image_records_by_path.get(_canonical(head.image_path))
        if (
            record is None or record.image_id != head.target["image_id"]
            or _canonical(record.canonical_session_label_path) != head.label_path
        ):
            raise ValueError("失败图片与会话不匹配")
        return context

    def resolve_conflict(self):
        head = self.last_failed_snapshot
        try:
            self._check_conflict(head)
            prepared = self.pause_bar.preview(head)
            if prepared is None:
                return False
            context = self._check_conflict(head)
            pending = (head.pending_commit or {}).get("event")
            item = context.annotation_item_store.adopt_session_label(
                head.target, pending, prepared.current
            )
        except Exception as exc:
            name = os.path.basename(head.source_image_path or head.image_path) if head else ""
            self.widget.status(f"{name} 未采用，已保留草稿：{exc}")
            return False

        # Only now is the reviewed revision durable. Leave other drafts and
        # their predecessor chains untouched, including unqueued canvas edits.
        key = self._key(head)
        self.queue = deque(task for task in self.queue if self._key(task) != key)
        self.queued_bytes = sum(task.size_bytes for task in self.queue)
        draft = self.drafts.pop(self._draft_key(head.image_path), None)
        if draft is not None:
            self.draft_bytes -= draft["size_bytes"]
        self._durable.pop(key, None)
        self._latest.pop(key, None)
        context._load_baselines.pop(item["image_id"], None)
        context._initial_display_snapshots.pop(item["image_id"], None)
        self.last_failed_outcome = self.last_failed_snapshot = None
        self.failure_message = ""
        self.paused = self.conflict = self._backpressure = False
        self.pause_bar.refresh()
        widget = self.widget
        current = prepared.current
        prepared.target.update(
            item_revision=item["revision"],
            document_digest=current.document_digest,
            semantic_digest=current.semantic_digest,
        )
        display = context.annotation_display_snapshot_from_checkpoint(
            item, current.presence, current.document_digest, current.semantic_digest
        )
        if self._current(head):
            prepared.display = display
            widget.load_file(head.image_path, _prepared=prepared)
        else:
            widget.empty_annotation_controller.accept_checkpoint(
                context, head.image_path, display
            )
        widget.status("已采用核对过的会话标注，关闭时同步到工程")
        self._start_next()
        return True

    def resume(self):
        if not self.paused:
            return False
        widget = self.widget
        save_current = (
            widget.dirty and not self.current_is_durable
            and not self._generation_queued()
        )
        self.paused = False
        self.pause_bar.refresh()
        self._start_next()
        if save_current:
            return self.request(
                widget.get_label_file(), "MANUAL_SAVE", retry=False
            )
        return True

    def request(self, filename, writer_kind, *, retry=True):
        widget = self.widget
        self.last_request_error = ""
        try:
            if self.paused and retry and writer_kind == "MANUAL_SAVE":
                return self.resume()
            if (writer_kind == "MANUAL_SAVE" and self._generation_queued()
                    or self._duplicate(filename, widget._annotation_edit_generation, writer_kind)):
                return True
            widget.dirty = True
            widget.actions.save.setEnabled(True)
            return self._request(filename, writer_kind)
        except Exception as exc:
            detail = self.report_request_failure(exc)
            logger.exception(detail)
            return False

    def _request(self, filename, writer_kind):
        widget = self.widget
        widget.canvas.installEventFilter(self)
        widget.shape_text_edit.installEventFilter(self)
        QtWidgets.QApplication.instance().installEventFilter(self)
        context = widget.auto_labeling_host_context
        manager = getattr(widget.auto_labeling_widget, "model_manager", None)
        lease = getattr(manager, "inference_lease", None)
        if getattr(lease, "is_active", False) and not getattr(
                widget, "_applying_auto_labeling_result", False):
            widget.status("推理正在运行，请等待结果返回后保存")
            return False
        bridge = widget.annotation_commit_bridge
        target = bridge.loaded_save_target
        if (not target or target["label_path"] != _canonical(filename)
                or target["project_id"] != context.project_id
                or target["session_id"] != context.active_session_id
                or target["sink"] is not context.annotation_commit_sink
                or target["item_store"] is not context.annotation_item_store):
            self.report_request_failure("保存上下文已变化，请重新加载当前图片")
            return False
        record = context.image_records_by_path.get(_canonical(widget.filename))
        if (record is None or record.image_id != target["image_id"]
                or getattr(context.annotation_session_lease, "released", True)):
            self.report_request_failure("标注会话权限已失效，未开始保存")
            return False
        if self.full:
            self._queue_status("保存队列已满，当前修改仍在内存，请等待后再保存")
            return False
        diagnostics = get_diagnostics()
        trace = diagnostics.new_request(
            "save", identity=(context.project_id, context.active_session_id,
                              target["image_id"]),
            generation=widget._annotation_edit_generation,
        ) if diagnostics else {}
        if diagnostics:
            diagnostics.milestone("annotation.save.requested", trace)
        payload = copy.deepcopy(widget.annotation_save_payload(filename))
        validate = getattr(target["sink"], "validate_document", None)
        if validate:
            try:
                validate(target["image_id"], {"shapes": payload["shapes"],
                    "imageWidth": payload["image_width"], "imageHeight": payload["image_height"]})
            except (ValueError, OSError) as exc:
                self.report_request_failure(exc)
                return False  # No pending intent: the current draft can be corrected immediately.
        size = _snapshot_size(payload)
        if self.queued_bytes + self.draft_bytes + size > self.MAX_BYTES:
            self._backpressure = self.has_work
            self._queue_status("保存快照超过内存上限，当前修改已保留，请等待或减少内嵌数据")
            return False
        self._serial += 1
        recovery = self._recovery_state()
        snapshot = SaveSnapshot(
            widget._annotation_edit_generation, id(context), context.project_id,
            context.active_session_id, widget.filename, _canonical(filename),
            writer_kind, payload, dict(target), widget._loaded_label_path,
            widget._loaded_label_document_digest, recovery["pending_commit"],
            recovery["blocked"], trace, self._serial,
            size_bytes=size,
            display_signature_reader=getattr(context, "annotation_display_signature", None),
            source_image_path=getattr(record, "source_image_path", ""),
        )
        key = self._key(snapshot)
        snapshot = replace(snapshot, predecessor=self._latest.get(key, 0))
        self._latest[key] = snapshot.task_id
        if diagnostics:
            diagnostics.milestone("annotation.save.snapshot_finished", trace,
                                  snapshot_bytes=size)
            diagnostics.milestone("annotation.save.queued", trace,
                                  queue_depth=len(self.queue) + 1)
        self.queue.append(snapshot)
        self.queued_bytes += size
        controller = widget.empty_annotation_controller
        controller.invalidate_status()
        controller.set_row_status(widget.filename, "saving")
        self.pause_bar.refresh()
        self._queue_status("正在后台保存标注，可以继续编辑...")
        self._start_next()
        return True

    def _start_next(self):
        if self.thread is not None or self.paused or not self.queue:
            return
        snapshot = self.queue.popleft()
        previous = self._durable.get(self._key(snapshot))
        # Only a verified local predecessor may advance a queued CAS base.
        if (previous is not None and snapshot.predecessor == previous[0]
                and snapshot.pending_commit is None and not snapshot.blocked
                and snapshot.recovery_checkpoint is None):
            outcome = previous[1]
            snapshot = replace(
                snapshot, target=dict(outcome.loaded_save_target),
                loaded_path=outcome.widget._loaded_label_path,
                loaded_digest=outcome.widget._loaded_label_document_digest,
                pending_commit=None, blocked=False,
            )
        self.thread = _SaveThread(snapshot)
        self.thread.finished.connect(self._finished)
        try:
            self.thread.start()
        except Exception as exc:
            self.thread.error = exc
            self._finished()

    @QtCore.pyqtSlot()
    def _finished(self):
        thread, self.thread = self.thread, None
        if thread is None:
            return
        snapshot, outcome = thread.snapshot, thread.bridge
        same_session = self._identity() == (
            snapshot.context_id, snapshot.project_id, snapshot.session_id)
        success = thread.error is None and same_session
        current = self._current(snapshot)
        diagnostics = get_diagnostics()
        if diagnostics:
            diagnostics.milestone("annotation.save.callback", snapshot.trace,
                                  success=success)
        if success:
            self.queued_bytes -= snapshot.size_bytes
            self._backpressure = False
            self._durable[self._key(snapshot)] = (
                snapshot.task_id, outcome, snapshot.generation
            )
            if self.last_failed_snapshot is not None and not current:
                name = os.path.basename(snapshot.source_image_path or snapshot.image_path)
                self.widget.status(f"标注已保存：{name}")
            self.last_failed_snapshot = self.last_failed_outcome = None
            self.failure_message = ""
            draft_key = self._draft_key(snapshot.image_path)
            draft = self.drafts.get(draft_key)
            if draft is not None and draft["generation"] == snapshot.generation:
                self.draft_bytes -= draft["size_bytes"]
                self.drafts.pop(draft_key)
        else:
            # Keep the exact failed version ahead of all successors. A retry
            # recovers its intent/checkpoint before writing any newer version.
            retry = replace(
                snapshot, target=dict(outcome.loaded_save_target),
                loaded_path=outcome.widget._loaded_label_path,
                loaded_digest=outcome.widget._loaded_label_document_digest,
                pending_commit=copy.deepcopy(outcome.pending_commit),
                blocked=outcome.widget.auto_labeling_commit_blocked,
                recovery_checkpoint=outcome.checkpoint,
            )
            self.queue.appendleft(retry)
            self.paused = True
            self.last_failed_snapshot = retry
            self.last_failed_outcome = outcome
            error = thread.error if thread.error is not None else (
                "保存完成时标注会话已变更，无法确认本次保存结果"
            )
            self.conflict = _content_conflict(error)
            self.failure_message = format_save_failure(
                snapshot.source_image_path or snapshot.image_path, error
            )
            self.pause_bar.refresh()
            self.save_failed_detail.emit(self.failure_message)
            self._queue_status(self.failure_message)
        try:
            self._apply_outcome(thread, current, success)
        except Exception:
            # Presentation does not revoke an already durable version.
            logger.exception("Cannot display annotation save result")
            if current:
                self.widget.dirty = True
                self.widget.actions.save.setEnabled(True)
        finally:
            if success:
                # Future saves only need the verified revision and digests.
                # Do not retain the readback JSON/embedded image per baseline.
                outcome.checkpoint = None
                outcome.snapshot_checkpoint = None
            thread.deleteLater()
        self.task_finished.emit(snapshot.image_path, snapshot.generation, success)
        if success:
            self._start_next()
            if (self.widget.dirty and self.widget._config["auto_save"]
                    and not self.current_is_durable
                    and self.available() and not self.full):
                self.request(self.widget.get_label_file(), "AUTO_SAVE")
                self._start_next()
        self._prune_baselines()
        self.widget.empty_annotation_controller.refresh_action()
        if not self.pending:
            self.finished.emit(success and not self.paused)

    def _apply_outcome(self, thread, current, success):
        widget = self.widget
        snapshot, outcome = thread.snapshot, thread.bridge
        controller = widget.empty_annotation_controller
        if current:
            bridge = widget.annotation_commit_bridge
            bridge._pending_commit = copy.deepcopy(outcome.pending_commit)
            bridge.loaded_save_target = dict(outcome.loaded_save_target)
            widget._loaded_label_path = outcome.widget._loaded_label_path
            widget._loaded_label_document_digest = outcome.widget._loaded_label_document_digest
            widget.auto_labeling_commit_blocked = outcome.widget.auto_labeling_commit_blocked
            widget.auto_labeling_commit_error = outcome.widget.auto_labeling_commit_error
            if thread.label_file is not None:
                widget.label_file = thread.label_file
            if success and outcome.checkpoint is not None:
                # Project the checkpoint for its image even if another is displayed.
                image_path, result, observation = outcome.checkpoint
                context = widget.auto_labeling_host_context
                project = context.annotation_display_snapshot_from_checkpoint
                display = project(
                    result[1], observation.presence, observation.document_digest,
                    observation.semantic_digest,
                )
                display["signature"] = thread.display_signature
                controller.accept_checkpoint(context, image_path, display)
            if success and widget._annotation_edit_generation == snapshot.generation:
                widget.set_clean()
                widget.status("标注已保存")
            else:
                widget.dirty = True
                widget.actions.save.setEnabled(True)
                if success:
                    widget.status("有新修改待保存")
        if success and not current and outcome.checkpoint is not None:
            image_path, result, observation = outcome.checkpoint
            context = widget.auto_labeling_host_context
            display = context.annotation_display_snapshot_from_checkpoint(
                result[1], observation.presence, observation.document_digest,
                observation.semantic_digest,
            )
            controller.accept_checkpoint(context, image_path, display)
        if success:
            widget.add_recent_file(snapshot.label_path)
            for item in widget.file_list_widget.findItems(
                    snapshot.image_path, QtCore.Qt.MatchExactly):
                item.setCheckState(QtCore.Qt.Checked)
            if any(s.image_path == snapshot.image_path for s in self.queue):
                controller.set_row_status(snapshot.image_path, "saving")
        else:
            controller.set_row_status(snapshot.image_path, "save_failed")
            widget.actions.save.setEnabled(widget.dirty)
