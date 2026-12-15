"""Embedded geometry sessions: the project owns all deletion decisions."""

import os

from PyQt5 import QtCore, QtGui, QtWidgets

from .auto_labeling_host import _canonical, _record_value
from .auto_labeling_i18n import _configured_text_v1
from .empty_annotation import NAME_ROLE, PENDING_ROLE
from .qt import new_icon


def deletion_text(widget, source, **values):
    return _configured_text_v1(
        "ProjectImageDeletion", source, widget._config
    ).format(**values)


def _warning_icon():
    pixmap = new_icon("trash", "svg").pixmap(32, 32)
    painter = QtGui.QPainter(pixmap)
    painter.setCompositionMode(QtGui.QPainter.CompositionMode_SourceIn)
    painter.fillRect(pixmap.rect(), QtGui.QColor("#dc3545"))
    painter.end()
    return QtGui.QIcon(pixmap)


def _describe(action, title, hint, icon):
    action.setText(title)
    action.setIconText(title)
    action.setToolTip(hint + "  " + action.shortcut().toString())
    action.setStatusTip(hint)
    action.setIcon(icon)


class ProjectImageDeletion(QtCore.QObject):
    """Keep row identity/annotation status and the host's ID set separate."""

    def __init__(self, widget):
        super().__init__(widget)
        self.widget = widget
        self.host = widget.auto_labeling_host_context
        self.action = widget.actions.delete_image_file
        self.undo_id = self.waiting_id = None
        self.readonly = False
        self.busy = False
        self._disabled = {}
        self._by_path = {}
        self._rows = {}
        self._mark_icon = _warning_icon()
        self._restore_icon = new_icon("undo")
        self._setup_actions()
        self._setup_bar()
        widget.annotation_save_controller.finished.connect(self._saved)
        widget.annotation_load_controller.finished.connect(self.displayed)
        widget.empty_annotation_controller.timer.timeout.connect(
            self.refresh_controls
        )
        if self.host.images_ready:
            self.bind_rows()
        self.displayed()

    def text(self, source, **values):
        return deletion_text(self.widget, source, **values)

    @property
    def audit(self):
        return self.widget._auto_labeling_audit_session

    @property
    def pending(self):
        return self.host.pending_delete_ids

    def _setup_actions(self):
        w = self.widget
        clear = w.actions.delete_file
        _describe(
            clear,
            self.text("Clear current annotations"),
            self.text("Clear annotations only; keep the image"),
            new_icon("eraser", "svg"),
        )
        clear.setShortcut("Ctrl+Delete")
        self.action.setShortcut("Ctrl+Shift+Delete")
        self.action.setAutoRepeat(False)
        w.menus.file.insertSeparator(self.action)
        tool = w.actions.tool
        i = tool.index(clear) + 1
        w.actions.tool = tool[:i] + (None, self.action) + tool[i:]
        w.populate_mode_actions()

    def _setup_bar(self):
        w = self.widget
        self.filter = QtWidgets.QComboBox()
        self.filter.addItems(
            [self.text(s) for s in ("All", "Normal", "Pending deletion")]
        )
        self.filter.currentIndexChanged.connect(self.apply_filter)
        w.file_dock.widget().layout().insertWidget(0, self.filter)
        bar = QtWidgets.QWidget(w.label_instruction.parentWidget())
        layout = QtWidgets.QHBoxLayout(bar)
        layout.setContentsMargins(6, 0, 6, 0)
        self.banner = QtWidgets.QLabel()
        self.banner.setTextFormat(QtCore.Qt.PlainText)
        self.banner.setStyleSheet("color:#d28819; font-weight:bold")
        self.notice = QtWidgets.QLabel()
        self.notice.setTextFormat(QtCore.Qt.PlainText)
        self.notice.setSizePolicy(
            QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred
        )
        self.button = QtWidgets.QToolButton()
        self.button.setToolButtonStyle(QtCore.Qt.ToolButtonTextBesideIcon)
        self.button.setDefaultAction(self.action)
        self.undo = QtWidgets.QPushButton(self.text("Undo"))
        self.undo.clicked.connect(self.undo_last)
        self.back = QtWidgets.QPushButton(self.text("Return to review"))
        self.back.clicked.connect(self.return_to_review)
        self.review = QtWidgets.QPushButton()
        self.review.clicked.connect(self.open_review)
        for item in (
            self.button,
            self.banner,
            self.back,
            self.notice,
            self.undo,
            self.review,
        ):
            layout.addWidget(item, int(item is self.notice))
        w._central_layout.insertWidget(1, bar)
        bar.show()

    def bind_rows(self):
        w = self.widget
        self._by_path.clear()
        self._rows.clear()
        with QtCore.QSignalBlocker(w.file_list_widget):
            for i, path in enumerate(w.image_list):
                records = self.host.image_records_by_path
                record = records.get(os.path.normcase(path))
                if record is None:
                    record = records.get(_canonical(path))
                image_id = _record_value(record, "image_id")
                if not image_id:
                    continue
                self._by_path[str(path)] = image_id
                self._rows[image_id] = i
                name = _record_value(record, "name")
                group = _record_value(record, "group")
                title = f"{group} / {name}" if group else name
                item = w.file_list_widget.item(i)
                item.setData(NAME_ROLE, title)
                item.setToolTip(title)
                self._update_row(image_id)
        self.displayed()

    def _update_row(self, image_id):
        item = self.widget.file_list_widget.item(self._rows[image_id])
        pending = self.host.is_image_pending_delete(image_id)
        item.setData(
            PENDING_ROLE, self.text("Pending deletion") if pending else None
        )
        mode = self.filter.currentIndex()
        query = self.widget.file_search.text().casefold().strip()
        name = item.data(NAME_ROLE) or item.text()
        item.setHidden(
            (mode == 1 and pending)
            or (mode == 2 and not pending)
            or query not in name.casefold()
        )

    def apply_filter(self):
        with QtCore.QSignalBlocker(self.widget.file_list_widget):
            for image_id in self._rows:
                self._update_row(image_id)

    def image_id(self, path):
        if not path:
            return None
        if str(path) in self._by_path:
            return self._by_path[str(path)]
        record = self.host.image_records_by_path.get(_canonical(path))
        return _record_value(record, "image_id")

    def current_name(self):
        row = self._rows.get(self.current)
        if row is not None:
            return self.widget.file_list_widget.item(row).data(NAME_ROLE)
        return None

    def read_only_display(self):
        return (
            self.readonly
            or self.host.is_image_pending_delete(self.current)
            or (not self.widget.filename and bool(self.pending))
        )

    @property
    def current(self):
        return self.image_id(self.widget.filename)

    def navigate(self, step, checked=None, *, wrap=False, load=True):
        """Filters affect only list visibility, never manifest order."""
        w = self.widget
        if self.audit or self.waiting_id or self.busy:
            return False
        loader = w.annotation_load_controller
        current = loader.target or w.filename
        start = w.fn_to_index.get(str(current), -1)
        paths = w.image_list
        stop = len(paths) if step > 0 else -1
        for i in range(start + step, stop, step):
            path = paths[i]
            if self.host.is_image_pending_delete(self.image_id(path)):
                continue
            if checked is not None:
                item = w.file_list_widget.item(i)
                if (item.checkState() == QtCore.Qt.Checked) != checked:
                    continue
            if not load:
                w.filename = path
                return True
            if loader.available() or w.may_continue():
                return w.request_load_file(path)
            return False
        if wrap:
            for path in paths[:start]:
                if not self.host.is_image_pending_delete(self.image_id(path)):
                    return w.request_load_file(path)
            self.clear_display()
        return False

    def clear_display(self):
        w = self.widget
        self.release_controls()
        w.reset_state()
        w.canvas.shapes = []
        w.canvas.selected_shapes = []
        with QtCore.QSignalBlocker(w.shape_text_edit):
            w.shape_text_edit.clear()
        w.canvas.setEnabled(False)
        w.image = QtGui.QImage()
        w.toggle_actions(False)
        w.actions.close.setEnabled(True)
        w.update_progress_title()
        w.thumbnail_pixmap = None
        w.thumbnail_image_label.clear()
        w.thumbnail_container.hide()
        with QtCore.QSignalBlocker(w.file_list_widget):
            w.file_list_widget.setCurrentRow(-1)
        self.displayed()

    def release_controls(self):
        if self._disabled:
            for obj, enabled in self._disabled.items():
                obj.setEnabled(enabled)
            self._disabled.clear()
            self.widget.canvas.set_sequence_edit_locked(False)
        self.readonly = False

    def _protect_edits(self):
        w = self.widget
        actions = w.actions
        controls = (
            w.auto_labeling_widget,
            w.label_dock,
            w.shape_dock,
            w.shape_text_edit,
            w.flag_widget,
            actions.save,
            actions.save_as,
            actions.confirm_empty_next,
            actions.delete_file,
            actions.group_selected_shapes,
            actions.ungroup_selected_shapes,
            actions.open_vqa,
            actions.open_classifier,
            *w.menus.tool.actions(),
            *w.menus.upload.actions(),
            *actions.menu,
            *actions.on_load_active,
        )
        w.canvas.set_sequence_edit_locked(True)
        for obj in controls:
            if obj is not None and obj != actions.close:
                self._disabled.setdefault(obj, obj.isEnabled())
                obj.setEnabled(False)

    def _align_review_row(self, image_id):
        """Keep the list on the displayed ID, regardless of path spelling."""
        row = self._rows.get(image_id)
        listing = self.widget.file_list_widget
        if row is not None and listing.currentRow() != row:
            with QtCore.QSignalBlocker(listing):
                listing.setCurrentRow(row)

    def displayed(self, *_):
        current = self.current
        image = self.widget.image
        if self.audit and image is not None and not image.isNull():
            self._align_review_row(current)
        pending = self.host.is_image_pending_delete(current)
        empty = bool(
            self._rows and not current and len(self._rows) == len(self.pending)
        )
        if pending or empty:
            self.readonly = True
            self._protect_edits()
        else:
            self.release_controls()
        self._show_action(pending)
        message = ""
        if pending:
            message = self.text("Pending deletion (read only)")
        elif empty:
            message = self.text("All images are marked for deletion")
        self.banner.setText(message)
        self.banner.setVisible(bool(message))
        self.widget.label_instruction.setVisible(not message)
        self._has_pending = bool(self.pending)
        self.review.setText(
            self.text("View pending images")
            if empty
            else self.text("{count} pending deletion", count=len(self.pending))
        )
        self.back.setVisible(bool(pending and self.audit))
        self.undo.setVisible(self.undo_id in self.pending)
        if self.undo_id not in self.pending:
            self.notice.clear()
        self.refresh_controls()

    def _show_action(self, pending):
        if pending:
            _describe(
                self.action,
                self.text("Restore image"),
                self.text("Remove the deletion mark for this image"),
                self._restore_icon,
            )
        else:
            _describe(
                self.action,
                self.text("Mark for deletion"),
                self.text("Confirm deletion on close"),
                self._mark_icon,
            )
        self.button.setStyleSheet("" if pending else "color:#dc3545")

    def _idle(self):
        w = self.widget
        saver = w.annotation_save_controller
        empty = w.empty_annotation_controller
        manager = w.auto_labeling_widget.model_manager
        lease = getattr(manager, "inference_lease", None)
        if self.audit and not self.audit.deletion_idle():
            return False
        return not (
            self.busy
            or self.waiting_id
            or not self.host.images_ready
            or self.host.annotation_session_lease.released
            or w.annotation_load_controller.pending
            or saver.paused
            or saver.closing
            or w.auto_labeling_commit_blocked
            or empty.busy
            or empty._status_suspended
            or w.auto_labeling_widget._fast_run_session
            or getattr(w, "_sequence_presentation_session", None)
            or getattr(w, "fast_auto_labeling_edit_locked", False)
            or getattr(lease, "is_active", False)
            or w.canvas.current is not None
        )

    def _can_change(self):
        if self.current not in self._rows or not self._idle():
            return False
        if self.widget.image is None or self.widget.image.isNull():
            return False
        return (
            not self.audit
            or self.readonly
            or (
                self.audit._item_presented
                and self.audit.current_image_id == self.current
            )
        )

    def refresh_controls(self):
        enabled = bool(self._idle() and self._has_pending)
        self.action.setEnabled(self._can_change())
        self.undo.setEnabled(
            enabled and self.host.is_image_pending_delete(self.undo_id)
        )
        self.review.setEnabled(enabled)
        self.back.setEnabled(enabled)

    def trigger(self):
        if not self._can_change():
            return False
        w = self.widget
        image_id = self.current
        if image_id in self.pending:
            return self._restore(image_id)
        saver = w.annotation_save_controller
        if w.dirty:
            if saver.available():
                if not saver.request(
                    w.get_label_file(), "MANUAL_SAVE", retry=False
                ):
                    return False
            elif not w.save_file() or w.dirty:
                return False
        if saver.pending:
            self.waiting_id = image_id
            self.refresh_controls()
            return True
        return self._mark(image_id)

    def _saved(self, success):
        image_id, self.waiting_id = self.waiting_id, None
        if image_id and success:
            self._mark(image_id)
        self.refresh_controls()

    def _mark(self, image_id):
        w = self.widget
        if not self._can_change() or w.dirty or self.current != image_id:
            return False
        review = self.audit or self.host.session_purpose == "review"
        try:
            self.host.mark_image_pending_delete(
                image_id, source="review" if review else "labeling"
            )
        except Exception as exc:
            self._warning(exc)
            return False
        self.undo_id = image_id
        row = w.file_list_widget.item(self._rows[image_id])
        message = self.text(
            "Marked for deletion: {name}", name=row.data(NAME_ROLE)
        )
        self.notice.setText(message)
        self.notice.setToolTip(message)
        self._changed({image_id})
        if self.audit:
            self.audit.refresh_after_deletion()
        else:
            self.navigate(1, wrap=True)
        return True

    def _warning(self, exc):
        QtWidgets.QMessageBox.warning(
            self.widget,
            self.text("Image deletion"),
            self.text(
                "Could not update the list. Retry: {error}", error=str(exc)
            ),
        )

    def _changed(self, ids):
        with QtCore.QSignalBlocker(self.widget.file_list_widget):
            for image_id in ids:
                self._update_row(image_id)
        self.displayed()
        if not self.audit:
            self.widget.refresh_auto_labeling_pending_review_counts()

    def _restore(self, image_id):
        if not self._idle() or image_id not in self.pending:
            return False
        try:
            self.host.unmark_image_pending_delete(image_id)
        except Exception as exc:
            self._warning(exc)
            return False
        self._after_restore({image_id})
        return True

    def _after_restore(self, restored):
        self._changed(restored)
        if self.audit:
            self.audit.refresh_after_deletion(self.current)
        elif self.current is None and restored:
            index = min(self._rows[i] for i in restored)
            self.widget.request_load_file(self.widget.image_list[index])

    def undo_last(self):
        self._restore(self.undo_id)

    def open_review(self):
        if not self._idle() or not self.pending:
            return
        before = self.pending
        self.busy = True
        self.refresh_controls()
        try:
            if not self.host.request_pending_delete_review():
                return
        except Exception as exc:
            self._warning(exc)
            return
        finally:
            self.busy = False
            self.refresh_controls()
        if before != self.pending:
            self._after_restore(before - self.pending)

    def select_during_review(self, path):
        self._align_review_row(self.current)
        if self._idle() and self.image_id(path) in self.pending:
            self.audit.preview_pending(path)

    def return_to_review(self):
        if self.audit and self._idle():
            self.audit.refresh_after_deletion(self.audit.current_image_id)
