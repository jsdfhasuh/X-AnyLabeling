"""Project image deletion uses temporary images only; no model or real project."""

from dataclasses import replace
import hashlib
import os
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from PIL import Image
from PyQt5 import QtCore, QtWidgets
from PyQt5.QtTest import QTest
import pytest

import anylabeling.config as config
from anylabeling.resources import resources  # noqa: F401
from anylabeling.services.auto_labeling.prediction_runner import (
    PredictionRunner,
)
from anylabeling.views.labeling.utils import batch
from anylabeling.views.labeling.utils.continuous_auto_labeling import (
    ContinuousAutoLabelingController,
    FastControllerError,
    create_host_sequence_activation_v1,
)
from anylabeling.views.labeling.utils.empty_annotation import (
    NAME_ROLE,
    PENDING_ROLE,
    STATUS_ROLE,
)
from anylabeling.views.labeling.widgets.auto_labeling_run_dialog import (
    FastRunUiSession,
    _candidate_counts,
)
from tests.test_auto_labeling_audit_dialog import (
    _AuditClient,
    _finish_session,
    _item,
    _wait_until,
)
from tests.test_auto_labeling_layout import _widget
from tests.test_auto_labeling_resume import _canonical, _context, _options
from tests.test_continuous_auto_labeling_phase4 import _Manager, _success


def _host(tmp_path, n=4):
    host = _context(tmp_path)
    host.image_records_by_path.clear()
    root = Path(host._session_root)
    for i in range(n):
        path = root / "images" / f"id{i}.png"
        Image.new("RGB", (4, 3), color=(i, 20, 40)).save(path)
        key = _canonical(path)
        host.image_records_by_path[key] = SimpleNamespace(
            name=f"original-{i}.png",
            group="sample",
            image_id=path.stem,
            canonical_session_image_path=key,
            canonical_session_label_path=_canonical(
                root / "labels" / f"{path.stem}.json"
            ),
            source_image_digest=hashlib.sha256(path.read_bytes()).hexdigest(),
            source_label_file_sha256="MISSING",
            manifest_sequence=i,
        )

    def mark(image_id, source):
        host.sources.append((image_id, source))
        host.pending_delete_ids |= {image_id}

    def restore(image_id):
        host.pending_delete_ids -= {image_id}

    host.sources = []
    host.project_image_deletion_enabled = True
    host.is_image_pending_delete = lambda i: i in host.pending_delete_ids
    host.pending_delete_ids = frozenset()
    host.mark_image_pending_delete = mark
    host.unmark_image_pending_delete = restore
    host.set_pending_delete_ids = lambda ids: setattr(
        host, "pending_delete_ids", frozenset(ids)
    )
    host.request_pending_delete_review = mock.Mock(return_value=False)
    return host


@pytest.fixture(scope="session", autouse=True)
def application():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture(autouse=True)
def isolated_config(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "_work_directory", str(tmp_path))


@pytest.fixture
def panel(tmp_path):
    app, window, w = _widget()
    try:
        host = _host(tmp_path)
        w._config.update(
            review_language="zh_CN",
            keep_prev=False,
            auto_save=True,
            switch_to_checked=False,
        )
        w.output_dir = str(Path(host._session_root) / "labels")
        w.set_auto_labeling_host_context(host)
        w.configure_project_image_deletion()
        for i, path in enumerate(host.image_records_by_path):
            w.fn_to_index[path] = i
            row = QtWidgets.QListWidgetItem(path, w.file_list_widget)
            row.setCheckState(
                QtCore.Qt.Checked if i % 2 else QtCore.Qt.Unchecked
            )
            row.setData(STATUS_ROLE, "unlabeled")
        w.set_auto_labeling_images_ready(True)
        w.open_next_image()
        app.processEvents()
        yield w, host, w.project_image_deletion
    finally:
        w.dirty = False
        if w._auto_labeling_audit_session:
            assert _finish_session(w._auto_labeling_audit_session)
        w.clear_auto_labeling_host_context()
        w.hide()
        window.close()
        config.current_config_file = w._test_previous_config_file
        app.processEvents()
        # processEvents alone does not drain deferred deletes. Retire the
        # previous window's actions and timers before building the next one.
        for obj in (w, window):
            obj.deleteLater()
            QtCore.QCoreApplication.sendPostedEvents(
                obj, QtCore.QEvent.DeferredDelete
            )


def test_legacy_embed_redirects_and_standalone_is_unchanged():
    app, window, w = _widget()
    try:
        original = w.actions.delete_image_file.text()
        w.configure_project_image_deletion(embedded=False)
        assert w.project_image_deletion is None
        assert w.actions.delete_image_file.text() == original
        w._config["review_language"] = "en_US"
        w.configure_project_image_deletion()
        with mock.patch.object(QtWidgets.QMessageBox, "information") as msg:
            assert not w.delete_image_file()
            assert "main window" in msg.call_args.args[-1]
    finally:
        w.hide()
        window.close()
        w.deleteLater()
        config.current_config_file = w._test_previous_config_file
        app.processEvents()


def test_delete_controls_are_visible_in_embedded_window(panel):
    w, host, ctrl = panel
    app = QtWidgets.QApplication.instance()
    window = w.parent.parent
    outer = QtWidgets.QDialog()
    window.setCentralWidget(w)
    QtWidgets.QVBoxLayout(outer).addWidget(window)
    outer.resize(1202, 665)
    outer.show()

    def shown(control):
        return control.isVisible() and not control.visibleRegion().isEmpty()

    try:
        app.processEvents()
        assert shown(w.label_instruction)
        tabs = w.right_sidebar_tabs
        assert tabs.cornerWidget() is None
        assert tabs.count() == 3 and tabs.widget(2) is ctrl.page
        assert tabs.tabText(2) == "待删除 0 张" and not shown(ctrl.bar)
        ctrl.action.trigger()
        app.processEvents()
        assert ctrl.current == "id1"
        assert shown(ctrl.undo) and shown(ctrl.notice)
        assert not shown(ctrl.button)
        assert tabs.tabText(2) == "待删除 1 张"
        QTest.mouseClick(
            tabs.tabBar(), QtCore.Qt.LeftButton,
            pos=tabs.tabBar().tabRect(2).center(),
        )
        app.processEvents()
        assert tabs.currentWidget() is ctrl.page
        assert shown(ctrl.listing) and ctrl.listing.model().rowCount() == 1
        host.request_pending_delete_review.assert_not_called()
        assert "original-0.png" in ctrl.notice.text()
        index = ctrl.listing.model().index(0, 0)
        QTest.mouseClick(
            ctrl.listing.viewport(), QtCore.Qt.LeftButton,
            pos=ctrl.listing.visualRect(index).center(),
        )
        app.processEvents()
        assert ctrl.current == "id0" and ctrl.readonly
        assert shown(ctrl.banner) and "只读" in ctrl.banner.text()
        assert shown(ctrl.button) and ctrl.button.text() == "恢复图片"
        assert not shown(w.label_instruction)
        ctrl.button.click()
        app.processEvents()
        assert ctrl.current == "id0" and not ctrl.readonly
        assert shown(w.label_instruction) and not shown(ctrl.banner)
        assert not shown(ctrl.bar) and tabs.tabText(2) == "待删除 0 张"
        assert not shown(ctrl.listing) and shown(ctrl.hint)
    finally:
        outer.hide()
        window.takeCentralWidget()
        window.setParent(None)
        outer.deleteLater()


def test_inline_history_never_requests_close_with_pending_images(panel):
    w, host, ctrl = panel
    host.request_historical_review = mock.Mock(return_value=True)
    host.inline_review = True
    host.audit_client = _AuditClient([
        dict(_item("id3", 3), canonical_image_path=w.image_list[3])
    ])
    for _ in range(3):
        ctrl.action.trigger()
    w.set_auto_labeling_pending_review_count(1, scope="historical")
    tabs = w.right_sidebar_tabs
    tabs.setCurrentWidget(w.audit_sidebar_page)
    assert _wait_until(lambda: ctrl.audit and ctrl.audit._item_presented)
    assert ctrl.current == "id3"
    host.request_historical_review.assert_not_called()
    host.request_pending_delete_review.assert_not_called()
    assert tabs.currentWidget() is w.audit_sidebar_page
    tabs.setCurrentWidget(ctrl.page)
    ctrl._preview(ctrl.listing.model().index(1, 0))
    assert ctrl.current == "id1" and ctrl.readonly
    tabs.setCurrentWidget(w.audit_sidebar_page)
    assert _wait_until(lambda: ctrl.audit.is_idle() and ctrl.current == "id3")
    tabs.setCurrentWidget(w.labels_sidebar_page)
    assert _wait_until(lambda: ctrl.audit is None)
    assert ctrl.current == "id3" and not ctrl.readonly
    assert len(host.pending_delete_ids) == 3
    tabs.setCurrentWidget(ctrl.page)
    ctrl._preview(ctrl.listing.model().index(0, 0))
    assert ctrl.readonly and not w.auto_labeling_widget.isEnabled()
    tabs.setCurrentWidget(w.audit_sidebar_page)
    assert _wait_until(lambda: ctrl.audit and ctrl.audit._item_presented)
    assert w.canvas.isEnabled() and not w.auto_labeling_widget.isEnabled()
    tabs.setCurrentWidget(ctrl.page)
    ctrl._preview(ctrl.listing.model().index(1, 0))
    assert ctrl.readonly
    ctrl.return_button.click()
    assert _wait_until(lambda: ctrl.audit is None)
    assert w.auto_labeling_widget.isEnabled() and ctrl.current == "id3"
    tabs.setCurrentWidget(ctrl.page)
    ctrl.restore_all.click()
    assert not host.pending_delete_ids and ctrl.listing.model().rowCount() == 0
    ctrl.return_button.click()
    assert tabs.currentWidget() is w.labels_sidebar_page
    assert ctrl.current == "id3"


def test_mark_undo_lookback_navigation_and_empty(panel):
    w, host, ctrl = panel
    action = w.actions.delete_image_file
    assert action in w.tools.actions() and action in w.menus.file.actions()
    assert action.text() == "标记删除"
    assert action.shortcut().toString() == "Ctrl+Shift+Del"
    assert not action.autoRepeat()
    assert w.actions.delete_file.text() == "清空当前标注"
    assert (
        not w.actions.delete_file.icon().isNull()
        and not action.icon().isNull()
    )
    original_map = dict(w.fn_to_index)
    paths = w.image_list
    assert ctrl.current == "id0"
    for i in (1, 2, 3):
        action.trigger()
        assert ctrl.current == f"id{i}"
        assert action.text() == "标记删除"
    assert len(host.pending_delete_ids) == 3
    ctrl.undo.click()
    assert ctrl.current == "id3"
    assert host.pending_delete_ids == {"id0", "id1"}
    ctrl.filter.setCurrentIndex(2)
    assert [w.file_list_widget.item(i).isHidden() for i in range(4)] == [
        False,
        False,
        True,
        True,
    ]
    row = w.file_list_widget.item(0)
    assert row.data(NAME_ROLE) == "sample / original-0.png"
    assert row.data(PENDING_ROLE) == "待删除"
    assert row.data(STATUS_ROLE) == "unlabeled"
    assert row.checkState() == QtCore.Qt.Unchecked
    w._config["keep_prev"] = True
    assert not Path(w.output_dir, "id0.json").exists()
    w.file_list_widget.setCurrentRow(0)
    assert ctrl.readonly and w.canvas.sequence_edit_locked
    assert ctrl.current == "id0" and action.text() == "恢复图片"
    assert not w.annotation_edit_allowed
    assert not w.actions.paste.isEnabled()
    assert not w.actions.confirm_empty_next.isEnabled()
    assert not w.actions.open_classifier.isEnabled()
    assert not w.actions.digit_shortcut_2.isEnabled()
    assert not any(
        a.isEnabled() for a in w.menus.tool.actions() if not a.isSeparator()
    )
    assert not w.delete_file() and not w.save_file()
    with mock.patch.object(
        w.auto_labeling_widget.model_manager, "predict_shapes_threading"
    ) as predict:
        w.auto_labeling_widget.run_prediction()
        w.auto_labeling_widget.run_vl_prediction()
        predict.assert_not_called()
    assert not w.dirty
    action.trigger()
    assert ctrl.current == "id0" and not ctrl.readonly
    assert w.annotation_edit_allowed and not w.canvas.sequence_edit_locked
    assert not Path(w.output_dir, "id0.json").exists()
    w._config["keep_prev"] = False
    w.open_checked_image(4, 1)
    assert ctrl.current == "id3"
    w.open_prev_unchecked_image()
    assert ctrl.current == "id2"
    w.open_prev_image()
    assert ctrl.current == "id0"
    w.open_prev_image()
    assert ctrl.current == "id0"
    w.open_next_image()
    assert ctrl.current == "id2"
    w.open_next_image()
    assert ctrl.current == "id3"
    action.trigger()
    assert ctrl.current == "id0"  # wrap only on marking the final image
    action.trigger()
    action.trigger()
    assert not w.filename and not w.image_path and w.image.isNull()
    assert not action.isEnabled() and ctrl.listing.model().rowCount() == 4
    assert not w.actions.delete_file.isEnabled()
    assert not w.save_file() and not w.delete_file()
    assert w.image_list == paths and w.fn_to_index == original_map
    w.right_sidebar_tabs.setCurrentWidget(ctrl.page)
    assert len(host.pending_delete_ids) == 4
    ctrl.undo.click()
    assert ctrl.current == "id2" and action.isEnabled()
    ctrl.listing.setCurrentIndex(ctrl.listing.model().index(1, 0))
    ctrl.restore_selected.click()
    assert ctrl.current == "id2" and host.pending_delete_ids == {"id0", "id3"}
    w.open_prev_image()
    assert ctrl.current == "id1"
    ctrl.listing.selectAll()
    ctrl.restore_selected.click()
    assert not host.pending_delete_ids and ctrl.listing.model().rowCount() == 0


def test_failure_and_save_barrier_are_bound_to_displayed_id(panel):
    w, host, ctrl = panel
    with (
        mock.patch.object(
            host, "mark_image_pending_delete", side_effect=OSError("locked")
        ),
        mock.patch.object(QtWidgets.QMessageBox, "warning") as warning,
    ):
        assert not ctrl.trigger()
        assert "locked" in warning.call_args.args[-1]
    assert not host.pending_delete_ids and ctrl.current == "id0"
    saver = w.annotation_save_controller
    w.dirty = True
    with mock.patch.object(w, "save_file", return_value=False):
        assert not ctrl.trigger()
    assert not host.pending_delete_ids and w.dirty
    saver.paused = True
    assert not ctrl.trigger()
    saver.paused = False
    with (
        mock.patch.object(saver, "available", return_value=True),
        mock.patch.object(saver, "request", return_value=True) as request,
    ):
        saver.thread = object()
        try:
            assert ctrl.trigger()
            request.assert_called_once_with(
                w.get_label_file(), "MANUAL_SAVE", retry=False
            )
            assert not host.pending_delete_ids and not ctrl.trigger()
        finally:
            saver.thread = None
        saver.finished.emit(False)
        assert not host.pending_delete_ids and ctrl.current == "id0"
        saver.thread = object()
        try:
            assert ctrl.trigger()
        finally:
            saver.thread = None
        w.dirty = False
        saver.finished.emit(True)
    assert host.pending_delete_ids == {"id0"}


def test_async_navigation_and_late_result(panel):
    w, host, ctrl = panel
    host.background_annotation_save_enabled = True
    assert ctrl.trigger()
    assert not ctrl.trigger()
    assert _wait_until(lambda: ctrl.current == "id1")
    assert not w.annotation_load_controller.pending
    assert host.pending_delete_ids == {"id0"}
    late = SimpleNamespace(source_filename=w.image_list[0])
    w.new_shapes_from_auto_labeling(late)
    ctrl.undo_last()
    w.new_shapes_from_auto_labeling(late)
    assert not w.dirty
    assert ctrl.trigger()
    assert _wait_until(lambda: ctrl.current == "id2")
    w.open_prev_image()
    assert _wait_until(lambda: ctrl.current == "id0")
    w.open_next_image()
    assert _wait_until(lambda: ctrl.current == "id2")


def test_audit_mark_restore_recount_and_resume(panel):
    w, host, ctrl = panel
    client = _AuditClient(
        [
            dict(_item(f"id{i}", i), canonical_image_path=path)
            for i, path in enumerate(w.image_list)
        ]
    )
    assert w.start_auto_labeling_review(client)
    audit = ctrl.audit
    assert not ctrl.trigger()
    assert _wait_until(lambda: audit.is_idle() and audit._item_presented)
    assert ctrl.trigger()
    assert not ctrl.trigger()
    assert _wait_until(
        lambda: audit.current_image_id == "id1" and audit.is_idle()
    )
    assert host.sources == [("id0", "review")]
    assert ctrl.current == "id1" and audit._summary["pending_review"] == 3
    assert not w.open_next_image()
    assert not audit.previous()
    with mock.patch.object(audit, "_choose_batch", return_value=[]) as choose:
        audit.confirm_batch()
        assert _wait_until(lambda: choose.called)
        assert [item["image_id"] for item in choose.call_args.args[0]] == [
            "id1",
            "id2",
            "id3",
        ]
    w.file_list_widget.setCurrentRow(0)
    assert ctrl.current == "id0" and ctrl.readonly
    assert not audit.confirm_and_next() and not audit.mark_needs_fix()
    assert ctrl.trigger()
    assert _wait_until(
        lambda: audit.is_idle() and audit.current_image_id == "id0"
    )
    assert audit._summary["pending_review"] == 4
    assert not client.calls
    for n in range(4):
        assert ctrl.trigger()
        assert _wait_until(audit.is_idle)
        assert audit._summary["pending_review"] == 3 - n
    assert not ctrl.current and not audit.current_image_id and not client.calls
    ctrl.undo_last()
    assert _wait_until(audit.is_idle)
    assert ctrl.current == "id3" and audit.current_image_id == "id3"
    w._config["auto_save"] = False
    w.other_data["description"] = "uncommitted draft"
    w.set_dirty()
    audit.request_safe_shutdown("close")
    assert _wait_until(lambda: not ctrl.audit)
    assert w.resume_after_delete_review_cancel()
    assert _wait_until(
        lambda: ctrl.audit.is_idle() and ctrl.audit._item_presented
    )
    assert ctrl.current == "id3" and not client.calls
    assert w.dirty and w.other_data["description"] == "uncommitted draft"


def test_review_selection_follows_the_loaded_image_id(panel):
    w, host, ctrl = panel
    paths = list(w.image_list)
    listing = w.file_list_widget
    with QtCore.QSignalBlocker(listing):
        w.fn_to_index.clear()
        for i, path in enumerate(paths):
            folder, name = os.path.split(path)
            alias = os.path.join(folder, os.curdir, name)
            assert alias != path and _canonical(alias) == _canonical(path)
            w.fn_to_index[alias] = i
            listing.item(i).setText(alias)
        listing.setCurrentRow(0)
    ctrl.bind_rows()
    client = _AuditClient(
        [
            dict(_item(f"id{i}", i), canonical_image_path=path)
            for i, path in enumerate(paths)
        ]
    )
    assert w.start_auto_labeling_review(client)
    audit = ctrl.audit
    assert _wait_until(lambda: audit.is_idle() and audit._item_presented)
    assert ctrl.current == "id0"
    assert listing.currentRow() == 0 and w.filename not in w.fn_to_index

    assert ctrl.trigger()
    assert _wait_until(lambda: audit.is_idle() and ctrl.current == "id1")
    assert w.filename not in w.fn_to_index
    assert listing.currentRow() == 1
    listing.setCurrentRow(2)
    assert ctrl.current == "id1" and listing.currentRow() == 1

    listing.setCurrentRow(0)
    assert ctrl.current == "id0" and ctrl.readonly
    assert listing.currentRow() == 0
    assert ctrl.trigger()
    assert _wait_until(audit.is_idle)
    assert ctrl.current == "id0" and not ctrl.readonly
    assert listing.currentRow() == 0 and not host.pending_delete_ids


def test_batch_confirmation_refreshes_visible_review_counts(panel):
    w, host, ctrl = panel
    client = _AuditClient(
        [
            dict(_item(f"id{i}", i), canonical_image_path=path)
            for i, path in enumerate(w.image_list)
        ]
    )
    cached = set(client.items)

    def recount(image_id=None, *, image_ids=None):
        ids = image_ids if image_ids is not None else (image_id,)
        for key in ids:
            if (
                key
                and client.items[key].get("review_status") == "staged_approved"
            ):
                cached.discard(key)
        pending = len(cached - host.pending_delete_ids)
        return {"session": pending, "historical": 0, "total": pending}

    host.refresh_pending_review_counts = mock.Mock(side_effect=recount)
    assert w.start_auto_labeling_review(client)
    audit = ctrl.audit
    assert _wait_until(lambda: audit.is_idle() and audit._item_presented)
    assert w._session_pending_review_count == 4

    assert ctrl.trigger()
    assert _wait_until(
        lambda: audit.is_idle() and audit.current_image_id == "id1"
    )
    assert w._session_pending_review_count == 3
    replied_ids = ("id1", "id2", "id3")
    for key in replied_ids:
        client.items[key]["review_status"] = "staged_approved"
    audit._apply_operation_result(
        "batch_approve",
        {
            "items": [dict(client.items[key]) for key in replied_ids],
            "summary": dict(audit._summary, pending_review=0),
            "approved": len(replied_ids),
            "skipped": [],
            "remaining": 0,
        },
    )
    assert client.items["id0"].get("review_status") != "staged_approved"
    assert audit._summary["pending_review"] == 0
    assert w._session_pending_review_count == 0
    host.refresh_pending_review_counts.assert_any_call(
        image_ids=("id1", "id2", "id3")
    )

    ctrl.undo_last()
    assert _wait_until(
        lambda: audit.is_idle() and w._session_pending_review_count == 1
    )
    assert w._session_pending_review_count == 1


def test_legacy_and_continuous_use_same_filtered_ids(tmp_path):
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    host = _host(tmp_path, 21)
    host.review_only_image_ids = frozenset({"id20"})
    host.pending_delete_ids = frozenset(f"id{i}" for i in [0, 3, 8, 12, 19])
    paths = list(host.image_records_by_path)[:20]
    eligible = [
        Path(p).stem
        for p in paths
        if Path(p).stem not in host.pending_delete_ids
    ]
    summary = FastRunUiSession._preview_summary(host, paths, None, "id8")
    assert summary["workset_total"] == 15
    selected = {
        "range": "CURRENT_TO_END",
        "filter": "ALL",
        "write_policy": "SKIP_EXISTING",
    }
    assert _candidate_counts(summary, selected) == (9, 0)
    activation = create_host_sequence_activation_v1(
        host,
        replace(
            _options(), range="CURRENT_TO_END", current_anchor_image_id="id8"
        ),
    )
    assert [
        item["image_id"]
        for item in activation.run_store.list_items(activation.run_id)
        if item["execution_status"] == "queued"
    ] == eligible[-9:]
    manager = _Manager()
    manager.loaded_model_config = {"type": "yolov8", "model": object()}
    calls = []

    def predict(image, path, **kwargs):
        assert image.pixelColor(0, 0).red() == int(Path(path).stem[2:])
        calls.append(Path(path).stem)
        return SimpleNamespace(shapes=[], replace=True, description="")

    manager.predict_shapes = predict
    output = tmp_path / "legacy"
    output.mkdir()
    widget = SimpleNamespace(
        output_dir=str(output),
        _config={"store_data": False},
        fn_to_index={p: i for i, p in enumerate(paths)},
        file_list_widget=mock.Mock(),
        image_list=paths,
        image_index=0,
        image=None,
        project_image_deletion=True,
        auto_labeling_host_context=host,
        text_prompt="",
        run_tracker=False,
        cancel_processing=False,
        auto_labeling_widget=SimpleNamespace(
            model_manager=manager,
            button_skip_detection=mock.Mock(),
        ),
    )
    assert [
        Path(paths[i]).stem for i in batch._legacy_indices(widget, 8)
    ] == eligible[-9:]
    with (
        mock.patch.object(batch, "finish_processing"),
        mock.patch.object(
            batch,
            "save_auto_labeling_result",
            wraps=batch.save_auto_labeling_result,
        ) as save,
    ):
        batch.process_next_image(widget, mock.Mock())
        assert calls == eligible
        assert [
            Path(call.args[1]).stem for call in save.call_args_list
        ] == eligible
    batch.save_auto_labeling_result(widget, paths[0], None)
    assert {p.stem for p in output.glob("*.json")} == set(eligible)
    assert widget.file_list_widget.item.call_count == 15

    calls.clear()

    def execute(request, _lease):
        calls.append(request.image_id)
        outcome = _success(request)
        digest = host.image_records_by_path[
            request.canonical_image_path
        ].source_image_digest
        return replace(
            outcome, result=replace(outcome.result, source_image_digest=digest)
        )

    runner = PredictionRunner(manager, request_executor=execute)
    controller = ContinuousAutoLabelingController(
        runner, _options(), host_context=host
    )
    finished = []
    controller.finished.connect(finished.append)
    assert controller.start()
    assert _wait_until(lambda: finished, 15000)
    assert _wait_until(lambda: runner.worker_thread is None)
    assert calls == eligible
    assert finished[0]["succeeded"] == 15
    assert {
        p.stem for p in (Path(host._session_root) / "labels").glob("*.json")
    } == set(eligible)
    summary = FastRunUiSession._preview_summary(host, paths, None, "id8")
    assert _candidate_counts(summary, selected) == (0, 0)
    selected.update(write_policy="FORCE_REPLACE")
    assert _candidate_counts(summary, selected) == (9, 9)
    host.pending_delete_ids = frozenset(Path(p).stem for p in paths)
    assert not batch._legacy_indices(widget, 0)
    with pytest.raises(FastControllerError, match="host_workset_empty"):
        create_host_sequence_activation_v1(host, _options())
    app.processEvents()
