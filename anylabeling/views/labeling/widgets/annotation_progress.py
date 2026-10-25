"""Read-only annotation progress for the current file list."""

from PyQt5 import QtCore, QtWidgets

from ..utils.empty_annotation import STATUS_ROLE


class AnnotationProgressBanner(QtWidgets.QFrame):
    def __init__(self, file_list: QtWidgets.QListWidget, parent=None):
        super().__init__(parent)
        self.setObjectName("annotationProgressBanner")
        self.setAccessibleName("标注进度")
        self.setStyleSheet(
            "QFrame#annotationProgressBanner {"
            "background: #eff6ff; border: 1px solid #dbeafe;"
            "border-radius: 6px; }"
            "QLabel { background: transparent; border: none;"
            "color: #1e3a5f; }"
            "QLabel#annotationProgressPercent {"
            "color: #2563eb; font-weight: bold; }"
            "QProgressBar { border: none; border-radius: 3px;"
            "background: #dbeafe; }"
            "QProgressBar::chunk { background: #3b82f6;"
            "border-radius: 3px; }"
        )
        self.counts_label = QtWidgets.QLabel()
        self.counts_label.setWordWrap(True)
        self.percent_label = QtWidgets.QLabel()
        self.percent_label.setObjectName("annotationProgressPercent")
        self.percent_label.setAlignment(
            QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter
        )
        row = QtWidgets.QHBoxLayout()
        row.setSpacing(8)
        row.addWidget(self.counts_label, 1)
        row.addWidget(self.percent_label)
        self.progress_bar = QtWidgets.QProgressBar()
        self.progress_bar.setAccessibleName("标注完成率")
        self.progress_bar.setRange(0, 1000)
        self.progress_bar.setTextVisible(False)
        self.progress_bar.setFixedHeight(6)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(8, 6, 8, 6)
        layout.setSpacing(5)
        layout.addLayout(row)
        layout.addWidget(self.progress_bar)

        self._model = file_list.model()
        self._completed_rows = []
        self.annotated_count = 0
        self._refresh_timer = QtCore.QTimer(self)
        self._refresh_timer.setSingleShot(True)
        self._refresh_timer.timeout.connect(self._render)
        self._model.rowsInserted.connect(self._rows_inserted)
        self._model.rowsRemoved.connect(self._rows_removed)
        self._model.dataChanged.connect(self._data_changed)
        self._model.modelReset.connect(self._reset)
        self._model.layoutChanged.connect(self._reset)
        self._model.rowsMoved.connect(self._reset)
        self._reset()
        self._render()

    @property
    def total_count(self) -> int:
        return len(self._completed_rows)

    def _is_completed(self, row: int) -> bool:
        index = self._model.index(row, 0)
        status = index.data(STATUS_ROLE)
        if status:
            return status in {"annotated", "confirmed_empty"}
        return index.data(QtCore.Qt.CheckStateRole) == QtCore.Qt.Checked

    def _schedule_refresh(self) -> None:
        if not self._refresh_timer.isActive():
            self._refresh_timer.start(0)

    def _reset(self) -> None:
        self._completed_rows = [
            self._is_completed(row) for row in range(self._model.rowCount())
        ]
        self.annotated_count = sum(self._completed_rows)
        self._schedule_refresh()

    def _rows_inserted(self, _parent, first: int, last: int) -> None:
        added = [self._is_completed(row) for row in range(first, last + 1)]
        self._completed_rows[first:first] = added
        self.annotated_count += sum(added)
        self._schedule_refresh()

    def _rows_removed(self, _parent, first: int, last: int) -> None:
        self.annotated_count -= sum(self._completed_rows[first : last + 1])
        del self._completed_rows[first : last + 1]
        self._schedule_refresh()

    def _data_changed(self, first, last, roles) -> None:
        if roles and not {STATUS_ROLE, QtCore.Qt.CheckStateRole}.intersection(
            roles
        ):
            return
        # Saving one image must not rescan a potentially large file list.
        for row in range(first.row(), last.row() + 1):
            completed = self._is_completed(row)
            self.annotated_count += completed - self._completed_rows[row]
            self._completed_rows[row] = completed
        self._schedule_refresh()

    def _render(self) -> None:
        self._refresh_timer.stop()
        total = self.total_count
        annotated = self.annotated_count
        percent = 100 * annotated / total if total else 0.0
        self.counts_label.setText(
            f"已标注 {annotated}  ·  未标注 {total - annotated}"
        )
        self.percent_label.setText(f"{percent:.1f}%")
        self.progress_bar.setValue(round(percent * 10))
        self.setToolTip(
            f"当前文件列表共 {total} 张，完成率 {percent:.1f}%。\n"
            "已标注包含已保存的目标标注和已确认无目标。\n"
            "未标注包含空标注、待审核及其他尚未完成的状态。\n"
            "未保存的修改不计入；无详细状态时按列表勾选状态统计。"
        )
