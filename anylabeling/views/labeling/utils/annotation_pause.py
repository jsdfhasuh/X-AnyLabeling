"""Persistent actions for a paused manual annotation queue."""

import hashlib
import os

from PyQt5 import QtCore, QtGui, QtWidgets


class SavePauseBar(QtWidgets.QFrame):
    def __init__(self, controller):
        super().__init__(controller.widget)
        self.controller = controller
        self.hide()
        layout = QtWidgets.QHBoxLayout(self)
        layout.setContentsMargins(6, 4, 6, 4)
        self.summary = QtWidgets.QLabel()
        self.summary.setTextFormat(QtCore.Qt.PlainText)
        self.summary.setWordWrap(True)
        self.summary.setStyleSheet("color: #bb591b; font-weight: bold")
        layout.addWidget(self.summary, 1)
        self.commands = {
            "重试保存": controller.resume,
            "定位失败图片": self.locate,
            "查看详情": self.details,
            "处理冲突": self.resolve,
        }
        for text, callback in self.commands.items():
            button = QtWidgets.QPushButton(text)
            button.setAutoDefault(False)
            button.clicked.connect(callback)
            layout.addWidget(button)
            if text == "处理冲突":
                self.resolve_button = button
        controller.widget.annotation_changed.connect(self.refresh)

    def refresh(self):
        saver = self.controller
        head = saver.last_failed_snapshot
        if not saver.paused or head is None:
            self.hide()
            return
        widget = saver.widget
        pending = {s.target["image_id"] for s in saver.queue}
        if widget.dirty:
            target = widget.annotation_commit_bridge.loaded_save_target
            if target:
                pending.add(target["image_id"])
        pending.discard(head.target["image_id"])
        name = os.path.basename(head.source_image_path or head.image_path)
        text = f"保存已暂停 · {name} 未保存"
        text += f" · 另有 {len(pending)} 张待保存"
        self.summary.setText(text)
        self.summary.setToolTip(saver.failure_message)
        self.resolve_button.setVisible(saver.conflict)
        self.show()

    def locate(self):
        saver = self.controller
        head = saver.last_failed_snapshot
        if not saver.paused or head is None:
            return
        if saver._current(head):
            saver.widget._restore_annotation_file_selection()
            saver.widget.canvas.setFocus()
        elif saver._identity() == saver._key(head)[:3]:
            saver.widget.request_load_file(head.image_path)

    def _dialog(self, title, text):
        dialog = QtWidgets.QDialog(self.window())
        dialog.finished.connect(dialog.deleteLater)
        dialog.setWindowTitle(title)
        layout = QtWidgets.QVBoxLayout(dialog)
        message = QtWidgets.QLabel(text)
        message.setTextFormat(QtCore.Qt.PlainText)
        message.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        message.setWordWrap(True)
        layout.addWidget(message)
        return dialog

    def details(self):
        dialog = self._dialog("保存失败详情", self.controller.failure_message)
        dialog.setMinimumWidth(460)
        back = QtWidgets.QPushButton("返回标注")
        back.clicked.connect(dialog.reject)
        dialog.layout().addWidget(back)
        dialog.exec_()

    def prompt_close(self):
        dialog = self._dialog(
            "保存标注失败",
            self.summary.text() + "\n保存完成前不会关闭标注窗口。",
        )
        buttons = QtWidgets.QHBoxLayout()
        dialog.layout().addLayout(buttons)
        actions = []
        for text, action in self.commands.items():
            if text == "处理冲突" and not self.controller.conflict:
                continue
            actions.append(action)
            button = QtWidgets.QPushButton(text)
            button.clicked.connect(
                lambda checked, index=len(actions): dialog.done(index)
            )
            buttons.addWidget(button)
        back = QtWidgets.QPushButton("返回标注")
        back.clicked.connect(dialog.reject)
        buttons.addWidget(back)
        back.setDefault(True)
        result = dialog.exec_()
        if result:
            actions[result - 1]()

    def resolve(self):
        self.controller.resolve_conflict()

    def preview(self, head):
        """Prepare the exact bytes being reviewed, without touching the canvas."""
        from .. import utils
        from ..label_file import LabelFile
        from .annotation_load import PreparedLoad
        from .auto_labeling_commit import resolve_existing_label

        current = resolve_existing_label(head.label_path)
        document = current.document
        if document is None:
            raise ValueError("会话标注缺失或格式无效，请先修复文件")
        if os.path.normcase(document["imagePath"]) != os.path.normcase(
            os.path.basename(head.image_path)
        ):
            raise ValueError("会话标注与图片不匹配")
        label = LabelFile(
            head.label_path, os.path.dirname(head.image_path),
            capture_audit=True,
        )
        image = utils.decode_image_for_labeling(label.image_data)
        if (
            image.isNull()
            or image.width() != document["imageWidth"]
            or image.height() != document["imageHeight"]
            or hashlib.sha256(label.image_data).hexdigest()
            != head.target["source_image_digest"]
            or label.semantic_digest != current.semantic_digest
            or resolve_existing_label(head.label_path).raw_file_sha256
            != current.raw_file_sha256
        ):
            raise ValueError("会话标注或图片已变化，请重新核对")
        context = self.controller.widget.auto_labeling_host_context
        validate = getattr(context, "validate_label_for_adoption", None)
        if validate is not None:
            validate(document, image.width(), image.height())
        pil = utils.img_data_to_pil(label.image_data)
        pil.load()
        name = os.path.basename(head.source_image_path or head.image_path)
        if not self.confirm(name, image, label.shapes):
            return None
        label.shapes = [shape.to_dict() for shape in label.shapes]
        return PreparedLoad(
            head.image_path, head.label_path, label, label.image_data, image,
            pil, current, dict(head.target),
        )

    def confirm(self, name, image, shapes):
        dialog = self._dialog(
            "核对会话磁盘版本 · 只读",
            f"采用 {name} 的会话磁盘版本并放弃该图全部未保存修改？"
            "这将记为人工审核通过，关闭时同步到工程。其他图片不受影响。",
        )
        pixmap = QtGui.QPixmap.fromImage(image).scaled(
            640, 360, QtCore.Qt.KeepAspectRatio, QtCore.Qt.SmoothTransformation
        )
        painter = QtGui.QPainter(pixmap)
        try:
            scale = pixmap.width() / image.width()
            painter.scale(scale, pixmap.height() / image.height())
            for shape in shapes:
                shape.scale = scale
                shape.paint(painter)
                painter.drawText(shape.points[0], shape.label)
        finally:
            painter.end()
        preview = QtWidgets.QLabel()
        preview.setPixmap(pixmap)
        preview.setAlignment(QtCore.Qt.AlignCenter)
        dialog.layout().insertWidget(0, preview)
        dialog.setMinimumWidth(520)
        buttons = QtWidgets.QHBoxLayout()
        back = QtWidgets.QPushButton("返回，保留草稿")
        back.clicked.connect(dialog.reject)
        adopt = QtWidgets.QPushButton(
            "确认标注并采用" if shapes else "确认无目标并采用"
        )
        adopt.clicked.connect(dialog.accept)
        buttons.addStretch()
        buttons.addWidget(back)
        buttons.addWidget(adopt)
        dialog.layout().addLayout(buttons)
        back.setDefault(True)
        back.setFocus()
        return dialog.exec_() == QtWidgets.QDialog.Accepted
