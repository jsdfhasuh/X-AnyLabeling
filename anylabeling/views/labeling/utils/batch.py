import base64
import json
import os.path as osp
from PIL import Image

from PyQt5 import QtGui, QtWidgets
from PyQt5.QtCore import QSignalBlocker, Qt, QTimer
from PyQt5.QtWidgets import (
    QVBoxLayout,
    QProgressDialog,
    QDialog,
    QLabel,
    QLineEdit,
    QDialogButtonBox,
    QApplication,
)

from anylabeling.app_info import __version__
from anylabeling.services.auto_labeling import (
    _BATCH_PROCESSING_INVALID_MODELS,
    _BATCH_PROCESSING_TEXT_PROMPT_MODELS,
    _BATCH_PROCESSING_VIDEO_MODELS,
    _SKIP_DET_MODELS,
)
from anylabeling.views.labeling.logger import logger
from anylabeling.views.labeling.shape import Shape
from anylabeling.views.labeling.utils._io import io_open
from anylabeling.views.labeling.utils.auto_labeling_host import (
    pending_image_path,
)
from anylabeling.views.labeling.utils.auto_labeling_i18n import (
    auto_labeling_text_v1,
)
from anylabeling.views.labeling.utils.qt import new_icon_path
from anylabeling.views.labeling.utils.style import get_msg_box_style
from anylabeling.views.labeling.widgets.popup import Popup


__all__ = ["run_all_images", "run_all_images_legacy"]


class TextInputDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.init_ui()

    def init_ui(self):
        self.setWindowTitle(self.tr("Enter Text Prompt"))
        self.setFixedSize(400, 180)
        self.setWindowFlags(Qt.Dialog | Qt.MSWindowsFixedSizeDialogHint)

        layout = QVBoxLayout()
        layout.setContentsMargins(24, 24, 24, 24)
        layout.setSpacing(12)

        prompt_label = QLabel(self.tr("Please enter your text prompt:"))
        prompt_label.setStyleSheet(
            "font-size: 13px; color: #1d1d1f; font-weight: 500;"
        )
        layout.addWidget(prompt_label)

        self.text_input = QLineEdit()
        self.text_input.setPlaceholderText(self.tr("Enter prompt here..."))
        layout.addWidget(self.text_input)

        button_box = QDialogButtonBox(
            QDialogButtonBox.Ok | QDialogButtonBox.Cancel
        )
        button_box.accepted.connect(self.accept)
        button_box.rejected.connect(self.reject)
        layout.addWidget(button_box)

        self.setLayout(layout)
        self.setStyleSheet(
            """
            QDialog {
                background-color: #ffffff;
                border-radius: 10px;
            }

            QLineEdit {
                border: 1px solid #E5E5E5;
                border-radius: 8px;
                background-color: #F9F9F9;
                font-size: 13px;
                height: 36px;
                padding: 0 12px;
            }

            QLineEdit:hover {
                background-color: #DBDBDB;
            }

            QLineEdit:focus {
                border: 2px solid #0066FF;
                background-color: #F9F9F9;
            }

            QPushButton {
                min-width: 100px;
                height: 36px;
                border-radius: 8px;
                font-weight: 500;
                font-size: 13px;
            }

            QPushButton[text="OK"] {
                background-color: #0066FF;
                color: white;
                border: none;
            }

            QPushButton[text="OK"]:hover {
                background-color: #0077ED;
            }

            QPushButton[text="OK"]:pressed {
                background-color: #0068D0;
            }

            QPushButton[text="Cancel"] {
                background-color: #f5f5f7;
                color: #1d1d1f;
                border: 1px solid #d2d2d7;
            }

            QPushButton[text="Cancel"]:hover {
                background-color: #e5e5e5;
            }

            QPushButton[text="Cancel"]:pressed {
                background-color: #d5d5d5;
            }
        """
        )

    def get_input_text(self):
        if self.exec_() == QDialog.Accepted:
            return self.text_input.text().strip()
        return ""


def get_image_size(image_path):
    with Image.open(image_path) as img:
        return img.size


def load_existing_shapes(image_file):
    """
    Loads existing shapes from the JSON file for skip detection.

    Args:
        image_file (str): The path to the image file.

    Returns:
        list: A list of Shape objects loaded from the JSON file, or None if
              the file does not exist or contains no shapes.
    """
    label_file = osp.splitext(image_file)[0] + ".json"
    if not osp.exists(label_file):
        return None

    try:
        with io_open(label_file, "r") as f:
            data = json.load(f)

        shapes = data.get("shapes", [])
        if not shapes:
            return None

        existing_shapes = []
        for shape_data in shapes:
            shape = Shape()
            shape.load_from_dict(shape_data, close=False)
            if shape.shape_type in ["rectangle", "rotation", "polygon"]:
                shape.selected = True
                existing_shapes.append(shape)

        return existing_shapes if existing_shapes else None

    except Exception as e:
        logger.warning(f"Failed to load existing shapes: {e}")
        return None


def finish_processing(self, progress_dialog):
    target_index = self.current_index
    target_file = self.image_list[self.current_index]
    if getattr(self, "project_image_deletion", None):
        # Reimporting the session directory would lose IDs, statuses and
        # mark visibility, and reorder a project workset by filename.
        with QSignalBlocker(self.file_list_widget):
            self.file_list_widget.setCurrentRow(target_index)
        self.load_file(target_file)
    else:
        self.import_image_folder(osp.dirname(target_file), load=False)
        self.file_list_widget.setCurrentRow(target_index)

    del self.text_prompt
    del self.run_tracker
    del self.image_index
    del self.current_index

    progress_dialog.close()

    popup = Popup(
        self.tr("Processing completed successfully!"),
        self,
        icon=new_icon_path("copy-green", "svg"),
    )
    popup.show_popup(self, position="center")


def cancel_operation(self):
    self.cancel_processing = True


def _pending(widget, image_file):
    context = getattr(widget, "auto_labeling_host_context", None)
    return pending_image_path(context, image_file)


def _legacy_indices(widget, start):
    return [
        index
        for index, path in enumerate(widget.image_list)
        if index >= start and not _pending(widget, path)
    ]


def save_auto_labeling_result(self, image_file, auto_labeling_result):
    if _pending(self, image_file):
        return
    try:
        label_file = osp.splitext(image_file)[0] + ".json"
        if self.output_dir:
            label_file = osp.join(self.output_dir, osp.basename(label_file))

        if auto_labeling_result is None:
            new_shapes = []
            new_description = ""
            replace = True
        else:
            new_shapes = [
                shape.to_dict() for shape in auto_labeling_result.shapes
            ]
            new_description = auto_labeling_result.description
            replace = auto_labeling_result.replace

        if osp.exists(label_file):
            with io_open(label_file, "r") as f:
                data = json.load(f)

            if replace:
                data["shapes"] = new_shapes
                data["description"] = new_description
            else:
                data["shapes"].extend(new_shapes)
                if "description" in data:
                    data["description"] += new_description
                else:
                    data["description"] = new_description
        else:
            if self._config["store_data"]:
                with open(image_file, "rb") as f:
                    image_data = f.read()
                image_data = base64.b64encode(image_data).decode("utf-8")
            else:
                image_data = None

            image_path = osp.basename(image_file)
            image_width, image_height = get_image_size(image_file)

            data = {
                "version": __version__,
                "flags": {},
                "shapes": new_shapes,
                "imagePath": image_path,
                "imageData": image_data,
                "imageHeight": image_height,
                "imageWidth": image_width,
                "description": new_description,
            }

        with io_open(label_file, "w") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        if getattr(self, "project_image_deletion", None):
            row = self.fn_to_index[image_file]
            self.file_list_widget.item(row).setCheckState(Qt.Checked)

    except Exception as e:
        logger.error(
            f"Failed to save auto labeling result for image file '{image_file}': {str(e)}"
        )


def process_next_image(self, progress_dialog, batch=True):
    """Process images in batch mode.

    Args:
        progress_dialog: Progress dialog widget for displaying progress.
        batch: If True, results are saved directly without updating canvas.
               If False, results trigger UI updates and canvas refresh.
               Defaults to True for batch processing mode.
    """
    model_type = self.auto_labeling_widget.model_manager.loaded_model_config[
        "type"
    ]
    model = self.auto_labeling_widget.model_manager.loaded_model_config[
        "model"
    ]
    paths = self.image_list
    indices = _legacy_indices(self, self.image_index)
    total_images = len(indices)
    self._progress_dialog = progress_dialog
    manager = self.auto_labeling_widget.model_manager
    acquire_lease = getattr(manager, "acquire_inference_lease", None)
    if callable(acquire_lease):
        lease_token = acquire_lease(
            "LEGACY_AUTO_RUN", f"legacy-auto-run:{id(progress_dialog)}"
        )
    else:
        lease_token = manager.inference_lease.acquire(
            "LEGACY_AUTO_RUN", f"legacy-auto-run:{id(progress_dialog)}"
        )

    try:
        if lease_token is None:
            raise RuntimeError("inference_lease_busy")
        for current_progress, index in enumerate(indices, 1):
            if self.cancel_processing:
                break
            self.image_index = index
            image_file = paths[index]
            progress_dialog.setValue(current_progress)
            progress_dialog.setLabelText(
                f"Progress: {current_progress}/{total_images}"
            )
            QApplication.processEvents()
            if self.cancel_processing or _pending(self, image_file):
                continue

            batch_processing_mode = "default"
            if model_type == "remote_server":
                batch_processing_mode = model.get_batch_processing_mode()
                if batch_processing_mode == "video":
                    model._widget = self
                    self.filename = image_file
                    self.load_file(self.filename)
                    batch = False
            elif model_type in _BATCH_PROCESSING_VIDEO_MODELS:
                self.filename = image_file
                self.load_file(self.filename)
                batch = False

            image = self.image
            if batch and getattr(self, "project_image_deletion", None):
                # Never send the displayed canvas as another file's pixels.
                image = QtGui.QImage(image_file)
            if self.text_prompt:
                auto_labeling_result = (
                    self.auto_labeling_widget.model_manager.predict_shapes(
                        image,
                        image_file,
                        text_prompt=self.text_prompt,
                        batch=batch,
                        lease_token=lease_token,
                    )
                )
            elif self.run_tracker:
                auto_labeling_result = (
                    self.auto_labeling_widget.model_manager.predict_shapes(
                        image,
                        image_file,
                        run_tracker=self.run_tracker,
                        batch=batch,
                        lease_token=lease_token,
                    )
                )
                if batch_processing_mode == "video":
                    logger.info("Video propagation completed, breaking loop")
                    self.image_index = total_images
                    break
            else:
                existing_shapes = None
                if (
                    model_type in _SKIP_DET_MODELS
                    and self.auto_labeling_widget.button_skip_detection.isChecked()
                ):
                    existing_shapes = load_existing_shapes(image_file)

                auto_labeling_result = (
                    self.auto_labeling_widget.model_manager.predict_shapes(
                        image,
                        image_file,
                        batch=batch,
                        existing_shapes=existing_shapes,
                        lease_token=lease_token,
                    )
                )

            if batch:
                save_auto_labeling_result(
                    self, image_file, auto_labeling_result
                )

            self.image_index += 1

        finish_processing(self, progress_dialog)

    except Exception as e:
        progress_dialog.close()

        logger.error(f"Error occurred while processing images: {e}")
        popup = Popup(
            self.tr("Error occurred while processing images!"),
            self,
            icon=new_icon_path("error", "svg"),
        )
        popup.show_popup(self, position="center")
    finally:
        if lease_token is not None:
            lease_token.release()
            manager.on_inference_idle()


def show_progress_dialog_and_process(self):
    self.cancel_processing = False
    count = len(_legacy_indices(self, self.image_index))
    if not count:
        self.status(auto_labeling_text_v1("no_eligible_images", self._config))
        return

    progress_dialog = QProgressDialog(
        self.tr("Processing..."),
        self.tr("Cancel"),
        0,
        count,
        self,
    )
    progress_dialog.setWindowModality(Qt.WindowModal)
    progress_dialog.setWindowTitle(self.tr("Batch Processing"))
    progress_dialog.setMinimumWidth(400)
    progress_dialog.setMinimumHeight(150)

    progress_dialog.setValue(0)
    progress_dialog.setLabelText(f"Progress: 0/{count}")
    progress_bar = progress_dialog.findChild(QtWidgets.QProgressBar)

    if progress_bar:
        model_type = (
            self.auto_labeling_widget.model_manager.loaded_model_config.get(
                "type", ""
            )
        )
        batch_processing_mode = "default"
        if model_type == "remote_server":
            model = self.auto_labeling_widget.model_manager.loaded_model_config.get(
                "model"
            )
            batch_processing_mode = model.get_batch_processing_mode()

        def update_progress(value):
            if batch_processing_mode != "video":
                progress_dialog.setLabelText(f"{value}/{count}")

        progress_bar.valueChanged.connect(update_progress)

    progress_dialog.setStyleSheet(
        """
        QProgressDialog {
            background-color: rgba(255, 255, 255, 0.95);
            border-radius: 12px;
            min-width: 280px;
            min-height: 120px;
            padding: 20px;
            backdrop-filter: blur(20px);
            box-shadow: 0 10px 20px rgba(0, 0, 0, 0.08),
                        0 2px 6px rgba(0, 0, 0, 0.04);
        }
        QProgressBar {
            border: none;
            border-radius: 4px;
            background-color: rgba(0, 0, 0, 0.05);
            text-align: center;
            color: #1d1d1f;
            font-size: 13px;
            min-height: 20px;
            max-height: 20px;
            margin: 16px 0;
        }
        QProgressBar::chunk {
            background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                stop:0 #0066FF,
                stop:0.5 #00A6FF,
                stop:1 #0066FF);
            border-radius: 3px;
        }
        QLabel {
            color: #1d1d1f;
            font-size: 13px;
            font-weight: 500;
            margin-bottom: 8px;
        }
        QPushButton {
            background-color: rgba(255, 255, 255, 0.8);
            border: 0.5px solid rgba(0, 0, 0, 0.1);
            border-radius: 6px;
            font-weight: 500;
            font-size: 13px;
            color: #0066FF;
            min-width: 82px;
            height: 36px;
            padding: 0 16px;
            margin-top: 16px;
        }
        QPushButton:hover {
            background-color: rgba(0, 0, 0, 0.05);
        }
        QPushButton:pressed {
            background-color: rgba(0, 0, 0, 0.08);
        }
    """
    )
    progress_dialog.canceled.connect(lambda: cancel_operation(self))
    progress_dialog.show()

    QTimer.singleShot(200, lambda: process_next_image(self, progress_dialog))


def _select_legacy_start(widget, current):
    if getattr(widget, "project_image_deletion", None):
        eligible = _legacy_indices(widget, 0)
        if not eligible:
            widget.status(
                auto_labeling_text_v1("no_eligible_images", widget._config)
            )
            return None
        box = QtWidgets.QMessageBox(widget)
        box.setWindowTitle(auto_labeling_text_v1("legacy_range", widget._config))
        box.setText(auto_labeling_text_v1("legacy_range", widget._config))
        all_images = box.addButton(
            auto_labeling_text_v1("legacy_all", widget._config,
                                  count=len(eligible)),
            box.AcceptRole,
        )
        if current:
            from_current = box.addButton(
                auto_labeling_text_v1(
                    "legacy_from", widget._config,
                    count=sum(i >= current for i in eligible),
                ),
                box.AcceptRole,
            )
            box.setDefaultButton(from_current)
        box.addButton(box.Cancel)
        box.exec_()
        if box.clickedButton() is all_images:
            return 0
        if current and box.clickedButton() is from_current:
            return current
        return None

    response = QtWidgets.QMessageBox()
    response.setIcon(QtWidgets.QMessageBox.Warning)
    response.setWindowTitle(widget.tr("Confirmation"))
    response.setText(widget.tr("Do you want to process all images?"))
    response.setStandardButtons(
        QtWidgets.QMessageBox.Cancel | QtWidgets.QMessageBox.Ok
    )
    response.setStyleSheet(get_msg_box_style())
    return current if response.exec_() == QtWidgets.QMessageBox.Ok else None


def run_all_images_legacy(self):
    if len(self.image_list) < 1:
        return

    if self.auto_labeling_widget.model_manager.loaded_model_config is None:
        self.auto_labeling_widget.model_manager.new_model_status.emit(
            self.tr("Model is not loaded. Choose a mode to continue.")
        )
        return

    if (
        self.auto_labeling_widget.model_manager.loaded_model_config["type"]
        in _BATCH_PROCESSING_INVALID_MODELS
    ):
        logger.warning(
            f"The model `{self.auto_labeling_widget.model_manager.loaded_model_config['type']}`"
            f" is not supported for this action."
            f" Please choose a valid model to execute."
        )
        self.auto_labeling_widget.model_manager.new_model_status.emit(
            self.tr(
                "Invalid model type, please choose a valid model_type to run."
            )
        )
        return

    current = self.fn_to_index.get(str(self.filename), 0)
    start = _select_legacy_start(self, current)
    if start is None:
        return
    logger.info("Start running all images...")
    self.current_index = current
    self.image_index = start
    self.text_prompt = ""
    self.run_tracker = False

    model_type = self.auto_labeling_widget.model_manager.loaded_model_config[
        "type"
    ]

    if model_type == "remote_server":
        batch_processing_mode = "default"
        model = self.auto_labeling_widget.model_manager.loaded_model_config[
            "model"
        ]
        if hasattr(model, "get_batch_processing_mode"):
            batch_processing_mode = model.get_batch_processing_mode()
        else:
            batch_processing_mode = "default"
        if batch_processing_mode is None:
            self.auto_labeling_widget.model_manager.new_model_status.emit(
                self.tr(
                    "Batch processing is not supported for the current task."
                )
            )
            return
        if batch_processing_mode == "video":
            self.run_tracker = True
            show_progress_dialog_and_process(self)
        elif batch_processing_mode == "text_prompt":
            text_input_dialog = TextInputDialog(parent=self)
            self.text_prompt = text_input_dialog.get_input_text()
            if self.text_prompt:
                show_progress_dialog_and_process(self)
        else:
            show_progress_dialog_and_process(self)
    elif model_type in _BATCH_PROCESSING_TEXT_PROMPT_MODELS:
        text_input_dialog = TextInputDialog(parent=self)
        self.text_prompt = text_input_dialog.get_input_text()
        if self.text_prompt or model_type == "yoloe":
            show_progress_dialog_and_process(self)
    elif (
        self.auto_labeling_widget.model_manager.loaded_model_config["type"]
        == "florence2"
    ):
        self.text_prompt = self.auto_labeling_widget.edit_text.text()
        show_progress_dialog_and_process(self)
    elif (
        self.auto_labeling_widget.model_manager.loaded_model_config["type"]
        in _BATCH_PROCESSING_VIDEO_MODELS
    ):
        self.run_tracker = True
        show_progress_dialog_and_process(self)
    else:
        show_progress_dialog_and_process(self)


def run_all_images(self):
    """Route Ctrl+B to zero-delay sequence or preserve Legacy Batch."""

    if getattr(self, "project_image_deletion", None):
        if getattr(self, "auto_labeling_audit_active", False):
            return False
        if not _legacy_indices(self, 0):
            self.status(
                auto_labeling_text_v1("no_eligible_images", self._config)
            )
            return False
    auto_widget = self.auto_labeling_widget
    manager = auto_widget.model_manager
    model_config = manager.loaded_model_config
    if model_config is None:
        manager.new_model_status.emit(
            self.tr("Model is not loaded. Choose a mode to continue.")
        )
        return None

    from .auto_labeling_sequence import (
        UNIFIED_SEQUENCE_ROUTE_V1,
        resolve_sequence_capability_decision_v1,
    )

    decision = resolve_sequence_capability_decision_v1(model_config)
    if decision.route == UNIFIED_SEQUENCE_ROUTE_V1:
        opener = getattr(auto_widget, "open_continuous_auto_labeling", None)
        if not callable(opener):
            manager.new_model_status.emit(
                auto_labeling_text_v1("sequence_unavailable_no_fallback")
            )
            return False
        return opener()

    manager.new_model_status.emit(auto_labeling_text_v1("legacy_no_audit"))
    return run_all_images_legacy(self)
