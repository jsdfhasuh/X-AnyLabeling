from pathlib import Path
from unittest.mock import patch

import numpy as np
import onnx
from onnx import helper, numpy_helper
from PyQt5.QtGui import QImage
import pytest
from tokenizers import Tokenizer
import yaml

from anylabeling.services.auto_labeling.__base__ import yolo
from anylabeling.services.auto_labeling.utils.grounding import decode_phrases


ROOT = Path(__file__).resolve().parents[2] / "anylabeling"


def test_wordpiece_recovery_and_prompt_boundaries():
    path = ROOT / "services/auto_labeling/configs/bert"
    tokenizer = Tokenizer.from_file(
        str(path / "bert_base_uncased_tokenizer.json")
    )
    for label in ("screwdriver", "microcrack", "person"):
        caption = f"{label}. cat."
        tokens = tokenizer.encode(caption).tokens
        scores = np.zeros((2, 256))
        scores[0, tokens.index(".") - 1] = 0.95
        scores[:, tokens.index("cat")] = 0.6
        assert decode_phrases(tokenizer, caption, scores, 0.25, True) == [
            [label, 0.95], ["cat", 0.6]
        ]
        assert decode_phrases(tokenizer, caption, scores, 0.99, False) == [
            [label, 1.0], ["cat", 1.0]
        ]


def _onnx_fixture(path, outputs):
    nodes, values = [], []
    for i, data in enumerate(outputs):
        name = f"output{i}"
        nodes.append(helper.make_node(
            "Constant", [], [name], value=numpy_helper.from_array(data)
        ))
        values.append(helper.make_tensor_value_info(
            name, onnx.TensorProto.FLOAT, data.shape
        ))
    image = helper.make_tensor_value_info(
        "image", onnx.TensorProto.FLOAT, [1, 3, 64, 64]
    )
    graph = helper.make_graph(nodes, "fixture", [image], values)
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=8
    )
    onnx.save(model, str(path))


@pytest.mark.parametrize("task", ["seg", "pose"])
def test_yolo26_end_to_end(tmp_path, task):
    configs = ROOT / "configs"
    filename = f"yolo26s_{task}.yaml"
    cfg = yaml.safe_load(
        (configs / "auto_labeling" / filename).read_text(encoding="utf-8")
    )
    registry = yaml.safe_load((configs / "models.yaml").read_text("utf-8"))
    assert dict(model_name=cfg["name"], config_file=":/" + filename) in registry
    # The input is twice the source width and has 16 rows of padding per side.
    row = [8, 20, 56, 44, 0.9, 0]
    if task == "pose":
        row += [32, 32, 0.95] + [32, 32, 0.01] * 16
    else:
        row += [1, 0]
    preds = [np.array([[row]], dtype=np.float32)]
    if task == "seg":
        preds.append(np.ones((1, 2, 16, 16), dtype=np.float32))
    path = tmp_path / "model.onnx"
    _onnx_fixture(path, preds)
    cfg.update(model_path=str(path), show_boxes=True)
    with (
        patch.object(yolo, "__preferred_device__", "cpu"),
        patch.object(yolo.YOLO, "get_model_abs_path", return_value=str(path)),
        patch("anylabeling.services.auto_labeling.model.get_config", return_value={}),
    ):
        model = yolo.YOLO(cfg, lambda *_: None)
    image = QImage(32, 16, QImage.Format_RGB32)
    image.fill(0)
    box, detail = model.predict_shapes(image).shapes
    assert box.label == "person"
    assert [(p.x(), p.y()) for p in box.points[::2]] == [(4, 2), (28, 14)]
    if task == "pose":
        assert (detail.shape_type, detail.label) == ("point", "nose")
        assert detail.group_id == box.group_id
        assert (detail.points[0].x(), detail.points[0].y()) == (16, 8)
    else:
        assert (detail.shape_type, detail.label) == ("polygon", "person")
        assert len(detail.points) >= 3
    with pytest.raises(ValueError):
        model.postprocess([preds[0][:, :, :-1], *preds[1:]])
    for col, value in ((5, -1), (5, 0.5), (5, model.nc), (0, np.nan)):
        bad = preds[0].copy()
        bad[0, 0, col] = value
        with pytest.raises(ValueError):
            model.postprocess([bad, *preds[1:]])
    model.conf_thres = 0.99
    assert not model.predict_shapes(image).shapes
