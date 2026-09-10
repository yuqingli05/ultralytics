# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

from __future__ import annotations

import types

import torch

from ultralytics.nn.modules import Detect, Pose
from ultralytics.utils.tal import make_anchors


def onnx_rknn_wrapper(model: torch.nn.Module) -> torch.nn.Module:
    """Bind RKNN-friendly multi-branch forwards onto detection heads for export.

    Replaces each head's ``forward`` so the traced graph stops before decode and emits the raw
    per-scale branch outputs instead of one decoded tensor. Decoding then happens outside the
    model, which keeps coordinates out of the same tensor as class scores — mixing them (e.g.
    0-640 box pixels with 0-1 probabilities) makes RKNN's per-tensor INT8 scale crush the scores.

    Follows the ``tf_wrapper`` binding pattern; ``nn/modules/head.py`` stays untouched.
    """
    for m in model.modules():
        if isinstance(m, Pose):  # Pose is a Detect subclass, so check it first
            m.forward = types.MethodType(_rknn_pose_forward, m)
            m.onnx_output_names = [n for i in range(m.nl) for n in (f"box_{i}", f"cls_{i}")]
            m.onnx_output_names += ["kpt_xy", "kpt_conf"]
        elif isinstance(m, Detect):
            m.forward = types.MethodType(_rknn_detect_forward, m)
            m.onnx_output_names = [n for i in range(m.nl) for n in (f"box_{i}", f"cls_{i}", f"cls_sum_{i}")]
    return model


def _rknn_detect_forward(self, x: list[torch.Tensor]) -> list[torch.Tensor]:
    """Per-scale box/scores/score-sum branches, undecoded.

    Boxes stay raw (``4 * reg_max`` channels — DFL logits, or plain distances when ``reg_max == 1``)
    and scores keep their sigmoid, so the external postprocess only needs anchor decoding plus DFL
    integration for heads that have a DFL.
    """
    out = []
    for i in range(self.nl):
        out.append(self.cv2[i](x[i]))  # raw DFL logits
        cls = torch.sigmoid(self.cv3[i](x[i]))
        out.append(cls)
        out.append(torch.clamp(cls.sum(1, keepdim=True), 0, 1))  # score sum for fast threshold filtering
    return out


def _rknn_pose_forward(self, x: list[torch.Tensor]) -> list[torch.Tensor]:
    """Per-scale box/scores branches, plus decoded keypoints split into xy and confidence.

    Every output carries one kind of quantity only. That matters because RKNN gives each output
    tensor a single per-tensor INT8 scale: mixing kinds makes the widest one set the scale and
    starves the others (measured: cls logits spanning -53 crush box distances to ~30 levels;
    keypoint pixels spanning 0-664 crush the 0-1 confidence to exactly 0).

    ``kpts_decode`` is reused so the Pose and Pose26 formulas stay correct on their own.
    """
    bs = x[0].shape[0]
    out = []
    for i in range(self.nl):
        out.append(self.cv2[i](x[i]))  # box distances (grid units)
        out.append(self.cv3[i](x[i]))  # class logits

    # Pose26 keeps cv4 as a shared trunk feeding a 1x1 cv4_kpts head; Pose's cv4 already emits nk channels
    if getattr(self, "cv4_kpts", None) is not None:
        feats = [self.cv4[i](x[i]) for i in range(self.nl)]
        kpts = torch.cat([self.cv4_kpts[i](feats[i]).view(bs, self.nk, -1) for i in range(self.nl)], 2)
    else:
        kpts = torch.cat([self.cv4[i](x[i]).view(bs, self.nk, -1) for i in range(self.nl)], 2)

    # kpts_decode reads self.anchors/self.strides, normally filled by _get_decode_boxes. Compute them
    # directly here so the box decode (and its DFL softmax) never enters the graph.
    self.anchors, self.strides = (a.transpose(0, 1) for a in make_anchors(x, self.stride, 0.5))
    self.shape = x[0].shape
    # Split xy from conf: in one tensor the pixel-scale xy range crushes conf to exactly 0
    nk_dim = self.kpt_shape[1]  # 3 = (x, y, conf); 2 = (x, y) with no confidence to emit
    decoded = self.kpts_decode(kpts).view(bs, self.kpt_shape[0], nk_dim, -1)
    out.append(decoded[:, :, :2].reshape(bs, -1, decoded.shape[-1]))  # kpt_xy
    conf = decoded[:, :, 2] if nk_dim > 2 else torch.ones_like(decoded[:, :, 0])
    out.append(conf.reshape(bs, self.kpt_shape[0], -1))  # kpt_conf
    return out
