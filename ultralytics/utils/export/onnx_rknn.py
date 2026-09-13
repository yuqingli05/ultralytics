# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

from __future__ import annotations

import types

import torch

from ultralytics.nn.modules import Detect, Pose, Pose26


def onnx_rknn_wrapper(model: torch.nn.Module) -> torch.nn.Module:
    """Bind RKNN-friendly multi-branch forwards onto detection heads for export.

    Replaces each head's ``forward`` so the traced graph stops before decode and emits the raw
    per-scale branch outputs instead of one decoded tensor. Decoding then happens outside the
    model, which keeps coordinates out of the same tensor as class scores — mixing them (e.g.
    0-640 box pixels with 0-1 probabilities) makes RKNN's per-tensor INT8 scale crush the scores.

    Pose heads get one more cut: the 1x1 conv emitting ``nk * ndim`` channels is split into an xy
    conv and a confidence conv, and the decode is inlined per branch, so no tensor anywhere in the
    graph carries both quantities (see ``_split_pose_head``).

    Follows the ``tf_wrapper`` binding pattern; ``nn/modules/head.py`` stays untouched.
    """
    # Two passes: patching a head adds submodules to it, which would mutate the tree while
    # ``model.modules()`` is still walking it ("dictionary changed size during iteration").
    heads = [m for m in model.modules() if isinstance(m, Detect)]
    for m in heads:
        if isinstance(m, Pose):  # Pose is a Detect subclass, so check it first
            _split_pose_head(m)
            m.forward = types.MethodType(_rknn_pose_forward, m)
            m.onnx_output_names = [
                n for i in range(m.nl) for n in (f"box_{i}", f"cls_{i}", f"kpt_xy_{i}", f"kpt_conf_{i}")
            ]
        else:
            m.forward = types.MethodType(_rknn_detect_forward, m)
            m.onnx_output_names = [n for i in range(m.nl) for n in (f"box_{i}", f"cls_{i}", f"cls_sum_{i}")]
    return model


def _split_pose_head(head: Pose) -> None:
    """Cut the pose head's keypoint conv in two, one conv per quantity.

    That conv is a plain 1x1 whose output channels are independent, so slicing its weights by channel
    reproduces the original values bit for bit — no retraining, same parameters and FLOPs. What
    changes is that xy and confidence stop sharing a tensor, so RKNN scales each on its own instead
    of letting the 0-640 pixel range flatten the 0-1 scores.

    Pose26 keeps ``cv4`` as a shared trunk feeding the 1x1 ``cv4_kpts``; Pose's ``cv4`` is a
    Sequential whose last layer is that same 1x1 head. Both are reduced to trunk-only, and the
    slices land in ``cv4_xy`` / ``cv4_conf`` (``cv4_conf`` is ``None`` when ``kpt_shape`` carries no
    confidence dim).
    """
    nk, ndim = head.kpt_shape
    xy_idx = [k * ndim + d for k in range(nk) for d in (0, 1)]  # channel layout is keypoint-major
    cf_idx = [k * ndim + 2 for k in range(nk)] if ndim > 2 else None

    if getattr(head, "cv4_kpts", None) is not None:  # Pose26: 1x1 head on a shared cv4 trunk
        srcs = list(head.cv4_kpts)
        head.cv4_kpts = None
    else:  # Pose: cv4 is Sequential(Conv, Conv, 1x1 head), keep all but the last layer
        srcs = [s[-1] for s in head.cv4]
        for i, s in enumerate(head.cv4):
            head.cv4[i] = torch.nn.Sequential(*list(s)[:-1])

    head.cv4_xy = torch.nn.ModuleList(_slice_channels(s, xy_idx) for s in srcs)
    head.cv4_conf = torch.nn.ModuleList(_slice_channels(s, cf_idx) for s in srcs) if cf_idx else None


def _slice_channels(conv: torch.nn.Conv2d, idx: list[int]) -> torch.nn.Conv2d:
    """Return a new 1x1 conv holding only the output channels ``idx`` of ``conv``."""
    if conv.groups != 1:
        raise ValueError(f"onnx_rknn keypoint split expects a groups=1 conv, got groups={conv.groups}")
    out = torch.nn.Conv2d(
        conv.in_channels,
        len(idx),
        conv.kernel_size,
        conv.stride,
        conv.padding,
        conv.dilation,
        conv.groups,
        bias=conv.bias is not None,
    )
    with torch.no_grad():
        out.weight.copy_(conv.weight[idx])
        if conv.bias is not None:
            out.bias.copy_(conv.bias[idx])
    return out.to(conv.weight.device, conv.weight.dtype)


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
    """Per-scale box / scores / keypoint-xy / keypoint-confidence branches, undecoded.

    Every output carries one kind of quantity only, and every scale gets its own tensors. That
    matters because RKNN gives each output tensor a single per-tensor INT8 scale: mixing kinds makes
    the widest one set the scale and starves the others (measured: cls logits spanning -53 crush box
    distances to ~30 levels; keypoint pixels spanning 0-664 crush the 0-1 confidence to exactly 0),
    and concatenating scales would let the coarsest scale set the scale for all of them.

    The keypoint decode is inlined instead of delegated to ``kpts_decode`` because that method
    concatenates xy and confidence back into one tensor — the very merge this export exists to
    avoid, and one that happens *inside* the graph, where splitting the outputs afterwards can no
    longer undo it. ``_split_pose_head`` did the conv-side cut; ``check_kpt_decode_equivalence``
    asserts this copy of the formula still agrees with ``kpts_decode``.

    Anchors are built here per scale rather than through ``make_anchors``: that helper seeds arange
    with ``new_full((w,), 0, dtype=...)``, and a static-shape export types that constant INT64 from
    its Python fill value (the ``dtype=`` argument does not survive), so ``arange(out=...)`` comes
    out int64, ``+ 0.5`` then has to be promoted to DOUBLE, and the whole xy branch — output
    included — ends up double. Explicit float dtypes keep the graph float32 end to end.
    """
    bs = x[0].shape[0]
    nk = self.kpt_shape[0]
    out = []
    for i in range(self.nl):
        h, w = x[i].shape[2:]
        n = h * w
        # Grid centres (col + 0.5, row + 0.5) laid out row-major with x varying fastest, which is the
        # order make_anchors produces and therefore the order the host side indexes anchors in.
        ax = (torch.arange(w, dtype=x[i].dtype, device=x[i].device) + 0.5).repeat(h)  # (n,)
        ay = (torch.arange(h, dtype=x[i].dtype, device=x[i].device) + 0.5).repeat_interleave(w)  # (n,)
        anchors = torch.stack((ax, ay))  # (2, n)
        strides = x[i].new_full((1, n), self.stride[i])  # (1, n)

        out.append(self.cv2[i](x[i]))  # box distances (grid units)
        out.append(self.cv3[i](x[i]))  # class logits

        f = self.cv4[i](x[i])  # trunk only; the 1x1 head was split into cv4_xy / cv4_conf
        xy = self.cv4_xy[i](f).view(bs, nk, 2, n)
        # Pose26 and Pose offset the grid differently; keep each formula verbatim from kpts_decode
        if isinstance(self, Pose26):
            xy = (xy + anchors) * strides
        else:
            xy = (xy * 2.0 + (anchors - 0.5)) * strides
        out.append(xy.reshape(bs, nk * 2, n))  # kpt_xy_i: canvas pixels, (x, y) interleaved

        if self.cv4_conf is not None:
            out.append(self.cv4_conf[i](f).view(bs, nk, n).sigmoid())  # kpt_conf_i: 0-1
        else:  # kpt_shape without a confidence dim: keep the slot so the output contract holds
            out.append(torch.ones_like(xy[:, :, 0]))
    return out


def check_kpt_decode_equivalence(model: torch.nn.Module, x: torch.Tensor, tol: float = 1e-5) -> None:
    """Self-check that the split keypoint chains reproduce ``head.kpts_decode`` (pose models only).

    Runs the model once before and once after ``onnx_rknn_wrapper`` and compares the keypoint
    outputs, so a copy of the Pose/Pose26 formula that drifts from ``nn/modules/head.py`` fails
    loudly instead of silently shifting every keypoint. Run it on a throwaway copy of the model —
    the wrapper mutates the head in place.

    Args:
        model (torch.nn.Module): pose model carrying its trained weights.
        x (torch.Tensor): example input, e.g. ``torch.zeros(1, 3, 640, 640)``.
        tol (float): absolute tolerance for the comparison.

    Raises:
        AssertionError: if the two decodes disagree.
    """
    head = model.model[-1]
    head.export, head.dynamic, head.format = True, True, "onnx"  # what Exporter sets before tracing
    nk, ndim = head.kpt_shape
    bs = x.shape[0]

    with torch.no_grad():
        ref = model(x)
    ref = ref[1] if isinstance(ref, tuple) else ref
    ref = ref[:, 4 + head.nc :, :].view(bs, nk, ndim, -1)  # box + cls channels come first

    onnx_rknn_wrapper(model)
    with torch.no_grad():
        outs = model(x)
    outs = dict(zip(head.onnx_output_names, outs[1] if isinstance(outs, tuple) else outs))
    # One tensor per scale now; rebuild the flat cross-scale layout kpts_decode returns so the scale
    # order and the per-scale anchor offsets are checked along with the decode formula.
    xy = torch.cat([outs[f"kpt_xy_{i}"].view(bs, nk, 2, -1) for i in range(head.nl)], 3)
    parts = [xy[:, :, 0], xy[:, :, 1]]
    if ndim > 2:
        parts.append(torch.cat([outs[f"kpt_conf_{i}"].view(bs, nk, -1) for i in range(head.nl)], 2))
    max_err = (ref - torch.stack(parts, 2)).abs().max()
    assert max_err <= tol, f"keypoint decode diverged from kpts_decode: max error {max_err}"
