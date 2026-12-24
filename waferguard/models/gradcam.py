"""Grad-CAM explainability on WaferNetHybrid's last residual block (PRD Section 5.5)."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import torch
import torch.nn.functional as F

from waferguard.models.network import WaferNetHybrid


def compute_gradcam(
    model: WaferNetHybrid,
    x: torch.Tensor,
    sensors: torch.Tensor | None = None,
    target_class: int | None = None,
) -> tuple[npt.NDArray[np.float32], tuple[int, int]]:
    """Compute [64, 64] Grad-CAM heat-map and (row, col) peak coordinates for one wafer.

    Args:
        model: Trained WaferNetHybrid in eval mode.
        x: Single wafer tensor of shape [1, 3, 64, 64].
        sensors: Optional sensor tensor of shape [1, 48].
        target_class: Class index to explain; defaults to argmax logit.
    """
    model.eval()
    activations: list[torch.Tensor] = []
    gradients: list[torch.Tensor] = []

    def _fwd_hook(_module: torch.nn.Module, _inp: tuple[torch.Tensor, ...], out: torch.Tensor) -> None:
        activations.append(out)

    def _bwd_hook(
        _module: torch.nn.Module,
        _grad_in: tuple[torch.Tensor | None, ...],
        grad_out: tuple[torch.Tensor | None, ...],
    ) -> None:
        if grad_out[0] is not None:
            gradients.append(grad_out[0])

    h_fwd = model.block3.register_forward_hook(_fwd_hook)
    h_bwd = model.block3.register_full_backward_hook(_bwd_hook)

    try:
        model.zero_grad(set_to_none=True)
        out = model(x, sensors)
        logits = out["logits"]
        cls_idx = int(logits.argmax(dim=-1).item()) if target_class is None else int(target_class)
        score = logits[0, cls_idx]
        score.backward()

        act = activations[0]  # [1, 256, 8, 8]
        grad = gradients[0]  # [1, 256, 8, 8]

        # alpha_k = (1/Z) sum_ij d(y_c)/d(A^k_ij)
        weights = grad.mean(dim=(2, 3), keepdim=True)  # [1, 256, 1, 1]
        cam = F.relu((weights * act).sum(dim=1, keepdim=True))  # [1, 1, 8, 8]
        cam_up = F.interpolate(cam, size=(64, 64), mode="bilinear", align_corners=False)
        cam_np = cam_up[0, 0].detach().cpu().numpy().astype(np.float32)

        # Mask strictly inside wafer circle (Ch2 > 0)
        wafer_mask = (x[0, 2].detach().cpu().numpy() > 0.0).astype(np.float32)
        cam_np = cam_np * wafer_mask
        c_max = float(cam_np.max())
        if c_max > 1e-8:
            cam_np = cam_np / c_max

        peak_flat = int(np.argmax(cam_np))
        peak_r, peak_c = divmod(peak_flat, 64)
        return cam_np, (int(peak_r), int(peak_c))
    finally:
        h_fwd.remove()
        h_bwd.remove()