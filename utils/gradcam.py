# grad-cam
from __future__ import annotations

from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import torch
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from ultralytics.data.augment import LetterBox


class _YOLOOutput(torch.nn.Module):
    def __init__(self, net: torch.nn.Module):
        super().__init__()
        self.net = net

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.net(x)
        return out[0] if isinstance(out, tuple) else out


def show_gradcam(
    yolo_model,
    image_path: str | Path,
    imgsz: int = 640,
    save_path: str | Path | None = None,
    show: bool = True,
) -> Path | None:
    bgr = cv2.imread(str(image_path))
    if bgr is None:
        raise FileNotFoundError(f'Gagal membaca gambar: {image_path}')

    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    padded = LetterBox((imgsz, imgsz), auto=False, stride=32)(image=rgb)

    net = yolo_model.model
    orig_dtype = next(net.parameters()).dtype
    device = next(net.parameters()).device
    tensor = (torch.from_numpy(padded.transpose(2, 0, 1)).float().to(device)[None] / 255.0).requires_grad_(True)

    try:
        net.float().eval()
        net.model[-1].shape = None
        target_layer = net.model[net.model[-1].f[0]]
        with GradCAM(model=_YOLOOutput(net), target_layers=[target_layer]) as cam:
            grayscale = cam(input_tensor=tensor, targets=[lambda out: out[4:].max()])[0]
    finally:
        net.to(dtype=orig_dtype)

    overlay = show_cam_on_image(padded / 255.0, grayscale, use_rgb=True)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, img, title in zip(axes, (padded, overlay), (f'Asli | {Path(image_path).name}', f'Grad-CAM (P3, {imgsz}px)')):
        ax.imshow(img)
        ax.set_title(title)
        ax.axis('off')
    plt.tight_layout()

    saved: Path | None = None
    if save_path is not None:
        saved = Path(save_path)
        saved.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(saved, dpi=150, bbox_inches='tight')
    if show:
        plt.show()
    else:
        plt.close(fig)
    return saved
