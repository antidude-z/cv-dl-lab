from torch._tensor import Tensor
from torchvision.transforms import InterpolationMode, v2


class Letterbox:
    def __init__(self, size: int = 224, fill: tuple[int, ...] = (0, 0, 0)) -> None:
        self.size: int = size
        self.fill: tuple[int, ...] = fill

    def __call__(self, img: Tensor) -> Tensor:
        _, w, h = img.size()

        scale: float = self.size / max(w, h)

        new_w: int = round(w * scale)
        new_h: int = round(h * scale)

        img: Tensor = v2.Resize(
            size=(new_h, new_w),
            interpolation=InterpolationMode.BILINEAR,
            antialias=True
        )(img)

        pad_w: int = self.size - new_w
        pad_h: int = self.size - new_h

        left: int = pad_w // 2
        right: int = pad_w - left
        top: int = pad_h // 2
        bottom: int = pad_h - top

        img: Tensor = v2.Pad(
            padding=(left, top, right, bottom),
            fill=self.fill
        )(img)

        return img