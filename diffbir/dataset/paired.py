"""
Paired LQ/GT dataset for training with pre-existing degraded images.
LQ and GT images must have the same filename and same resolution.
"""
from typing import Mapping, Any, Optional, Dict, Union
import os
import time
import io
import random

import numpy as np
from PIL import Image
import torch.utils.data as data

from .utils import center_crop_arr, random_crop_arr
from ..utils.common import instantiate_from_config


class PairedDataset(data.Dataset):
    """
    Dataset that reads paired LQ/GT images from two separate folders.
    LQ and GT images are matched by filename.

    Args:
        gt_dir: Path to the folder containing ground-truth images.
        lq_dir: Path to the folder containing low-quality images.
        out_size: Output crop size (both LQ and GT will be cropped to this size).
        crop_type: 'center', 'random', or 'none' (no cropping, images must already be out_size).
        file_backend_cfg: Config for file backend (e.g., HardDiskBackend).
    """

    def __init__(
        self,
        gt_dir: str,
        lq_dir: str,
        file_backend_cfg: Mapping[str, Any],
        out_size: int = 0,
        crop_type: str = "none",
        pad_multiple: int = 0,
    ) -> None:
        super().__init__()
        self.gt_dir = gt_dir
        self.lq_dir = lq_dir
        self.out_size = out_size
        self.crop_type = crop_type
        self.pad_multiple = pad_multiple
        assert self.crop_type in ["none", "center", "random"]
        self.file_backend = instantiate_from_config(file_backend_cfg)

        # Collect filenames that exist in both gt_dir and lq_dir
        gt_files = set(os.listdir(gt_dir))
        lq_files = set(os.listdir(lq_dir))
        common = sorted(gt_files & lq_files)
        assert len(common) > 0, (
            f"No matching filenames found between gt_dir={gt_dir} and lq_dir={lq_dir}"
        )
        self.filenames = common
        self.file_list = f"paired:{gt_dir}|{lq_dir}"  # for logging compatibility

    def _load_image(self, path: str, max_retry: int = 5) -> Optional[np.ndarray]:
        image_bytes = None
        while image_bytes is None:
            if max_retry == 0:
                return None
            image_bytes = self.file_backend.get(path)
            max_retry -= 1
            if image_bytes is None:
                time.sleep(0.5)
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        return image

    def _crop(self, pil_image: Image.Image) -> np.ndarray:
        if self.crop_type == "none" or self.out_size == 0:
            return np.array(pil_image)
        if pil_image.height == self.out_size and pil_image.width == self.out_size:
            return np.array(pil_image)
        if self.crop_type == "center":
            return center_crop_arr(pil_image, self.out_size)
        elif self.crop_type == "random":
            return random_crop_arr(pil_image, self.out_size, min_crop_frac=0.7)

    def _pad_to_multiple(self, img: np.ndarray) -> np.ndarray:
        """Pad image (HWC) so that H and W are divisible by pad_multiple."""
        if self.pad_multiple <= 0:
            return img
        h, w, c = img.shape
        pad_h = (self.pad_multiple - h % self.pad_multiple) % self.pad_multiple
        pad_w = (self.pad_multiple - w % self.pad_multiple) % self.pad_multiple
        if pad_h == 0 and pad_w == 0:
            return img
        # Reflect padding to avoid edge artifacts
        return np.pad(img, ((0, pad_h), (0, pad_w), (0, 0)), mode="reflect")

    def __getitem__(self, index: int) -> Dict[str, Union[np.ndarray, str]]:
        filename = self.filenames[index]
        gt_path = os.path.join(self.gt_dir, filename)
        lq_path = os.path.join(self.lq_dir, filename)

        # Load images, retry with random index if failed
        gt_pil = self._load_image(gt_path)
        lq_pil = self._load_image(lq_path)
        while gt_pil is None or lq_pil is None:
            print(f"Failed to load {filename}, trying another image")
            index = random.randint(0, len(self) - 1)
            filename = self.filenames[index]
            gt_path = os.path.join(self.gt_dir, filename)
            lq_path = os.path.join(self.lq_dir, filename)
            gt_pil = self._load_image(gt_path)
            lq_pil = self._load_image(lq_path)

        # For paired images with same size: apply same random crop
        if self.crop_type == "random":
            # Use same random seed for both to get identical crop
            seed = random.randint(0, 2**31)
            random.seed(seed)
            np.random.seed(seed % (2**31))
            img_gt = self._crop(gt_pil)
            random.seed(seed)
            np.random.seed(seed % (2**31))
            img_lq = self._crop(lq_pil)
        else:
            img_gt = self._crop(gt_pil)
            img_lq = self._crop(lq_pil)

        # Pad to multiple if needed (for SwinIR window_size or VAE)
        img_gt = self._pad_to_multiple(img_gt)
        img_lq = self._pad_to_multiple(img_lq)

        # hwc, rgb, float32
        # GT: [-1, 1] (matches CodeformerDataset output format)
        gt = (img_gt.astype(np.float32) / 255.0) * 2 - 1
        # LQ: [0, 1] (matches CodeformerDataset output format)
        lq = img_lq.astype(np.float32) / 255.0

        prompt = ""
        return gt, lq, prompt

    def __len__(self) -> int:
        return len(self.filenames)
