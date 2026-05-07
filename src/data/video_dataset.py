"""CAER video dataset.

Provides:
  - CAERVideoDataset       : CAER video dataset with fixed-length frame sampling.
  - list_caer_split_files  : enumerate CAER split files.

Labels are restricted to the three emotions used in the EEG paradigm
(neutral, happy, fearful) so that downstream RSA can compare model and EEG
geometries directly.

Usage
-----
::

    from src.data.video_dataset import CAERVideoDataset
    ds = CAERVideoDataset("data/videos/caer", split="train", clip_len=16)
"""

import os
import random
import subprocess
from typing import List, Tuple, Dict

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
from torchvision.transforms import functional as TF


LABEL_MAP = {
    0: "neutral",
    1: "happy",
    2: "fearful",
}

CAER_CLASS_TO_LABEL = {
    "neutral": 0,
    "happy": 1,
    "fear": 2,
    "fearful": 2,
}


def list_caer_split_files(root_dir: str, split: str) -> List[Tuple[str, int]]:
    """Enumerate ``(video_path, label)`` pairs for one CAER split.

    CAER is laid out as ``root_dir/<split>/<class_name>/*.mp4``.  Class names
    are mapped to {0, 1, 2} via :data:`CAER_CLASS_TO_LABEL`; classes outside
    that mapping are silently dropped.
    """
    split_dir = os.path.join(root_dir, split)
    if not os.path.isdir(split_dir):
        raise ValueError(f"CAER split directory not found: {split_dir}")

    valid_exts = {".avi", ".mp4", ".mov", ".mkv"}
    out: List[Tuple[str, int]] = []
    for class_dir in sorted(os.listdir(split_dir)):
        class_path = os.path.join(split_dir, class_dir)
        if not os.path.isdir(class_path):
            continue
        label = CAER_CLASS_TO_LABEL.get(class_dir.lower())
        if label is None:
            continue
        for fname in sorted(os.listdir(class_path)):
            ext = os.path.splitext(fname)[1].lower()
            if ext in valid_exts:
                out.append((os.path.join(class_path, fname), label))

    if len(out) == 0:
        raise ValueError(f"No CAER videos found in split: {split_dir}")
    return out


class CAERVideoDataset(Dataset):
    """CAER video dataset with fixed-length frame sampling.

    Each item is one video, decoded with ``ffmpeg``, optionally face- or
    centre-cropped, sampled to exactly ``clip_len`` frames (centre clip with
    last-frame padding if shorter, optional random temporal jitter on train),
    and normalised with ImageNet statistics.

    The constructor exposes train-only augmentations
    (colour jitter, Gaussian blur, additive noise) gated by ``augment`` and
    ``split == "train"``.
    """

    def __init__(
        self,
        root_dir: str,
        split: str,
        normalize: bool = True,
        hflip_prob: float = 0.0,
        temporal_stride: int = 1,
        clip_len: int = 16,
        resize_hw: Tuple[int, int] = (112, 112),
        seed: int = 42,
        temporal_jitter: bool = False,
        augment: bool = False,
        center_crop_ratio: float = 1.0,
        face_crop: bool = False,
        face_expand: float = 1.3,
        face_detect_interval: int = 4,
        color_jitter: float = 0.2,
        blur_prob: float = 0.15,
        noise_std: float = 0.02,
    ) -> None:
        self.root_dir = root_dir
        self.split = split
        self.normalize = normalize
        self.hflip_prob = hflip_prob
        self.temporal_stride = max(1, temporal_stride)
        self.clip_len = max(1, clip_len)
        self.resize_hw = resize_hw
        self.rng = random.Random(seed)
        self.temporal_jitter = temporal_jitter
        self.augment = augment
        self.center_crop_ratio = min(1.0, max(0.5, center_crop_ratio))
        self.face_crop = face_crop
        self.face_expand = max(1.0, face_expand)
        self.face_detect_interval = max(1, face_detect_interval)
        self.color_jitter = max(0.0, color_jitter)
        self.blur_prob = min(1.0, max(0.0, blur_prob))
        self.noise_std = max(0.0, noise_std)

        self.samples = list_caer_split_files(root_dir, split)
        self._face_detector = None
        self._cv2 = None
        if self.face_crop:
            try:
                import cv2  # type: ignore
                cascade_path = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
                detector = cv2.CascadeClassifier(cascade_path)
                if not detector.empty():
                    self._cv2 = cv2
                    self._face_detector = detector
            except Exception:
                # Fallback to center crop if OpenCV/haar cascade isn't available in runtime env.
                self._cv2 = None
                self._face_detector = None

    def __len__(self) -> int:
        return len(self.samples)

    @staticmethod
    def label_counts(samples: List[Tuple[str, int]]) -> Dict[int, int]:
        """Return ``{label: count}`` for the three target classes."""
        counts = {0: 0, 1: 0, 2: 0}
        for _, label in samples:
            counts[label] = counts.get(label, 0) + 1
        return counts

    def _load_video(self, path: str) -> np.ndarray:
        target_h, target_w = self.resize_hw
        cmd = [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            path,
            "-vf",
            f"scale={target_w}:{target_h}",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-",
        ]
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
        if proc.returncode != 0:
            raise ValueError(f"ffmpeg failed for {path}: {proc.stderr.decode('utf-8', errors='ignore')[:200]}")

        frame_size = target_h * target_w * 3
        raw = proc.stdout
        if len(raw) < frame_size:
            raise ValueError(f"Failed to load frames from video: {path}")

        n_frames = len(raw) // frame_size
        arr = np.frombuffer(raw[: n_frames * frame_size], dtype=np.uint8)
        return arr.reshape(n_frames, target_h, target_w, 3)

    def _sample_fixed_clip(self, frames: np.ndarray) -> np.ndarray:
        frames = frames[:: self.temporal_stride]
        t = frames.shape[0]
        if t == self.clip_len:
            return frames
        if t > self.clip_len:
            if self.temporal_jitter and self.split == "train":
                start = self.rng.randint(0, t - self.clip_len)
            else:
                start = max(0, (t - self.clip_len) // 2)
            return frames[start : start + self.clip_len]

        pad = np.repeat(frames[-1][None, ...], self.clip_len - t, axis=0)
        return np.concatenate([frames, pad], axis=0)

    def _crop_region(self, frames: np.ndarray, cx: float, cy: float, size: float) -> np.ndarray:
        t, h, w, _ = frames.shape
        side = int(max(8, min(min(h, w), round(size))))
        x1 = int(round(cx - side / 2))
        y1 = int(round(cy - side / 2))
        x1 = max(0, min(w - side, x1))
        y1 = max(0, min(h - side, y1))
        cropped = frames[:, y1 : y1 + side, x1 : x1 + side, :]
        if cropped.shape[1] == self.resize_hw[0] and cropped.shape[2] == self.resize_hw[1]:
            return cropped
        x = torch.from_numpy(cropped.copy()).permute(0, 3, 1, 2).to(torch.float32)
        x = F.interpolate(x, size=self.resize_hw, mode="bilinear", align_corners=False)
        return x.permute(0, 2, 3, 1).clamp(0, 255).to(torch.uint8).cpu().numpy()

    def _face_or_center_crop(self, frames: np.ndarray) -> np.ndarray:
        h, w = frames.shape[1], frames.shape[2]
        if self.face_crop and self._face_detector is not None and self._cv2 is not None:
            boxes = []
            for i in range(0, frames.shape[0], self.face_detect_interval):
                gray = self._cv2.cvtColor(frames[i], self._cv2.COLOR_RGB2GRAY)
                detected = self._face_detector.detectMultiScale(
                    gray,
                    scaleFactor=1.1,
                    minNeighbors=4,
                    minSize=(max(20, w // 8), max(20, h // 8)),
                )
                if len(detected) == 0:
                    continue
                x, y, bw, bh = max(detected, key=lambda b: int(b[2] * b[3]))
                boxes.append((x, y, bw, bh))

            if boxes:
                arr = np.asarray(boxes, dtype=np.float32)
                x, y, bw, bh = np.median(arr, axis=0)
                cx = x + bw / 2.0
                cy = y + bh / 2.0
                size = max(bw, bh) * self.face_expand
                return self._crop_region(frames, cx, cy, size)

        if self.center_crop_ratio < 0.999:
            size = min(h, w) * self.center_crop_ratio
            return self._crop_region(frames, w / 2.0, h / 2.0, size)
        return frames

    def _maybe_hflip(self, frames: np.ndarray) -> np.ndarray:
        if self.hflip_prob <= 0:
            return frames
        if self.rng.random() < self.hflip_prob:
            return frames[:, :, ::-1, :]
        return frames

    def _apply_augmentations(self, frames: torch.Tensor) -> torch.Tensor:
        if not self.augment or self.split != "train":
            return frames

        if self.color_jitter > 0:
            b = self.rng.uniform(1.0 - self.color_jitter, 1.0 + self.color_jitter)
            c = self.rng.uniform(1.0 - self.color_jitter, 1.0 + self.color_jitter)
            s = self.rng.uniform(1.0 - self.color_jitter, 1.0 + self.color_jitter)
            frames = TF.adjust_brightness(frames, b)
            frames = TF.adjust_contrast(frames, c)
            frames = TF.adjust_saturation(frames, s)

        if self.rng.random() < self.blur_prob:
            frames = TF.gaussian_blur(frames, kernel_size=[3, 3], sigma=[0.1, 1.0])

        if self.noise_std > 0:
            frames = (frames + torch.randn_like(frames) * self.noise_std).clamp(0.0, 1.0)
        return frames

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        """Decode → clip → crop → augment → normalise → return ``(frames, label)``.

        Output ``frames`` shape is ``(clip_len, 3, H, W) float32``.
        """
        path, label = self.samples[idx]
        frames = self._load_video(path)
        frames = self._sample_fixed_clip(frames)
        frames = self._face_or_center_crop(frames)
        frames = self._maybe_hflip(frames)

        frames = torch.from_numpy(frames.copy()).permute(0, 3, 1, 2).contiguous().to(torch.float32) / 255.0
        frames = self._apply_augmentations(frames)
        if self.normalize:
            mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
            std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
            frames = (frames - mean) / std
        return frames, label
