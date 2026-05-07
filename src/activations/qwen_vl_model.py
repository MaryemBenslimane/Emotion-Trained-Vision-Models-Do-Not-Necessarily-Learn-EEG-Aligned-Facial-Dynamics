"""Qwen2.5-VL activation extractor + per-frame emotion classifier.

This module is the canonical Qwen2.5-VL extractor for the EEG-RSA pipeline.
It runs each stimulus video through Qwen2.5-VL and, for every video, returns
both:

1. **Per-layer activations** (mean-pooled, L2-normalised hidden states) saved
   as one ``.pkl`` per stimulus, with the same dict-of-layers layout as the
   other extractors in this release:

   ::

       results/activations/qwen_vl/<condition_id>.pkl
            ↳  dict[ "layer_00", "layer_01", ... ]  →  (n_frames, hidden_size) ndarray


2. **Emotion predictions for every stimulus video**:
     - per-frame emotion label (greedy decode of a one-shot FER prompt);
     - per-video emotion label (majority vote across frames).

Pipeline
--------
For every video listed in ``metadata_csv``:

  1. Decode ``n_frames`` evenly-spaced RGB frames with OpenCV.
  2. For each frame, write a temporary JPEG, build the chat-style messages,
     and run one Qwen2.5-VL forward pass.
  3. Mean-pool every transformer layer's hidden states with the attention
     mask and L2-normalise → ``(n_layers, hidden_size)`` per frame.
  4. Greedy-generate a single-token emotion label (one of
     :data:`EMOTION_LABELS`) per frame.
  5. After all frames are processed, stack the per-layer activations into
     ``(n_frames, hidden_size)`` per layer and save them as one ``.pkl``.
  6. Take the majority-vote frame label as the video-level prediction.

Outputs
-------
::

    output_dir/
      activations/<condition_id>.pkl       # dict[layer_name → (n_frames, hidden_size)]
      frame_predictions.csv                # per-frame metadata + raw + parsed labels
      video_level_predictions.csv          # one majority-vote row per video
      frame_bounds.npy                     # (n_frames, 2) start/end times for RSA alignment
      summary.json                         # run-level metadata, accuracy

Expected metadata CSV columns
-----------------------------
Required: ``video_path``, ``stimulus_id``.
Optional: ``label`` (ground-truth emotion; enables accuracy reporting).

Usage
-----
::

    python -m src.activations.qwen_vl_model \\
        --metadata_csv  data/stimuli.csv \\
        --output_dir    results/activations/qwen_vl \\
        --model_id      Qwen/Qwen2.5-VL-7B-Instruct \\
        --n_frames      16
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import re
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

# Force standard HF Hub downloads on clusters where Xet is unavailable.
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "0")

from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

try:
    from qwen_vl_utils import process_vision_info
except ImportError:
    process_vision_info = None


# ---------------------------------------------------------------------------
# Emotion labels & prompt
# ---------------------------------------------------------------------------

EMOTION_LABELS = [
    "neutral",
    "happy",
    "fearful",
]

DEFAULT_PROMPT = (
    "What is the facial emotion of the person in this image? "
    f"Choose exactly one from: {', '.join(EMOTION_LABELS)}. "
    "Reply with only the label, nothing else."
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def ensure_dir(path: str | Path) -> Path:
    """Create *path* (and parents) if needed; return it as a ``Path``."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def set_seed(seed: int) -> None:
    """Seed numpy and torch (CPU + CUDA) for reproducible decoding."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def normalize_label(text: str) -> str:
    """Lowercase a label and map common aliases (``fear`` → ``fearful``)."""
    text = str(text).strip().lower()
    aliases = {
        "fear": "fearful",
        "happiness": "happy",
        "hapiness": "happy",
    }
    return aliases.get(text, text)


def make_condition_id(video_path: str, fallback_id: str, label: Optional[str]) -> str:
    """Pick a stable per-condition identifier (file stem, falling back to id+label)."""
    stem = Path(video_path).stem.strip()
    if stem:
        return stem
    if label is None:
        return fallback_id
    return f"{fallback_id}_{normalize_label(label)}"


def extract_emotion(text: str) -> str:
    """Parse a single emotion label from VLM generation output."""
    text = text.strip().lower()
    text = re.sub(r"[.,;:!?\"\']", "", text)
    text = text.split("\n")[0].strip()

    aliases = {
        "fear": "fearful",
        "happiness": "happy",
        "hapiness": "happy",
    }

    for lbl in EMOTION_LABELS:
        if re.search(rf"\b{re.escape(lbl)}\b", text):
            return lbl
    for src, tgt in aliases.items():
        if re.search(rf"\b{re.escape(src)}\b", text) and tgt in EMOTION_LABELS:
            return tgt

    return "unknown"


# ---------------------------------------------------------------------------
# Frame extraction
# ---------------------------------------------------------------------------

def extract_frames(video_path: str, n_frames: int):
    """Sample ``n_frames`` evenly-spaced RGB frames from *video_path*.

    Returns
    -------
    (frames_rgb, frame_indices, video_fps, duration_sec)
        ``frames_rgb`` is a list of HxWx3 ``uint8`` arrays;
        ``frame_indices`` are the source-video frame indices (used for
        per-frame timestamps); ``video_fps`` and ``duration_sec`` are
        decoded for downstream RSA alignment.
    """
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    video_fps = cap.get(cv2.CAP_PROP_FPS)
    if video_fps <= 0:
        video_fps = 25.0

    if total_frames <= 0:
        cap.release()
        raise RuntimeError(f"Could not read video: {video_path}")

    duration_sec = total_frames / video_fps

    if total_frames <= n_frames:
        indices = list(range(total_frames))
    else:
        indices = np.linspace(0, total_frames - 1, n_frames, dtype=int).tolist()

    frames: List[np.ndarray] = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if ret:
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        else:
            print(f"  [WARN] Could not read frame {idx} from {video_path}")

    cap.release()
    return frames, indices[:len(frames)], video_fps, duration_sec


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def load_vlm_model(
    model_id: str,
    device: str,
    dtype: str,
    attn_implementation: Optional[str] = None,
):
    """Load a Qwen2.5-VL checkpoint via ``Qwen2_5_VLForConditionalGeneration``.

    Returns ``(model, "Qwen2_5_VLForConditionalGeneration")``.  Only the
    Qwen2.5-VL class is supported; pass a Qwen2.5-VL ``model_id`` such as
    ``Qwen/Qwen2.5-VL-7B-Instruct``.
    """
    if dtype == "float16":
        torch_dtype = torch.float16
    elif dtype == "float32":
        torch_dtype = torch.float32
    else:
        torch_dtype = torch.bfloat16

    kwargs: Dict[str, Any] = {"torch_dtype": torch_dtype}
    if device == "cuda":
        kwargs["device_map"] = "auto"
    if attn_implementation:
        kwargs["attn_implementation"] = attn_implementation

    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(model_id, **kwargs)
    model.eval()
    return model, "Qwen2_5_VLForConditionalGeneration"


def mean_pool(hidden: torch.Tensor, attention_mask: Optional[torch.Tensor]) -> torch.Tensor:
    """Attention-weighted mean over the sequence axis, then L2-normalised."""
    if attention_mask is None:
        pooled = hidden.mean(dim=1)
    else:
        mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
        pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
    return F.normalize(pooled, dim=-1)


# ---------------------------------------------------------------------------
# Per-frame VLM extractor
# ---------------------------------------------------------------------------

class QwenVLExtractor:
    """Run Qwen2.5-VL on one frame at a time to capture activations + emotion.

    A single instance loads the model and processor once and writes individual
    frames to a private tmp directory (so the VLM ingests them as standard
    image inputs).  Each :meth:`infer_frame` call performs one forward pass
    for hidden states and one greedy ``generate`` for the emotion label.
    """

    def __init__(
        self,
        model_id: str,
        device: str = "cuda",
        dtype: str = "bfloat16",
        attn_implementation: Optional[str] = None,
    ):
        self.model, self.model_class = load_vlm_model(
            model_id, device, dtype, attn_implementation
        )
        self.processor = AutoProcessor.from_pretrained(model_id)
        self._tmpdir = tempfile.mkdtemp(prefix="qwen_vl_frames_")

    def _save_frame(self, frame_rgb: np.ndarray, idx: int) -> str:
        """Write one RGB frame as a JPEG inside the per-extractor tmp dir."""
        path = os.path.join(self._tmpdir, f"frame_{idx:06d}.jpg")
        bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
        cv2.imwrite(path, bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
        return path

    @torch.inference_mode()
    def infer_frame(
        self,
        frame_rgb: np.ndarray,
        frame_idx: int,
        prompt: str,
        max_new_tokens: int,
    ) -> Dict[str, Any]:
        """Run one image-prompt pass: returns hidden-state activations + emotion label.

        Returns
        -------
        dict
            ``prediction_text`` (raw VLM string), ``pred_label`` (parsed
            label in :data:`EMOTION_LABELS`), and ``layer_activations``
            of shape ``(n_layers, hidden_size)`` after attention-weighted
            mean pooling and L2 normalisation.
        """
        img_path = self._save_frame(frame_rgb, frame_idx)

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": img_path},
                    {"type": "text", "text": prompt},
                ],
            }
        ]

        prompt_text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

        image_inputs = None
        video_inputs = None
        if process_vision_info is not None:
            image_inputs, video_inputs = process_vision_info(messages)

        inputs = self.processor(
            text=[prompt_text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        )
        model_device = next(self.model.parameters()).device
        inputs = {
            k: (v.to(model_device) if torch.is_tensor(v) else v)
            for k, v in inputs.items()
        }

        # --- hidden states from forward pass ---
        outputs = self.model(
            **inputs, output_hidden_states=True, return_dict=True
        )
        hidden_states = outputs.hidden_states
        if hidden_states is None:
            raise RuntimeError("Model did not return hidden_states.")

        attention_mask = inputs.get("attention_mask", None)
        pooled_layers: List[np.ndarray] = []
        for layer_hidden in hidden_states:
            lp = mean_pool(layer_hidden, attention_mask)[0]
            pooled_layers.append(lp.detach().float().cpu().numpy())

        # --- generation for emotion prediction ---
        gen_ids = self.model.generate(
            **inputs, max_new_tokens=max_new_tokens, do_sample=False
        )
        input_len = inputs["input_ids"].shape[1]
        gen_only = gen_ids[:, input_len:]
        pred_text = self.processor.batch_decode(
            gen_only, skip_special_tokens=True, clean_up_tokenization_spaces=True
        )[0].strip()

        os.remove(img_path)

        return {
            "prediction_text": pred_text,
            "pred_label": extract_emotion(pred_text),
            "layer_activations": np.stack(pooled_layers, axis=0),  # (n_layers, hidden)
        }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    """CLI argument parser for :func:`main`."""
    p = argparse.ArgumentParser(
        description="Extract Qwen2.5-VL activations and emotion predictions from stimulus videos."
    )
    p.add_argument("--metadata_csv", type=str, required=True,
                   help="CSV with at least 'video_path' and 'stimulus_id' columns.")
    p.add_argument("--output_dir", type=str, required=True,
                   help="Output directory; activations/<id>.pkl + CSVs are written here.")

    p.add_argument("--model_id", type=str, default="Qwen/Qwen2.5-VL-7B-Instruct")
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--dtype", type=str, default="bfloat16")
    p.add_argument("--attn_implementation", type=str, default=None)

    p.add_argument("--n_frames", type=int, default=16,
                   help="Frames to sample per video (default 16, matching DINOv2).")
    p.add_argument("--max_new_tokens", type=int, default=8)
    p.add_argument("--prompt", type=str, default=DEFAULT_PROMPT)

    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max_samples", type=int, default=0,
                   help="If > 0, only process the first N videos (smoke testing).")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    """Run the unified Qwen2.5-VL extractor for every video in the metadata CSV.

    For each video the script:
      * extracts ``n_frames`` evenly-spaced frames,
      * runs Qwen2.5-VL once per frame for activations + emotion label,
      * saves a single ``.pkl`` of layer activations per video,
      * writes per-frame and per-video CSVs of the predictions.
    """
    args = parse_args()
    set_seed(args.seed)

    out_dir = ensure_dir(args.output_dir)
    act_dir = ensure_dir(out_dir / "activations")

    df = pd.read_csv(args.metadata_csv)
    required = {"video_path", "stimulus_id"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    if args.max_samples > 0:
        df = df.iloc[: args.max_samples].copy()

    extractor = QwenVLExtractor(
        model_id=args.model_id,
        device=args.device,
        dtype=args.dtype,
        attn_implementation=args.attn_implementation,
    )

    frame_rows: List[Dict[str, Any]] = []

    for row_idx, row in df.iterrows():
        video_path = str(row["video_path"])
        stimulus_id = str(row["stimulus_id"])
        label_value = row["label"] if "label" in row else None
        condition_id = make_condition_id(video_path, stimulus_id, label_value)

        if not os.path.exists(video_path):
            print(f"[WARN] Missing video, skipping: {video_path}")
            continue

        frames, frame_indices, video_fps, duration = extract_frames(
            video_path, args.n_frames
        )
        n_actual = len(frames)
        print(
            f"[{row_idx + 1}/{len(df)}] {condition_id}: "
            f"{n_actual} frames from {duration:.2f}s video"
        )

        condition_activations: List[np.ndarray] = []

        for fi, (frame, vid_frame_idx) in enumerate(zip(frames, frame_indices)):
            t_sec = vid_frame_idx / video_fps

            out = extractor.infer_frame(
                frame_rgb=frame,
                frame_idx=fi,
                prompt=args.prompt,
                max_new_tokens=args.max_new_tokens,
            )

            condition_activations.append(out["layer_activations"])

            rec: Dict[str, Any] = {
                "condition_id": condition_id,
                "stimulus_id": stimulus_id,
                "video_path": video_path,
                "frame_index": fi,
                "video_frame_index": int(vid_frame_idx),
                "t_sec": float(t_sec),
                "duration_sec": float(duration),
                "prediction_text": out["prediction_text"],
                "pred_label": out["pred_label"],
                "n_layers": int(out["layer_activations"].shape[0]),
                "hidden_size": int(out["layer_activations"].shape[1]),
            }
            if label_value is not None:
                rec["label"] = label_value
            frame_rows.append(rec)

            print(
                f"  frame {fi + 1}/{n_actual}: "
                f"pred={out['pred_label']}  raw='{out['prediction_text']}'"
            )

        # Save per-condition activation dict {f"layer_NN": (n_frames, hidden_size)}
        # to match the format used by cnn2d/3d, dinov2, resnet18 and vggface extractors.
        act_array = np.stack(condition_activations, axis=0)  # (n_frames, n_layers, hidden_size)
        n_layers = act_array.shape[1]
        act_dict = {f"layer_{i:02d}": act_array[:, i, :] for i in range(n_layers)}
        with open(act_dir / f"{condition_id}.pkl", "wb") as f:
            pickle.dump(act_dict, f, protocol=pickle.HIGHEST_PROTOCOL)

    if not frame_rows:
        raise RuntimeError("No frames were processed. Check metadata paths.")

    # ---- per-frame CSV ----
    frame_df = pd.DataFrame(frame_rows)
    frame_csv = out_dir / "frame_predictions.csv"
    frame_df.to_csv(frame_csv, index=False)

    # ---- video-level predictions (majority vote across frames) ----
    video_rows: List[Dict[str, Any]] = []
    for condition_id, sub in frame_df.groupby("condition_id", sort=False):
        pred_counts = sub["pred_label"].value_counts()
        majority_label = pred_counts.index[0]
        video_rows.append(
            {
                "condition_id": condition_id,
                "stimulus_id": sub["stimulus_id"].iloc[0],
                "video_path": sub["video_path"].iloc[0],
                "majority_pred": majority_label,
                "pred_distribution": json.dumps(pred_counts.to_dict()),
                "n_frames": int(len(sub)),
            }
        )
    video_df = pd.DataFrame(video_rows)
    video_df.to_csv(out_dir / "video_level_predictions.csv", index=False)

    # ---- frame timestamps for RSA alignment ----
    frame_bounds_dict: Dict[str, np.ndarray] = {}
    for condition_id, sub in frame_df.groupby("condition_id", sort=False):
        sub = sub.sort_values("frame_index")
        t_secs = sub["t_sec"].values
        duration = float(sub["duration_sec"].iloc[0])
        n = len(t_secs)
        if n > 1:
            half_dt = np.diff(t_secs).mean() / 2.0
        else:
            half_dt = duration / 2.0
        starts = np.clip(t_secs - half_dt, 0.0, duration)
        ends = np.clip(t_secs + half_dt, 0.0, duration)
        frame_bounds_dict[condition_id] = np.column_stack([starts, ends])

    first_key = list(frame_bounds_dict.keys())[0]
    np.save(out_dir / "frame_bounds.npy", frame_bounds_dict[first_key])

    # ---- summary ----
    summary: Dict[str, Any] = {
        "model_id": args.model_id,
        "model_class": extractor.model_class,
        "n_frames_per_video": args.n_frames,
        "n_frame_rows": int(len(frame_df)),
        "n_stimuli": int(frame_df["condition_id"].nunique()),
        "n_layers": int(frame_df["n_layers"].iloc[0]),
        "hidden_size": int(frame_df["hidden_size"].iloc[0]),
    }
    if "label" in frame_df.columns:
        valid = frame_df["label"].notna()
        if valid.any():
            sub = frame_df.loc[valid]
            frame_hits = sub.apply(
                lambda r: normalize_label(str(r["label"])) == r["pred_label"],
                axis=1,
            )
            summary["frame_accuracy"] = float(frame_hits.mean())

    if "label" in frame_df.columns and len(video_df) > 0:
        # Video-level accuracy from majority-vote labels (one row per video).
        gt_per_video = frame_df.groupby("condition_id")["label"].first()
        if gt_per_video.notna().any():
            valid_videos = video_df.set_index("condition_id").join(gt_per_video).dropna(subset=["label"])
            video_hits = valid_videos.apply(
                lambda r: normalize_label(str(r["label"])) == r["majority_pred"],
                axis=1,
            )
            summary["video_accuracy"] = float(video_hits.mean())

    with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\nDone.")
    print(f"Saved frame predictions: {frame_csv}")
    print(f"Saved video predictions: {out_dir / 'video_level_predictions.csv'}")
    print(f"Saved activations:       {act_dir}")
    print(f"Saved frame bounds:      {out_dir / 'frame_bounds.npy'}")


if __name__ == "__main__":
    main()
