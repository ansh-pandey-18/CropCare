"""
predict.py (enhanced)

Prediction utilities for Crop Disease Detection:
- DiseasePredictor: load checkpoint + mappings, run single / batch inference
- parse_class_name: parse PlantVillage style labels "Crop___Disease"
"""

from __future__ import annotations
import os
import json
import argparse
from pathlib import Path
from typing import List, Tuple, Union, Dict, Any, Optional

import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import numpy as np

# Try import of local model class (from train.py). If not found, we will provide a clear message.
try:
    # expected in your repo: train.py defines CropDiseaseModel(...)
    from train import CropDiseaseModel  # type: ignore
    _HAS_CROP_MODEL = True
except Exception:
    CropDiseaseModel = None  # type: ignore
    _HAS_CROP_MODEL = False


# ---------------------------
# Utility helpers
# ---------------------------
def _is_image_file(path: Union[str, Path]) -> bool:
    p = Path(path)
    return p.exists() and p.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")


def _load_image(path_or_pil: Union[str, Path, Image.Image, np.ndarray]) -> Image.Image:
    """Accept path, PIL.Image or numpy array and return PIL RGB image."""
    if isinstance(path_or_pil, Image.Image):
        return path_or_pil.convert("RGB")
    if isinstance(path_or_pil, (str, Path)):
        p = Path(path_or_pil)
        if not p.exists():
            raise FileNotFoundError(f"Image file not found: {p}")
        return Image.open(p).convert("RGB")
    if isinstance(path_or_pil, np.ndarray):
        # assume HxWxC in 0..255
        arr = path_or_pil
        if arr.dtype != np.uint8:
            # try scale
            arr = (255 * (arr - arr.min()) / (arr.max() - arr.min())).astype(np.uint8)
        return Image.fromarray(arr).convert("RGB")
    raise TypeError("Unsupported image input type. Provide path, PIL.Image, or numpy.ndarray.")


def _safe_json_load(path: Union[str, Path]) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _invert_dict(d: Dict[str, int]) -> Dict[int, str]:
    return {int(v): k for k, v in d.items()}


# ---------------------------
# Main predictor class
# ---------------------------
class DiseasePredictor:
    """
    Loads a trained model and mappings and performs inference.

    - checkpoint_path: path to .pth/.pt checkpoint (may contain 'model_state_dict' or be the state_dict)
    - class_mappings_path: json mapping file (supports multiple formats; optional)
    - device: 'cuda'|'mps'|'cpu' or torch.device (optional)
    """

    def __init__(
        self,
        checkpoint_path: Union[str, Path],
        class_mappings_path: Optional[Union[str, Path]] = None,
        device: Optional[Union[str, torch.device]] = None,
        input_size: int = 224,
    ):
        # device selection
        if device is None:
            if torch.cuda.is_available():
                self.device = torch.device("cuda")
            elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
                self.device = torch.device("mps")
            else:
                self.device = torch.device("cpu")
        else:
            self.device = torch.device(device)

        self.checkpoint_path = Path(checkpoint_path)
        if not self.checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {self.checkpoint_path}")

        # load checkpoint
        ckpt = torch.load(str(self.checkpoint_path), map_location="cpu")
        # Accept both raw state_dict or a dict with keys
        if isinstance(ckpt, dict):
            self._raw_ckpt = ckpt
        else:
            # sometimes checkpoints saved as state_dict directly
            self._raw_ckpt = {"model_state_dict": ckpt}

        # Attempt to read metadata (model_name, num_classes, class_names, class_to_idx)
        self.model_name = self._raw_ckpt.get("model_name", None)
        self.num_classes = int(self._raw_ckpt.get("num_classes", 0)) if self._raw_ckpt.get("num_classes") else None
        # class names may be in checkpoint
        self.class_names = None
        if "class_names" in self._raw_ckpt:
            self.class_names = list(self._raw_ckpt["class_names"])
        if "class_to_idx" in self._raw_ckpt:
            # invert to idx->class if present
            self.idx_to_class = _invert_dict(self._raw_ckpt["class_to_idx"])
            self.class_names = [self.idx_to_class[i] for i in sorted(self.idx_to_class.keys())]
        else:
            self.idx_to_class = None

        # If a mappings file was passed, try load it (flexible formats)
        if class_mappings_path:
            mappings_path = Path(class_mappings_path)
            if not mappings_path.exists():
                raise FileNotFoundError(f"Class mappings JSON not found: {mappings_path}")
            mappings = _safe_json_load(mappings_path)
            # Multiple expected structures: { "idx_to_class": { "0": "Tomato___Late_blight", ... } }
            # or { "class_to_idx": { "Tomato___Late_blight": 0, ... } } or ["class1", "class2", ...]
            if isinstance(mappings, dict):
                if "idx_to_class" in mappings:
                    self.idx_to_class = {int(k): v for k, v in mappings["idx_to_class"].items()}
                elif "class_to_idx" in mappings:
                    self.idx_to_class = _invert_dict(mappings["class_to_idx"])
                elif "class_names" in mappings:
                    # list or dict mapping
                    vals = mappings["class_names"]
                    if isinstance(vals, list):
                        self.idx_to_class = {i: v for i, v in enumerate(vals)}
                else:
                    # maybe the file itself is the mapping dict key->meta; try to detect list
                    # fallback: if keys are numeric strings map to values
                    numeric_keys = all(k.isdigit() for k in mappings.keys()) if mappings.keys() else False
                    if numeric_keys:
                        self.idx_to_class = {int(k): v for k, v in mappings.items()}
            elif isinstance(mappings, list):
                self.idx_to_class = {i: v for i, v in enumerate(mappings)}
            # update class_names if available
            if self.idx_to_class and not self.class_names:
                self.class_names = [self.idx_to_class[i] for i in sorted(self.idx_to_class.keys())]

        # Final safety: if still missing class names, try to read from checkpoint 'classes' or 'labels'
        if not self.class_names:
            for key in ("classes", "labels", "class_labels"):
                if key in self._raw_ckpt:
                    maybe = self._raw_ckpt[key]
                    if isinstance(maybe, (list, tuple)):
                        self.class_names = list(maybe)
                        self.idx_to_class = {i: v for i, v in enumerate(self.class_names)}
                        break

        # If still not available, raise (we need labels to map indices)
        if not self.class_names and self.num_classes is None:
            raise ValueError("Could not determine class names or num_classes from checkpoint or mappings. "
                             "Provide a proper mappings JSON or re-run training to save 'class_names' in checkpoint.")
        if not self.idx_to_class:
            # build from class_names if possible
            if self.class_names:
                self.idx_to_class = {i: v for i, v in enumerate(self.class_names)}
            else:
                # fallback: create trivial mapping 0..n-1 as strings
                self.idx_to_class = {i: str(i) for i in range(self.num_classes or 1)}

        # Determine number of classes if not known
        if self.num_classes is None:
            self.num_classes = max(self.idx_to_class.keys()) + 1

        # Build the model
        self.model = self._build_model_from_checkpoint(self._raw_ckpt, num_classes=self.num_classes)

        # Send model to device
        self.model.to(self.device)
        self.model.eval()

        # Create default transforms. If checkpoint included input size, use it.
        self.input_size = int(self._raw_ckpt.get("input_size", input_size))
        self.transform = transforms.Compose([
            transforms.Resize((self.input_size, self.input_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225])
        ])

        # --- fallback: center-crop variant (helps if image has background / different scale)
        # We keep this ready and use it only if first inference is low-confidence.
        self.center_transform = transforms.Compose([
            transforms.Resize((max(self.input_size, 256), max(self.input_size, 256))),
            transforms.CenterCrop(self.input_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225])
        ])

        # Confirmation logs
        print(f"[Predictor] Loaded checkpoint: {self.checkpoint_path}")
        print(f"[Predictor] Device: {self.device}")
        print(f"[Predictor] Model name metadata: {self.model_name}")
        print(f"[Predictor] Num classes: {self.num_classes}")
        print(f"[Predictor] Available classes: {len(self.idx_to_class)}")

    def _build_model_from_checkpoint(self, ckpt: Dict[str, Any], num_classes: int):
        """
        Try to construct model instance to load state dict.
        Priority:
          1) If CropDiseaseModel is available (from train.py), instantiate it.
          2) If checkpoint contains entire model object (rare), try to use it.
          3) Otherwise raise helpful error telling what to do.
        """
        # If checkpoint contains the whole model object (not typical), try to return it
        if "model" in ckpt and hasattr(ckpt["model"], "eval"):
            model_obj = ckpt["model"]
            try:
                model_obj.eval()
                return model_obj
            except Exception:
                pass

        # If local CropDiseaseModel is available, instantiate and load state
        if _HAS_CROP_MODEL and CropDiseaseModel is not None:
            try:
                # Try to infer model_name; fallback to None
                model_name = ckpt.get("model_name", None)
                model = CropDiseaseModel(model_name=model_name or "efficientnet-b3", num_classes=num_classes, pretrained=False)
                state = ckpt.get("model_state_dict", ckpt)
                # allow non-strict load (in case of name mismatches)
                model.load_state_dict(state, strict=False)
                return model
            except Exception as e:
                print(f"[Predictor] Warning: failed to instantiate CropDiseaseModel: {e}")

        # If we cannot build model, try to provide an explicit instruction
        raise RuntimeError(
            "Unable to construct model for inference. Make sure your repository contains:\n"
            "  - train.py with CropDiseaseModel class that accepts (model_name, num_classes, pretrained)\n"
            "  - OR save an entire model object in checkpoint under key 'model'\n"
            "If you prefer to use a standard architecture (like efficientnet/timm), modify this method to build it."
        )

    # ---------------------------
    # Prediction methods
    # ---------------------------
    def predict(self, image: Union[str, Path, Image.Image, np.ndarray], top_k: int = 3) -> List[Tuple[str, float]]:
        """
        Predict top-k classes for a single image.
        Returns list of (class_name, confidence_percent)
        """

        # load PIL image
        img = _load_image(image)

        # primary transform (same as training)
        x = self.transform(img).unsqueeze(0).to(self.device)

        with torch.no_grad():
            outputs = self.model(x)
            if isinstance(outputs, tuple):
                outputs = outputs[0]

            # debug: shape and a peek at logits (helpful while debugging)
            # NOTE: commented by default to avoid clutter — uncomment while diagnosing
            # print(f"[Debug] outputs.shape: {outputs.shape}")
            probs = F.softmax(outputs, dim=1)
            topk = min(top_k, probs.shape[1])
            top_probs, top_idxs = torch.topk(probs, topk, dim=1)

        top_probs_np = top_probs[0].cpu().numpy()
        top_idxs_np = top_idxs[0].cpu().numpy()

        # Build readable predictions
        preds = []
        for p, idx in zip(top_probs_np, top_idxs_np):
            cls = self.idx_to_class.get(int(idx), str(idx))
            conf = float(p) * 100.0
            preds.append((cls, conf))

        # If top confidence is suspiciously low (e.g. below 45%), try center-crop fallback once
        # (This is non-destructive and sometimes recovers correct high-confidence for dataset-like images.)
        try_center_fallback = (len(preds) > 0 and preds[0][1] < 45.0)
        if try_center_fallback:
            x2 = self.center_transform(img).unsqueeze(0).to(self.device)
            with torch.no_grad():
                outputs2 = self.model(x2)
                if isinstance(outputs2, tuple):
                    outputs2 = outputs2[0]
                probs2 = F.softmax(outputs2, dim=1)
                tp2, ti2 = torch.topk(probs2, topk, dim=1)
            tp2_np = tp2[0].cpu().numpy()
            ti2_np = ti2[0].cpu().numpy()

            # build fallback preds
            fallback_preds = [(self.idx_to_class.get(int(idx), str(idx)), float(p) * 100.0)
                              for p, idx in zip(tp2_np, ti2_np)]

            # If fallback top confidence is better, use fallback result and log that swap
            if fallback_preds and fallback_preds[0][1] > preds[0][1] + 5.0:
                # it's significantly better — swap
                preds = fallback_preds

        return preds

    def predict_batch(self, image_paths: List[Union[str, Path]], top_k: int = 3) -> List[Dict[str, Any]]:
        """Predict multiple images; returns list of dicts {image: path, predictions: [...] }"""
        out = []
        for p in image_paths:
            try:
                res = self.predict(p, top_k=top_k)
                out.append({"image": str(p), "predictions": res})
            except Exception as e:
                out.append({"image": str(p), "error": str(e)})
        return out


# ---------------------------
# Helper to parse class names
# ---------------------------
def parse_class_name(class_name: str) -> Tuple[Optional[str], str]:
    """
    Parse PlantVillage class names of form "Crop___Disease" and return (crop, disease).
    Handles several naming quirks.
    """
    if not class_name:
        return None, ""
    if "___" in class_name:
        crop, disease = class_name.split("___", 1)
        return crop.replace("_", " ").title(), disease.replace("_", " ").title()
    # Fallback patterns: 'Crop_Disease' or 'Crop Disease'
    if "_" in class_name and class_name.count("_") >= 1:
        parts = class_name.split("_", 1)
        return parts[0].replace("_", " ").title(), parts[1].replace("_", " ").title()
    if " " in class_name:
        parts = class_name.split(" ", 1)
        return parts[0].title(), parts[1].title()
    return None, class_name


# ---------------------------
# Command-line support
# ---------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict crop disease from an image")
    parser.add_argument("--image", type=str, required=True, help="Path to image file")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/best_model.pth", help="Path to checkpoint .pth")
    parser.add_argument("--mappings", type=str, default="checkpoints/class_mappings.json", help="Path to class mappings JSON")
    parser.add_argument("--top_k", type=int, default=3, help="Number of top predictions")
    args = parser.parse_args()

    predictor = DiseasePredictor(args.checkpoint, args.mappings)
    print(f"\nPredicting: {args.image}")
    preds = predictor.predict(args.image, top_k=args.top_k)
    print("\n" + "=" * 60)
    print("PREDICTION RESULTS")
    print("=" * 60)
    for i, (cls, conf) in enumerate(preds, 1):
        crop, disease = parse_class_name(cls)
        print(f"\n{i}. {disease}")
        print(f"   Crop: {crop}")
        print(f"   Confidence: {conf:.2f}%")
        print(f"   Class: {cls}")
