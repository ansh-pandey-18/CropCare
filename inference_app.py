"""
Robust Inference Application (Final)
- Handles weights alias, auto-discovers checkpoints/mappings
- Validates inputs, prints clean results, optional JSON export
- Keeps your existing DiseasePredictor / DiseaseSolutionProvider
"""

import argparse
import os
import sys
import json
import mimetypes
from pathlib import Path
from typing import Optional, List, Tuple

# Your existing project imports
from predict import DiseasePredictor, parse_class_name
from disease_solutions import DiseaseSolutionProvider

# ---------- utilities ----------

COMMON_CKPT_CANDIDATES = [
    "checkpoints/best_model.pth",
    "checkpoints/final_model.pth",
    "models/best_model.pth",
    "models/final_model.pth",
]

COMMON_MAPPING_CANDIDATES = [
    "checkpoints/class_mappings.json",
    "checkpoints/class_to_idx.json",
    "checkpoints/classes.json",
    "class_mappings.json",
    "class_to_idx.json",
    "classes.json",
    "labels.txt",
]

def is_image_file(path: Path) -> bool:
    if not path.exists() or not path.is_file():
        return False
    mime, _ = mimetypes.guess_type(str(path))
    return (mime or "").startswith("image/")

def discover_first(paths: List[str]) -> Optional[Path]:
    for p in paths:
        cand = Path(p)
        if cand.exists():
            return cand
    return None

def load_labels_from_text(path: Path) -> Optional[dict]:
    """Support labels.txt where each line is a class name."""
    try:
        with path.open("r", encoding="utf-8") as f:
            lines = [ln.strip() for ln in f if ln.strip()]
        if not lines:
            return None
        # Build {class_name: index}
        return {name: idx for idx, name in enumerate(lines)}
    except Exception:
        return None

def coerce_predictions(preds) -> List[Tuple[str, float]]:
    """
    Ensure predictions are list[(class_name, confidence_percent_float)].
    Accepts confidences in 0..1 or 0..100.
    """
    out = []
    for cls, conf in preds:
        c = float(conf)
        if 0.0 <= c <= 1.0:
            c *= 100.0
        out.append((str(cls), c))
    return out

def pick_device_hint() -> str:
    # This is just a display hint; actual device selection is inside DiseasePredictor.
    try:
        import torch
        if torch.cuda.is_available():
            return "cuda"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
        return "cpu"
    except Exception:
        return "cpu"

# ---------- main ----------

def main():
    parser = argparse.ArgumentParser(
        description="Crop Disease Detection & Solution (robust inference)"
    )
    parser.add_argument("--image", type=str, required=True, help="Path to image file")
    # alias: allow --weights as a friendlier name
    parser.add_argument("--checkpoint", "--weights", dest="checkpoint", type=str,
                        default=None, help="Path to model checkpoint (.pth/.pt)")
    parser.add_argument("--mappings", type=str, default=None,
                        help="Path to class mappings file (json or labels.txt)")
    parser.add_argument("--solutions", type=str, default=None,
                        help="Path to solutions DB (JSON; default: disease_solutions.json)")
    parser.add_argument("--top_k", type=int, default=3, help="Number of top predictions")
    parser.add_argument("--save_json", type=str, default=None,
                        help="If set, save results to this JSON file")
    parser.add_argument("--quiet", action="store_true",
                        help="If set, print minimal logs")

    args = parser.parse_args()

    # --- Step 1: Validate image ---
    img_path = Path(args.image)
    if not is_image_file(img_path):
        print(f"Error: '{img_path}' is not a valid image file.", file=sys.stderr)
        return 1

    # --- Step 2: Resolve checkpoint (weights) ---
    ckpt_path: Optional[Path] = None
    if args.checkpoint:
        ckpt_path = Path(args.checkpoint)
        if not ckpt_path.exists():
            print(f"Warning: checkpoint not found at '{ckpt_path}'. Trying auto-discovery...")
            ckpt_path = None

    if ckpt_path is None:
        found = discover_first(COMMON_CKPT_CANDIDATES)
        if found is None:
            print("Error: No checkpoint found. Tried:\n  " + "\n  ".join(COMMON_CKPT_CANDIDATES), file=sys.stderr)
            print("Tip: pass --weights models/best_model.pth (or place file in a common path).", file=sys.stderr)
            return 1
        ckpt_path = found

    # --- Step 3: Resolve class mappings ---
    mappings_path: Optional[Path] = None
    mapping_dict: Optional[dict] = None

    if args.mappings:
        mappings_path = Path(args.mappings)
        if not mappings_path.exists():
            print(f"Warning: mappings file not found at '{mappings_path}'. Will try auto-discovery...")
            mappings_path = None

    if mappings_path is None:
        found = discover_first(COMMON_MAPPING_CANDIDATES)
        if found:
            mappings_path = found

    # If it's a .txt, build dict on the fly
    if mappings_path and mappings_path.suffix.lower() == ".txt":
        mapping_dict = load_labels_from_text(mappings_path)
        if mapping_dict is None:
            print(f"Warning: failed to read labels from '{mappings_path}'. Continuing without explicit mappings.")

    if not args.quiet:
        print("==============================================")
        print("🔧 Inference Configuration")
        print(f"Image         : {img_path}")
        print(f"Checkpoint    : {ckpt_path}")
        print(f"Mappings      : {mappings_path if mappings_path else 'auto/none'}")
        print(f"Solutions     : {args.solutions or 'disease_solutions.json (default)'}")
        print(f"Top-K         : {args.top_k}")
        print(f"Device (hint) : {pick_device_hint()}")
        print("==============================================")

    # --- Step 4: Initialize predictor & solutions ---
    try:
        # If mapping_dict is provided, pass it to predictor (if supported).
        # Your existing DiseasePredictor signature is (checkpoint, mappings_path).
        # We keep that, but if we built mapping_dict from labels.txt, pass None path
        # and let the predictor load internal mappings if needed.
        predictor = DiseasePredictor(str(ckpt_path), str(mappings_path) if mappings_path else None)

        # Optionally, if your DiseasePredictor supports setting a mapping dict directly,
        # you could add a method like: predictor.set_class_mapping(mapping_dict)
        # For now, we stick to your existing interface.

    except Exception as e:
        print(f"Error: Failed to load model/checkpoint. Details: {e}", file=sys.stderr)
        return 1

    solutions_path = Path(args.solutions) if args.solutions else Path("disease_solutions.json")
    solution_provider = None
    if solutions_path.exists():
        try:
            solution_provider = DiseaseSolutionProvider(str(solutions_path))
        except Exception as e:
            print(f"Warning: Could not load solutions DB '{solutions_path}': {e}", file=sys.stderr)
    else:
        print(f"Note: Solutions DB not found at '{solutions_path}'. Continuing without recommendations.")

    # --- Step 5: Predict ---
    try:
        raw_preds = predictor.predict(str(img_path), top_k=max(1, args.top_k))
        preds = coerce_predictions(raw_preds)

        if not preds:
            print("Error: Predictor returned no results.", file=sys.stderr)
            return 1

        # --- Step 6: Present results ---
        if not args.quiet:
            print("\n🔍 DISEASE DETECTION RESULTS")
            print("=" * 70)

        table = []
        for rank, (class_name, confidence) in enumerate(preds, start=1):
            crop, disease = parse_class_name(class_name)
            status = "ℹ️ LOW" if confidence <= 30 else ("⚠️ MODERATE" if confidence <= 50 else "✅ HIGH")
            if not args.quiet:
                print(f"{rank}. {disease}")
                print(f"   Crop       : {crop}")
                print(f"   Confidence : {confidence:.2f}%")
                print(f"   Status     : {status}\n")
            table.append({
                "rank": rank,
                "class": class_name,
                "crop": crop,
                "disease": disease,
                "confidence_percent": round(confidence, 2),
                "status": status
            })

        # Solution for top prediction (if DB present and confidence reasonable)
        top_class, top_conf = preds[0]
        solution_text = None
        if solution_provider and top_conf > 30:
            if not args.quiet:
                print("=" * 70)
                print("💡 RECOMMENDED SOLUTION")
                print("=" * 70)
            try:
                solution_text = solution_provider.get_solution(top_class)
                if not args.quiet:
                    solution_provider.print_solution(top_class)
            except AttributeError:
                # Older provider with only print method
                if not args.quiet:
                    solution_provider.print_solution(top_class)
            except Exception as e:
                print(f"Warning: could not fetch solution: {e}", file=sys.stderr)
        elif not args.quiet:
            print("⚠️ Top prediction confidence is low; skipping solution recommendation.")

        # --- Step 7: Optional JSON export ---
        if args.save_json:
            out = {
                "image": str(img_path),
                "checkpoint": str(ckpt_path),
                "mappings": str(mappings_path) if mappings_path else None,
                "top_k": args.top_k,
                "predictions": table,
                "top_solution": {
                    "class": top_class,
                    "confidence_percent": round(top_conf, 2),
                    "solution_text": solution_text
                } if solution_text is not None else None
            }
            try:
                with open(args.save_json, "w", encoding="utf-8") as f:
                    json.dump(out, f, ensure_ascii=False, indent=2)
                if not args.quiet:
                    print(f"\n📄 Results saved to: {args.save_json}")
            except Exception as e:
                print(f"Warning: could not save JSON to '{args.save_json}': {e}", file=sys.stderr)

        return 0

    except Exception as e:
        print(f"Error during prediction: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
