"""Unified TrOCR Engine with automatic fine-tuned model discovery and caching.

Supports:
  - 'auto': uses models/trocr_finetuned/ if present, else pretrained microsoft/trocr-base-handwritten
  - 'finetuned': loads models/trocr_finetuned/ (raises if missing)
  - 'pretrained': loads microsoft/trocr-base-handwritten
  - 'small': loads microsoft/trocr-small-handwritten
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_FINETUNED_DIR = ROOT / "models" / "trocr_finetuned"
PRETRAINED_BASE = "microsoft/trocr-base-handwritten"
PRETRAINED_SMALL = "microsoft/trocr-small-handwritten"


def available_models() -> dict:
    ft_ok = (DEFAULT_FINETUNED_DIR / "config.json").exists()
    return {
        "finetuned_available": ft_ok,
        "finetuned_path": str(DEFAULT_FINETUNED_DIR),
        "pretrained_base": PRETRAINED_BASE,
        "pretrained_small": PRETRAINED_SMALL,
    }


class TrOCREngine:
    def __init__(self, model_choice: str = "auto", model_path: Optional[str] = None):
        import torch
        from transformers import TrOCRProcessor, VisionEncoderDecoderModel

        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        if model_path:
            target = model_path
            label = str(model_path)
            local_only = Path(model_path).exists()
        elif model_choice == "finetuned":
            if not (DEFAULT_FINETUNED_DIR / "config.json").exists():
                raise FileNotFoundError(f"Fine-tuned model not found at {DEFAULT_FINETUNED_DIR}")
            target = str(DEFAULT_FINETUNED_DIR)
            label = "trocr-base-finetuned"
            local_only = True
        elif model_choice == "small":
            target = PRETRAINED_SMALL
            label = PRETRAINED_SMALL
            local_only = False
        elif model_choice == "auto" and (DEFAULT_FINETUNED_DIR / "config.json").exists():
            target = str(DEFAULT_FINETUNED_DIR)
            label = "trocr-base-finetuned"
            local_only = True
        else:
            target = PRETRAINED_BASE
            label = PRETRAINED_BASE
            local_only = True  # try local cache first

        self.model_name = label
        self.model_source = target

        try:
            self.processor = TrOCRProcessor.from_pretrained(target, local_files_only=local_only)
            self.model = VisionEncoderDecoderModel.from_pretrained(target, local_files_only=local_only)
        except Exception:
            if not local_only:
                raise
            # If fine-tuned folder lacks processor files, borrow from pretrained base
            if target == str(DEFAULT_FINETUNED_DIR):
                self.processor = TrOCRProcessor.from_pretrained(PRETRAINED_BASE, local_files_only=True)
                self.model = VisionEncoderDecoderModel.from_pretrained(target, local_files_only=True)
            else:
                self.processor = TrOCRProcessor.from_pretrained(target)
                self.model = VisionEncoderDecoderModel.from_pretrained(target)

        self.model.to(self.device).eval()

    def read_lines(
        self,
        pil_images: List[Image.Image],
        batch_size: int = 8,
        max_new_tokens: int = 64,
        num_beams: int = 1,
    ) -> List[Tuple[str, float, float]]:
        """Return list of (text, conf_mean, conf_min) for each cropped line image."""
        if not pil_images:
            return []
        torch = self.torch
        results: List[Tuple[str, float, float]] = []
        for i in range(0, len(pil_images), batch_size):
            chunk = [im.convert("RGB") for im in pil_images[i:i + batch_size]]
            pix = self.processor(images=chunk, return_tensors="pt").pixel_values.to(self.device)
            with torch.no_grad():
                gen = self.model.generate(
                    pix,
                    max_new_tokens=max_new_tokens,
                    num_beams=num_beams,
                    output_scores=True,
                    return_dict_in_generate=True,
                )
            texts = self.processor.batch_decode(gen.sequences, skip_special_tokens=True)
            trans = self.model.compute_transition_scores(
                gen.sequences, gen.scores, normalize_logits=True
            )
            tokens = gen.sequences[:, -len(gen.scores):]
            pad = self.processor.tokenizer.pad_token_id
            for k, t in enumerate(texts):
                mask = tokens[k] != pad
                lp = trans[k][mask]
                probs = lp.exp()
                # Clamp extreme negative log-probs cleanly
                mean_p = float(probs.mean()) if len(probs) else 0.0
                min_p = float(probs.min()) if len(probs) else 0.0
                results.append((t.strip(), max(0.0, min(1.0, mean_p)), max(0.0, min(1.0, min_p))))
        return results
