"""TrOCR Fine-Tuning Script (Module 2 - Improved Recognition).

Fine-tunes `microsoft/trocr-base-handwritten` on the aligned handwritten line
pairs in `data/annotations/line_pairs.csv` (381 train, 76 val).

Because training a 334M-parameter VisionEncoderDecoderModel on CPU can be slow,
this script supports:
  --freeze-encoder      Freeze the ViT encoder and fine-tune only the decoder
                        (or last K decoder layers via --unfreeze-decoder-layers).
  --epochs N            Number of epochs (default: 4)
  --batch-size B        Training batch size (default: 8)
  --lr LR               Learning rate (default: 5e-5)
  --max-train-samples   Optional cap for quick feasibility benchmarking

Saves the best validation-CER checkpoint to `models/trocr_finetuned/` and logs
metrics to `results/finetune/training_log.json`.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
from PIL import Image
from rapidfuzz.distance import Levenshtein
from torch.utils.data import DataLoader, Dataset
from transformers import TrOCRProcessor, VisionEncoderDecoderModel

ROOT = Path(__file__).resolve().parent.parent
PAIRS_CSV = ROOT / "data" / "annotations" / "line_pairs.csv"
BASE_MODEL = "microsoft/trocr-base-handwritten"
DEFAULT_OUT_DIR = ROOT / "models" / "trocr_finetuned"
LOG_DIR = ROOT / "results" / "finetune"


def compute_cer(refs: List[str], hyps: List[str]) -> float:
    edits = sum(Levenshtein.distance(r, h) for r, h in zip(refs, hyps))
    total = sum(max(1, len(r)) for r in refs)
    return edits / max(1, total)


def compute_wer(refs: List[str], hyps: List[str]) -> float:
    edits = sum(Levenshtein.distance(r.split(), h.split()) for r, h in zip(refs, hyps))
    total = sum(max(1, len(r.split())) for r in refs)
    return edits / max(1, total)


class LinePairDataset(Dataset):
    def __init__(self, df: pd.DataFrame, processor: TrOCRProcessor, max_target_len: int = 64):
        self.rows = df.reset_index(drop=True)
        self.processor = processor
        self.max_target_len = max_target_len

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        row = self.rows.iloc[idx]
        img = Image.open(ROOT / row["crop_path"]).convert("RGB")
        pixel_values = self.processor(images=img, return_tensors="pt").pixel_values.squeeze(0)
        labels = self.processor.tokenizer(
            str(row["text"]).strip(),
            padding="max_length",
            truncation=True,
            max_length=self.max_target_len,
            return_tensors="pt",
        ).input_ids.squeeze(0)
        labels = labels.clone()
        labels[labels == self.processor.tokenizer.pad_token_id] = -100
        return {"pixel_values": pixel_values, "labels": labels, "text": str(row["text"]).strip()}


def evaluate(model, processor, val_df: pd.DataFrame, device: str, batch_size: int = 8) -> Dict[str, float]:
    model.eval()
    refs, hyps = [], []
    paths = [ROOT / p for p in val_df["crop_path"].tolist()]
    texts = [str(t).strip() for t in val_df["text"].tolist()]
    for i in range(0, len(paths), batch_size):
        chunk_imgs = [Image.open(p).convert("RGB") for p in paths[i:i + batch_size]]
        chunk_refs = texts[i:i + batch_size]
        pix = processor(images=chunk_imgs, return_tensors="pt").pixel_values.to(device)
        with torch.no_grad():
            ids = model.generate(pix, max_new_tokens=64, num_beams=1)
        preds = [t.strip() for t in processor.batch_decode(ids, skip_special_tokens=True)]
        refs.extend(chunk_refs)
        hyps.extend(preds)
    cer = compute_cer(refs, hyps)
    wer = compute_wer(refs, hyps)
    cer_ci = compute_cer([r.lower() for r in refs], [h.lower() for h in hyps])
    return {
        "cer": round(cer, 4),
        "wer": round(wer, 4),
        "cer_ignore_case": round(cer_ci, 4),
        "n_val": len(refs),
    }


def apply_freezing(model, freeze_encoder: bool = True, unfreeze_decoder_layers: int = 0):
    """Freeze encoder and optionally keep only top K decoder layers + lm_head trainable."""
    if freeze_encoder:
        for p in model.encoder.parameters():
            p.requires_grad = False
    if unfreeze_decoder_layers > 0:
        for p in model.decoder.parameters():
            p.requires_grad = False
        layers = getattr(model.decoder.model.decoder, "layers", None)
        if layers is not None:
            for layer in layers[-unfreeze_decoder_layers:]:
                for p in layer.parameters():
                    p.requires_grad = True
        if hasattr(model.decoder.model.decoder, "layernorm_embedding"):
            for p in model.decoder.model.decoder.layernorm_embedding.parameters():
                p.requires_grad = True
        if hasattr(model.decoder, "output_projection"):
            for p in model.decoder.output_projection.parameters():
                p.requires_grad = True
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=4e-5)
    ap.add_argument("--freeze-encoder", action="store_true", default=True)
    ap.add_argument("--unfreeze-all", action="store_true", default=False)
    ap.add_argument("--unfreeze-decoder-layers", type=int, default=2,
                    help="0 = entire decoder trainable, >0 = last K decoder layers + lm_head")
    ap.add_argument("--max-train-samples", type=int, default=0)
    ap.add_argument("--max-val-samples", type=int, default=0)
    ap.add_argument("--out-dir", type=str, default=str(DEFAULT_OUT_DIR))
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    df = pd.read_csv(PAIRS_CSV)
    df = df[(df["status"] == "aligned") & df["text"].notna()].copy()
    df["text"] = df["text"].astype(str).str.strip()
    df = df[(df["text"].str.len() > 0) & df["crop_path"].apply(lambda p: (ROOT / p).exists())]

    train_df = df[df["split"] == "train"].copy()
    val_df = df[df["split"] == "val"].copy()
    if args.max_train_samples > 0:
        train_df = train_df.head(args.max_train_samples)
    if args.max_val_samples > 0:
        val_df = val_df.head(args.max_val_samples)

    print(f"Device: {device} | Train lines: {len(train_df)} | Val lines: {len(val_df)}")
    print(f"Loading {BASE_MODEL} ...")
    processor = TrOCRProcessor.from_pretrained(BASE_MODEL, local_files_only=True)
    model = VisionEncoderDecoderModel.from_pretrained(BASE_MODEL, local_files_only=True)
    # Preserve the checkpoint's native decoder_start_token_id (2 for trocr-base-handwritten).
    # Overriding it with cls_token_id (0) breaks pretrained decoding and spikes loss!
    if model.generation_config.decoder_start_token_id is not None:
        model.config.decoder_start_token_id = model.generation_config.decoder_start_token_id
    else:
        model.config.decoder_start_token_id = processor.tokenizer.eos_token_id
    model.config.pad_token_id = processor.tokenizer.pad_token_id
    model.config.eos_token_id = processor.tokenizer.eos_token_id
    model.config.vocab_size = model.config.decoder.vocab_size
    model.to(device)

    freeze_enc = not args.unfreeze_all
    dec_layers = 0 if args.unfreeze_all else args.unfreeze_decoder_layers
    trainable, total = apply_freezing(model, freeze_encoder=freeze_enc, unfreeze_decoder_layers=dec_layers)
    print(f"Trainable params: {trainable:,} / {total:,} ({100.0 * trainable / total:.2f}%)")

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    out_dir = Path(args.out_dir)

    print("Evaluating pretrained baseline on aligned validation lines ...")
    t0 = time.time()
    base_metrics = evaluate(model, processor, val_df, device, batch_size=args.batch_size)
    print(f"Baseline val: {base_metrics} ({time.time() - t0:.1f}s)")

    ds_train = LinePairDataset(train_df, processor)
    loader = DataLoader(ds_train, batch_size=args.batch_size, shuffle=True, num_workers=0)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.01)

    history = [{
        "epoch": 0,
        "train_loss": None,
        "elapsed_sec": round(time.time() - t0, 1),
        **base_metrics,
    }]
    best_cer = base_metrics["cer"]
    saved = False

    for epoch in range(1, args.epochs + 1):
        model.train()
        ep_start = time.time()
        losses = []
        for step, batch in enumerate(loader, 1):
            pix = batch["pixel_values"].to(device)
            labels = batch["labels"].to(device)
            out = model(pixel_values=pix, labels=labels)
            loss = out.loss
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(float(loss.item()))
            if step % 10 == 0 or step == len(loader):
                print(f"  Epoch {epoch}/{args.epochs} step {step}/{len(loader)} | loss={loss.item():.4f}", flush=True)

        mean_loss = float(np.mean(losses)) if losses else 0.0
        val_metrics = evaluate(model, processor, val_df, device, batch_size=args.batch_size)
        elapsed = round(time.time() - ep_start, 1)
        row = {"epoch": epoch, "train_loss": round(mean_loss, 4), "elapsed_sec": elapsed, **val_metrics}
        history.append(row)
        print(f"Epoch {epoch} done ({elapsed}s) | loss={mean_loss:.4f} | val CER={val_metrics['cer']:.4f} | WER={val_metrics['wer']:.4f}")

        if val_metrics["cer"] < best_cer:
            best_cer = val_metrics["cer"]
            out_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(str(out_dir))
            processor.save_pretrained(str(out_dir))
            saved = True
            print(f"  -> Saved improved checkpoint to {out_dir} (val CER {best_cer:.4f})")

    summary = {
        "base_model": BASE_MODEL,
        "device": device,
        "train_lines": len(train_df),
        "val_lines": len(val_df),
        "trainable_params": trainable,
        "total_params": total,
        "freeze_encoder": freeze_enc,
        "unfreeze_decoder_layers": dec_layers,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "baseline_val": base_metrics,
        "best_val_cer": best_cer,
        "improved": saved,
        "checkpoint_dir": str(out_dir) if saved else None,
        "history": history,
    }
    (LOG_DIR / "training_log.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nTraining log saved to {LOG_DIR / 'training_log.json'}")
    if not saved:
        print("Note: fine-tuning did not beat pretrained baseline val CER; pretrained model remains default.")


if __name__ == "__main__":
    main()
