"""Segment an image using either text or independent foreground clicks."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch


def _point_masks(model, state, points, *, low_vram=False):
    candidates = []
    for point in points:
        masks, scores, logits = model.predict_inst(
            state,
            point_coords=np.asarray([point], dtype=np.float32),
            point_labels=np.array([1], dtype=np.int32),
            multimask_output=True,
        )
        best = int(np.argmax(scores))
        mask = masks[best].astype(bool)
        if mask.any():
            candidates.append((float(scores[best]), mask))
        if low_vram:
            # Drop all proposals before allocating the next click's masks.
            del masks, scores, logits, mask

    # Two clicks can land on the same object. Prefer the higher predicted IoU.
    kept = []
    for _, mask in sorted(candidates, key=lambda item: item[0], reverse=True):
        duplicate = any(
            np.count_nonzero(mask & other) > 0.9 * np.count_nonzero(mask | other)
            for other in kept
        )
        if not duplicate:
            kept.append(mask)
    return kept


def load_sam(interactive=True):
    """An interactive model handles both text and clicks."""
    from sam3.model_builder import build_sam3_image_model

    # Meta's tracker enters autocast in its constructor. Isolate it from Gradio's workers.
    with ThreadPoolExecutor(max_workers=1) as loader:
        return loader.submit(
            build_sam3_image_model, device="cuda", load_from_HF=True,
            enable_inst_interactivity=interactive,
        ).result()


def segment(image, *, points=None, text=None, model=None):
    """Return a list of full-resolution boolean masks on the CPU."""
    if (points is None) == (text is None):
        raise ValueError("Supply either points or text.")
    if points is not None and len(points) == 0:
        return []

    from sam3.model.sam3_image_processor import Sam3Processor

    low_vram = model is None
    if low_vram:
        model = load_sam(interactive=points is not None)

    processor = state = output = None
    try:
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            processor = Sam3Processor(model, confidence_threshold=0.5)
            state = processor.set_image(image)
            if points is not None:
                return _point_masks(model, state, points, low_vram=low_vram)
            output = processor.set_text_prompt(prompt=text, state=state)
            return [mask for mask in output["masks"][:, 0].cpu().numpy() if mask.any()]
    finally:
        if low_vram:
            del output, state, processor, model
