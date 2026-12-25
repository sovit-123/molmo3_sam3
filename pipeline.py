"""Manage model lifetimes for the app's single inference queue."""

import ctypes
import gc
import sys
from functools import cache

import torch

from molmo3_utils import load_molmo, point_to
from sam3_utils import load_sam, segment

GIB = 1024**3

# Only standard mode uses these no-argument calls. Never cache an image or its features.
_cached_molmo = cache(load_molmo)
_cached_sam = cache(load_sam)


def gpu_capacity():
    """Allow for cards that report slightly less than their advertised capacity."""
    if not torch.cuda.is_available():
        return 0
    return round(torch.cuda.get_device_properties(0).total_memory / GIB)


def clear_models():
    _cached_molmo.cache_clear()
    _cached_sam.cache_clear()
    gc.collect()
    torch.cuda.empty_cache()


def trim_cpu_memory():
    """Ask glibc to return unused heap pages after a sequential run."""
    if sys.platform != "linux":
        return
    try:
        trim = ctypes.CDLL(None)["malloc_trim"]
    except (AttributeError, OSError):
        return  # Some Linux systems use a C library without malloc_trim.
    trim(ctypes.c_size_t(0))


def _predict(image, concept, text_only, gpu_gib, cpu_gib, progress):
    # Only the sequential path supplies a GPU budget.
    sequential = gpu_gib is not None
    points = []
    if text_only:
        progress(0, desc="Segmenting with SAM 3 text")
        prompt = {"text": concept}
    else:
        progress(0, desc="Finding points with Molmo 3")
        if sequential:
            points = point_to(image, concept, gpu_gib, cpu_gib)
            clear_models()
        else:
            points = point_to(image, concept, molmo=_cached_molmo())
        if not points:
            return points, []
        progress(0.7, desc="Segmenting points with SAM 3")
        prompt = {"points": points}

    masks = segment(image, model=None if sequential else _cached_sam(), **prompt)
    return points, masks


def predict(image, concept, text_only, low_vram, gpu_gib, cpu_gib, progress):
    """Return points, masks and the GPU budget used for an automatic retry, if any."""
    if not low_vram:
        try:
            points, masks = _predict(image, concept, text_only, None, None, progress)
            return points, masks, None
        except torch.cuda.OutOfMemoryError:
            # Leave the exception handler before collecting the failed call's tensors.
            pass
        except Exception:
            # A failed interactive prediction may have left image features on SAM.
            clear_models()
            raise

    clear_models()
    if not low_vram:
        progress(0, desc="GPU memory full. Retrying in low VRAM mode")
        if not text_only:
            free_bytes, _ = torch.cuda.mem_get_info(0)
            gpu_gib = min(gpu_gib, max(2, int(free_bytes / GIB) - 1))
    try:
        points, masks = _predict(image, concept, text_only, gpu_gib, cpu_gib, progress)
        return points, masks, gpu_gib if not low_vram else None
    finally:
        clear_models()
