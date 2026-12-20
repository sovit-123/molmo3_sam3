"""Compare Molmo-guided clicks with direct SAM 3 text prompts."""

import gc

import gradio as gr
import torch
from huggingface_hub.errors import GatedRepoError

from molmo3_utils import point_to
from render import render
from sam3_utils import segment


def release_memory():
    # Collect model reference cycles before releasing unused CUDA blocks.
    gc.collect()
    torch.cuda.empty_cache()


def run(image, concept, text_only, gpu_gib, show_points=True, progress=gr.Progress()):
    if image is None:
        raise gr.Error("Upload an image first.")
    concept = (concept or "").strip()
    if not concept:
        raise gr.Error("Enter an object name or a short phrase.")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise gr.Error("This app requires a CUDA GPU with BF16 support.")

    image = image.convert("RGB")
    points = []
    try:
        if text_only:
            progress(0, desc="Segmenting with SAM 3 text")
            masks = segment(image, text=concept)
        else:
            progress(0, desc="Finding points with Molmo 3")
            points = point_to(image, concept, gpu_gib)
            masks = []
            if points:
                release_memory()
                progress(0.7, desc="Segmenting points with SAM 3")
                masks = segment(image, points=points)
    except GatedRepoError as exc:
        raise gr.Error(
            "Request access to facebook/sam3 on Hugging Face, then run hf auth login."
        ) from exc
    except torch.cuda.OutOfMemoryError as exc:
        raise gr.Error(
            "Out of GPU memory. Try a smaller image or close other GPU apps. "
            "For Molmo 3, lower the GPU budget."
        ) from exc
    finally:
        release_memory()

    if not text_only and not points:
        status = "Molmo found no points. SAM skipped."
    elif not masks:
        status = "SAM found no masks. Try a different phrase."
    else:
        status = "1 mask" if len(masks) == 1 else f"{len(masks)} masks"
        if not text_only:
            count = "1 point" if len(points) == 1 else f"{len(points)} points"
            status = f"{count} · {status}"
    result = (*render(image, masks, points if show_points else ()), status)
    unchanged = (gr.skip(),) * 3
    return unchanged + result if text_only else result + unchanged


def result_panel(title):
    with gr.Column():
        overlay = gr.Image(label=title, interactive=False, format="png", height=360)
        status = gr.Markdown()
        with gr.Accordion("Combined binary mask", open=False):
            mask = gr.Image(label=title, interactive=False, format="png")
    return [overlay, mask, status]


def build_app():
    with gr.Blocks(title="Molmo 3 + SAM 3") as demo:
        gr.Markdown(
            "# Molmo 3 + SAM 3\n"
            "Run each mode on the same image and phrase to compare results. "
            "White rings mark Molmo’s points."
        )
        with gr.Row():
            image = gr.Image(
                label="Input image", type="pil", format="png", sources=["upload"], height=300
            )
            with gr.Column():
                concept = gr.Textbox(label="Object", placeholder="e.g. cat, red cars, all the chairs")
                text_only = gr.Checkbox(label="Use SAM 3 text only", value=False)
                show_points = gr.Checkbox(label="Show Molmo 3 points", value=True)
                budget = gr.Slider(
                    2, 10, step=1, value=6, label="Molmo 3 GPU budget (GiB)",
                    info="Lower values offload more weights to CPU. Start at 6 on an 8 GB GPU.",
                )
                button = gr.Button("Segment image", variant="primary")
        with gr.Row():
            outputs = result_panel("Molmo 3 points → SAM 3") + result_panel("SAM 3 text")

        text_only.change(
            lambda enabled: (gr.update(visible=not enabled), gr.update(visible=not enabled)),
            text_only, [show_points, budget], queue=False,
        )
        # Serialize resets with inference so an edited input cannot keep an old result.
        gr.on(
            [image.change, concept.change], lambda: [None] * len(outputs), outputs=outputs,
            concurrency_id="segment", concurrency_limit=1, show_progress="hidden",
        )
        button.click(
            run, [image, concept, text_only, budget, show_points], outputs,
            concurrency_id="segment", concurrency_limit=1, show_progress="minimal",
        )
    return demo


if __name__ == "__main__":
    build_app().queue().launch(server_name="127.0.0.1", share=False)
