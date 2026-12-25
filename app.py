"""Compare Molmo-guided clicks with direct SAM 3 text prompts."""

import gradio as gr
import torch
from huggingface_hub.errors import GatedRepoError

from pipeline import clear_models, gpu_capacity, predict, trim_cpu_memory
from render import render


def run(
    image, concept, text_only, low_vram, gpu_gib, cpu_gib, show_points, progress=gr.Progress()
):
    if image is None:
        raise gr.Error("Upload an image first.")
    concept = (concept or "").strip()
    if not concept:
        raise gr.Error("Enter an object name or a short phrase.")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise gr.Error("This app requires a CUDA GPU with BF16 support.")

    image = image.convert("RGB")
    try:
        points, masks, retry_budget = predict(
            image, concept, text_only, low_vram, gpu_gib, cpu_gib, progress
        )
    except GatedRepoError as exc:
        raise gr.Error(
            "Request access to facebook/sam3 on Hugging Face, then run hf auth login."
        ) from exc
    except torch.cuda.OutOfMemoryError as exc:
        raise gr.Error(
            "Out of GPU memory. Try a smaller image or close other GPU apps. "
            "For Molmo 3, lower the GPU budget."
        ) from exc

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
    if low_vram or retry_budget is not None:
        # Release the full-resolution instance masks before returning unused heap pages.
        del image, masks, points
        trim_cpu_memory()

    unchanged = (gr.skip(),) * 3
    panels = unchanged + result if text_only else result + unchanged
    if retry_budget is not None:
        gr.Warning("GPU memory ran out. Retried successfully and enabled low VRAM mode.")
        return (*panels, True, retry_budget)
    return (*panels, gr.skip(), gr.skip())


def result_panel(title):
    with gr.Column():
        overlay = gr.Image(label=title, interactive=False, format="png", height=360)
        status = gr.Markdown()
        with gr.Accordion("Combined binary mask", open=False):
            mask = gr.Image(label=title, interactive=False, format="png")
    return [overlay, mask, status]


def build_app():
    capacity = gpu_capacity()
    default_low = capacity < 16
    default_budget = max(2, min(10, capacity - 2)) if capacity else 6
    with gr.Blocks(title="Molmo 3 + SAM 3") as demo:
        gr.Markdown(
            "# Molmo 3 + SAM 3\n"
            "Run each mode on the same image and phrase to compare results. "
            "Enable **Show Molmo 3 points** to mark clicks with white rings."
        )
        with gr.Row():
            image = gr.Image(
                label="Input image", type="pil", format="png", sources=["upload"], height=300
            )
            with gr.Column():
                concept = gr.Textbox(label="Object", placeholder="e.g. cat, red cars, all the chairs")
                text_only = gr.Checkbox(label="Use SAM 3 text only", value=False)
                show_points = gr.Checkbox(label="Show Molmo 3 points", value=True)
                low_vram = gr.Checkbox(
                    label="Low VRAM mode", value=default_low,
                    info="Enabled by default below 16 GB. Unloads each model after use.",
                )
                with gr.Group(visible=default_low) as budgets:
                    gpu = gr.Slider(
                        2, max(3, (capacity or 8) - 1), step=1, value=default_budget,
                        label="Molmo 3 GPU budget (GiB)",
                        info="Lower this to move more weights to system RAM.",
                    )
                    cpu = gr.Slider(
                        2, 16, step=1, value=12, label="Molmo 3 CPU budget (GiB)",
                        info="Allow enough RAM for weights that don't fit on the GPU.",
                    )
                button = gr.Button("Segment image", variant="primary")
        with gr.Row():
            outputs = result_panel("Molmo 3 points → SAM 3") + result_panel("SAM 3 text")

        gr.on(
            [text_only.change, low_vram.change],
            lambda text, low: (gr.update(visible=not text), gr.update(visible=low and not text)),
            [text_only, low_vram], [show_points, budgets], queue=False,
        )
        # Automatic retries already cleared the cache. Queue manual changes with inference.
        low_vram.input(
            clear_models, concurrency_id="segment", concurrency_limit=1, show_progress="hidden",
        )
        # Serialize resets with inference so an edited input cannot keep an old result.
        gr.on(
            [image.change, concept.change], lambda: [None] * len(outputs), outputs=outputs,
            concurrency_id="segment", concurrency_limit=1, show_progress="hidden",
        )
        button.click(
            run, [image, concept, text_only, low_vram, gpu, cpu, show_points],
            [*outputs, low_vram, gpu],
            concurrency_id="segment", concurrency_limit=1, show_progress="minimal",
        )
    return demo


if __name__ == "__main__":
    build_app().queue().launch(server_name="127.0.0.1", share=False)
