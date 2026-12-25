"""Use Molmo 3 only for 2D pointing."""

import torch

MODEL_ID = "allenai/Molmo3-4B"
REVISION = "820a65da1a4174c20f04a7dbbea1c6ccccd8451a"


def load_molmo(gpu_gib=None, cpu_gib=12):
    """Load on GPU 0, or let Accelerate split the weights for low VRAM mode."""
    from transformers import AutoModelForImageTextToText, AutoProcessor

    placement = {"device_map": {"": 0}}
    if gpu_gib is not None:
        placement = {
            "device_map": "auto",
            "max_memory": {0: f"{int(gpu_gib)}GiB", "cpu": f"{int(cpu_gib)}GiB"},
        }
    processor = AutoProcessor.from_pretrained(MODEL_ID, revision=REVISION)
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL_ID,
        revision=REVISION,
        dtype=torch.bfloat16,
        **placement,
    ).eval()
    return processor, model


def point_to(image, concept, gpu_gib=6, cpu_gib=12, *, molmo=None):
    """Return plain (x, y) pairs in original-image pixels."""
    processor, model = molmo if molmo is not None else load_molmo(gpu_gib, cpu_gib)
    messages = [{
        "role": "user",
        "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": f"Point to {concept}"},
        ],
    }]
    inputs = output = ids = None
    try:
        inputs = processor.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True,
            return_dict=True, return_tensors="pt",
        ).to(model.device)
        with torch.inference_mode():
            output = model.generate(
                **inputs, max_new_tokens=1024, do_sample=False, return_dict_in_generate=True
            )
            ids = output.sequences[:, inputs["input_ids"].shape[1]:]
            elements = processor.post_process_grounding(
                ids, output.grounding, inputs, target_sizes=[[(image.height, image.width)]]
            )[0]
    finally:
        if molmo is None:
            del model, processor, inputs, output, ids, messages

    points = [
        (x, y)
        for element in elements if element["type"] == "points"
        for x, y in element["points"].tolist()
        if 0 <= x < image.width and 0 <= y < image.height
    ]
    if molmo is None:
        del elements
    return points
