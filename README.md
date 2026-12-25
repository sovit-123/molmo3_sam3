# Molmo 3 + SAM 3

Can a point pick out an object better than its name? This local Gradio app lets you try both on the same photo.

Upload an image and enter a short phrase such as `red car` or `all the chairs`. Click **Segment image**. The app asks [Molmo 3 4B](https://huggingface.co/allenai/Molmo3-4B) to point to the objects, then sends the clicks to [SAM 3](https://github.com/facebookresearch/sam3). Uncheck **Show Molmo 3 points** before running to hide the white rings. SAM still receives the same clicks.

Turn on **Use SAM 3 text only** and click **Segment image** again. SAM receives the original phrase directly. Both results stay side by side until you change the image or phrase. Expand **Combined binary mask** below either result to download a full-resolution black-and-white PNG.

## Setup

These steps target Linux, Python 3.13 and an NVIDIA GPU with BF16 support. Request access to [facebook/sam3](https://huggingface.co/facebook/sam3) and accept the model terms before your first run.

Start in this repository with a fresh environment. These are the CUDA 12.8 wheels used for testing.

```bash
conda create -n molmo3-sam3 python=3.13 -y
conda activate molmo3-sam3
python -m pip install --upgrade pip
python -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
```

Clone Meta's code into a fresh folder inside this project. The [upstream package](https://github.com/facebookresearch/sam3/blob/main/pyproject.toml) pins NumPy below 2. [NumPy 2.1 added Python 3.13 support](https://numpy.org/doc/stable/release/2.1.0-notes.html), so the `sed` command changes that one dependency in the new clone. This workaround was tested for image inference with NumPy 2.5.5.

```bash
git clone https://github.com/facebookresearch/sam3.git facebook-sam3
git -C facebook-sam3 checkout e5c4f025d249bee7882e25251e6c331f3830d101
sed -i 's/"numpy>=1.26,<2"/"numpy>=2.1,<3"/' facebook-sam3/pyproject.toml
python -m pip install -e ./facebook-sam3 -r requirements.txt
python -m pip check
```

Keep the clone in place for the editable install. Log in with a Hugging Face read token from the account that has SAM 3 access.

```bash
hf auth login
python app.py
```

Open the local URL printed by Gradio, usually [http://127.0.0.1:7860](http://127.0.0.1:7860). Each model downloads from Hugging Face the first time you use it. Text-only mode skips Molmo entirely.

## GPU memory

The app checks the first GPU at startup and rounds its reported capacity to the nearest GiB. You can change **Low VRAM mode** on any GPU.

| GPU | Low VRAM mode by default | Molmo GPU budget | Molmo CPU budget |
| --- | --- | ---: | ---: |
| 8 GB | On | 6 GiB | 12 GiB |
| 10 GB | On | 8 GiB | 12 GiB |
| 12 GB | On | 10 GiB | 12 GiB |
| 16 GB or more | Off | Full model on GPU | — |

**Low VRAM mode** loads one model at a time. The app keeps the point coordinates, releases Molmo before loading SAM and releases SAM after segmentation. This takes longer because each run reloads the weights from the local Hugging Face cache.

Repeated model loading can leave unused memory in the CPU allocator. On Linux, the app automatically calls `malloc_trim(0)` after rendering each low VRAM result, including successful retries. This lets the allocator return unused RAM to the operating system. The app skips this step if the function is unavailable.

Use the two Molmo sliders to set the GPU and CPU weight budgets. For example, on an 8 GB card the app passes `max_memory={0: "6GiB", "cpu": "12GiB"}` to Transformers. Lowering the GPU budget moves more weights to system RAM, so leave enough room in the CPU budget. [Accelerate uses these limits for weight placement](https://huggingface.co/docs/accelerate/en/concept_guides/big_model_inference). Generation and image processing need additional memory. SAM runs on the GPU in both modes and ignores the sliders.

**Standard mode** loads each model on first use and keeps it on the GPU between requests. Text-only runs use SAM without loading Molmo. Switching memory modes clears cached models. The app processes one request at a time.

Other applications and large images can leave too little free VRAM even on a 16 GB card. If standard mode runs out of GPU memory, the app clears the models and retries once in low VRAM mode. A successful retry turns on the checkbox. If the retry also fails, enable low VRAM mode manually and try a smaller image or lower Molmo GPU budget.

### Example memory use

On an 8 GB RTX 5050 Laptop GPU, a 1280 × 853 cat photo gave these peak PyTorch allocations with sequential loading. Actual usage depends on the image and prompt.

| Stage | Peak allocated |
| --- | ---: |
| Molmo 3 pointing, 6 GiB budget | 6,261 MiB |
| SAM 3 with one point | 4,611 MiB |
| SAM 3 with text | 5,063 MiB |

If Molmo runs out of memory, try 5 GiB. If SAM runs out, close other GPU workloads or use a smaller image.

## How the prompts work

- **Points** — Typing `people` becomes `Point to people`. Molmo returns original-image pixel coordinates. SAM encodes the image once and treats each point as a separate foreground click. The app keeps the candidate with the highest predicted IoU for each click and removes near-duplicates above 0.9 mask IoU.
- **Text** — SAM sees `people` and filters detections at 0.5 confidence. A point on a jacket can select just the jacket, while the word `people` can select the whole person. Compare the boundaries as well as the counts.

If Molmo finds no points, the app skips SAM. An empty result gives a black mask. Colors are randomized for each overlay. Only the overlay gets anti-aliased outlines and markers, so the mask contains just 0 and 255.
