"""
AI Render Studio — Flask Backend
Routes image-to-image jobs to ComfyUI V2 / V3 servers via a FIFO queue.
All state is in-memory; no database required.
"""

import os
import copy
import json
import uuid
import threading
import time
import requests
from flask import Flask, request, jsonify, render_template, Response
from datetime import datetime, timezone

app = Flask(__name__)

# G: Fix HTML not auto-reloading — no server restart needed after editing templates
app.config["TEMPLATES_AUTO_RELOAD"] = True
app.jinja_env.auto_reload = True

# ──────────────────────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────────────────────

SERVERS: dict[str, str] = {
    "v2": os.getenv("SERVER_V2", "http://192.168.30.121:8188"),
    "v3": os.getenv("SERVER_V3", "http://192.168.30.122:8188"),
}

BASE_PROMPT = (
    "highly detailed architectural visualization, photorealistic rendering, "
    "ultra-high resolution, 8K quality, professional photography, "
    "sharp focus, intricate details, realistic materials and textures"
)

NEGATIVE_PROMPT = (
    "blurry, low quality, distorted, deformed, ugly, bad anatomy, "
    "low resolution, pixelated, watermark, text, signature, amateur"
)


# I: V3 safe base prompt — enforces preserve layout/colors/materials, no redesign
V3_DEFAULT_PROMPT = (
    "Transform this 3D interior render into a photorealistic real-world image.\n\n"
    "STRICTLY preserve:\n"
    "- layout\n- geometry\n- object positions\n- colors\n- materials\n- textures\n\n"
    "DO NOT change design, furniture, or structure.\n\n"
    "Enhance ONLY:\n"
    "- lighting\n- shadows\n- reflections\n- realism\n\n"
    "The output must look like a real photograph of the SAME room.\n"
)

# J: Safe lighting styles only — no luxury/redesign risk
LIGHTING_STYLES: list[str] = [
    "Natural Daylight",
    "Warm Ambient Lighting",
    "Soft Overcast Light",
    "Studio Light",
]

# C: V3 Flux workflow file path (loaded fresh per task — never cached)
V3_WORKFLOW_PATH = os.getenv("V3_WORKFLOW_PATH", "workflows/v3_flux.json")


# Sampler settings
STEPS = int(os.getenv("STEPS", "25"))
CFG = float(os.getenv("CFG", "7.5"))
DENOISE = float(os.getenv("DENOISE", "0.75"))
SAMPLER = os.getenv("SAMPLER", "dpmpp_2m")
SCHEDULER = os.getenv("SCHEDULER", "karras")

# Polling / timeout
JOB_TIMEOUT = int(os.getenv("JOB_TIMEOUT", "300"))   # seconds
POLL_INTERVAL = int(os.getenv("POLL_INTERVAL", "3"))  # seconds

# ──────────────────────────────────────────────────────────────
# In-Memory Storage
# ──────────────────────────────────────────────────────────────

TASKS: dict = {}
QUEUE: list = []
TASKS_LOCK = threading.Lock()
QUEUE_LOCK = threading.Lock()

# ──────────────────────────────────────────────────────────────
# A: Dynamic Config — reads env on every call, no restart needed
# ──────────────────────────────────────────────────────────────

def get_checkpoint(version: str) -> str:
    """
    Read checkpoint name from environment on every call.
    Change env var → effective on next task. No server restart.
    """
    return os.getenv(
        {"v2": "CHECKPOINT_V2", "v3": "CHECKPOINT_V3"}.get(version, ""),
        {"v2": "v1-5-pruned-emaonly.safetensors", "v3": "flux1-dev.safetensors"}.get(version, ""),
    )

# ──────────────────────────────────────────────────────────────
# Prompt Builder
# ──────────────────────────────────────────────────────────────

def build_prompt(lighting_style: str, user_input: str, version: str = "v2") -> str:
    """
    Build final prompt. V3 always prepends V3_DEFAULT_PROMPT to prevent redesign.
    V2 uses standard SD architectural prompt (unchanged).
    """
    if version == "v3":
        # --- V3: Flux — safety base always prepended ---
        prompt = V3_DEFAULT_PROMPT
        if lighting_style:
            prompt += f"\nLighting style: {lighting_style}"
        if user_input:
            prompt += f"\nAdditional details: {user_input}"
        return prompt
    else:
        # --- V2: Stable Diffusion — unchanged ---
        parts = [BASE_PROMPT, f"Lighting style: {lighting_style}"]
        if user_input:
            parts.append(f"Additional details: {user_input}")
        return "\n".join(parts)


# ──────────────────────────────────────────────────────────────
# B: Workflow Builders — strictly separated by version
# ──────────────────────────────────────────────────────────────

# --- V2: Stable Diffusion ---
def build_workflow_v2(image_filename: str, positive_prompt: str, checkpoint: str) -> dict:
    """
    Stable Diffusion img2img workflow. DO NOT modify — V2 is stable and working.
    Uses CheckpointLoaderSimple → LoadImage → CLIP → VAEEncode → KSampler → SaveImage
    """
    seed = int(time.time() * 1000) % (2 ** 32)
    return {
        "1": {
            "class_type": "CheckpointLoaderSimple",
            "inputs": {"ckpt_name": checkpoint},
        },
        "2": {
            "class_type": "LoadImage",
            "inputs": {"image": image_filename, "upload": "image"},
        },
        "3": {
            "class_type": "CLIPTextEncode",
            "inputs": {"text": positive_prompt, "clip": ["1", 1]},
        },
        "4": {
            "class_type": "CLIPTextEncode",
            "inputs": {"text": NEGATIVE_PROMPT, "clip": ["1", 1]},
        },
        "5": {
            "class_type": "VAEEncode",
            "inputs": {"pixels": ["2", 0], "vae": ["1", 2]},
        },
        "6": {
            "class_type": "KSampler",
            "inputs": {
                "seed": seed,
                "steps": STEPS,
                "cfg": CFG,
                "sampler_name": SAMPLER,
                "scheduler": SCHEDULER,
                "denoise": DENOISE,
                "model": ["1", 0],
                "positive": ["3", 0],
                "negative": ["4", 0],
                "latent_image": ["5", 0],
            },
        },
        "7": {
            "class_type": "VAEDecode",
            "inputs": {"samples": ["6", 0], "vae": ["1", 2]},
        },
        "8": {
            "class_type": "SaveImage",
            "inputs": {"filename_prefix": "ai_render", "images": ["7", 0]},
        },
    }


# --- V3: Flux Image Editing ---
def load_workflow(path: str) -> dict:
    """Load ComfyUI workflow JSON from disk. Called fresh every task — never cached."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def prepare_flux_workflow(workflow: dict, image: str, image_ref: str, prompt: str) -> dict:
    """
    Inject runtime values into the V3 Flux workflow template (deep copy — never mutates original).

    Injection map (matches workflows/v3_flux.json node IDs):
      Node "4"  → main input image   (LoadImage)
      Node "5"  → reference image    (LoadImage — falls back to main image if no ref uploaded)
      Node "6"  → positive prompt    (CLIPTextEncode)
      Node "9"  → noise seed         (KSamplerAdvanced — randomised per job)
    
    Model names injected from env vars on every call (dynamic config — no restart).
    If your actual exported workflow uses different node IDs, update the keys below.
    """
    wf = copy.deepcopy(workflow)

    # Model names — read from env every call (A: dynamic config)
    if "1" in wf:  # UNETLoader
        wf["1"]["inputs"]["unet_name"] = os.getenv("FLUX_UNET", "flux1-dev.safetensors")
    if "2" in wf:  # DualCLIPLoader
        wf["2"]["inputs"]["clip_name1"] = os.getenv("FLUX_CLIP1", "t5xxl_fp16.safetensors")
        wf["2"]["inputs"]["clip_name2"] = os.getenv("FLUX_CLIP2", "clip_l.safetensors")
    if "3" in wf:  # VAELoader
        wf["3"]["inputs"]["vae_name"] = os.getenv("FLUX_VAE", "ae.safetensors")

    # Images — H: main + reference image support
    if "4" in wf:
        wf["4"]["inputs"]["image"] = image
    if "5" in wf:
        wf["5"]["inputs"]["image"] = image_ref or image  # fallback to main if no ref

    # Prompt — I: safety prompt already baked in via build_prompt()
    if "6" in wf:
        wf["6"]["inputs"]["text"] = prompt

    # Seed — randomise per job
    if "9" in wf and "noise_seed" in wf["9"].get("inputs", {}):
        wf["9"]["inputs"]["noise_seed"] = int(time.time() * 1000) % (2 ** 32)

    return wf


# ──────────────────────────────────────────────────────────────
# ComfyUI API Helpers
# ──────────────────────────────────────────────────────────────

def upload_image(image_data: bytes, filename: str, server_url: str) -> str:
    """Upload image bytes to ComfyUI and return the stored filename."""
    resp = requests.post(
        f"{server_url}/upload/image",
        files={"image": (filename, image_data, "image/png")},
        timeout=30,
    )
    resp.raise_for_status()
    return resp.json()["name"]


def submit_prompt(workflow: dict, server_url: str) -> str:
    """Submit a workflow to ComfyUI and return the prompt_id."""
    resp = requests.post(
        f"{server_url}/prompt",
        json={"prompt": workflow},
        timeout=30,
    )
    resp.raise_for_status()
    data = resp.json()
    if "error" in data:
        raise RuntimeError(f"ComfyUI rejected prompt: {data['error']}")
    return data["prompt_id"]


def await_completion(prompt_id: str, server_url: str) -> list[dict]:
    """
    Poll ComfyUI history until the job appears with output images.
    Returns a list of image dicts (filename, subfolder, type).
    Raises TimeoutError if JOB_TIMEOUT is exceeded.
    """
    deadline = time.monotonic() + JOB_TIMEOUT
    while time.monotonic() < deadline:
        time.sleep(POLL_INTERVAL)
        try:
            resp = requests.get(
                f"{server_url}/history/{prompt_id}", timeout=10
            )
            resp.raise_for_status()
            history = resp.json()
            if prompt_id in history:
                outputs = history[prompt_id].get("outputs", {})
                images = [
                    {
                        "filename": img["filename"],
                        "subfolder": img.get("subfolder", ""),
                        "type": img.get("type", "output"),
                    }
                    for node_out in outputs.values()
                    for img in node_out.get("images", [])
                ]
                if images:
                    return images
        except requests.RequestException:
            pass  # transient network hiccup — retry
    raise TimeoutError(
        f"Job {prompt_id} did not complete within {JOB_TIMEOUT}s"
    )


# ──────────────────────────────────────────────────────────────
# Queue Worker
# ──────────────────────────────────────────────────────────────

# F: Used by /reload endpoint to signal worker to stop gracefully
_WORKER_STOP = threading.Event()


def _process_task(task_id: str) -> None:
    """Execute one task end-to-end. Branches on version for V2/V3 workflow."""
    with TASKS_LOCK:
        task = TASKS.get(task_id)
        if not task or task["status"] != "queued":
            return
        task["status"] = "processing"

    server_url = SERVERS[task["version"]]

    try:
        # Step 1 — upload main image
        img_name = upload_image(
            task["image_data"],
            f"input_{task_id[:8]}.png",
            server_url,
        )

        # D: Select workflow based on version
        if task["version"] == "v3":
            # --- V3: Flux Image Editing ---
            # H: Upload reference image if provided; fallback to main image
            img_ref_name = img_name
            if task.get("ref_image_data"):
                img_ref_name = upload_image(
                    task["ref_image_data"],
                    f"ref_{task_id[:8]}.png",
                    server_url,
                )

            # E: Load workflow fresh from disk — never cached, picks up JSON edits instantly
            raw_workflow = load_workflow(V3_WORKFLOW_PATH)
            workflow = prepare_flux_workflow(raw_workflow, img_name, img_ref_name, task["prompt"])

        else:
            # --- V2: Stable Diffusion ---
            # A+E: get_checkpoint reads env every call — config changes apply without restart
            workflow = build_workflow_v2(img_name, task["prompt"], get_checkpoint("v2"))

        # Step 3 — submit & wait
        prompt_id = submit_prompt(workflow, server_url)

        with TASKS_LOCK:
            TASKS[task_id]["prompt_id"] = prompt_id

        images = await_completion(prompt_id, server_url)

        with TASKS_LOCK:
            TASKS[task_id].update(
                images=images,
                status="done",
                completed_at=datetime.now(timezone.utc).isoformat(),
            )

    except Exception as exc:
        with TASKS_LOCK:
            TASKS[task_id].update(status="error", error=str(exc))

    finally:
        with QUEUE_LOCK:
            try:
                QUEUE.remove(task_id)
            except ValueError:
                pass


def queue_worker() -> None:
    """
    FIFO background worker. Checks _WORKER_STOP so /reload can restart it gracefully.
    E: Reads config fresh on every iteration — no caching.
    """
    while not _WORKER_STOP.is_set():
        task_id = None
        with QUEUE_LOCK:
            if QUEUE:
                task_id = QUEUE[0]

        if task_id:
            with TASKS_LOCK:
                status = TASKS.get(task_id, {}).get("status")
            if status == "queued":
                _process_task(task_id)

        time.sleep(1)


# ──────────────────────────────────────────────────────────────
# Routes — Pages
# ──────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template(
        "index.html",
        lighting_styles=LIGHTING_STYLES,
        # BUG FIX: expose base prompts to JS for live preview (read-only, never sent to backend)
        base_prompt_v2=BASE_PROMPT,
        base_prompt_v3=V3_DEFAULT_PROMPT,
    )


@app.route("/queue")
def queue_page():
    return render_template("queue.html")


# ──────────────────────────────────────────────────────────────
# Routes — API
# ──────────────────────────────────────────────────────────────

@app.route("/upload", methods=["POST"])
def upload():
    """Accept an image + settings, enqueue a new render job."""
    # --- validation ---
    if "image" not in request.files:
        return jsonify({"error": "No image file in request"}), 400

    file = request.files["image"]
    if not file or file.filename == "":
        return jsonify({"error": "No file selected"}), 400

    content_type = file.content_type or ""
    if not content_type.startswith("image/"):
        return jsonify({"error": "Uploaded file must be an image"}), 400

    version = request.form.get("version", "v2").lower()
    if version not in SERVERS:
        return jsonify({"error": f"Invalid version '{version}'. Use 'v2' or 'v3'"}), 400

    lighting_style = request.form.get("lighting_style", LIGHTING_STYLES[0])
    if lighting_style not in LIGHTING_STYLES:
        lighting_style = LIGHTING_STYLES[0]

    user_input = (request.form.get("user_input") or "").strip()

    image_data = file.read()
    if not image_data:
        return jsonify({"error": "Uploaded file is empty"}), 400

    # H: V3 optional reference image (ignored for V2)
    ref_image_data = None
    ref_file = request.files.get("ref_image")
    if ref_file and ref_file.filename:
        ref_ct = ref_file.content_type or ""
        if ref_ct.startswith("image/"):
            ref_image_data = ref_file.read() or None

    # I: build_prompt now version-aware — V3 always gets safety base prompt
    prompt = build_prompt(lighting_style, user_input, version)

    # --- create task ---
    task_id = str(uuid.uuid4())
    task = {
        "task_id": task_id,
        "status": "queued",
        "version": version,
        "prompt": prompt,
        "lighting_style": lighting_style,
        "user_input": user_input,
        "prompt_id": None,
        "images": [],
        "image_data": image_data,
        "ref_image_data": ref_image_data,  # H: V3 reference image (None for V2)
        "created_at": datetime.now(timezone.utc).isoformat(),
        "completed_at": None,
        "error": None,
    }

    with TASKS_LOCK:
        TASKS[task_id] = task
    with QUEUE_LOCK:
        QUEUE.append(task_id)
        position = len(QUEUE)

    return jsonify({
        "task_id": task_id,
        "status": "queued",
        "queue_position": position,
    }), 201


@app.route("/task/<task_id>", methods=["GET"])
def get_task(task_id: str):
    """Return task status and output data (no binary image_data)."""
    with TASKS_LOCK:
        task = TASKS.get(task_id)
    if not task:
        return jsonify({"error": "Task not found"}), 404

    with QUEUE_LOCK:
        try:
            queue_position = QUEUE.index(task_id) + 1
        except ValueError:
            queue_position = None

    return jsonify({
        "task_id": task["task_id"],
        "status": task["status"],
        "version": task["version"],
        "lighting_style": task["lighting_style"],
        "user_input": task["user_input"],
        "prompt_id": task["prompt_id"],
        "images": task["images"],
        "created_at": task["created_at"],
        "completed_at": task["completed_at"],
        "queue_position": queue_position,
        "error": task["error"],
    })


@app.route("/queue_status", methods=["GET"])
def queue_status():
    """Return a summary of all tasks, newest first."""
    with TASKS_LOCK:
        snapshot = list(TASKS.values())
    with QUEUE_LOCK:
        current_queue = list(QUEUE)

    result = []
    for task in sorted(snapshot, key=lambda t: t["created_at"], reverse=True):
        tid = task["task_id"]
        try:
            pos = current_queue.index(tid) + 1
        except ValueError:
            pos = None
        result.append({
            "task_id": tid,
            "status": task["status"],
            "version": task["version"],
            "lighting_style": task["lighting_style"],
            "images": task["images"],
            "created_at": task["created_at"],
            "completed_at": task["completed_at"],
            "queue_position": pos,
            "error": task["error"],
        })

    return jsonify({
        "tasks": result,
        "queue_length": len(current_queue),
        "total": len(result),
    })


@app.route("/view/<version>/<path:filename>", methods=["GET"])
def view_image(version: str, filename: str):
    """Proxy an output image from the ComfyUI server."""
    if version not in SERVERS:
        return jsonify({"error": "Invalid version"}), 400

    server_url = SERVERS[version]
    params = {
        "filename": filename,
        "type": request.args.get("type", "output"),
    }
    subfolder = request.args.get("subfolder", "")
    if subfolder:
        params["subfolder"] = subfolder

    try:
        upstream = requests.get(
            f"{server_url}/view",
            params=params,
            timeout=20,
            stream=True,
        )
        upstream.raise_for_status()

        content_type = upstream.headers.get("content-type", "image/png")
        headers = {
            "Content-Disposition": f'attachment; filename="{filename}"',
            "Cache-Control": "public, max-age=3600",
        }
        return Response(
            upstream.iter_content(chunk_size=8192),
            content_type=content_type,
            headers=headers,
        )

    except requests.ConnectionError:
        return jsonify({"error": f"Cannot reach {version.upper()} server at {server_url}"}), 502
    except requests.Timeout:
        return jsonify({"error": "ComfyUI server timed out"}), 504
    except requests.HTTPError as exc:
        return jsonify({"error": f"ComfyUI error {exc.response.status_code}"}), 502
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.route("/reload", methods=["POST"])
def reload_worker():
    """
    F: Gracefully restart the background queue worker.
    Use when: env vars changed, worker stuck, workflow JSON updated.
    Does NOT restart Flask. In-flight task finishes before stop.
    """
    def _restart():
        _WORKER_STOP.set()
        time.sleep(1.5)          # let current worker loop iteration exit cleanly
        _WORKER_STOP.clear()
        new_thread = threading.Thread(
            target=queue_worker, daemon=True, name="queue-worker-reloaded"
        )
        new_thread.start()

    threading.Thread(target=_restart, daemon=True, name="reload-trigger").start()
    return jsonify({"status": "ok", "message": "Worker restarting gracefully — in-flight task will finish first"})


# ──────────────────────────────────────────────────────────────
# Health check
# ──────────────────────────────────────────────────────────────

@app.route("/health", methods=["GET"])
def health():
    with QUEUE_LOCK:
        q_len = len(QUEUE)
    with TASKS_LOCK:
        t_len = len(TASKS)
    return jsonify({
        "status": "ok",
        "tasks": t_len,
        "queued": q_len,
        "worker_active": not _WORKER_STOP.is_set(),
    })


# ──────────────────────────────────────────────────────────────
# Entry Point
# ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    _WORKER_STOP.clear()
    worker_thread = threading.Thread(target=queue_worker, daemon=True, name="queue-worker")
    worker_thread.start()
    print(f"  V2 (Stable Diffusion) : {SERVERS['v2']}")
    print(f"  V3 (Flux Image Edit)  : {SERVERS['v3']}")
    print(f"  V3 workflow path      : {V3_WORKFLOW_PATH}")
    print(f"  Template auto-reload  : ON")
    # G: debug=True enables template auto-reload (use_reloader=False to keep our worker thread)
    app.run(host="0.0.0.0", port=5000, debug=True, use_reloader=False)
