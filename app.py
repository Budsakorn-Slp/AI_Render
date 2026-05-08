"""
AI Render Studio — Flask Backend
Routes image-to-image jobs to ComfyUI V2 / V3 servers via a FIFO queue.
All state is in-memory; no database required.
"""

import os
import copy
import json
import uuid
import random
import threading
import time
import requests
from flask import Flask, request, jsonify, render_template, Response
from typing import Optional, List, Dict
from datetime import datetime, timezone

app = Flask(__name__)

# G: Fix HTML not auto-reloading — no server restart needed after editing templates
app.config["TEMPLATES_AUTO_RELOAD"] = True
app.jinja_env.auto_reload = True

# ──────────────────────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────────────────────

SERVERS: Dict[str, str] = {
    "v2": os.getenv("SERVER_V2", "http://192.168.30.121:8188"),
    "v3": os.getenv("SERVER_V3", "http://192.168.30.122:8188"),
}

# V2 (Qwen Image Edit) — Rendering Style base prompts
V2_RENDER_STYLE_PROMPTS: Dict[str, str] = {
    "photorealistic": (
        "Convert this interior design render into a realistic photorealistic image. "
        "Keep the exact layout, furniture, colors, and decorations the same as in the reference image. "
        "Do not change positions, proportions, or objects. "
        "Just enhance textures, lighting, shadows, and materials to make it look like a real photo. "
        "Ultra realistic, natural lighting, high detail, sharp focus, 8K render."
    ),
    "luxury": (
        "Transform this interior render into a luxury high-end photorealistic image. "
        "Keep all furniture positions and layout exactly as shown. "
        "Enhance surfaces to look premium — polished marble, rich fabrics, gilded accents. "
        "Add elegant warm ambient lighting. Ultra detailed, luxury interior photography, 8K."
    ),
    "minimalist": (
        "Convert this interior render to a clean minimalist photorealistic image. "
        "Preserve exact layout and all objects. "
        "Enhance with natural diffused light, white and neutral tones, simple refined materials. "
        "Nordic minimalist interior photography, sharp focus, 8K."
    ),
    "warm_cozy": (
        "Transform this interior into a warm cozy photorealistic render. "
        "Keep all objects and layout unchanged. "
        "Add warm golden-hour lighting, soft diffused shadows, inviting cozy atmosphere. "
        "Lifestyle interior photography, high detail, 8K."
    ),
    "industrial": (
        "Convert this interior to an industrial style photorealistic image. "
        "Preserve all layout and furniture positions exactly. "
        "Enhance with dramatic lighting, raw concrete textures, metal accents, exposed structure. "
        "Urban industrial interior photography, high contrast, 8K."
    ),
    "scandinavian": (
        "Transform this interior render into a Scandinavian photorealistic image. "
        "Keep exact layout and all objects. "
        "Enhance with natural wood textures, bright white tones, soft diffused daylight. "
        "Clean Nordic hygge aesthetic, ultra realistic, 8K."
    ),
    "mid_century": (
        "Convert this interior to a mid-century modern photorealistic image. "
        "Preserve all objects and layout exactly. "
        "Enhance with warm tones, retro-modern materials, characteristic period-accurate lighting. "
        "High quality mid-century interior photography, 8K."
    ),
    "natural_daylight": (
        "Transform this interior render with natural daylight illumination. "
        "Keep all furniture and objects exactly as shown. "
        "Add realistic sunlight through windows, accurate soft shadows, natural color temperature. "
        "Photorealistic daylight interior photography, 8K."
    ),
    "evening": (
        "Convert this interior to an evening ambiance photorealistic image. "
        "Preserve all layout and objects completely. "
        "Add warm interior artificial lighting, glowing fixtures, deep moody shadows, night-time atmosphere. "
        "Ultra realistic evening interior photography, 8K."
    ),
}

# Default fallback when no style chosen
BASE_PROMPT = V2_RENDER_STYLE_PROMPTS["photorealistic"]

# V2 (Qwen) — additional ceiling / wall feature text additions
V2_CEILING_FEATURES: Dict[str, str] = {
    "recessed_lights": "recessed ceiling downlights flush-mounted into the ceiling",
    "chandelier": "an elegant statement chandelier as the central ceiling fixture",
    "track_lighting": "a modern adjustable track lighting system on the ceiling",
    "coffered_ceiling": "architectural coffered ceiling with decorative recessed panels",
    "exposed_beams": "exposed natural wooden ceiling beams as a rustic architectural feature",
    "led_strip": "LED strip lighting along ceiling perimeter for soft indirect ambient glow",
    "pendant_lights": "stylish decorative pendant lights hanging from the ceiling",
    "ceiling_fan": "a ceiling fan with integrated light fixture",
}

NEGATIVE_PROMPT = (
    "blurry, low quality, distorted, deformed, ugly, bad anatomy, "
    "low resolution, pixelated, watermark, text, signature, amateur"
)


# I: V3 safe base prompt — enforces preserve layout/colors/materials, no redesign
V3_DEFAULT_PROMPT = (
    "Ultra photorealistic interior render, preserve 100% original layout, composition, "
    "furniture placement, object positions, proportions, colors, materials, decorations "
    "exactly as the reference image, no changes allowed, no object movement, no redesign\n\n"
    "Enhance realism with physically accurate lighting, global illumination, ray tracing, "
    "soft shadows, ambient occlusion, high dynamic range, realistic reflections, detailed "
    "textures, natural color grading\n\n"
    "Improve floor material realism, subtle reflection, correct roughness, micro surface detail\n\n"
    "Maintain original camera angle, focal length, perspective\n\n"
    "8K, ultra detailed, cinematic quality, sharp focus"
)

# V3 Lighting options — 7 styles with Thai labels + prompt additions
V3_LIGHTING_OPTIONS: Dict[str, Dict[str, str]] = {
    "morning": {
        "label": "แสงแดดยามเช้า",
        "sub":   "Morning Light",
        "icon":  "🌅",
        "prompt": (
            "Add soft warm morning sunlight, low angle sunlight entering from window, "
            "golden tone, long soft shadows, gentle light rays, slightly cool ambient balance, "
            "calm atmosphere"
        ),
    },
    "noon": {
        "label": "แสงแดดตอนกลางวัน",
        "sub":   "Noon Light",
        "icon":  "☀️",
        "prompt": (
            "Bright neutral daylight, sunlight from high angle, balanced white light, "
            "minimal shadow softness, clean and crisp illumination, natural exposure, "
            "realistic indoor brightness"
        ),
    },
    "afternoon": {
        "label": "แสงแดดยามบ่าย",
        "sub":   "Afternoon Light",
        "icon":  "🌤️",
        "prompt": (
            "Warm afternoon sunlight, medium angle sun, slightly stronger contrast, "
            "warmer tone, defined shadows, cozy and natural lighting"
        ),
    },
    "golden_hour": {
        "label": "แสงแดดยามเย็น",
        "sub":   "Golden Hour",
        "icon":  "🌇",
        "prompt": (
            "Golden hour lighting, rich warm orange sunlight, long dramatic shadows, "
            "soft glow, cinematic atmosphere, warm highlights and soft contrast"
        ),
    },
    "dusk": {
        "label": "แสงแดดยามหัวค่ำ",
        "sub":   "Dusk / Blue Hour",
        "icon":  "🌆",
        "prompt": (
            "Cool blue ambient light from outside, dim natural light, interior lights softly visible, "
            "subtle contrast between warm indoor lighting and cool outdoor tones, cinematic evening mood"
        ),
    },
    "studio": {
        "label": "แสงจากไฟ Studio",
        "sub":   "Studio Light",
        "icon":  "💡",
        "prompt": (
            "Professional studio lighting, softbox illumination, controlled highlights, soft shadows, "
            "evenly lit scene, high-end interior photography style, clean and polished look"
        ),
    },
    "window_rays": {
        "label": "แสงสาดเข้าทางหน้าต่าง",
        "sub":   "Window Light Rays",
        "icon":  "🪟",
        "prompt": (
            "Strong directional sunlight beams entering through window, visible light rays, "
            "volumetric lighting, dust particles in air, high contrast between light and shadow, "
            "dramatic interior lighting"
        ),
    },
}

LIGHTING_STYLES: List[str] = list(V3_LIGHTING_OPTIONS.keys())

# ── V3 Enhancement Strength — controls how much Flux changes the image ──
# Mapped to KSamplerAdvanced start_at_step (higher = less change / more original preserved)
V3_ENHANCEMENT_LEVELS: Dict[str, Dict] = {
    "subtle":   {"start_at_step": 14, "label": "Subtle — รักษาต้นฉบับ"},
    "balanced": {"start_at_step": 8,  "label": "Balanced — สมดุล"},
    "strong":   {"start_at_step": 2,  "label": "Strong — เปลี่ยนแปลงมาก"},
}

# ── V3 Guidance Strength — controls how strictly Flux follows the prompt ──
# Mapped to FluxGuidance node's guidance value
V3_GUIDANCE_LEVELS: Dict[str, Dict] = {
    "soft":   {"guidance": 2.0, "label": "Soft — นุ่มนวล"},
    "normal": {"guidance": 3.5, "label": "Normal — ปกติ"},
    "sharp":  {"guidance": 5.5, "label": "Sharp — เข้มข้น"},
}

# ── V3 Quality Steps ──
V3_STEPS_OPTIONS: Dict[str, Dict] = {
    "fast":     {"steps": 15, "label": "Fast — เร็ว (15 steps)"},
    "standard": {"steps": 20, "label": "Standard — มาตรฐาน (20 steps)"},
    "quality":  {"steps": 30, "label": "Quality — คุณภาพสูง (30 steps)"},
}

# C: V3 Flux workflow file path (loaded fresh per task — never cached)
V3_WORKFLOW_PATH = os.getenv("V3_WORKFLOW_PATH", "workflows/v3_flux.json")
V2_WORKFLOW_PATH = os.getenv("V2_WORKFLOW_PATH", "workflows/v2_qwen.json")



# Sampler settings
STEPS = int(os.getenv("STEPS", "25"))
CFG = float(os.getenv("CFG", "7.5"))
DENOISE = float(os.getenv("DENOISE", "0.75"))
SAMPLER = os.getenv("SAMPLER", "dpmpp_2m")
SCHEDULER = os.getenv("SCHEDULER", "karras")

# Polling / timeout
JOB_TIMEOUT = int(os.getenv("JOB_TIMEOUT", "1800"))   # seconds
POLL_INTERVAL = int(os.getenv("POLL_INTERVAL", "3"))  # seconds

# ──────────────────────────────────────────────────────────────
# In-Memory Storage
# ──────────────────────────────────────────────────────────────

TASKS: dict = {}
TASKS_LOCK = threading.Lock()

# ── Per-version independent queues — V2 and V3 run in parallel on separate servers ──
QUEUES: Dict[str, list] = {"v2": [], "v3": []}
QUEUE_LOCKS: Dict[str, threading.Lock] = {
    "v2": threading.Lock(),
    "v3": threading.Lock(),
}

def _get_queue_position(task_id: str, version: str) -> Optional[int]:
    """Return 1-based position in the version's queue, or None if not queued."""
    lock = QUEUE_LOCKS.get(version)
    if not lock:
        return None
    with lock:
        try:
            return QUEUES[version].index(task_id) + 1
        except ValueError:
            return None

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

def build_prompt(
    lighting_style: str,
    user_input: str,
    version: str = "v2",
    rendering_style: str = "photorealistic",
    ceiling_features: Optional[List[str]] = None,
) -> str:
    """
    Build final prompt.
    - V3: always prepends V3_DEFAULT_PROMPT (Flux safety base).
    - V2: builds from selected rendering_style + optional ceiling features + user input.
    """
    if version == "v3":
        # --- V3: Flux — safety base always prepended ---
        prompt = V3_DEFAULT_PROMPT
        if lighting_style and lighting_style in V3_LIGHTING_OPTIONS:
            prompt += "\n\nLighting: " + V3_LIGHTING_OPTIONS[lighting_style]["prompt"]
        if user_input:
            prompt += f"\nAdditional details: {user_input}"
        return prompt
    else:
        # --- V2: Qwen Image Edit ---
        base = V2_RENDER_STYLE_PROMPTS.get(rendering_style, BASE_PROMPT)
        parts = [base]

        # Append selected ceiling/wall features
        if ceiling_features:
            valid = [
                V2_CEILING_FEATURES[f]
                for f in ceiling_features
                if f in V2_CEILING_FEATURES
            ]
            if valid:
                parts.append(
                    "Include the following ceiling and wall features: " + "; ".join(valid) + "."
                )

        if user_input:
            parts.append(f"Additional details: {user_input}")

        return "\n".join(parts)

# --- V3: Flux Image Editing ---
def load_workflow(path: str) -> dict:
    """Load ComfyUI workflow JSON from disk. Called fresh every task — never cached."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def prepare_flux_workflow(
    workflow: dict,
    image: str,
    image_ref: str,
    prompt: str,
    enhancement: str = "balanced",
    guidance: str = "normal",
    quality: str = "standard",
) -> dict:

    import copy, random, os

    wf = copy.deepcopy(workflow)

    # ─────────────────────────────
    # 1. Model names
    # ─────────────────────────────
    if "1" in wf:
        wf["1"]["inputs"]["unet_name"] = os.getenv("FLUX_UNET", "flux1-dev.safetensors")

    if "2" in wf:
        wf["2"]["inputs"]["clip_name1"] = os.getenv("FLUX_CLIP1", "t5xxl_fp16.safetensors")
        wf["2"]["inputs"]["clip_name2"] = os.getenv("FLUX_CLIP2", "clip_l.safetensors")

    if "3" in wf:
        wf["3"]["inputs"]["vae_name"] = os.getenv("FLUX_VAE", "ae.safetensors")


    # ─────────────────────────────
    # 2. Inject IMAGE (สำคัญสุด)
    # ─────────────────────────────
    load_nodes = [n for n in wf.values() if n.get("class_type") == "LoadImage"]

    if not load_nodes:
        print("[WARN] No LoadImage node found in workflow")

    # main image
    if load_nodes:
        load_nodes[0]["inputs"]["image"] = image

    # reference image (ถ้ามี)
    if len(load_nodes) > 1:
        load_nodes[1]["inputs"]["image"] = image_ref or image


    # ─────────────────────────────
    # 3. Prompt
    # ─────────────────────────────
    if "6" in wf:
        wf["6"]["inputs"]["text"] = prompt
    else:
        # fallback: หา CLIPTextEncode
        for node in wf.values():
            if node.get("class_type") == "CLIPTextEncode":
                node["inputs"]["text"] = prompt


    # ─────────────────────────────
    # 4. Guidance (FluxGuidance)
    # ─────────────────────────────
    if "8" in wf and "guidance" in wf["8"].get("inputs", {}):
        g = V3_GUIDANCE_LEVELS.get(guidance, V3_GUIDANCE_LEVELS["normal"])
        wf["8"]["inputs"]["guidance"] = g["guidance"]


    # ─────────────────────────────
    # 5. Sampler (seed / steps / strength)
    # ─────────────────────────────
    if "9" in wf:
        enh  = V3_ENHANCEMENT_LEVELS.get(enhancement, V3_ENHANCEMENT_LEVELS["balanced"])
        qual = V3_STEPS_OPTIONS.get(quality, V3_STEPS_OPTIONS["standard"])

        inp = wf["9"].setdefault("inputs", {})
        inp["noise_seed"]    = random.randint(0, 2**32)
        inp["steps"]         = qual["steps"]
        inp["start_at_step"] = enh["start_at_step"]

    else:
        # fallback: หา SamplerCustomAdvanced
        for node in wf.values():
            if node.get("class_type") in ["SamplerCustomAdvanced", "KSamplerAdvanced"]:
                inp = node.setdefault("inputs", {})
                inp["noise_seed"] = random.randint(0, 2**32)


    return wf

def prepare_v2_workflow(wf, image, prompt):
    import copy, random
    wf = copy.deepcopy(wf)

    def find_nodes(class_type):
        return [v["inputs"] for v in wf.values() if v.get("class_type") == class_type]

    # ── inject image ──
    for node in find_nodes("LoadImage"):
        node["image"] = image

    # ── inject prompt ──
    for node in find_nodes("TextEncodeQwenImageEdit"):
        node["prompt"] = prompt

    # ── inject seed ──
    for node in find_nodes("KSampler"):
        node["seed"] = random.randint(0, 999999999)

    return wf

# ──────────────────────────────────────────────────────────────
# ComfyUI API Helpers
# ──────────────────────────────────────────────────────────────

def upload_image(
    image_data: bytes,
    filename: str,
    server_url: str,
    mime_type: str = "image/png",
    retries: int = 3,
) -> str:
    """
    Upload image bytes to ComfyUI /upload/image and return the stored filename.

    - Uses the actual mime_type so ComfyUI doesn't receive a JPEG labelled as PNG.
    - Derives the correct file extension from mime_type automatically.
    - Retries up to `retries` times with a short backoff on transient errors.
    """
    # ── Map mime → extension so ComfyUI can identify the format ──
    _EXT = {
        "image/jpeg": ".jpg",
        "image/jpg":  ".jpg",
        "image/png":  ".png",
        "image/webp": ".webp",
        "image/gif":  ".gif",
        "image/bmp":  ".bmp",
    }
    ext = _EXT.get(mime_type.lower(), ".png")

    # ── Ensure filename carries the right extension ──────────────
    base = filename.rsplit(".", 1)[0] if "." in filename else filename
    safe_filename = base + ext

    last_exc: Exception = RuntimeError("upload_image: no attempts made")

    for attempt in range(1, retries + 1):
        try:
            resp = requests.post(
                f"{server_url}/upload/image",
                files={"image": (safe_filename, image_data, mime_type)},
                timeout=30,
            )
            if not resp.ok:
                raise RuntimeError(
                    f"ComfyUI upload failed [{resp.status_code}]: {resp.text[:200]}"
                )
            data = resp.json()
            stored_name = data.get("name") or data.get("filename")
            if not stored_name:
                raise RuntimeError(
                    f"ComfyUI upload response missing 'name': {data}"
                )
            print(
                f"[upload_image] ✓ attempt={attempt} "
                f"filename={safe_filename!r} → stored={stored_name!r} "
                f"server={server_url}"
            )
            return stored_name

        except requests.Timeout as exc:
            last_exc = RuntimeError(f"Upload timeout (attempt {attempt}/{retries})")
            print(f"[upload_image] timeout attempt {attempt}")
        except requests.ConnectionError as exc:
            last_exc = RuntimeError(
                f"Cannot reach ComfyUI at {server_url} (attempt {attempt}/{retries})"
            )
            print(f"[upload_image] connection error attempt {attempt}: {exc}")
        except RuntimeError:
            raise  # don't retry on ComfyUI-level errors (400/500)
        except Exception as exc:
            last_exc = exc
            print(f"[upload_image] unexpected error attempt {attempt}: {exc}")

        if attempt < retries:
            time.sleep(2 * attempt)  # back-off: 2s, 4s

    raise last_exc


def submit_prompt(workflow: dict, server_url: str) -> str:
    """
    Submit a workflow to ComfyUI and return the prompt_id.
    On failure, raises RuntimeError with the full ComfyUI response body
    so node errors and missing-model errors are visible in the task log.
    """
    resp = requests.post(
        f"{server_url}/prompt",
        json={"prompt": workflow, "client_id": str(uuid.uuid4())},
        timeout=30,
    )

    # ── Capture ComfyUI error details before raising ────────────
    if not resp.ok:
        try:
            body = resp.json()
            # ComfyUI returns {"error": {...}, "node_errors": {...}} on validation failure
            err_msg  = body.get("error", {})
            node_err = body.get("node_errors", {})
            detail   = f"ComfyUI {resp.status_code}: {err_msg}"
            if node_err:
                detail += f" | node_errors: {node_err}"
        except Exception:
            detail = f"ComfyUI {resp.status_code}: {resp.text[:500]}"
        raise RuntimeError(detail)

    data = resp.json()
    if "error" in data:
        raise RuntimeError(f"ComfyUI rejected prompt: {data['error']}")
    return data["prompt_id"]


def await_completion(prompt_id: str, server_url: str):
    while True:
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
            pass  # retry forever

# ──────────────────────────────────────────────────────────────
# Queue Worker
# ──────────────────────────────────────────────────────────────

# F: Used by /reload endpoint to signal worker to stop gracefully
_WORKER_STOP = threading.Event()

def _process_task(task_id: str) -> None:
    """Execute one task end-to-end. Branches on version for V2/V3 workflow (JSON-based)."""

    with TASKS_LOCK:
        task = TASKS.get(task_id)
        if not task or task["status"] != "queued":
            return
        task["status"] = "processing"

    server_url = SERVERS[task["version"]]
    ver         = task["version"]
    mime        = task.get("image_mime", "image/png")
    ref_mime    = task.get("ref_image_mime", "image/png")
    orig        = task.get("orig_name", "upload")

    try:
        # ─────────────────────────────
        # STEP 1: Upload main image
        # ─────────────────────────────
        print(f"[task:{task_id[:8]}] [{ver}] uploading main image "
              f"orig={orig!r} mime={mime} → {server_url}")

        img_name = upload_image(
            task["image_data"],
            f"input_{task_id[:8]}",
            server_url,
            mime_type=mime,
        )

        print(f"[task:{task_id[:8]}] [{ver}] main image stored as {img_name!r}")

        # ─────────────────────────────
        # STEP 2: Build workflow
        # ─────────────────────────────

        if ver == "v3":
            # ===== V3 (Flux) =====
            img_ref_name = img_name

            if task.get("ref_image_data"):
                print(f"[task:{task_id[:8]}] [v3] uploading reference image "
                      f"mime={ref_mime} → {server_url}")

                img_ref_name = upload_image(
                    task["ref_image_data"],
                    f"ref_{task_id[:8]}",
                    server_url,
                    mime_type=ref_mime,
                )

                print(f"[task:{task_id[:8]}] [v3] ref image stored as {img_ref_name!r}")

            raw_workflow = load_workflow(V3_WORKFLOW_PATH)

            workflow = prepare_flux_workflow(
                raw_workflow,
                img_name,
                img_ref_name,
                task["prompt"],
                enhancement=task.get("v3_enhancement", "balanced"),
                guidance=task.get("v3_guidance", "normal"),
                quality=task.get("v3_quality", "standard"),
            )

            print(f"[task:{task_id[:8]}] [v3] workflow ready — submitting to {server_url}")

        else:
            # ===== V2 (Qwen JSON) =====
            raw_workflow = load_workflow(V2_WORKFLOW_PATH)

            workflow = prepare_v2_workflow(
                raw_workflow,
                img_name,
                task["prompt"]
            )

            print(f"[task:{task_id[:8]}] [v2] workflow ready — submitting to {server_url}")

        # ─────────────────────────────
        # STEP 3: Submit
        # ─────────────────────────────
        prompt_id = submit_prompt(workflow, server_url)

        with TASKS_LOCK:
            TASKS[task_id]["prompt_id"] = prompt_id

        # ─────────────────────────────
        # STEP 4: Wait result
        # ─────────────────────────────
        images = await_completion(prompt_id, server_url)

        with TASKS_LOCK:
            TASKS[task_id].update(
                images=images,
                status="done",
                completed_at=datetime.now(timezone.utc).isoformat(),
            )

    except Exception as exc:
        print(f"[task:{task_id[:8]}] ERROR → {exc}")

        with TASKS_LOCK:
            TASKS[task_id].update(
                status="error",
                error=str(exc)
            )

    finally:
        # ─────────────────────────────
        # CLEAN QUEUE
        # ─────────────────────────────
        version = task["version"] if task else "v2"
        q_lock = QUEUE_LOCKS.get(version, QUEUE_LOCKS["v2"])

        with q_lock:
            try:
                QUEUES[version].remove(task_id)
            except (ValueError, KeyError):
                pass

def queue_worker(version: str) -> None:
    """
    Per-version FIFO background worker.
    V2 and V3 run completely independently — no blocking between them.
    Checks _WORKER_STOP so /reload can restart gracefully.
    """
    q_lock = QUEUE_LOCKS[version]
    while not _WORKER_STOP.is_set():
        task_id = None
        with q_lock:
            if QUEUES[version]:
                task_id = QUEUES[version][0]

        if task_id:
            with TASKS_LOCK:
                status = TASKS.get(task_id, {}).get("status")

            if status == "queued":
                # Normal path — process the task
                _process_task(task_id)
            elif status in ("done", "error", "processing", None):
                # ── Ghost task fix ──────────────────────────────────
                # Task is in queue but status is stale (error/done/etc.)
                # This happens when the finally block in _process_task
                # fails to remove the task, or the task was completed
                # out-of-band. Remove it so the next task can proceed.
                with q_lock:
                    try:
                        QUEUES[version].remove(task_id)
                        print(f"[worker-{version}] Removed stale task {task_id[:8]} "
                              f"(status={status}) from queue")
                    except ValueError:
                        pass  # Already removed — safe to ignore

        time.sleep(1)


# ──────────────────────────────────────────────────────────────
# Routes — Pages
# ──────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template(
        "index.html",
        lighting_styles=LIGHTING_STYLES,
        v3_lighting_options=V3_LIGHTING_OPTIONS,
        v3_enhancement_levels=V3_ENHANCEMENT_LEVELS,
        v3_guidance_levels=V3_GUIDANCE_LEVELS,
        v3_steps_options=V3_STEPS_OPTIONS,
        v2_render_styles=list(V2_RENDER_STYLE_PROMPTS.keys()),
        v2_render_style_prompts=V2_RENDER_STYLE_PROMPTS,
        v2_ceiling_features=list(V2_CEILING_FEATURES.keys()),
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

    lighting_style = request.form.get("lighting_style", "")
    if lighting_style not in LIGHTING_STYLES:
        lighting_style = ""

    user_input = (request.form.get("user_input") or "").strip()

    # V2-specific: rendering style + ceiling/wall features
    rendering_style = request.form.get("rendering_style", "photorealistic")
    if rendering_style not in V2_RENDER_STYLE_PROMPTS:
        rendering_style = "photorealistic"
    ceiling_features: List[str] = request.form.getlist("ceiling_features")

    # V3-specific: enhancement strength, guidance, quality steps
    v3_enhancement = request.form.get("v3_enhancement", "balanced")
    if v3_enhancement not in V3_ENHANCEMENT_LEVELS:
        v3_enhancement = "balanced"
    v3_guidance = request.form.get("v3_guidance", "normal")
    if v3_guidance not in V3_GUIDANCE_LEVELS:
        v3_guidance = "normal"
    v3_quality = request.form.get("v3_quality", "standard")
    if v3_quality not in V3_STEPS_OPTIONS:
        v3_quality = "standard"

    image_data = file.read()
    if not image_data:
        return jsonify({"error": "Uploaded file is empty"}), 400

    # ── Store original mime type so upload_image uses correct extension ──
    image_mime = content_type  # e.g. "image/jpeg", "image/png"

    # Original filename for logging (safe, no path traversal)
    orig_name = (file.filename or "upload").rsplit("/", 1)[-1].rsplit("\\", 1)[-1]

    # H: V3 optional reference image (ignored for V2)
    ref_image_data = None
    ref_image_mime = "image/png"
    ref_file = request.files.get("ref_image")
    if ref_file and ref_file.filename:
        ref_ct = ref_file.content_type or ""
        if ref_ct.startswith("image/"):
            ref_image_data = ref_file.read() or None
            ref_image_mime = ref_ct

    # I: build_prompt now version-aware — V3 always gets safety base prompt
    prompt = build_prompt(lighting_style, user_input, version, rendering_style, ceiling_features)

    # --- create task ---
    task_id = str(uuid.uuid4())
    task = {
        "task_id": task_id,
        "status": "queued",
        "version": version,
        "prompt": prompt,
        "lighting_style": lighting_style,
        "rendering_style": rendering_style,
        "ceiling_features": ceiling_features,
        "v3_enhancement": v3_enhancement,
        "v3_guidance": v3_guidance,
        "v3_quality": v3_quality,
        "user_input": user_input,
        "prompt_id": None,
        "images": [],
        "image_data": image_data,
        "image_mime": image_mime,
        "orig_name": orig_name,
        "ref_image_data": ref_image_data,
        "ref_image_mime": ref_image_mime,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "completed_at": None,
        "error": None,
    }

    with TASKS_LOCK:
        TASKS[task_id] = task
    with QUEUE_LOCKS[version]:
        QUEUES[version].append(task_id)
        position = len(QUEUES[version])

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

    task_version = task["version"]
    queue_position = _get_queue_position(task_id, task_version)

    return jsonify({
        "task_id": task["task_id"],
        "status": task["status"],
        "version": task["version"],
        "lighting_style": task["lighting_style"],
        "rendering_style": task.get("rendering_style", ""),
        "ceiling_features": task.get("ceiling_features", []),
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

    result = []
    for task in sorted(snapshot, key=lambda t: t["created_at"], reverse=True):
        tid = task["task_id"]
        ver = task["version"]
        pos = _get_queue_position(tid, ver)
        result.append({
            "task_id": tid,
            "status": task["status"],
            "version": ver,
            "lighting_style": task["lighting_style"],
            "images": task["images"],
            "created_at": task["created_at"],
            "completed_at": task["completed_at"],
            "queue_position": pos,
            "error": task["error"],
        })

    v2_len = len(QUEUES["v2"])
    v3_len = len(QUEUES["v3"])
    return jsonify({
        "tasks": result,
        "queue_length": v2_len + v3_len,
        "queue_v2": v2_len,
        "queue_v3": v3_len,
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



# ──────────────────────────────────────────────────────────────
# Debug Endpoints — help diagnose V2 workflow / ComfyUI issues
# ──────────────────────────────────────────────────────────────

@app.route("/debug/workflow/<version>", methods=["GET"])
def debug_workflow(version: str):
    """
    Return the workflow JSON that would be sent to ComfyUI for this version.
    Use this to verify node IDs and model names before submitting.
    GET /debug/workflow/v2
    """
    if version == "v2":
        raw = load_workflow(V2_WORKFLOW_PATH)
        wf = prepare_v2_workflow(raw, "__test.png", "test prompt")
        return jsonify({"version": "v2", "server": SERVERS["v2"], "workflow": wf})
    return jsonify({"error": "Only /debug/workflow/v2 is supported for workflow inspection"}), 400


@app.route("/debug/comfyui/<version>", methods=["GET"])
def debug_comfyui(version: str):
    """
    Ping ComfyUI server and return installed custom node types.
    Use to verify that TextEncodeQwenImageEdit, UnetLoaderGGUF, etc. are loaded.
    GET /debug/comfyui/v2
    """
    if version not in SERVERS:
        return jsonify({"error": f"Unknown version '{version}'"}), 400

    server_url = SERVERS[version]
    result = {"version": version, "server": server_url}

    try:
        # ComfyUI exposes all registered node types at /object_info
        resp = requests.get(f"{server_url}/object_info", timeout=10)
        resp.raise_for_status()
        all_nodes = list(resp.json().keys())

        # Check Qwen-specific nodes
        qwen_nodes = [
            "TextEncodeQwenImageEdit",
            "UnetLoaderGGUF",
            "CLIPLoader",
            "VAELoader",
            "ModelSamplingAuraFlow",
            "CFGNorm",
            "LoraLoaderModelOnly",
            "ImageScaleToTotalPixels",
            "KSampler",
            "VAEEncode",
            "VAEDecode",
            "SaveImage",
            "LoadImage",
        ]
        node_status = {n: (n in all_nodes) for n in qwen_nodes}
        missing = [n for n, ok in node_status.items() if not ok]

        result.update({
            "reachable": True,
            "total_node_types": len(all_nodes),
            "qwen_nodes": node_status,
            "missing_nodes": missing,
            "verdict": "OK — all required nodes present" if not missing else f"MISSING {len(missing)} node(s) — workflow will fail",
        })

    except requests.ConnectionError:
        result.update({"reachable": False, "error": "Cannot connect to ComfyUI server"})
    except requests.Timeout:
        result.update({"reachable": False, "error": "Connection timed out"})
    except Exception as exc:
        result.update({"reachable": False, "error": str(exc)})

    return jsonify(result)


@app.route("/fix_queue", methods=["POST"])
def fix_queue():
    """
    Manually purge ghost tasks from all queues.
    Use when queue shows tasks stuck in non-queued status.
    POST /fix_queue
    """
    removed = {"v2": [], "v3": []}
    with TASKS_LOCK:
        tasks_snapshot = dict(TASKS)

    for version, q_lock in QUEUE_LOCKS.items():
        with q_lock:
            stale = [
                tid for tid in list(QUEUES[version])
                if tasks_snapshot.get(tid, {}).get("status") not in ("queued", None)
            ]
            for tid in stale:
                try:
                    QUEUES[version].remove(tid)
                    removed[version].append(tid[:8])
                except ValueError:
                    pass

    total = sum(len(v) for v in removed.values())
    return jsonify({
        "status": "ok",
        "removed": removed,
        "total_removed": total,
        "message": f"Purged {total} ghost task(s) from queues",
    })


@app.route("/reload", methods=["POST"])
def reload_worker():
    """
    F: Gracefully restart the background queue worker.
    Use when: env vars changed, worker stuck, workflow JSON updated.
    Does NOT restart Flask. In-flight task finishes before stop.
    """
    def _restart():
        _WORKER_STOP.set()
        time.sleep(1.5)
        _WORKER_STOP.clear()
        for ver in SERVERS:
            t = threading.Thread(
                target=queue_worker, args=(ver,), daemon=True,
                name=f"queue-worker-{ver}-reloaded"
            )
            t.start()

    threading.Thread(target=_restart, daemon=True, name="reload-trigger").start()
    return jsonify({"status": "ok", "message": "Workers restarting — V2 and V3 queues are independent"})


# ──────────────────────────────────────────────────────────────
# Health check
# ──────────────────────────────────────────────────────────────

@app.route("/health", methods=["GET"])
def health():
    with TASKS_LOCK:
        t_len = len(TASKS)
    return jsonify({
        "status": "ok",
        "tasks": t_len,
        "queued_v2": len(QUEUES["v2"]),
        "queued_v3": len(QUEUES["v3"]),
        "queued_total": len(QUEUES["v2"]) + len(QUEUES["v3"]),
        "worker_active": not _WORKER_STOP.is_set(),
    })

@app.route("/history")
def history():
    return render_template("history.html", current_page="history")

# ──────────────────────────────────────────────────────────────
# Entry Point
# ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    _WORKER_STOP.clear()
    # Start one independent worker thread per version — V2 and V3 run in parallel
    for ver in SERVERS:
        t = threading.Thread(target=queue_worker, args=(ver,), daemon=True, name=f"queue-worker-{ver}")
        t.start()
    print(f"  V2 (Qwen Image Edit)  : {SERVERS['v2']}  [worker: queue-worker-v2]")
    print(f"  V3 (Flux Image Edit)  : {SERVERS['v3']}  [worker: queue-worker-v3]")
    print(f"  V3 workflow path      : {V3_WORKFLOW_PATH}")
    print(f"  Template auto-reload  : ON")
    print(f"  Queue mode            : PARALLEL — V2 and V3 independent")
    app.run(host="0.0.0.0", port=5000, debug=True, use_reloader=False)