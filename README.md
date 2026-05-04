# AI Render Studio — ai_render_v3

A production-ready Flask web application for AI image rendering via ComfyUI.
Supports dual-server routing (V2 / V3), FIFO job queue, real-time polling, and image download.

---

## Project Structure

```
ai_render_v3/
├── app.py                  # Flask backend (all API logic)
├── requirements.txt
├── templates/
│   ├── index.html          # Generate page  →  /
│   └── queue.html          # Queue & history →  /queue
└── README.md
```

---

## Setup & Run

### 1. Install dependencies

```bash
cd ai_render_v3
pip install -r requirements.txt
```

### 2. Configure servers (optional — env vars)

By default the app connects to:
- **V2** → `http://192.168.30.121:8188`
- **V3** → `http://192.168.30.122:8188`

Override via environment variables:

```bash
export SERVER_V2=http://192.168.30.121:8188
export SERVER_V3=http://192.168.30.122:8188

# Checkpoint filenames must match what is installed on each ComfyUI server
export CHECKPOINT_V2=v1-5-pruned-emaonly.safetensors
export CHECKPOINT_V3=v1-5-pruned-emaonly.safetensors

# Optional tuning
export STEPS=25
export CFG=7.5
export DENOISE=0.75        # img2img strength (0.0–1.0)
export SAMPLER=dpmpp_2m
export SCHEDULER=karras
export JOB_TIMEOUT=300     # seconds before a job is marked as error
```

### 3. Run

```bash
python app.py
```

Open **http://localhost:5000** in your browser.

---

## API Reference

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET`  | `/` | Generate page |
| `GET`  | `/queue` | Queue & history page |
| `POST` | `/upload` | Submit a new render job |
| `GET`  | `/task/<task_id>` | Poll a single task |
| `GET`  | `/queue_status` | All tasks summary |
| `GET`  | `/view/<version>/<filename>` | Proxy image from ComfyUI |
| `GET`  | `/health` | Health check |

### POST /upload — form fields

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `image` | file | Yes | Source image (PNG/JPG/WEBP, max 20 MB) |
| `version` | string | No | `v2` or `v3` (default: `v2`) |
| `lighting_style` | string | No | One of the preset lighting styles |
| `user_input` | string | No | Additional freeform prompt text |

### GET /task/<task_id> — response

```json
{
  "task_id": "uuid",
  "status": "queued | processing | done | error",
  "version": "v2",
  "lighting_style": "Golden Hour Sunset",
  "user_input": "...",
  "prompt_id": "comfyui-prompt-id or null",
  "images": [
    { "filename": "ai_render_00001_.png", "subfolder": "", "type": "output" }
  ],
  "created_at": "2024-01-01T12:00:00+00:00",
  "completed_at": "2024-01-01T12:01:30+00:00",
  "queue_position": null,
  "error": null
}
```

---

## How It Works

```
User uploads image
       │
       ▼
POST /upload  →  creates Task (UUID) + adds to QUEUE
       │
       ▼
Background Thread (FIFO Worker)
  ├─ picks first "queued" task
  ├─ uploads image to ComfyUI (/upload/image)
  ├─ submits workflow to ComfyUI (/prompt)
  ├─ polls ComfyUI history (/history/{prompt_id}) every 3s
  ├─ on completion → task.status = "done", stores image refs
  └─ on error/timeout → task.status = "error"
       │
       ▼
Frontend polls GET /task/<id> every 2.5s
  ├─ shows live status badges
  ├─ renders images via /view/<version>/<filename> proxy
  └─ provides Download button
```

---

## ComfyUI Workflow

The backend sends a standard **img2img** workflow:

```
CheckpointLoaderSimple
    → LoadImage (uploaded source)
    → CLIPTextEncode (positive prompt)
    → CLIPTextEncode (negative prompt)
    → VAEEncode
    → KSampler (denoise=0.75 by default)
    → VAEDecode
    → SaveImage
```

> **Note:** The checkpoint name (`CHECKPOINT_V2` / `CHECKPOINT_V3`) must exactly match
> a model file installed on your ComfyUI server. Check your server's `/models/checkpoints/` folder.

---

## Notes

- **No database.** All state is in Python memory (`TASKS` dict, `QUEUE` list).
  Jobs are lost on server restart.
- **No local file storage.** Images stay on ComfyUI servers.
  The `/view/` endpoint proxies them on demand.
- **Browser localStorage** persists task IDs across page refreshes.
- The queue worker is **single-threaded FIFO** — one job runs at a time per Flask process.
  This prevents overwhelming ComfyUI. Scale by running multiple Flask instances
  with separate port assignments if needed.
"# AI_Render" 
