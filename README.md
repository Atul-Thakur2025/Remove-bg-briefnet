# Jewelry Background Removal Pipeline (BiRefNet + FastAPI)

Pixel-perfect jewelry background removal for e-commerce. The jewelry pixels are never generated or altered.

## Why this pipeline is correct

Generative image tools can modify product details (metal texture, stone count, color). This service avoids that by using:

1. Segmentation only (BiRefNet + mask refinement)
2. Original pixel extraction via alpha mask
3. Programmatic background generation and compositing

No inpainting, no diffusion, no pixel regeneration.

## What is included

- `main.py`: FastAPI backend with full CV pipeline and output serving
- `index.html`: single-file upload/preview UI with drag slider comparison
- `requirements.txt`: pinned Python packages
- `outputs/`: generated PNG/WebP files

## MVP Setup (CPU, single machine)

### 1. Create virtual environment and install

```bash
cd /home/lipl-222/Desktop/Lemosys/Image-Model
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Start the FastAPI server

```bash
uvicorn main:app --host 0.0.0.0 --port 8000
```

Or:

```bash
python main.py
```

### 3. Open the UI

Open `index.html` directly in your browser (`file://.../index.html`).

- Frontend runs as a local file
- API endpoint is `http://localhost:8000`

### 4. First-run model download behavior

On first startup/inference, models download and cache locally:

- BiRefNet from Hugging Face: `ZhengPeng7/BiRefNet`
- YOLOv8 nano segmentation weights: `yolov8n-seg.pt`

After those assets are cached, the system works offline.

### 5. Test with curl

```bash
# Health
curl http://localhost:8000/api/health

# Process image
curl -X POST "http://localhost:8000/api/process-image" \
  -F "file=@/absolute/path/to/ring.jpg"

# Download result (replace filename from output_url)
curl -O "http://localhost:8000/outputs/<uuid>.png"
```

## API Summary

### `POST /api/process-image`

Input: multipart `file` (JPEG/PNG/WebP, max 20MB)

Output:

```json
{
  "output_url": "/outputs/uuid.png",
  "processing_time_ms": 642.18,
  "mask_confidence": 0.8123,
  "jewelry_detected": true
}
```

### `GET /outputs/{filename}`

Serves output PNG/WebP file.

### `GET /api/health`

Returns model load state, device/gpu availability, and memory usage.

## GPU Acceleration Upgrade Path

### 1. Check CUDA availability

```bash
python -c "import torch; print(torch.cuda.is_available())"
```

### 2. Use GPU-enabled torch/torchvision wheels

Example (adjust CUDA version to your machine):

```bash
pip uninstall -y torch torchvision
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

### 3. Confirm model placement

`main.py` already does:

```python
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
```

### 4. Expected speed

- CPU: ~4-8s/image
- NVIDIA T4: ~0.3-0.8s/image

### 5. Docker command (GPU)

```bash
docker build -t jewelry-cv:latest .
docker run --gpus all -p 8000:8000 \
  -v $(pwd)/outputs:/app/outputs \
  -e HF_HOME=/app/.cache/hf \
  jewelry-cv:latest
```

## Node.js Integration (Express/Fastify + Python CV service)

### Integration flow

1. Node.js receives client upload
2. Node validates MIME type and max size
3. Node stores temp file (or stream)
4. Node `POST`s multipart to `http://localhost:8000/api/process-image`
5. Node receives JSON with `output_url`
6. Node fetches processed image from Python service
7. Node stores final image in S3/R2 (or disk in dev)
8. Node saves DB record: `originalUrl`, `processedUrl`, `processingTimeMs`
9. Node returns `processedUrl` to client

### Complete Node.js example (axios + form-data + BullMQ)

```js
// node-image-integration.js
const fs = require('fs');
const path = require('path');
const express = require('express');
const multer = require('multer');
const axios = require('axios');
const FormData = require('form-data');
const { Queue, Worker } = require('bullmq');

const app = express();
const PYTHON_API = 'http://localhost:8000';
const redisConnection = { host: '127.0.0.1', port: 6379 };

const upload = multer({
  dest: '/tmp/jewelry-uploads',
  limits: { fileSize: 20 * 1024 * 1024 },
  fileFilter: (_req, file, cb) => {
    const ok = ['image/jpeg', 'image/png', 'image/webp'].includes(file.mimetype);
    cb(ok ? null : new Error('Invalid file type'), ok);
  }
});

const imageQueue = new Queue('jewelry-image-jobs', { connection: redisConnection });

async function callPythonService(localFilePath, originalName, mimeType) {
  const form = new FormData();
  form.append('file', fs.createReadStream(localFilePath), {
    filename: originalName,
    contentType: mimeType
  });

  const processResp = await axios.post(`${PYTHON_API}/api/process-image`, form, {
    headers: form.getHeaders(),
    timeout: 120000
  });

  const { output_url, processing_time_ms, mask_confidence, jewelry_detected } = processResp.data;

  const outputResp = await axios.get(`${PYTHON_API}${output_url}`, {
    responseType: 'arraybuffer',
    timeout: 120000
  });

  return {
    outputBuffer: outputResp.data,
    outputUrlFromPython: output_url,
    processingTimeMs: processing_time_ms,
    maskConfidence: mask_confidence,
    jewelryDetected: jewelry_detected
  };
}

// Synchronous endpoint
app.post('/api/process-jewelry', upload.single('image'), async (req, res) => {
  try {
    const file = req.file;
    if (!file) {
      return res.status(400).json({ error: 'image file is required' });
    }

    const result = await callPythonService(file.path, file.originalname, file.mimetype);

    const processedDir = path.join(process.cwd(), 'processed');
    fs.mkdirSync(processedDir, { recursive: true });

    const finalFilename = `${Date.now()}-${Math.random().toString(36).slice(2)}.png`;
    const finalPath = path.join(processedDir, finalFilename);
    fs.writeFileSync(finalPath, result.outputBuffer);

    // In production: upload to S3/R2 and store URL in DB
    const processedUrl = `/processed/${finalFilename}`;

    // Example DB payload:
    // await db.images.insert({
    //   originalUrl: req.body.originalUrl,
    //   processedUrl,
    //   processingTimeMs: result.processingTimeMs,
    //   maskConfidence: result.maskConfidence,
    //   jewelryDetected: result.jewelryDetected
    // });

    fs.unlinkSync(file.path);

    return res.json({
      processedUrl,
      processingTimeMs: result.processingTimeMs,
      maskConfidence: result.maskConfidence,
      jewelryDetected: result.jewelryDetected
    });
  } catch (err) {
    if (req.file && fs.existsSync(req.file.path)) fs.unlinkSync(req.file.path);
    return res.status(500).json({ error: err.message || 'Processing failed' });
  }
});

// Async queue endpoint
app.post('/api/process-jewelry-async', upload.single('image'), async (req, res) => {
  try {
    const file = req.file;
    if (!file) {
      return res.status(400).json({ error: 'image file is required' });
    }

    const job = await imageQueue.add('process-jewelry', {
      path: file.path,
      originalName: file.originalname,
      mimeType: file.mimetype,
      webhookUrl: req.body.webhookUrl || null
    }, {
      removeOnComplete: true,
      removeOnFail: true,
      attempts: 3,
      backoff: { type: 'exponential', delay: 1000 }
    });

    return res.json({ jobId: job.id, status: 'queued' });
  } catch (err) {
    return res.status(500).json({ error: err.message || 'Queueing failed' });
  }
});

// BullMQ worker
const worker = new Worker('jewelry-image-jobs', async (job) => {
  const { path: localPath, originalName, mimeType, webhookUrl } = job.data;

  const result = await callPythonService(localPath, originalName, mimeType);

  const processedDir = path.join(process.cwd(), 'processed');
  fs.mkdirSync(processedDir, { recursive: true });

  const finalFilename = `${job.id}.png`;
  const finalPath = path.join(processedDir, finalFilename);
  fs.writeFileSync(finalPath, result.outputBuffer);
  if (fs.existsSync(localPath)) fs.unlinkSync(localPath);

  const processedUrl = `/processed/${finalFilename}`;

  // Save DB record here in real implementation.

  if (webhookUrl) {
    await axios.post(webhookUrl, {
      jobId: job.id,
      status: 'completed',
      processedUrl,
      processingTimeMs: result.processingTimeMs,
      maskConfidence: result.maskConfidence,
      jewelryDetected: result.jewelryDetected
    }, { timeout: 10000 });
  }

  return {
    processedUrl,
    processingTimeMs: result.processingTimeMs,
    maskConfidence: result.maskConfidence,
    jewelryDetected: result.jewelryDetected
  };
}, {
  connection: redisConnection,
  concurrency: 4
});

worker.on('failed', (job, err) => {
  console.error('Job failed:', job && job.id, err.message);
});

app.listen(3000, () => {
  console.log('Node API listening on http://localhost:3000');
});
```

## Scaling Options

### Option A - Single Server (current)

- One machine, FastAPI + `index.html`
- Good for: prototyping, up to ~200 images/day, minimal cost

### Option B - Containerized (next step)

- Docker Compose with Node API, Python CV service, Redis
- Good for: teams, staging, reproducible deployment

```yaml
version: "3.9"
services:
  node-api:
    build: ./node-api
    ports:
      - "3000:3000"
    environment:
      PYTHON_CV_URL: http://cv-service:8000
      REDIS_HOST: redis
    depends_on:
      - cv-service
      - redis

  cv-service:
    build: .
    ports:
      - "8000:8000"
    volumes:
      - ./outputs:/app/outputs
      - ./hf-cache:/app/.cache/huggingface

  redis:
    image: redis:7-alpine
    ports:
      - "6379:6379"
```

### Option C - Queue-based async (production)

- Node.js -> BullMQ (Redis) -> Python CV workers
- Background processing with webhook/status polling
- Good for: 1000+ images/day, bursty uploads
- Worker scaling model: increase worker count and concurrency per worker based on CPU/GPU capacity

### Option D - Cloud GPU inference (scale-out)

- Replace self-hosted Python worker with Replicate.com or Modal.com
- Node calls hosted inference API directly
- Good for: variable traffic, no GPU ops overhead
- Typical estimate: Replicate ~`$0.0023/sec`; jewelry inference ~0.5s => ~`$0.0012/image`

### Option E - Full production (high volume)

- Multiple GPU CV worker instances behind queue/load balancer
- Node enqueues jobs via Redis
- Workers pull jobs, process, upload to S3, update database
- Good for: 10,000+ images/day
- Horizontal scaling: add more worker instances as queue lag grows

## Model Quality Tuning Tips

### Thin chain detection

- Tune foreground threshold from `0.50` to `0.45` for masks:
  - In `main.py`, change `mask_final >= 0.50` to `>= 0.45` in refinement.
  - This keeps fine chain links and micro-prongs.

### Transparent gemstones

- Add alpha heuristic pass for glass-like highlights:
  - Identify high-value, low-saturation sparkle regions near detected jewelry mask edges.
  - Union them into mask before blur (`mask_refined = max(mask_refined, heuristic_mask)`).

### Reflective metals

- BiRefNet generally handles mirror-like metals well because DIS-style training includes high-frequency boundary cases and reflections.
- Keep `MORPH_CLOSE` kernel small (5x5) to preserve contour details.

### SAM2 second-pass refinement

Use SAM2 only as a mask refiner for hard cases, never as a generator:

1. Run BiRefNet first (current pipeline)
2. If confidence is low or contour complexity is high, pass BiRefNet mask bbox as prompt to SAM2
3. Merge/refine mask
4. Continue with same compositing path using original pixels

Integration point: immediately after Step 4 (mask algebra), before Step 5 refinement.

## Operational Notes

- Keep `outputs/` on persistent storage in production.
- Use object storage (S3/R2/GCS) for generated assets beyond MVP stage.
- Add request IDs + structured logs for traceability.
- Keep a cache mount (`HF_HOME`) so restarts do not re-download models.
# Remove-bg-briefnet
