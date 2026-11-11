# SmartDesk backend - NVIDIA Jetson Orin
#
# BASE IMAGE: ultralytics/ultralytics:latest-jetson-jetpack6
#
# This is the official Ultralytics image built for JetPack 6 (L4T r36.x),
# which is what the Jetson Orin ships with. It already contains CUDA,
# cuDNN, TensorRT, and CUDA-enabled PyTorch / torchvision compiled for
# arm64 Jetson. Building on top of it avoids the usual Jetson trap of
# pip pulling x86 PyTorch wheels that fall back to CPU.
#
# If your Orin is still on JetPack 5 (L4T r35.x), swap the tag to:
#   ultralytics/ultralytics:latest-jetson-jetpack5
# Check with:  cat /etc/nv_tegra_release
#
# Build:
#   sudo docker build -t smartdesk-backend:1.0 .
#
# Run (camera + persisted database + weights mounted from the host):
#   sudo docker run --rm -it \
#     --runtime nvidia \
#     --device /dev/video0:/dev/video0 \
#     -p 8000:8000 \
#     -v $(pwd)/models:/app/models \
#     -v $(pwd)/data:/app/data \
#     --env-file .env \
#     smartdesk-backend:1.0

FROM ultralytics/ultralytics:latest-jetson-jetpack6

LABEL org.opencontainers.image.title="SmartDesk Backend"
LABEL org.opencontainers.image.description="Workspace awareness backend for NVIDIA Jetson Orin"
LABEL org.opencontainers.image.source="https://github.com/KHUSHI0809/smartdesk-backend"

WORKDIR /app

# Python chatter off, logs unbuffered so docker logs shows them live.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app

# Install our own dependencies, but never touch the CUDA stack that the
# base image provides.
COPY requirements.txt .
RUN python3 -m pip install --no-cache-dir \
        fastapi==0.115.6 \
        "uvicorn[standard]==0.34.0" \
        python-multipart==0.0.20 \
        pydantic==2.10.4

COPY app/ ./app/
COPY static/ ./static/
COPY scripts/ ./scripts/
COPY train/ ./train/

# Mount points for the trained model and the SQLite database so neither is
# baked into the image or lost when the container is replaced.
RUN mkdir -p /app/models /app/data
VOLUME ["/app/models", "/app/data"]

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
    CMD python3 -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:8000/health',timeout=4).status==200 else 1)"

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
