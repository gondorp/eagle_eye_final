# ── Pick the line that matches your Jetson (check: cat /etc/nv_tegra_release) ─
# JetPack 5.1.2 / L4T R35.4  (most common — try this first)
FROM dustynv/pytorch:2.1-r35.4.1
# JetPack 5.1.1 / L4T R35.3
# FROM dustynv/pytorch:2.1-r35.3.1
# JetPack 5.1   / L4T R35.2
# FROM dustynv/pytorch:2.1-r35.2.1
# JetPack 5.0.2 / L4T R35.1
# FROM dustynv/pytorch:2.0-r35.1.0
# JetPack 5.0   / L4T R34.1  (oldest — PyTorch 1.13 only)
# FROM dustynv/pytorch:1.13-r34.1.1

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1

# ── System libraries ──────────────────────────────────────────────────────────
# python3-opencv: JetPack-compiled OpenCV with CUDA support (better than pip)
# libgl1 / libglib2: OpenCV display backend
# libusb-1.0-0: Vimba USB transport layer
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3-pip \
        python3-opencv \
        libgl1-mesa-glx \
        libglib2.0-0 \
        libusb-1.0-0 \
        udev \
    && rm -rf /var/lib/apt/lists/*

# ── Vimba X SDK (required by vmbpy) ──────────────────────────────────────────
# Download VimbaX_Setup-*-Linux_ARM64.tar.gz from Allied Vision and place it
# next to this Dockerfile, then uncomment:
#
# COPY VimbaX_Setup-2026-1-Linux_ARM64.tar.gz /tmp/vimba.tar.gz
# RUN mkdir -p /tmp/vimba \
#     && tar -xzf /tmp/vimba.tar.gz -C /tmp/vimba --strip-components=1 \
#     && chmod +x /tmp/vimba/Install.sh \
#     && /tmp/vimba/Install.sh --skip-driver-install \
#     && rm -rf /tmp/vimba /tmp/vimba.tar.gz

# ── Python dependencies ───────────────────────────────────────────────────────
# torch / torchvision: already in the base image — do NOT reinstall
# opencv: using apt python3-opencv above — do NOT pip install opencv-python
# Use --system-site-packages so the venv can see system torch and cv2
WORKDIR /app
COPY requirements.txt .

RUN python3 -m venv --system-site-packages /app/venv \
    && /app/venv/bin/pip install --no-cache-dir --upgrade pip \
    && /app/venv/bin/pip install --no-cache-dir \
        flask \
        flask-socketio \
        pycomm3 \
        requests \
        "ultralytics==8.3.198" \
        "vmbpy==1.1.1"

# ── Application ───────────────────────────────────────────────────────────────
COPY . .

ENV PATH="/app/venv/bin:$PATH"

CMD ["python3", "eagle_eye_app.py"]
