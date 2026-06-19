#!/bin/bash
# Uses system Python 3.8 which has JetPack-installed PyTorch with CUDA support.
cd "$(dirname "$0")"
python3.8 eagle_eye_app.py "$@"
