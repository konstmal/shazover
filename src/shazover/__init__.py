import os

# Demucs on Apple MPS occasionally hits unsupported ops; let PyTorch fall back to CPU for them.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
