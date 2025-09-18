import torch, platform, os
print("python:", platform.python_version())
print("torch:", torch.__version__)
print("torch.cuda.is_available():", torch.cuda.is_available())
print("torch.version.cuda:", torch.version.cuda)      # None 表示 CPU 版
print("torch.backends.cudnn.version():", torch.backends.cudnn.version() if torch.cuda.is_available() else None)
print("CUDA_VISIBLE_DEVICES:", os.environ.get("CUDA_VISIBLE_DEVICES"))
if torch.cuda.is_available():
    print("GPU count:", torch.cuda.device_count())
    print("GPU name:", torch.cuda.get_device_name(0))
