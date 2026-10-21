import sys, platform
from importlib.metadata import version, PackageNotFoundError

PKGS = ["numpy", "pandas", "scikit-learn", "scipy", "matplotlib", "seaborn",
        "torch", "torchvision", "torchinfo", "thop", "onnx", "onnxruntime",
        "mlflow", "memory-profiler", "psutil", "codecarbon", "fastapi",
        "uvicorn", "pytest", "httpx", "locust", "requests", "pyarrow",
        "joblib", "tqdm"]

print(f"Python {sys.version.split()[0]} on {platform.platform()}")
for p in PKGS:
    try:
        print(f"{p}=={version(p)}")
    except PackageNotFoundError:
        print(f"{p}: NOT INSTALLED")
