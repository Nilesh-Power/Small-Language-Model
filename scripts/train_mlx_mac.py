"""Local Apple Silicon (M1 8GB RAM) 4-bit QLoRA Fine-Tuning Wrapper using mlx-lm."""

from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    try:
        import mlx_lm  # noqa: F401
    except ImportError:
        print("mlx-lm is not installed yet on this Mac.")
        print("To run local QLoRA fine-tuning natively on Apple M1 (8GB RAM), run:")
        print("  /Library/Frameworks/Python.framework/Versions/3.12/bin/python3 -m pip install mlx mlx-lm")
        print("Then re-run: python3 scripts/train_mlx_mac.py")
        sys.exit(1)

    data_dir = ROOT / "data" / "sft"
    adapter_dir = ROOT / "adapters" / "aerospaceguard-qwen1.5b"
    adapter_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        sys.executable,
        "-m",
        "mlx_lm.lora",
        "--model",
        "mlx-community/Qwen2.5-1.5B-Instruct-4bit",
        "--train",
        "--data",
        str(data_dir),
        "--adapter-path",
        str(adapter_dir),
        "--batch-size",
        "1",
        "--lora-layers",
        "8",
        "--iters",
        "200",
        "--max-seq-length",
        "1536",
    ]
    print("Running memory-safe M1 8GB QLoRA command:\n ", " ".join(cmd))
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
