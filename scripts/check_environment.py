"""Check the actual installed torch build, including CUDA FFT forward/backward."""
import argparse
import json
import platform
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-cuda", action="store_true")
    args = parser.parse_args()
    import torch
    import numpy
    import pandas
    report = {"python": sys.version, "platform": platform.platform(), "torch": torch.__version__,
              "numpy": numpy.__version__, "pandas": pandas.__version__, "cuda_build": torch.version.cuda,
              "cuda_available": torch.cuda.is_available()}
    device = "cuda" if report["cuda_available"] else "cpu"
    if device == "cuda":
        prop = torch.cuda.get_device_properties(0)
        report.update(gpu=prop.name, memory_gib=round(prop.total_memory / 2 ** 30, 2),
                      capability=list(torch.cuda.get_device_capability(0)), architectures=torch.cuda.get_arch_list())
    if args.require_cuda and device != "cuda":
        print(json.dumps(report, indent=2))
        raise SystemExit("CUDA unavailable: check driver and install a GPU build of PyTorch (not the CPU wheel).")
    x = torch.randn(4, 50, 64, device=device, requires_grad=True)
    spectrum = torch.fft.rfft(x, dim=1, norm="ortho")
    mask = (torch.arange(spectrum.shape[1], device=device) < 3)[None, :, None]
    restored = torch.fft.irfft(spectrum * mask, n=50, dim=1, norm="ortho")
    (restored.square().mean() + (x[:, -1] @ x[:, -1].T).square().mean()).backward()
    if not torch.isfinite(x.grad).all():
        raise RuntimeError("FFT gradient check produced non-finite values")
    report.update(checked_device=device, float32_length50_fft_and_backward="passed")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
