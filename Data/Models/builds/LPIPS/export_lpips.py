"""Export lpips.LPIPS(net=NET, version="0.1") to ONNX: LPIPS/LPIPS_<NET>.onnx, .onnx.data and .json.

    python export_lpips.py OUT_DIR [NET ...]

NET is alex, vgg or squeeze, every one of them when none is named.

Graph contract:
    inputs   in0, in1  float32 [N, 3, H, W], images in [-1, 1] (lpips' normalize=False), N, H and W free
    output   distance  float32 [N, 1, 1, 1], the LPIPS distance of each pair
The weights are the lpips package's linear layers (v0.1) over torchvision's ImageNet features of the network,
unchanged.
The graph is checked against the package on several sizes before it is written.
"""

import hashlib
import json
import sys
from pathlib import Path

import lpips  # 0.1.4, which carries no __version__
import numpy as np
import onnx
import onnxruntime
import torch

SIZES = [(2, 320, 320), (1, 64, 80), (3, 400, 336)]

#: The torchvision features each network of lpips reads, as torchvision names their weights.
FEATURES = {
    "alex": "torchvision alexnet IMAGENET1K_V1 (alexnet-owt-7be5be79.pth)",
    "vgg": "torchvision vgg16 IMAGENET1K_V1 (vgg16-397923af.pth)",
    "squeeze": "torchvision squeezenet1_1 IMAGENET1K_V1 (squeezenet1_1-b8a52dc0.pth)",
}


def main(out: Path, net: str) -> None:
    torch.manual_seed(0)
    model = lpips.LPIPS(net=net, version="0.1", verbose=False).eval()
    folder = out / "LPIPS"
    folder.mkdir(parents=True, exist_ok=True)
    graph = folder / f"LPIPS_{net}.onnx"
    example = (torch.rand(2, 3, 320, 320) * 2 - 1, torch.rand(2, 3, 320, 320) * 2 - 1)
    staged = folder / f"staged_{net}.onnx"
    with torch.no_grad():
        torch.onnx.export(
            model, example, staged, opset_version=18, dynamo=False, input_names=["in0", "in1"],
            output_names=["distance"],
            dynamic_axes={"in0": {0: "N", 2: "H", 3: "W"}, "in1": {0: "N", 2: "H", 3: "W"}, "distance": {0: "N"}},
        )
    proto = onnx.load(staged)
    staged.unlink()
    onnx.save_model(proto, graph, save_as_external_data=True, all_tensors_to_one_file=True,
                    location=graph.name + ".data", size_threshold=1024)
    onnx.checker.check_model(str(graph))
    session = onnxruntime.InferenceSession(str(graph), providers=["CPUExecutionProvider"])
    worst = 0.0
    for n, h, w in SIZES:
        a, b = torch.rand(n, 3, h, w) * 2 - 1, torch.rand(n, 3, h, w) * 2 - 1
        with torch.no_grad():
            expected = model(a, b).numpy()
        got = session.run(None, {"in0": a.numpy(), "in1": b.numpy()})[0]
        gap = float(np.max(np.abs(got - expected) / np.abs(expected)))
        assert got.shape == expected.shape and gap < 1e-5, (n, h, w, gap)
        worst = max(worst, gap)
    data = graph.with_name(graph.name + ".data")
    metadata = {
        "model": f"LPIPS_{net}",
        "source": {"package": "lpips 0.1.4", "net": net, "version": "0.1", "features": FEATURES[net]},
        "inputs": {"in0": "float32 [N, 3, H, W] in [-1, 1]", "in1": "float32 [N, 3, H, W] in [-1, 1]"},
        "outputs": {"distance": "float32 [N, 1, 1, 1]"},
        "opset": 18,
        "checked": {"sizes": [list(size) for size in SIZES], "worst_relative_gap": worst},
        "sha256": {graph.name: hashlib.sha256(graph.read_bytes()).hexdigest(),
                   data.name: hashlib.sha256(data.read_bytes()).hexdigest()},
        "licenses": ["LICENSES/lpips-BSD-2-Clause.txt", "LICENSES/torchvision-BSD-3-Clause.txt"],
    }
    graph.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(net, json.dumps(metadata["checked"]), data.stat().st_size, graph.stat().st_size)


if __name__ == "__main__":
    for name in sys.argv[2:] or list(FEATURES):
        main(Path(sys.argv[1]), name)
