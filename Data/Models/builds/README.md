### 🔧 Model Generation from Source

This folder contains the scripts used to generate the TorchScript-exported models from their original sources.

These scripts reproduce the models provided at:
🔗 https://huggingface.co/VBoussot/impact-torchscript-models

Use them if you want to regenerate the models yourself from the official sources.

### ONNX exports

`ONNX/export_onnx.py` exports a TorchScript model of the repository to ONNX, for runtimes that do not read
TorchScript. It reads the `.pt` itself, whatever the network: one graph per model, returning every layer the `.pt`
returns, each output named by the module that computed it, with a `.json` of metadata beside it (the sizes the graph
takes, its memory per voxel, its layers):

```bash
python ONNX/export_onnx.py TS/M730.pt --out onnx-out   # -> onnx-out/TS/M730.onnx, .onnx.data and .json
```

Per model: `<model>.onnx`, the graph; `<model>.onnx.data`, its weights past 1 KiB (ONNX's external data), when it has
any; `<model>.json`, its metadata. A consumer fetches the `.data` with the graph: each initializer gives its offset and
length in it, so a reader may fetch only the ranges the outputs it keeps read.

The script's docstring gives the graph contract (inputs `x` and `stats`, no direction), the metadata, and the checks
it runs against the `.pt` before writing the file.
It reads each layer's receptive field with `receptive_fields(..., handed=)` of `konfai.export`, which comes after
KonfAI 1.9.0: until the next release, install KonfAI from its `main` branch.

`ONNX/models_json.py` writes the repository's `models.json` from that metadata: per model, its dimension, its
channels, each layer's receptive field, and the multiple and the minimum size its input takes.

### Rebuilding the repository

1. The `.pt`: each folder's script (`TS/TS.py`, `Anatomix/Anatomix.py`, `ImpactSeg/ImpactSeg.py`, ...) builds its
   models from their sources.
2. The graphs and their metadata, from the `.pt` at the revision `REVISION` names in `export_onnx.py`: for each model
   of `models.json`, `python ONNX/export_onnx.py <model> --out onnx-out` writes its files (above), with
   `--size 48 32 64 --check 32 64 80` for `Anatomix/Anatomix.pt` and `--size 128 128 128 --check 128 128 128
   --largest 160` for `Anatomix/AnatomixDevViT.pt`. It reads each model's dimension and channels from `models.json`.
3. `models.json`: `python ONNX/models_json.py onnx-out > models.json`.

### LPIPS

`LPIPS/export_lpips.py` exports the `lpips` package's networks (`net="alex"`, `"vgg"` and `"squeeze"`, v0.1) to
`LPIPS/LPIPS_<net>.onnx`, its `.onnx.data` and `.json`: two images in [-1, 1] in, their distance out, checked against
the package before it is written (`pip install lpips==0.1.4`). It exports all three, or the networks named after the
output folder.

