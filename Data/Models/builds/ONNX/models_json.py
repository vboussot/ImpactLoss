"""Write the repository's models.json from the metadata export_onnx.py writes beside each graph.

    python models_json.py onnx-out > models.json            # or a checkout of the repository

Per model, by its .pt's path: dimension and numberofchannels as the metadata gives them; fov, the receptive field of
each layer in the order the .pt returns them, the largest over the axes of x (null where the layer reads the whole
image, and for the model when every layer does); multiple, the size each axis of x must divide by, where it is more
than 1 and the model takes more than one size; minimum, the smallest size each axis of x may have, where it is more
than 1 (a model of one size: that size).
"""

import json
import math
import sys
from pathlib import Path

registry = {}
for path in sorted(Path(sys.argv[1]).rglob("*.json")):
    metadata = json.loads(path.read_text())
    if "dims" not in metadata:  # not a model's graph metadata: models.json itself, LPIPS
        continue
    fov = [max(layer["fov"]) if layer["fov"] else None for layer in metadata["layers"]]
    multiple = math.lcm(*metadata["multiple"])
    registry[metadata["model"]] = {
        "dimension": str(metadata["dims"]),
        "numberofchannels": str(metadata["numberofchannels"]),
        "fov": None if all(field is None for field in fov) else fov,
        **({"multiple": multiple} if multiple > 1 and "native" not in metadata else {}),
        **({"minimum": max(metadata["minimum"])} if max(metadata["minimum"]) > 1 else {}),
    }
print(json.dumps(registry, indent=4))
