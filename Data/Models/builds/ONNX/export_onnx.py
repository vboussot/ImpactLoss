"""Export a TorchScript model of VBoussot/impact-torchscript-models to ONNX: one graph, every layer it returns.

    python export_onnx.py TS/M291.pt                      # -> onnx-out/TS/M291.onnx, .onnx.data and .json
    python export_onnx.py Anatomix/Anatomix.pt --size 48 32 64
    python export_onnx.py Dino/DinoV2_Small_PatchTokens.pt --revision b0a0f9f4e75e9f768277e7e2bdcc79b08cb9fd0b
    python export_onnx.py SAM2.1/SAM2.1_Small.pt --named   # weights named by the .pt's state_dict

The export reads the TorchScript itself, whatever the network, rather than rebuilding it:
    1. the .pt is frozen, its parameters kept as attributes, and called as forward(x, nb_layers, stats) with
       nb_layers the number of layers it returns at most, no direction and no norms;
    2. its branches go: constant propagation folds those the arguments decide; what the input leaves open and ONNX
       cannot (a branch on the input's size or on a flag of the model, a loop's count, a tensor's rank, a size clamped
       by a constant as ImpactSeg's pooling kernel min(stride, n)) is decided by running the graph on the export
       input, then folded. Loops are unrolled, the lists the forward appends to become plain lists, an unfold
       becomes its windows' slices, stacked (its exporter wants the axis static), and a mean over several axes a
       mean over each (ONNX Runtime sums it in one float32 pass, 1e-4 off over a volume). What is left has no branch;
    3. each layer is named by the module whose call computed it, as named_modules() writes it: the outermost call
       holding the operation that made it, one call deeper while two layers would share a name, read through
       permutes and reshapes (a token grid); layer_<index> when no call made it alone (DINOv2's norm, shared by its
       stages);
    4. the TorchScript ONNX exporter writes the graph, opset 18, its sizes computed in the graph (Shape, Gather,
       Slice), and ONNX Runtime's basic optimisation folds its constants. The initializers past 1 KiB go to
       <model>.onnx.data beside the graph, ONNX's external data: a reader fetches the graph, then the bytes it needs.
       With --named, each floating-point weight is instead an initializer named by its path in the .pt's state_dict,
       which nothing folds, so that a checkpoint of other weights for the same network (ImpactSynth's metric-tuned
       SAM 2.1) binds to the graph by name.

The export input decides the branches that depend on the size: the default is a size no stage divides, so that the
graph keeps the general branch (DINOv2 resizes its input, SAM 2.1 pads its windows), which holds at every size. A model
that runs on multiples only (Anatomix on the konfai branch: 16) is exported at one.

Graph contract:
    inputs   x      float32 [1, 1, *spatial], the spatial axes dynamic
             stats  float32 [4], the image's [min, max, mean, std]; a model that normalises by fixed statistics (the
                    TotalSegmentator CT models) ignores it, so every graph takes the same two inputs
    outputs  one per layer the .pt returns, float32 [1, C, *spatial_i], in the .pt's order, named as above; a token
             grid as [1, C, h, w]; nothing is computed past the last
    The .pt's normalisation is in the graph. No direction: a model that reorients its input (`Canonical`) is exported
    without it, which the metadata says ("orientation": "canonical"); a consumer that has a direction applies it to x
    and undoes it on each layer. No If, Loop or Scan, no operator outside the default domain.

Metadata, <model>.json beside the graph:
    model, revision   the .pt it was exported from, and the repository revision it was read at
    dims              2 or 3, the spatial axes of x
    numberofchannels  the channels the .pt is fed, as models.json declares them (the graph's x has one, which a
                      model of colour images broadcasts)
    stats             whether the graph reads the stats input
    orientation       "canonical" (see above) or "none"
    multiple          the size each spatial axis of x must divide by (1: any size), one per axis
    minimum           the smallest size each spatial axis of x may have, a multiple of multiple, one per axis
    native            for a model whose position embedding fixes its token count, the one size x may have (a consumer
                      resamples to it rather than tiling)
    layers            per output, in order: name, index (its place in the list the .pt returns), channels, stride
                      ([x's size over the layer's] per axis), differentiable (whether the layer has a gradient with
                      respect to x: not a one-hot head), fov (its receptive field per axis of x, read from the graph
                      by konfai.export.receptive_fields: a block of x with fov // 2 voxels around it gives the layer's
                      values over the block exactly, the instance normalisations handed the norms; null where the
                      layer reads the whole of x, as an attention does), and the memory of the graph cut after it,
                      over the tensors it and the layers before it need: widest, the largest linear coefficient of
                      such a tensor (each tensor's element count fitted as widest * V + quadratic * V^2 over two sizes
                      of x, V its voxel count, constants left out; with native, its count over that size's V);
                      quadratic, the largest coefficient of V^2 (global attention), 0 when none grows faster than V,
                      so that each tensor holds at most widest * V + quadratic * V^2 elements; with quadratic > 0,
                      patch, the size per axis of x one token of that attention covers. The last layer's are the whole
                      graph's: it computes nothing past its last output
    norms             per statistic of the whole image a run in tiles measures and hands the graph, as the .pt's
                      norms and norm_input do, in the order the .pt runs them: name (the node's), input and output (the
                      tensors it reads and gives), reduce (what the consumer measures on input: "mean_var", the mean
                      and the biased variance per channel an InstanceNormalization takes; "mean", the mean over every
                      axis that replaces output, as MIND's bound), and for an InstanceNormalization scale and bias (its
                      initializers), epsilon, channels. A .pt that counts its normalisations (norm_count) has as many,
                      each found by what its norm_input gives

Checks, each layer's relative L2 gap to the .pt and a head's share of voxels whose labels differ (a tie flips one):
the folded graph on the export input (below 1e-5: equal to the bit but where a rewrite takes another convolution
path), the ONNX graph with ONNX Runtime on an input of another size (below 1e-4: a ViT's float32 rounding alone
reaches 2e-5), and every side from 1 to --largest for the sizes the metadata gives (below 1e-3, the labels of any
shape: a side the graph does not take is off by far more, where a deep instance normalisation over a few voxels
amplifies the rounding past 1e-4). Requires torch, onnx, onnxruntime, huggingface_hub, konfai.
"""

import argparse
import functools
import json
import math
import tempfile
from pathlib import Path

import onnx
import onnxruntime as ort
from onnx import numpy_helper
import torch
from huggingface_hub import hf_hub_download
from konfai.export import receptive_fields
from torch.jit._recursive import wrap_cpp_module
from torch.onnx import symbolic_helper

REPO = "VBoussot/impact-torchscript-models"
# The revision of the repository's konfai branch whose .pt this reads (those KonfAI's IMPACT reads).
REVISION = "08b63be03712138dcc634154b08f847cf1b4f141"
# Operations that move a layer's values without changing them: a layer one of them makes is named by what it reads.
LAYOUT = {"aten::permute", "aten::contiguous", "aten::reshape", "aten::view", "aten::transpose", "aten::flatten"}


def _inputs(shape, seed):
    x = torch.randn(1, 1, *shape, generator=torch.Generator().manual_seed(seed)) * 300 - 400
    return x, torch.stack([x.min(), x.max(), x.mean(), x.std()])


def _constant(graph, value, before):
    out = graph.insertConstant(value)
    out.node().moveBefore(before)
    return out


def _attribute(value):
    """The dotted path of a prim::GetAttr chain from the module, or ''."""
    parts = []
    while value.node().kind() == "prim::GetAttr":
        parts.append(value.node().s("name"))
        value = value.node().input()
    return ".".join(reversed(parts))


class Folded:
    """The .pt's forward(x, nb_layers, stats), its branches folded as the export input takes them."""

    def __init__(self, ts, depth, x, stats):
        self.x, self.stats = x, stats
        self.module = wrap_cpp_module(torch._C._freeze_module(ts._c, preserveParameters=True))
        self.graph = graph = self.module.forward.graph.copy()
        arguments = ts.forward.schema.arguments
        first, inputs = next(iter(graph.nodes())), list(graph.inputs())
        for i in reversed(range(4, len(arguments))):  # direction, norms: their defaults
            inputs[i].replaceAllUsesWith(_constant(graph, arguments[i].default_value, first))
            graph.eraseInput(i)
        inputs[2].replaceAllUsesWith(_constant(graph, torch.tensor([depth]), first))
        graph.eraseInput(2)
        assert [a.name for a in arguments[:4:3]] == ["self", "stats"], "forward(x, nb_layers, stats, ...)"
        self._fold()
        for _ in range(100):
            if not self._decide():
                break
            self._fold()
        else:
            raise SystemExit("branches still left after 100 runs")

    def run(self, graph=None):
        graph = (graph or self.graph).copy()
        graph.makeMultiOutputIntoTuple()
        with torch.no_grad():
            return torch._C._create_function_from_graph("forward", graph)(self.module._c, self.x, self.stats)

    def _decide(self):
        """Run the graph once for what it leaves to the input and ONNX cannot leave to it, and fold it: the branches,
        the loop counts, the ranks (the exporter writes [1] * x.dim() as a product of tensors, and a tile as Ifs on
        its rank), and the clamps of a size by a constant (min(stride, n), a pooling kernel ONNX wants static), to the
        constant where the export input takes it."""
        graph = self.graph
        nodes = [
            n for n in graph.nodes() if n.kind() in ("prim::If", "prim::Loop", "aten::tile", "aten::dim") or _clamp(n)
        ]
        if not nodes:
            return False
        outputs = len(list(graph.outputs()))
        for node in nodes:
            if node.kind() == "aten::tile":  # a repeat with its rank says it alone
                rank = graph.create("aten::dim", [node.inputsAt(0)])
                rank.insertBefore(node)
                rank.output().setType(torch._C.IntType.get())
                graph.registerOutput(rank.output())
            else:
                graph.registerOutput(node.inputsAt(0) if node.kind() in ("prim::If", "prim::Loop") else node.output())
        decided = self.run()[outputs:]
        for _ in nodes:
            graph.eraseOutput(outputs)
        for node, value in zip(nodes, decided):
            if node.kind() in ("prim::If", "prim::Loop"):
                node.replaceInput(0, _constant(graph, value, node))
                continue
            if node.kind() != "aten::tile":  # a rank, or a clamp: its operand where the export input does not clamp
                size, bound = _clamp(node) or (None, None)
                keep = size if bound is not None and value != bound.toIValue() else _constant(graph, value, node)
                node.output().replaceAllUsesWith(keep)
                node.destroy()
                continue
            if node.inputsAt(1).node().kind() != "prim::ListConstruct":
                raise SystemExit("a tile whose repeats are not a list")
            repeats = list(node.inputsAt(1).node().inputs())
            listed = graph.create("prim::ListConstruct", [_constant(graph, 1, node)] * (value - len(repeats)) + repeats)
            listed.output().setType(node.inputsAt(1).type())
            listed.insertBefore(node)
            repeat = graph.create("aten::repeat", [node.inputsAt(0), listed.output()])
            repeat.output().setType(node.output().type())
            repeat.insertBefore(node)
            node.output().replaceAllUsesWith(repeat.output())
            node.destroy()
        return True

    def _fold(self):
        graph = self.graph
        for _ in range(3):
            for node in [n for n in graph.nodes() if _rewritten(n)]:
                function = _rewritten(node).graph
                with graph.insert_point_guard(node):
                    (out,) = graph.insertGraph(function, list(node.inputs())[: len(list(function.inputs()))])
                node.output().replaceAllUsesWith(out)
                node.destroy()
            self._lower_appends()
            torch._C._jit_pass_constant_propagation(graph)
            torch._C._jit_pass_peephole(graph, True)
            torch._C._jit_pass_constant_loop_unrolling(graph)
            torch._C._jit_pass_remove_mutation(graph)
            torch._C._jit_pass_peephole_list_idioms(graph, True)
            torch._C._jit_pass_lower_all_tuples(graph)
            torch._C._jit_pass_dce(graph)

    def _lower_appends(self):
        """A list built by appends where no branch is left, as the list each later use of it sees."""
        graph = self.graph
        for node in [n for n in graph.nodes() if n.kind() == "prim::ListConstruct"]:
            name = node.output().debugName()
            users = [use.user for use in node.output().uses()]
            if any(u.owningBlock().owningNode() is not None for u in users) or all(
                u.kind() != "aten::append" for u in users
            ):
                continue
            elements = list(node.inputs())
            ordered = [
                n for n in [*graph.nodes(), graph.return_node()] if any(i.debugName() == name for i in n.inputs())
            ]
            for user in ordered:
                if user.kind() == "aten::append":
                    elements.append(user.inputsAt(1))
                    continue
                listed = graph.create("prim::ListConstruct", elements)
                listed.output().setType(node.output().type())
                listed.insertBefore(user)
                for i, value in enumerate(user.inputs()):
                    if value.debugName() == name:
                        user.replaceInput(i, listed.output())
            for user in ordered:
                if user.kind() == "aten::append":
                    user.destroy()

    def names(self):
        returned = self.graph.return_node().inputsAt(0).node()
        if returned.kind() != "prim::ListConstruct":
            raise SystemExit(f"the forward returns {returned.kind()}, not a list of layers")
        values = list(returned.inputs())
        depth = [0] * len(values)
        names = [self._module(v, 0) for v in values]
        while clash := {n for n in names if n is not None and names.count(n) > 1}:
            for i, name in enumerate(names):
                if name in clash:
                    depth[i] += 1
                    names[i] = self._module(values[i], depth[i])
        return [name or f"layer_{i}" for i, name in enumerate(names)]

    @staticmethod
    def _calls(node):
        """The module calls a node runs in, outermost first, as (instance name, class name)."""
        chain = node.getModuleHierarchy()
        return [tuple(part[:-1].split("(")) for part in chain.split(".") if not part.startswith(("SELF(", "UNKNOWN"))]

    def _module(self, value, depth):
        """The dotted path of the call at `depth` (0: the outermost) that made the value. The hierarchy names a call by
        its attribute alone (`0`, not `down.0`): the path is read off a parameter the call reads."""
        while value.node().kind() in LAYOUT:
            value = value.node().inputsAt(0)
        calls = self._calls(value.node())
        if len(calls) <= depth:
            return None
        region, seen, stack = calls[: depth + 1], set(), [value.node()]
        while stack:
            node = stack.pop()
            key = (node.kind(), node.outputsSize() and node.outputsAt(0).debugName())
            if key in seen or self._calls(node)[: depth + 1] != region:
                continue
            seen.add(key)
            for operand in node.inputs():
                if path := _attribute(operand):
                    parts, at = path.split("."), 0
                    for instance, kind in region:  # each call's attribute, of its class, after the one before
                        while at < len(parts) and not (
                            parts[at] == instance
                            and functools.reduce(getattr, parts[: at + 1], self.module).original_name == kind
                        ):
                            at += 1
                        at += 1
                    if at <= len(parts):
                        return ".".join(parts[:at])
                stack.append(operand.node())
        return None

    def function(self, dtypes, named=False):
        """A function of (x, stats) returning the layers as float32, the module's attributes as constants; with
        `named`, of (x, stats, *weights), each floating-point tensor attribute an input of its own, its dotted path
        and value in self.weights, which _write makes an initializer of that name."""
        graph = self.graph.copy()
        self.weights, inputs = [], {}
        for node in [n for n in graph.nodes() if n.kind() == "prim::GetAttr"]:
            if not isinstance(node.output().type(), torch._C.ClassType):
                path = _attribute(node.output())
                value = functools.reduce(getattr, path.split("."), self.module)
                value = value.detach() if isinstance(value, torch.Tensor) else value
                if named and isinstance(value, torch.Tensor) and value.is_floating_point() and value.dim() > 0:
                    if path not in inputs:
                        inputs[path] = graph.addInput(path.replace(".", "_"))
                        # its shape: the exporter hands a convolution a bias of known rank, adds one of unknown
                        inputs[path].setType(torch._C.TensorType.create_from_tensor(value))
                        self.weights.append((path, value))
                    node.output().replaceAllUsesWith(inputs[path])
                    continue
                node.output().replaceAllUsesWith(_constant(graph, value, node))
        torch._C._jit_pass_dce(graph)
        graph.eraseInput(0)
        layers = list(graph.return_node().inputsAt(0).node().inputs())
        graph.eraseOutput(0)
        for value, dtype in zip(layers, dtypes):
            if dtype != torch.float32:
                cast = graph.create("aten::to", [value, *(graph.insertConstant(c) for c in (6, False, False, None))])
                graph.insertNode(cast)
                value = cast.output()
            graph.registerOutput(value)
        _integer_rounding(graph)
        for node in graph.nodes():
            # Without padding, torch averages a window past the edge (ceil_mode) over its voxels inside, whatever
            # count_include_pad says; ONNX Runtime over the whole kernel unless it is false.
            padding = node.inputsAt(3).toIValue() if node.kind().startswith("aten::avg_pool") else None
            if padding is not None and not any(padding):
                node.replaceInput(5, _constant(graph, False, node))
        torch._C._jit_pass_dce(graph)
        graph.makeMultiOutputIntoTuple()
        return torch._C._create_function_from_graph("forward", graph)


def _rewritten(node):
    """The function an unfold or a mean over several axes is rewritten as, else None."""
    if node.kind() == "aten::unfold":  # its exporter wants the axis' size static
        return _windows
    if node.kind() == "aten::mean" and node.inputsSize() == 4 and node.inputsAt(3).toIValue() is None:
        dims = node.inputsAt(1).toIValue()
        return _means if isinstance(dims, list) and len(dims) > 1 else None
    return None


@torch.jit.script
def _means(x: torch.Tensor, dims: list[int], keepdim: bool) -> torch.Tensor:
    """x.mean(dims, keepdim) one axis after another: ONNX Runtime sums a reduction in one float32 pass, which over a
    whole volume parts from torch by 1e-4 (anatomix's ChannelDemean, 128^3 voxels), and x - mean amplifies it."""
    for d in dims:
        x = x.mean(d, keepdim=True)
    return x if keepdim else x.sum(dims)  # each axis of one voxel now: its sum drops it (the exporter squeezes one)


@torch.jit.script
def _windows(x: torch.Tensor, dimension: int, size: int, step: int) -> torch.Tensor:
    """x.unfold(dimension, size, step) as its windows' slices, stacked: the same values, the axis' size read in the
    graph."""
    last = (x.size(dimension) - size) // step * step
    return torch.stack([torch.ops.aten.slice(x, dimension, k, last + k + 1, step) for k in range(size)], -1)


def _clamp(node):
    """For min or max of an int computed in the graph and a constant int, the pair (computed, constant), else None."""
    if node.kind() not in ("prim::min", "prim::max") or node.inputsSize() != 2:
        return None
    pair = sorted(node.inputs(), key=lambda v: v.node().kind() == "prim::Constant")
    constant = [v.node().kind() == "prim::Constant" for v in pair]
    return pair if [str(v.type()) for v in pair] == ["int", "int"] and constant == [False, True] else None


def _integer_rounding(graph):
    """ceil and floor of a float give an int in TorchScript; the exporter writes the float, which Slice refuses, and
    erases a bare aten::Int. Each is the same rounding on a 0-d tensor, cast to int64: Ceil then Cast in the graph."""
    tensor = torch._C.TensorType.get()
    for node in [n for n in graph.nodes() if n.kind() in ("aten::ceil", "aten::floor")]:
        if str(node.inputsAt(0).type()) != "float":
            continue
        number = graph.create("prim::NumToTensor", [node.inputsAt(0)])
        rounded = graph.create(node.kind(), [number.output()])
        cast = graph.create(
            "aten::to", [rounded.output(), *(_constant(graph, c, node) for c in (4, False, False, None))]
        )
        integer = graph.create("aten::Int", [cast.output()])
        for step, kind in ((number, tensor), (rounded, tensor), (cast, tensor), (integer, torch._C.IntType.get())):
            step.output().setType(kind)
            step.insertBefore(node)
        node.output().replaceAllUsesWith(integer.output())
        node.destroy()


_by_size = symbolic_helper._interpolate_helper("upsample_bicubic2d", 4, "cubic")


def _bicubic(g, image, size, align_corners, scales):
    """aten::upsample_bicubic2d. By scales the graph computes (DINOv2's positions), which the exporter's own refuses:
    Resize by those scales, its coordinates mapped as torch maps them; by size, the exporter's own."""
    if symbolic_helper._is_none(scales):
        return _by_size(g, image, size, align_corners, scales)
    factors = [
        g.op("Unsqueeze", g.op("Cast", s, to_i=1), g.op("Constant", value_t=torch.tensor([0])))
        for s in symbolic_helper._unpack_list(scales)
    ]
    corners = symbolic_helper._maybe_get_const(align_corners, "b")
    return g.op(
        "Resize",
        image,
        symbolic_helper._optional_input_placeholder_tensor(g),
        g.op("Concat", g.op("Constant", value_t=torch.tensor([1.0, 1.0])), *factors, axis_i=0),
        coordinate_transformation_mode_s="align_corners" if corners else "half_pixel",
        cubic_coeff_a_f=-0.75,
        mode_s="cubic",
    )


def _write(function, x, stats, names, target, weights=()):
    """The graph at `target`: whether it reads stats, and its operators. `weights`, the (path, value) of each input
    past stats, become initializers of those names, and nothing folds them (a Linear's transposed weight would take
    another name)."""
    torch.onnx.register_custom_op_symbolic("aten::upsample_bicubic2d", _bicubic, 18)
    axes = {axis: f"axis_{axis}" for axis in range(2, x.dim())}
    with torch.no_grad(), tempfile.TemporaryDirectory() as scratch:
        raw = Path(scratch) / target.name
        paths = [path for path, _ in weights]
        torch.onnx.export(
            function,
            (x, stats, *(value for _, value in weights)),
            str(raw),
            dynamo=False,
            do_constant_folding=not weights,
            opset_version=18,
            input_names=["x", "stats", *paths],
            output_names=names,
            dynamic_axes={"x": axes} | {n: {a: f"{n}_{a}" for a in axes} for n in names},
        )
        graph = onnx.load(str(raw))
        values = dict(weights)
        for given in [i for i in graph.graph.input if i.name in values]:
            graph.graph.input.remove(given)
            graph.graph.initializer.append(numpy_helper.from_array(values[given.name].numpy(), given.name))
        onnx.save(graph, str(raw))
        reads = "stats" in [i.name for i in graph.graph.input]
        if not reads:  # a model with fixed statistics: stats is still an input
            graph.graph.input.append(onnx.helper.make_tensor_value_info("stats", onnx.TensorProto.FLOAT, [4]))
            onnx.save(graph, str(raw))
        # The constants folded, as initializers.
        options = ort.SessionOptions()
        options.graph_optimization_level = (
            ort.GraphOptimizationLevel.ORT_DISABLE_ALL if weights else ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
        )
        options.optimized_model_filepath = str(target)
        ort.InferenceSession(str(raw), options, providers=["CPUExecutionProvider"])
    # ONNX Runtime writes an import of each of its own domains: only the standard one stays.
    graph = onnx.load(str(target))
    kept = [o for o in graph.opset_import if o.domain in ("", "ai.onnx")]
    del graph.opset_import[:]
    graph.opset_import.extend(kept)
    if weights:  # a parameter the exporter reads off the module itself it names self.<path>
        named = {i.name: i.name.removeprefix("self.") for i in graph.graph.initializer if i.name.startswith("self.")}
        for initializer in graph.graph.initializer:
            initializer.name = named.get(initializer.name, initializer.name)
        for node in graph.graph.node:
            node.input[:] = [named.get(name, name) for name in node.input]
    data = target.with_name(f"{target.name}.data")
    data.unlink(missing_ok=True)  # onnx appends to the file it names
    onnx.save(graph, str(target), save_as_external_data=True, location=data.name, size_threshold=1024)
    onnx.checker.check_model(str(target))
    nodes = graph.graph.node
    ops = sorted({n.op_type for n in nodes})
    foreign = sorted(({n.domain for n in nodes} | {o.domain for o in graph.opset_import}) - {"", "ai.onnx"})
    assert not {"If", "Loop", "Scan"} & set(ops) and not foreign, f"control flow or another domain: {ops} {foreign}"
    return reads, ops


def _session(path):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


def _gaps(session, ts, depth, shape, seed, differentiable):
    """Each layer's relative L2 gap between the graph and the .pt on an input of `shape`; None where either fails or
    their shapes differ."""
    x, stats = _inputs(shape, seed)
    try:
        got = session.run(None, {"x": x.numpy(), "stats": stats.numpy()})
        with torch.no_grad():
            expected = [layer.float() for layer in ts(x, torch.tensor([depth]), stats)]
    except Exception:  # a size the graph or the .pt does not take
        return None
    if any(a.shape != tuple(b.shape) for a, b in zip(got, expected)):
        return None
    return [_gap(a, b, d) for a, b, d in zip(map(torch.from_numpy, got), expected, differentiable)]


def _gap(a, b, differentiable=True):
    """a's relative L2 distance to b, 0 when equal; for labels, the share of voxels they differ at (a tie flips one)."""
    if torch.equal(a, b):
        return 0.0
    return (
        float((a - b).norm() / b.norm().clamp_min(1e-30)) if differentiable else float((a != b).any(1).float().mean())
    )


def _sizes(session, ts, depth, dims, largest, differentiable):
    """(multiple, minimum, native): the sides, from 1 to `largest`, at which the graph gives the .pt's layers (the
    labels of a head may flip on a tie, so they need only have its shape); native, the one side of a model that takes
    no other (its token count frozen by its position embedding), else None."""

    def matches(side):
        gaps = _gaps(session, ts, depth, (side,) * dims, 2, differentiable)
        return gaps is not None and all(g < 1e-3 for g, d in zip(gaps, differentiable) if d)

    good = [side for side in range(1, largest + 1) if matches(side)]
    if not good:
        raise SystemExit(f"the graph gives the .pt's layers at no side up to {largest}: give a larger --largest")
    if good == [largest]:
        raise SystemExit(f"the graph gives the .pt's layers at side {largest} alone: give a larger --largest")
    if len(good) == 1:
        return good[0], good[0], good[0]
    multiple = functools.reduce(math.gcd, good)
    missing = [side for side in range(good[0], largest + 1, multiple) if side not in good]
    assert not missing, f"the graph does not give the .pt's layers at sides {missing}, multiples of {multiple}"
    return multiple, good[0], None


def _footprint(target, sizes):
    """Per output, (widest, quadratic, patch) over the tensors the graph computes for it and the outputs before it:
    each tensor's element count fitted as a * V + b * V^2 over the two `sizes` of x (constants left out), widest the
    largest a, quadratic the largest b of an attention and patch from its token axis. At one size (a native one), a is
    each tensor's count over V."""
    model = onnx.shape_inference.infer_shapes(onnx.load(str(target)))
    outputs = [o.name for o in model.graph.output]
    model.graph.output.extend(
        v for v in model.graph.value_info if v.name not in outputs and v.type.tensor_type.elem_type
    )
    names = [o.name for o in model.graph.output]
    with tempfile.TemporaryDirectory() as scratch:
        probe = Path(scratch) / "probe.onnx"
        onnx.save(model, str(probe))
        session = _session(probe)
        shapes = []
        for size in sizes:
            x, stats = _inputs(size, 3)
            shapes.append([v.shape for v in session.run(None, {"x": x.numpy(), "stats": stats.numpy()})])
    v1, v2 = math.prod(sizes[0]), math.prod(sizes[-1])
    fits = {}
    for name, s1, s2 in zip(names, shapes[0], shapes[-1]):
        n1, n2 = math.prod(s1), math.prod(s2)
        if len(sizes) == 1:
            fits[name] = n1 / v1, 0, None
        elif n1 != n2:
            b = (n2 / v2 - n1 / v1) / (v2 - v1)
            b = b if abs(b) * v2 > 1e-9 * n2 / v2 else 0  # a tensor that grows as V, to rounding
            attention = b > 0 and len(s1) >= 2 and s1[-1] == s1[-2] and s2[-1] != s1[-1]  # an N x N attention
            patch = round(((v2 - v1) / (s2[-1] - s1[-1])) ** (1 / len(sizes[0]))) if attention else None
            fits[name] = n1 / v1 - b * v1, b if attention else 0, patch
    producer = {out: node for node in model.graph.node for out in node.output}
    needed, footprints = set(), []
    for output in outputs:  # the tensors this output and those before it need
        stack = [output]
        while stack:
            if (name := stack.pop()) not in needed:
                needed.add(name)
                stack.extend(producer[name].input if name in producer else [])
        fitted = [fits[name] for name in names if name in needed and name in fits]
        widest = max((a for a, _, _ in fitted), default=0.0)
        quadratic, patch = max(((b, p) for _, b, p in fitted if b), key=lambda bp: bp[0], default=(0, None))
        footprints.append((widest, quadratic, patch))
    return footprints


def _norms(model):
    """The nodes of ``model`` (a ModelProto) that take a statistic of the whole image, in the order they run, as the
    metadata's norms: each InstanceNormalization, and each mean over every axis (MIND's bound)."""
    channels = {t.name: int(t.dims[0]) for t in model.graph.initializer if len(t.dims) == 1}
    return [
        {"name": node.name, "input": node.input[0], "output": node.output[0]}
        | (
            {
                "reduce": "mean_var",
                "scale": node.input[1],
                "bias": node.input[2],
                "epsilon": round(next((a.f for a in node.attribute if a.name == "epsilon"), 1e-5), 9),
                "channels": channels.get(node.input[1]),
            }
            if node.op_type == "InstanceNormalization"
            else {"reduce": "mean"}
        )
        for node in model.graph.node
        if node.op_type == "InstanceNormalization" or (node.op_type == "ReduceMean" and len(node.input) == 1)
    ]


def _ordered(norms, target, ts, size):
    """``norms`` in the order the .pt runs them, each found by what its norm_input gives (the earlier ones fed that
    input's own statistics): a graph may run independent branches (a residual block's projection) in another order."""
    model = onnx.load(str(target))
    model.graph.output.extend(
        onnx.helper.make_tensor_value_info(n["input"], onnx.TensorProto.FLOAT, None) for n in norms
    )
    session = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
    x, stats = _inputs(size, 3)
    held = dict(enumerate(session.run([n["input"] for n in norms], {"x": x.numpy(), "stats": stats.numpy()})))
    ordered, gathered = [], []
    with torch.no_grad():
        for _ in norms:
            layer = ts.norm_input(x, stats, torch.tensor([]), gathered)
            gaps = {i: _gap(torch.from_numpy(v), layer) for i, v in held.items() if v.shape == tuple(layer.shape)}
            at = min(gaps, key=gaps.get)
            assert gaps[at] < 1e-4, "a normalisation of the .pt reads what no norm of the graph reads"
            ordered.append(norms[at])
            del held[at]
            axes = (0, *range(2, layer.dim()))
            gathered.append(torch.stack([layer.double().mean(axes), layer.double().var(axes, unbiased=False)]).float())
    return ordered


def export(path, revision, out, size, check, largest, channels, named=False):
    ts = torch.jit.load(hf_hub_download(REPO, path, revision=revision), map_location="cpu").eval()
    x, stats = _inputs(size, 0)
    with torch.no_grad():
        depth = len(ts(x, torch.tensor([1000]), stats))  # every layer
        expected = ts(x, torch.tensor([depth]), stats)
    folded = Folded(ts, depth, x, stats)
    (got,) = folded.run()
    assert len(got) == depth and all(_gap(a, b) < 1e-5 for a, b in zip(got, expected)), (
        "the folded graph is not the .pt"
    )
    names = folded.names()
    print(f"{path}: {depth} layers {names}", flush=True)
    differentiable = [layer.requires_grad for layer in ts(x.clone().requires_grad_(), torch.tensor([depth]), stats)]

    target = out / Path(path).with_suffix(".onnx")
    target.parent.mkdir(parents=True, exist_ok=True)
    function = folded.function([layer.dtype for layer in expected], named)
    reads, ops = _write(function, x, stats, names, target, folded.weights)
    session = _session(target)
    assert [i.name for i in session.get_inputs()] == ["x", "stats"] and [o.name for o in session.get_outputs()] == names
    gaps = _gaps(session, ts, depth, check, 1, differentiable)
    assert gaps is not None, f"the graph or the .pt fails on {check}"
    for name, gap in zip(names, gaps):
        print(f"  onnxruntime {name} on {check}: relative L2 {gap:.1e}", flush=True)
    assert all(g < 1e-4 for g in gaps), "a layer is off the .pt, or a head's labels beyond its ties"

    dims = len(size)
    multiple, minimum, native = _sizes(session, ts, depth, dims, largest, differentiable)
    side = math.lcm(multiple, 32 if dims == 3 else 224)  # a side every stride divides
    side *= -(-max(minimum, 64) // side)
    sizes = [(native,) * dims] if native else [(side,) * dims, (side,) * (dims - 1) + (2 * side,)]
    footprints = _footprint(target, sizes)
    x, stats = _inputs(sizes[0], 0)
    layers = session.run(None, {"x": x.numpy(), "stats": stats.numpy()})
    norms = _norms(onnx.load(str(target), load_external_data=False))
    if hasattr(ts, "norm_count"):
        assert len(norms) == ts.norm_count(0), "the graph's normalisations are not the .pt's"
        norms = _ordered(norms, target, ts, size)
    handed = [norm["output"] for norm in norms if norm["reduce"] == "mean"]
    fields = receptive_fields(target, shape=list(x.shape), handed=handed)
    metadata = {
        "model": path,
        "revision": revision,
        "dims": dims,
        "numberofchannels": channels,
        "stats": reads,
        "orientation": "canonical" if hasattr(ts, "canonical") else "none",
        "multiple": [multiple] * dims,
        "minimum": [minimum] * dims,
        **({"native": [native] * dims} if native else {}),
        "layers": [
            {
                "name": name,
                "index": i,
                "channels": int(layer.shape[1]),
                "stride": [s // n for s, n in zip(sizes[0], layer.shape[2:])],
                "differentiable": d,
                "fov": fields[name],
                "widest": round(widest, 4),
                "quadratic": quadratic,
                **({"patch": [patch] * dims} if quadratic else {}),
            }
            for i, (name, layer, d, (widest, quadratic, patch)) in enumerate(
                zip(names, layers, differentiable, footprints)
            )
        ],
        "norms": norms,
    }
    target.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")
    widest, quadratic, _ = footprints[-1]
    mib = sum(p.stat().st_size for p in target.parent.glob(f"{target.name}*")) / 2**20  # the graph and its .data
    print(
        f"{target} ({mib:.1f} MiB): multiple {multiple}, minimum {minimum}, widest "
        f"{widest:.2f}, quadratic {quadratic:.3g}, operators {' '.join(ops)}",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", help="the .pt's path in the repository, e.g. TS/M291.pt")
    parser.add_argument("--revision", default=REVISION, help="the repository revision to read it at")
    parser.add_argument("--out", type=Path, default=Path("onnx-out"), help="the folder the .pt layout is mirrored in")
    parser.add_argument(
        "--size", type=int, nargs="+", help="the export input's spatial size (default: 45 37 53, 2-D 230 470)"
    )
    parser.add_argument(
        "--check", type=int, nargs="+", help="the check input's spatial size (default: 40 56 72, 2-D 256 320)"
    )
    parser.add_argument(
        "--largest", type=int, help="the largest side the sizes are measured up to (default: 64, 2-D 224)"
    )
    parser.add_argument(
        "--named",
        action="store_true",
        help="name each weight by its path in the .pt's state_dict, for a checkpoint of other weights to bind to",
    )
    args = parser.parse_args()
    declared = json.loads(Path(hf_hub_download(REPO, "models.json", revision=args.revision)).read_text())[args.model]
    dims = len(args.size) if args.size else int(declared["dimension"])
    size = tuple(args.size or ((45, 37, 53) if dims == 3 else (230, 470)))
    check = tuple(args.check or ((40, 56, 72) if dims == 3 else (256, 320)))
    torch.set_num_threads(8)
    largest = args.largest or (64 if dims == 3 else 224)
    export(args.model, args.revision, args.out, size, check, largest, int(declared["numberofchannels"]), args.named)
