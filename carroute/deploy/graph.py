"""FP32 inference view of the trained network. Never modifies its state dict."""

from io import BytesIO
import math
import json

import torch
from torch import nn
import torch.nn.functional as F

from carroute.deploy.contract import INPUTS, OUTPUTS, OPSET, contract


class SteeringGraph(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net
        g = net.gru
        if not (g.batch_first and g.num_layers == 1 and not g.bidirectional and g.hidden_size == 64):
            raise ValueError("不支持此 GRU 结构")
        x, y = net.head.centres.T
        # atan(y/x) equals atan2(y,x) only in this half-plane. Checking all
        # vertices covers their entire convex hull for this particular car.
        if not torch.all(1 - net.head.vertices[:, 0, None] * y > 1e-4):
            raise ValueError("此车型无法保证转角解算分母为正")
        self.register_buffer("xx", x.float().contiguous())
        self.register_buffer("yy", y.float().contiguous())
        self.register_buffer("vertices", net.head.vertices.float())

    def forward(self, bev_history, motion, previous_target_deg):
        context = self.net.encoder(bev_history.reshape(4, 1, 96, 96)).reshape(1, 4, 64)
        src = torch.cat((context, motion), dim=2)
        # PyTorch gate order is reset, update, new. A window starts at zero
        # exactly as in SteeringCNN.forward. Avoid a dynamic loop on the target.
        g = self.net.gru
        h = src.new_zeros((1, 64))
        for i in range(4):
            ir, iz, inn = F.linear(src[:, i], g.weight_ih_l0, g.bias_ih_l0).chunk(3, 1)
            hr, hz, hn = F.linear(h, g.weight_hh_l0, g.bias_hh_l0).chunk(3, 1)
            r, z = torch.sigmoid(ir + hr), torch.sigmoid(iz + hz)
            n = torch.tanh(inn + r * hn)
            h = n + z * (h - n)
        logits = self.net.policy(torch.cat((h, previous_target_deg / self.net.head.scale), 1))
        twist = torch.softmax(logits, -1) @ self.vertices
        k, v = twist[:, :1], twist[:, 1:]
        return torch.atan((v + self.xx * k) / (1 - self.yy * k)) * (180 / math.pi)


def export_graph(net):
    import onnx

    graph = SteeringGraph(net).eval()
    out = BytesIO()
    dummy = tuple(torch.zeros(shape, dtype=torch.float32) for shape in INPUTS.values())
    torch.onnx.export(
        graph,
        dummy,
        out,
        opset_version=OPSET,
        input_names=list(INPUTS),
        output_names=list(OUTPUTS),
        do_constant_folding=True,
    )
    raw = out.getvalue()
    model = onnx.load_model_from_string(raw)
    # Bind the vehicle, tensor layout and coordinate conventions inside the graph too.
    onnx.helper.set_model_props(
        model, {"carroute.contract": json.dumps(contract(net.contract), sort_keys=True)}
    )
    onnx.checker.check_model(model, full_check=True)
    if any(t.data_type == onnx.TensorProto.DOUBLE for t in model.graph.initializer):
        raise ValueError("发现不支持的双精度参数")
    return model.SerializeToString()
