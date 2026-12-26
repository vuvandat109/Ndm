"""Extract frozen penultimate CNN features from the upstream ONNX graph."""

import os
import time
import cv2
import numpy as np
import onnx
import onnxruntime as ort


class Encoder:
    def __init__(self, path):
        net = onnx.load_model(path, load_external_data=False)
        head = net.graph.node[-1]
        assert head.op_type == "Gemm"
        name = head.input[0]
        net.graph.output.extend(
            [
                onnx.helper.make_tensor_value_info(
                    name, onnx.TensorProto.FLOAT, ["batch_size", None]
                )
            ]
        )
        opt = ort.SessionOptions()
        opt.intra_op_num_threads = int(os.environ.get("FER_THREADS", "5"))
        opt.inter_op_num_threads = 1
        opt.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.session = ort.InferenceSession(
            net.SerializeToString(),
            sess_options=opt,
            providers=["CPUExecutionProvider"],
        )
        self.input = self.session.get_inputs()[0]
        self.size = self.input.shape[-1]
        self.mean = np.float32([0.485, 0.456, 0.406])[None, :, None, None]
        self.std = np.float32([0.229, 0.224, 0.225])[None, :, None, None]
        if self.size == 112:
            self.mean = self.std = np.full((1, 3, 1, 1), 0.5, np.float32)

    def __call__(self, x):
        a = np.stack(
            [
                cv2.resize(im, (self.size, self.size), interpolation=cv2.INTER_LINEAR)
                for im in x
            ]
        )
        a = (a[:, None, :, :].astype("float32") / 255.0 - self.mean) / self.std
        return self.session.run(None, {self.input.name: a})

    def run(self, x, batch=16):
        start = time.monotonic()
        out = []
        for i in range(0, len(x), batch):
            out.append(self(x[i : i + batch]))
            if i % 2048 == 0:
                print(i, len(x), round(time.monotonic() - start, 2), flush=True)
        return [np.concatenate(a) for a in zip(*out)]
