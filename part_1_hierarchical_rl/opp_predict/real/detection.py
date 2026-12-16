#!/usr/bin/env python3
import argparse
import time

import cv2
import numpy as np

INPUT_SIZE = 640
CAR_CLASS = 80


def preprocess(bgr):
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    rgb = cv2.resize(rgb, (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_LINEAR)
    x = rgb.astype(np.float32) / 255.0
    x = np.transpose(x, (2, 0, 1))                    # HWC -> CHW
    return np.ascontiguousarray(x[None])              # add batch dim


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def postprocess(logits, boxes, img_w, img_h, threshold=0.5):
    scores = sigmoid(logits[:, CAR_CLASS])
    keep = np.where(scores > threshold)[0]
    keep = keep[np.argsort(-scores[keep])]

    dets = []
    for q in keep:
        cx, cy, w, h = boxes[q]
        x1 = (cx - w / 2) * img_w
        y1 = (cy - h / 2) * img_h
        x2 = (cx + w / 2) * img_w
        y2 = (cy + h / 2) * img_h
        dets.append((float(np.clip(x1, 0, img_w)), float(np.clip(y1, 0, img_h)),
                     float(np.clip(x2, 0, img_w)), float(np.clip(y2, 0, img_h)), float(scores[q])))
    return dets


class Detector:
    def __init__(self, engine_path):
        import tensorrt as trt
        import pycuda.autoinit  # noqa: F401  (creates the CUDA context)
        import pycuda.driver as cuda
        self.cuda = cuda

        logger = trt.Logger(trt.Logger.WARNING)
        with open(engine_path, "rb") as f:
            self.engine = trt.Runtime(logger).deserialize_cuda_engine(f.read())
        if self.engine is None:
            raise RuntimeError(f"Could not load {engine_path}")
        self.context = self.engine.create_execution_context()
        self.stream = cuda.Stream()

        self.inputs, self.outputs = [], {}
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            shape = tuple(self.engine.get_tensor_shape(name))
            dtype = trt.nptype(self.engine.get_tensor_dtype(name))
            host = cuda.pagelocked_empty(int(np.prod(shape)), dtype)
            dev = cuda.mem_alloc(host.nbytes)
            self.context.set_tensor_address(name, int(dev))
            buf = {"shape": shape, "host": host, "dev": dev}
            if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                self.inputs.append(buf)
                kind = "input "
            else:
                self.outputs[name] = buf
                kind = "output"
            print(f"  {kind} {name}: {shape} {dtype.__name__}")

    def infer(self, x):
        inp = self.inputs[0]
        np.copyto(inp["host"], x.ravel())
        self.cuda.memcpy_htod_async(inp["dev"], inp["host"], self.stream)
        self.context.execute_async_v3(self.stream.handle)
        for out in self.outputs.values():
            self.cuda.memcpy_dtoh_async(out["host"], out["dev"], self.stream)
        self.stream.synchronize()
        get = lambda n: self.outputs[n]["host"].reshape(self.outputs[n]["shape"])[0]
        return get("logits"), get("boxes")

    def detect(self, bgr, threshold=0.5):
        h, w = bgr.shape[:2]
        logits, boxes = self.infer(preprocess(bgr))
        return postprocess(logits, boxes, w, h, threshold)


def draw(bgr, dets):
    img = bgr.copy()
    for x1, y1, x2, y2, score in dets:
        cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 2)
        cv2.putText(img, f"f1tenth_car {score:.2f}", (int(x1), max(int(y1) - 6, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    return img


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--engine", required=True)
    parser.add_argument("--image", help="run on one image and save <name>_det.jpg")
    parser.add_argument("--bench", type=int, default=0, help="number of timed inference runs")
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()

    det = Detector(args.engine)

    if args.image:
        img = cv2.imread(args.image)
        dets = det.detect(img, args.threshold)
        print("detections:", dets)
        out_path = args.image.rsplit(".", 1)[0] + "_det.jpg"
        cv2.imwrite(out_path, draw(img, dets))
        print("saved", out_path)

    if args.bench > 0:
        x = np.random.rand(1, 3, INPUT_SIZE, INPUT_SIZE).astype(np.float32)
        for _ in range(20):                           # warm-up
            det.infer(x)
        t0 = time.perf_counter()
        for _ in range(args.bench):
            det.infer(x)
        ms = (time.perf_counter() - t0) * 1000 / args.bench
        print(f"{args.engine}: {ms:.2f} ms per inference ({1000 / ms:.0f} FPS)")


if __name__ == "__main__":
    main()