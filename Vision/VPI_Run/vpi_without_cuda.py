from pathlib import Path
import math
import cv2 as cv
import numpy as np
import torch
import torchvision.transforms.functional as TF
from ultralytics import YOLO
import vpi
import tensorrt as trt
import time

class TensorRTInfer:
    def __init__(self, engine_path):
        self.logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.logger)

        # 1. Load and deserialize the engine
        with open(engine_path, "rb") as f:
            self.engine = self.runtime.deserialize_cuda_engine(f.read())

        self.context = self.engine.create_execution_context()
        self.stream = torch.cuda.Stream()

        # 2. Identify input and output tensor names
        self.inputs = []
        self.outputs = []
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                self.inputs.append(name)
            else:
                self.outputs.append(name)

    def infer(self, input_tensor):
        input_name = self.inputs[0]
        # Set input shape (required if engine uses dynamic shapes, safe for static too)
        self.context.set_input_shape(input_name, tuple(input_tensor.shape))
        self.context.set_tensor_address(input_name, input_tensor.data_ptr())

        # Allocate output GPU tensors based on context's resolved shapes
        output_tensors = {}
        for out_name in self.outputs:
            out_shape = tuple(self.context.get_tensor_shape(out_name))
            out_dtype = trt.nptype(self.engine.get_tensor_dtype(out_name))
            # Map numpy dtype to torch dtype
            torch_dtype = torch.from_numpy(np.empty(0, dtype=out_dtype)).dtype

            out_tensor = torch.empty(
                out_shape, dtype=torch_dtype, device="cuda"
            )
            output_tensors[out_name] = out_tensor
            self.context.set_tensor_address(out_name, out_tensor.data_ptr())

        # 3. Run asynchronous inference on the CUDA stream
        self.context.execute_async_v3(stream_handle=self.stream.cuda_stream)
        self.stream.synchronize()

        # Return outputs as NumPy arrays on CPU
        return output_tensors


# --- Usage Example ---
trt_model = TensorRTInfer("cnn_model.engine")

# Dummy preprocessed image: (Batch=1, Channels=1, Height=94, Width=80)
dummy_image = np.random.randn(1, 1, 94, 80).astype(np.float32)

input_tensor = (
    torch.from_numpy(np.ascontiguousarray(dummy_image))
    .cuda()
    .contiguous()
)


results = trt_model.infer(input_tensor)['output']
print(results)


device = ("cuda")

np_warped = np.zeros((256, 256), dtype=np.uint8)
_rectified = vpi.asimage(np_warped)

"""Load template matching files on CPU"""
def _load_templates() -> list[np.ndarray]:
    directory = Path("../Numbers")
    files = sorted(
        [f for f in directory.iterdir() if f.is_file() and f.suffix.lower() == ".jpg"]
    )
    return [cv.imread(str(entry))[:, :, 1] for entry in files]
templates = _load_templates()

# Exact 3x3 affine matrices for 90-degree rotations of a 256x128 (W x H) image -> 128x256
ROT90_CW_XFORM = np.array(
    [[0.0, -1.0, 127.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32
)
ROT90_CCW_XFORM = np.array(
    [[0.0, 1.0, 0.0], [-1.0, 0.0, 255.0], [0.0, 0.0, 1.0]], dtype=np.float32
)

"""Load CNN"""
def _load_cnn() -> torch.fx.GraphModule: 
    exported_program = torch.export.load("team_air_gcp_localization_protoype.pt2")
    return exported_program.module()
"""
TODO: Optimize CNN (and YOLO)
"""
cnn = _load_cnn()
test_input = torch.zeros((1, 1, 94, 80), dtype=torch.float32).to(device)
cnn(test_input)  # Warmup to avoid first-call overhead

"""Find Squares Algo"""
def _extract_corners(polygon: np.ndarray, shape: tuple[int, ...]) -> np.ndarray | None:
    h, w = shape[:2]
    x = polygon[:, 0]
    y = polygon[:, 1]

    threshold = 0.01
    valid = (
        threshold * w <= x.min()
        and x.max() < (1 - threshold) * w
        and threshold * h <= y.min()
        and y.max() < (1 - threshold) * h
    )

    if not valid:
        print("Captured image to close to borders, skipping")
        return None

    contour = np.asarray(polygon, dtype=np.float32).reshape(-1, 1, 2)
    perimeter = cv.arcLength(contour, True)

    for epsilon_factor in (0.01, 0.02, 0.03, 0.05):
        approx = cv.approxPolyDP(contour, epsilon_factor * perimeter, True)
        if len(approx) == 4:
            if epsilon_factor == 0.05:
                print("Received high noise")
            return approx.reshape(4, 2)

    print("Captured non-square; likely partially captured")
    return None


def _rectify_target(vpi_image: vpi.Image, corners: np.ndarray) -> vpi.Image:
    # Sort corners cyclically around their centroid
    center = corners.mean(axis=0)
    angles = np.arctan2(corners[:, 1] - center[1], corners[:, 0] - center[0])
    corners = corners[np.argsort(angles)]

    destination = np.array(
        [[0, 0], [255, 0], [255, 255], [0, 255]],
        dtype=np.float32,
    )

    # 3x3 homography computed on CPU; perspective warp executed on VPI CUDA backend
    H = cv.getPerspectiveTransform(corners.astype(np.float32), destination)
    with vpi.Backend.CUDA:
        vpi_image.perspwarp(
            H.astype(np.float32),
            out=_rectified,
            interp=vpi.Interp.LINEAR,
            border=vpi.Border.ZERO,
            backend=vpi.Backend.CUDA,
        )
    
    return _rectified


"""Display Numbers from Square Algo"""
def _analyze_squares(vpi_rectified: vpi.Image, padding: int = 10) -> tuple[str, str]:
    N = 256
    size_sq = 48
    center = (N - size_sq) // 2

    # rlock_cpu() exposes a zero-copy unified-memory read view on Jetson Orin Nano
    with vpi_rectified.rlock_cpu() as image:
        regions = {
            "top": image[padding : padding + size_sq, center : center + size_sq],
            "bottom": image[
                N - padding - size_sq : N - padding, center : center + size_sq
            ],
            "left": image[center : center + size_sq, padding : padding + size_sq],
            "right": image[
                center : center + size_sq, N - padding - size_sq : N - padding
            ],
        }
        means = {name: float(region.mean()) for name, region in regions.items()}

    horizontal = means["left"] + means["right"]
    vertical = means["top"] + means["bottom"]

    if horizontal > vertical:
        axis = "horizontal"
        candidates = ("left", "right")
    else:
        axis = "vertical"
        candidates = ("top", "bottom")

    number_side = min(candidates, key=lambda x: means[x])
    return axis, number_side


def _retrieve_numbers(vpi_rectified: vpi.Image) -> torch.Tensor:
    axis, number_side = _analyze_squares(vpi_rectified)

    with vpi_rectified.rlock_cuda() as cuda_buf:
        # Zero-copy (256, 256) uint8 tensor on GPU
        img = torch.as_tensor(cuda_buf, device=device)

        if axis == "horizontal":
            if number_side == "right":
                half = img[:, 128:256]
            else:
                half = torch.flip(img[:, 0:128], dims=(0, 1))
        else:
            if number_side == "top":
                # 90-degree clockwise: (128, 256) -> (256, 128)
                half = torch.rot90(img[0:128, :], k=-1, dims=(0, 1))
            else:
                # 90-degree counter-clockwise: (128, 256) -> (256, 128)
                half = torch.rot90(img[128:256, :], k=1, dims=(0, 1))

        # Final crop: y in [74, 168) -> h=94, x in [40, 120) -> w=80
        num_patch = half[74:168, 40:120]

    return num_patch.unsqueeze(0).unsqueeze(0).float().div_(255.0)  # (1, 1, 94, 80) normalized tensor


"""Classification with CPU template matching"""
def _conf_func(diff: float, val: float) -> float:
    return ((2 / (1 + math.exp(-20 * diff))) - 1) * (
        (2 / (1 + math.exp(-4.7 * val))) - 1
    )


def _template_match(img: np.ndarray) -> tuple[int, float]:
    scores = []
    for template in templates:
        res = cv.matchTemplate(img, template, cv.TM_CCOEFF_NORMED)
        scores.append(cv.minMaxLoc(res)[1])

    arr = sorted(scores)
    return int(np.argmax(scores)), _conf_func(arr[-1] - arr[-2], arr[-1])


"""ALL THAT NEEDS TO BE IMPORTED"""
def return_points(results, vpi_image: vpi.Image, scale_factor: int) -> str:
    """
    results: Results from YOLO Model
    vpi_image: We are going to have the images as 640\*scale_factor x 640\*scale_factor px VPI Image
    scale_factor: We rescale to (640\*scale_factor, 640\*scale_factor), so we need to rescale back
    """

    for i, result in enumerate(results):
        if result.masks is None:
            print(f"No results found in image {i}")
            continue

        for polygon in result.masks.xy:
            corners = _extract_corners(polygon*scale_factor, (640*scale_factor, 640*scale_factor))
            if corners is None:
                continue

            start = time.perf_counter()
            centroid = np.mean(corners, axis=0)  # (x, y) in pixels
            vpi_rectified = _rectify_target(vpi_image, corners)
            num_img = _retrieve_numbers(vpi_rectified)
            num, conf = -1, 0
            mod = "Tem"

            if conf < 0.85:
                with torch.inference_mode():
                    cnn_output = trt_model.infer(num_img)['output']
                    probs = torch.softmax(cnn_output, dim=1)
                    cnn_conf, cnn_num = torch.max(probs, dim=1)
                    if cnn_conf.item() > conf:
                        mod = "CNN"
                        num = int(cnn_num.item())
                        conf = float(cnn_conf.item())

            if conf < 0.7:
                print("Cannot reliably detect image; skipping")
                continue

            res = f"Number: {num}\nPixel coordinates: {centroid}\nModel: {mod}\nConfidence: {conf:.4f}\n\n"
            print(f"Time taken for detection: {(time.perf_counter() - start):.4f} seconds")
            print(res)
