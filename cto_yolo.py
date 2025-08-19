

# run_yolo_inference.py

import torch
import os
from PIL import Image
import matplotlib.pyplot as plt
import cv2
import numpy as np # for numpy conversion
import torch.nn as nn
import torch.nn.functional as F

### HVAI Backend Monkey Patching ###
from extension_cpp.ops import hvai_matmul
from extension_cpp.ops import hvai_relu
from extension_cpp.ops import hvai_silu
from extension_cpp.ops import hvai_gelu
torch.matmul = hvai_matmul
F.relu = hvai_relu
F.silu = hvai_silu
F.gelu = hvai_gelu

from my_custom_layers import HVAIConv2d
from my_custom_layers import HVAIBatchNorm2d
from my_custom_layers import HVAILinear
from my_custom_layers import HVAILayerNorm
from my_custom_layers import HVAIReLU
from my_custom_layers import HVAISiLU
from my_custom_layers import HVAIGELU
from my_custom_layers import HVAIAGLU
nn.Conv2d = HVAIConv2d
nn.BatchNorm2d = HVAIBatchNorm2d
nn.Linear = HVAILinear
nn.LayerNorm = HVAILayerNorm
nn.ReLU = HVAIReLU
nn.SiLU = HVAISiLU
nn.GELU = HVAIGELU
AGLU = HVAIAGLU
### HVAI Backend ###

# Model loading should occur after monkey patching is complete.
from ultralytics import YOLO
from ultralytics.nn.modules.conv import Conv as UltralyticsConv

'''
N = 1000000
X_py = torch.randn(N, dtype=torch.float32)
Y_py = torch.randn(N, dtype=torch.float32)
a_py = 2.0

# --- AXPY Test ---
Y_axpy_opencl = extension_cpp.ops.hvai_axpy(Y_py, X_py, a_py)
Y_axpy_torch = a_py * X_py + Y_py
print("\n--- AXPY Test ---")
print(f"Torch Result (First 5): {Y_axpy_torch[:5]}")
print(f"OpenCL Result (First 5): {Y_axpy_opencl[:5]}")
if torch.allclose(Y_axpy_opencl, Y_axpy_torch, atol=1e-5, rtol=1e-4):
    print("SUCCESS: AXPY results match!")
else:
    print("FAILURE: AXPY results do not match!")
'''

print("--- YOLOv13 Inference and Visualization Script with Custom Backend ---")

# --- 2. Model Settings and Weights Path ---
# Please modify the paths to match your environment.
model_cfg_path = 'ultralytics/cfg/models/v13/yolov13.yaml' # <-- .yaml file path
weights_path = 'weights/yolov13n.pt'
image_path = 'data/images/ts1.jpg'
imgsz = 640
conf_thres = 0.25
iou_thres = 0.45

# Check if files exist
if not os.path.exists(weights_path):
    raise FileNotFoundError(f"'{weights_path}' weights file not found. Please download it and place it in the correct path.")
if not os.path.exists(image_path):
    raise FileNotFoundError(f"'{image_path}' image file not found. Please provide an image to test.")

# --- 3. Load Model ---
print(f"\n3. Loading ViT Model...")
# 3.1. First, build the model structure from the .yaml file.
print("  - Instantiating model classes from the .yaml file...")
model = YOLO(model_cfg_path)

# At this point, all the [DEBUG] messages from your MyConv2d.__init__ and MyBatchNorm2d.__init__
# should be printed!

# 3.2. Then, load the pre-trained weights.
print("  - Loading pre-trained weights...")
model.load(weights_path)
print("Model loading complete.")

# --- 4. Run Inference ---
print(f"\n4. Running inference on the image... ({image_path})")
# The 'predict' method performs inference, pre/post-processing, and visualization.
results = model.predict(
    source=image_path,
    imgsz=imgsz,
    conf=conf_thres,                      
    iou=iou_thres,
    device='cpu', # Explicitly specify CPU as your OpenCL implementation runs on CPU
    show=False,
    save=True
)                                                                 
                                 
# --- 5. Visualize Results ---
print("\n5. Visualizing results...")
# model.predict returns a list of Results objects.
# results[0] is the result for the first image in the batch.
result_image_path = results[0].save_dir + '/' + os.path.basename(image_path)
print(f"Visualization results have been saved to '{result_image_path}'.")
# Show the saved result image using matplotlib
result_image = Image.open(result_image_path)
plt.figure(figsize=(12, 8))
plt.imshow(result_image)
plt.axis('off')
plt.title("YOLOv13 Detection Results with Custom OpenCL Backend")
plt.show()

print("\n--- Test complete ---")
                                        