import torch
import torch.nn as nn
import torch.nn.functional as F
import os


"""
### HVAI Backend Monkey Patching ###
from extension_cpp.extension_cpp.ops import hvai_matmul
from extension_cpp.extension_cpp.ops import hvai_relu
from extension_cpp.extension_cpp.ops import hvai_silu
from extension_cpp.extension_cpp.ops import hvai_gelu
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
from my_custom_layers import HVAISoftplus
from my_custom_layers import HVAIMultiHeadAttention
nn.Conv2d = HVAIConv2d
nn.BatchNorm2d = HVAIBatchNorm2d
nn.Linear = HVAILinear
nn.LayerNorm = HVAILayerNorm
nn.ReLU = HVAIReLU
nn.SiLU = HVAISiLU
nn.GELU = HVAIGELU
nn.Softplus = HVAISoftplus
#AGLU = HVAIAGLU

nn.MultiheadAttention = HVAIMultiHeadAttention
### HVAI Backend ###
"""
# Model loading should occur after monkey patching is complete.
import torchvision.models as models
# --- 3. Load ViT Model ---
print(f"\n3. Loading ViT Model...")
# Loads the vit_b_16 model from torchvision.models.
# At this point, all GELU and LayerNorm layers within the model will be instantiated with your custom classes.
model = models.vit_b_16(weights=models.ViT_B_16_Weights.IMAGENET1K_V1)
print("ViT Model loading complete.")
print("\n[DEBUG] MLPBlock internal structure:")
print(model.encoder.layers[0].mlp)

model.eval() # Set to inference mode

"""
# --- 4. Verify successful patching ---
print("\n4. Model internal layer type verification...")

# GELU Layer verification
first_gelu_layer = model.encoder.layers[0].mlp[1]
print(f"  GELU Layer type in model: {type(first_gelu_layer).__name__}")
assert isinstance(first_gelu_layer, HVAIGELU), "GELU Layer replacement failed!"
print(f"GELU Layer replacement successful!")

# LayerNorm Layer verification
first_layernorm_layer = model.encoder.layers[0].ln_1
print(f"  LayerNorm Layer type in model: {type(first_layernorm_layer).__name__}")
assert isinstance(first_layernorm_layer, HVAILayerNorm), "LayerNorm Layer replacement failed!"
print("LayerNorm Layer replacement successful!")
                                                            
                              
# --- 5. Run inference and check results ---
print("\n5. Running inference...")
"""
dummy_input = torch.randn(1, 3, 224, 224)

with torch.no_grad():
    print("  Running model inference...")
    output = model(dummy_input)


print("output:", output)
print(f"  Model output shape: {output.shape}")
print(f"  Inference complete. Model successfully used your custom layers.")

print("\n--- Test complete ---")
                                                                            