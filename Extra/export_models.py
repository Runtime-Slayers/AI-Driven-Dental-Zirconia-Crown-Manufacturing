import torch
import sys
import os

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))

print("Starting export...")

# 1. Export Segmentation Model
try:
    sys.path.append(os.path.join(REPO_ROOT, 'Stage1_Segmentation', 'Code_Files'))
    from model import AttentionUNet
    seg_model = AttentionUNet()
    seg_model.eval()
    
    # Export to ONNX for Netron
    dummy_input = torch.randn(1, 1, 64, 64, 64)
    seg_onnx = os.path.join(REPO_ROOT, 'Stage1_Segmentation', 'segmentation_unet.onnx')
    torch.onnx.export(seg_model, dummy_input, seg_onnx, 
                      export_params=True, opset_version=14, 
                      input_names=['input'], output_names=['output'])
    print(f"Successfully exported Segmentation model to {seg_onnx}")
except Exception as e:
    print(f"Error exporting Segmentation model: {e}")

# 2. Export Transformer Model
try:
    sys.path.append(os.path.join(REPO_ROOT, 'Stage2_Transformer', 'Code_Files'))
    from train_transformer import BidirectionalGraphTransformer
    trans_model = BidirectionalGraphTransformer(D_dim=64, num_heads=4, num_layers=3)
    trans_model.eval()
    
    # Export to ONNX for Netron
    dummy_nodes = torch.randn(1, 150, 3)
    dummy_forces = torch.randn(1, 150, 3)
    trans_onnx = os.path.join(REPO_ROOT, 'Stage2_Transformer', 'transformer_stress.onnx')
    torch.onnx.export(trans_model, (dummy_nodes, dummy_forces), trans_onnx, 
                      export_params=True, opset_version=14, 
                      input_names=['nodes_coord', 'forces'], output_names=['stress_pred'])
    print(f"Successfully exported Transformer model to {trans_onnx}")
except Exception as e:
    print(f"Error exporting Transformer model: {e}")
