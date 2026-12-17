"""Load PyTorch only for jobs that use it."""
import torch
import torch.nn.functional as F

# Restrict PyTorch threads for CPU efficiency
if torch.get_num_threads() > 4:
    torch.set_num_threads(4)

# Safe PyTorch padding fix for CUDA
_original_torch_pad = F.pad
def _safe_torch_pad(input, pad, mode='constant', value=0.0):
    if mode in ('reflect', 'replicate', 'circular') and input.dim() <= 2:
        if input.dim() == 1:
            x = input.unsqueeze(0).unsqueeze(0)
            res = _original_torch_pad(x, pad, mode=mode, value=value)
            return res.squeeze(0).squeeze(0)
        elif input.dim() == 2:
            x = input.unsqueeze(1)
            res = _original_torch_pad(x, pad, mode=mode, value=value)
            return res.squeeze(1)
    return _original_torch_pad(input, pad, mode=mode, value=value)

F.pad = _safe_torch_pad
torch.nn.functional.pad = _safe_torch_pad

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
