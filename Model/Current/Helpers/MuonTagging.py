import torch.nn as nn

def UseMuon(module: nn.Module):
    """
    Automatically tags any 2D parameters with _use_muon = True in a module.

    Usage:

        UseMuon(self.mlp) # Example where you set all 2D parameters (weights) in some MLP to be trained using muon

    Args:
        module (nn.Module): The module to set as muon compatible (for 2D parameters only)
    Returns:
        nn.Module: The module with all its 2D parameters marked as muon usable
    
    """
    for parameter in module.parameters():
        if parameter.ndim == 2:
            parameter._use_muon = True

    return module

