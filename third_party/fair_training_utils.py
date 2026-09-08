import torch
import torch.nn as nn
import torch.nn.functional as F

# MARS dataset bone connections (19 joints)
MARS_CONNECTIONS = [
    (2, 3), (2, 18), (18, 4), (4, 5), (5, 6), 
    (18, 7), (7, 8), (8, 9), (18, 1), (1, 0), 
    (0, 10), (10, 11), (11, 12), (12, 13), 
    (0, 14), (14, 15), (15, 16), (16, 17)
]

class BoneLengthLoss(nn.Module):
    """
    Penalizes the MSE difference between predicted bone lengths and ground truth bone lengths.
    This provides spatial structure awareness without risking mode collapse.
    """
    def __init__(self, connections=MARS_CONNECTIONS):
        super(BoneLengthLoss, self).__init__()
        self.connections = connections

    def forward(self, preds, targets):
        # preds and targets expected shape: (B, 57) or (B, T, 57)
        # Reshape to (..., 19, 3)
        if preds.shape[-1] == 57:
            p = preds.view(-1, 19, 3)
        elif preds.shape[-1] == 3 and preds.shape[-2] == 19:
            p = preds.view(-1, 19, 3)
        else:
            return torch.tensor(0.0, device=preds.device)
            
        if targets.shape[-1] == 57:
            t = targets.view(-1, 19, 3)
        elif targets.shape[-1] == 3 and targets.shape[-2] == 19:
            t = targets.view(-1, 19, 3)
        else:
            return torch.tensor(0.0, device=targets.device)

        loss = 0.0
        # Calculate length of each bone for predictions and targets
        # And penalize their difference
        for (i, j) in self.connections:
            # Predict
            bone_vec_p = p[:, i, :] - p[:, j, :]
            bone_len_p = torch.norm(bone_vec_p, dim=-1) # (N,)
            
            # Target
            bone_vec_t = t[:, i, :] - t[:, j, :]
            bone_len_t = torch.norm(bone_vec_t, dim=-1) # (N,)
            
            # Use MSE to force the skeleton size to match the true gesture
            loss += F.mse_loss(bone_len_p, bone_len_t)
                
        return loss

class CombinedFairLoss(nn.Module):
    def __init__(self, w_mse=1.0, w_bone=0.1):
        super(CombinedFairLoss, self).__init__()
        self.w_mse = w_mse
        self.w_bone = w_bone
        self.mse = nn.MSELoss()
        self.bone_loss = BoneLengthLoss()

    def forward(self, preds, targets):
        loss_mse = self.mse(preds, targets)
        loss_bone = self.bone_loss(preds, targets)
        
        return self.w_mse * loss_mse + self.w_bone * loss_bone

