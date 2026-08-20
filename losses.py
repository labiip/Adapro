from distutils.log import Log
import torch
import torch.nn as nn
import torch.nn.functional as F

# try:
    # from LovaszSoftmax.pytorch.lovasz_losses import lovasz_hinge
# except ImportError:
#     pass

__all__ = ['BCEDiceLoss', 'LovaszHingeLoss']


class BCEDiceLoss(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, input, target):
        smooth = 1e-5
        if input.size(1) == 1:
            bce = F.binary_cross_entropy_with_logits(input, target)
            input = torch.sigmoid(input)
            num = target.size(0)
            input = input.view(num, -1)
            target = target.view(num, -1)
            intersection = (input * target)
            dice = (2. * intersection.sum(1) + smooth) / (input.sum(1) + target.sum(1) + smooth)
            dice = 1 - dice.sum() / num
            loss = 0.5 * bce + dice
            
        else:  
            # -------- Multi-class case --------
            ce = F.cross_entropy(input, target.squeeze(1).long())
            probs = F.softmax(input, dim=1)
            target_onehot = F.one_hot(target.squeeze(1).long(), num_classes=input.shape[1])  # B,H,W,C
            target_onehot = target_onehot.permute(0, 3, 1, 2).float()             # B,C,H,W

            probs_flat = probs.contiguous().view(probs.size(0), probs.size(1), -1)
            target_flat = target_onehot.contiguous().view(target_onehot.size(0), target_onehot.size(1), -1)

            intersection = (probs_flat * target_flat).sum(2)
            dice = (2. * intersection + smooth) / (probs_flat.sum(2) + target_flat.sum(2) + smooth)
            dice_loss = 1 - dice.mean()
            loss = 0.5 * ce + dice_loss
        return loss


class PPC(nn.Module):
    """
    PPC:
        pixel -> semantic prototype
        inter-class discrimination

    Intra:
        pixel -> intra-class multiple prototypes
        intra-class compactness
    """

    def __init__(self, num_classes=2, num_prototypes=3, tau=0.1, lambda_intra=0.1):
    # def __init__(self, num_classes=2, num_prototypes=3, tau=0.05, lambda_intra=0.2):
        super().__init__()

        self.num_classes = num_classes
        self.num_prototypes = num_prototypes
        self.tau = tau
        self.lambda_intra = lambda_intra

    def forward(self,contrast_logits,contrast_target,valid_mask):

        valid_mask = valid_mask.view(-1)

        if valid_mask.numel() != contrast_target.numel():
            valid_mask = F.interpolate(
                valid_mask.float()[None,None,:],
                size=contrast_target.numel(),
                mode="nearest"
            ).view(-1)

        mask = valid_mask.bool()

        if mask.sum()==0:
            return torch.tensor(0., device=contrast_logits.device)

        logits = contrast_logits[mask]
        labels = contrast_target[mask].long()

        N = logits.shape[0]
        loss_ppc = F.cross_entropy(logits,labels)

        intra_logits = []
        intra_targets = []


        for c in range(self.num_classes):

            idx = labels == c
            if idx.sum()==0:
                continue

            start = c*self.num_prototypes
            end = (c+1)*self.num_prototypes

            cls_logits = logits[idx,start:end]
            proto_assign = torch.argmax(cls_logits.detach(),dim=1)

            intra_logits.append(cls_logits)
            intra_targets.append(proto_assign)

        if len(intra_logits)>0:

            intra_logits = torch.cat(intra_logits,dim=0)
            intra_targets = torch.cat(intra_targets,dim=0)
            loss_intra = F.cross_entropy(intra_logits/self.tau, intra_targets)
        else:
            loss_intra = torch.tensor(0.,device=logits.device)

        loss = (loss_ppc + self.lambda_intra*loss_intra)

        return loss
    
