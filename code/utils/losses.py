import torch
from torch.nn import functional as F
import numpy as np
import torch.nn as nn
from torch.autograd import Variable


def dice_loss(score, target):
    target = target.float()
    smooth = 1e-5
    intersect = torch.sum(score * target)
    y_sum = torch.sum(target * target)
    z_sum = torch.sum(score * score)
    loss = (2 * intersect + smooth) / (z_sum + y_sum + smooth)
    loss = 1 - loss
    return loss


def dice_loss1(score, target):
    target = target.float()
    smooth = 1e-5
    intersect = torch.sum(score * target)
    y_sum = torch.sum(target)
    z_sum = torch.sum(score)
    loss = (2 * intersect + smooth) / (z_sum + y_sum + smooth)
    loss = 1 - loss
    return loss


def entropy_loss(p, C=2):
    # p N*C*W*H*D
    y1 = -1*torch.sum(p*torch.log(p+1e-6), dim=1) / \
        torch.tensor(np.log(C)).cuda()
    ent = torch.mean(y1)

    return ent


def softmax_dice_loss(input_logits, target_logits):
    """Takes softmax on both sides and returns MSE loss

    Note:
    - Returns the sum over all examples. Divide by the batch size afterwards
      if you want the mean.
    - Sends gradients to inputs but not the targets.
    """
    assert input_logits.size() == target_logits.size()
    input_softmax = F.softmax(input_logits, dim=1)
    target_softmax = F.softmax(target_logits, dim=1)
    n = input_logits.shape[1]
    dice = 0
    for i in range(0, n):
        dice += dice_loss1(input_softmax[:, i], target_softmax[:, i])
    mean_dice = dice / n

    return mean_dice


def entropy_loss_map(p, C=2):
    ent = -1*torch.sum(p * torch.log(p + 1e-6), dim=1,
                       keepdim=True)/torch.tensor(np.log(C)).cuda()
    return ent


def softmax_mse_loss(input_logits, target_logits, sigmoid=False):
    """Takes softmax on both sides and returns MSE loss

    Note:
    - Returns the sum over all examples. Divide by the batch size afterwards
      if you want the mean.
    - Sends gradients to inputs but not the targets.
    """
    assert input_logits.size() == target_logits.size()
    if sigmoid:
        input_softmax = torch.sigmoid(input_logits)
        target_softmax = torch.sigmoid(target_logits)
    else:
        input_softmax = F.softmax(input_logits, dim=1)
        target_softmax = F.softmax(target_logits, dim=1)

    mse_loss = (input_softmax-target_softmax)**2
    return mse_loss


def softmax_kl_loss(input_logits, target_logits, sigmoid=False):
    """Takes softmax on both sides and returns KL divergence

    Note:
    - Returns the sum over all examples. Divide by the batch size afterwards
      if you want the mean.
    - Sends gradients to inputs but not the targets.
    """
    assert input_logits.size() == target_logits.size()
    if sigmoid:
        input_log_softmax = torch.log(torch.sigmoid(input_logits))
        target_softmax = torch.sigmoid(target_logits)
    else:
        input_log_softmax = F.log_softmax(input_logits, dim=1)
        target_softmax = F.softmax(target_logits, dim=1)

    # return F.kl_div(input_log_softmax, target_softmax)
    kl_div = F.kl_div(input_log_softmax, target_softmax, reduction='mean')
    # mean_kl_div = torch.mean(0.2*kl_div[:,0,...]+0.8*kl_div[:,1,...])
    return kl_div


def symmetric_mse_loss(input1, input2):
    """Like F.mse_loss but sends gradients to both directions

    Note:
    - Returns the sum over all examples. Divide by the batch size afterwards
      if you want the mean.
    - Sends gradients to both input1 and input2.
    """
    assert input1.size() == input2.size()
    return torch.mean((input1 - input2)**2)


class FocalLoss(nn.Module):
    def __init__(self, gamma=2, alpha=None, size_average=True):
        super(FocalLoss, self).__init__()
        self.gamma = gamma
        self.alpha = alpha
        if isinstance(alpha, (float, int)):
            self.alpha = torch.Tensor([alpha, 1-alpha])
        if isinstance(alpha, list):
            self.alpha = torch.Tensor(alpha)
        self.size_average = size_average

    def forward(self, input, target):
        if input.dim() > 2:
            # N,C,H,W => N,C,H*W
            input = input.view(input.size(0), input.size(1), -1)
            input = input.transpose(1, 2)    # N,C,H*W => N,H*W,C
            input = input.contiguous().view(-1, input.size(2))   # N,H*W,C => N*H*W,C
        target = target.view(-1, 1)

        logpt = F.log_softmax(input, dim=1)
        logpt = logpt.gather(1, target)
        logpt = logpt.view(-1)
        pt = Variable(logpt.data.exp())

        if self.alpha is not None:
            if self.alpha.type() != input.data.type():
                self.alpha = self.alpha.type_as(input.data)
            at = self.alpha.gather(0, target.data.view(-1))
            logpt = logpt * Variable(at)

        loss = -1 * (1-pt)**self.gamma * logpt
        if self.size_average:
            return loss.mean()
        else:
            return loss.sum()


class DiceLoss(nn.Module):
    def __init__(self, n_classes):
        super(DiceLoss, self).__init__()
        self.n_classes = n_classes

    def _one_hot_encoder(self, input_tensor):
        tensor_list = []
        for i in range(self.n_classes):
            temp_prob = input_tensor == i * torch.ones_like(input_tensor)
            tensor_list.append(temp_prob)
        output_tensor = torch.cat(tensor_list, dim=1)
        return output_tensor.float()

    def _dice_loss(self, score, target):
        target = target.float()
        smooth = 1e-5
        intersect = torch.sum(score * target)
        y_sum = torch.sum(target * target)
        z_sum = torch.sum(score * score)
        loss = (2 * intersect + smooth) / (z_sum + y_sum + smooth)
        loss = 1 - loss
        return loss

    def dice_batch_loss(self, inputs, target, smooth=1e-5):
        intersection = torch.sum(inputs * target, dim=(2, 3))
        cardinality = torch.sum(inputs + target, dim=(2, 3))

        dice = (2.0 * intersection + smooth) / (cardinality + smooth)
        dice_loss = 1.0 - dice

        return dice_loss

    def forward(self, inputs, target, weight=None, softmax=False, calculate_per_batch_loss=False):
        if softmax:
            inputs = torch.softmax(inputs, dim=1)
        target = self._one_hot_encoder(target)
        if weight is None:
            weight = [1] * self.n_classes
        assert inputs.size() == target.size(), 'predict & target shape do not match'
        class_wise_dice = []
        loss = 0.0
        if calculate_per_batch_loss:
            return torch.mean(self.dice_batch_loss(inputs,target),dim=1)
        else:
            for i in range(0, self.n_classes):
                dice = self._dice_loss(inputs[:, i], target[:, i])
                class_wise_dice.append(1.0 - dice.item())
                loss += dice * weight[i]
            return loss / self.n_classes

class BoundaryFocusedLoss(nn.Module):
    """Boundary-focused CE + Dice loss for 2D/3D hard-cropping perturbations.

    The implementation follows the manuscript definition:
    1) build/use a boundary band M_l around the crop box,
    2) compute local heterogeneity mu from the predicted class map,
    3) apply weighted CE/Dice inside M_l and standard CE/Dice outside M_l.

    Args:
        n_classes: Number of segmentation classes.
        window_size: Local window for mu. The paper uses 5 for 2D; for 3D
            this implementation uses the corresponding 5x5x5 neighborhood.
        epsilon: Expansion/shrinkage width used when boxes are provided.
        smooth: Numerical stability term for Dice.

    Expected inputs:
        logits: [B, C, H, W] or [B, C, D, H, W].
        target: [B, H, W], [B, 1, H, W], [B, D, H, W], or [B, 1, D, H, W].
        boundary_mask: optional [B, H, W] or [B, D, H, W].
        boxes: optional tensor/list. 2D boxes are [y0, x0, y1, x1],
            3D boxes are [z0, y0, x0, z1, y1, x1], with high coordinates
            treated as exclusive.
    """

    def __init__(self, n_classes, window_size=5, epsilon=13, smooth=1e-5):
        super(BoundaryFocusedLoss, self).__init__()
        if window_size % 2 == 0:
            raise ValueError("window_size must be odd.")
        self.n_classes = n_classes
        self.window_size = window_size
        self.epsilon = epsilon
        self.smooth = smooth
        self.ce_loss = nn.CrossEntropyLoss(reduction="none")

    @staticmethod
    def boundary_band_from_boxes(spatial_shape, boxes, epsilon, device=None, dtype=torch.float32):
        dim = len(spatial_shape)
        if dim not in (2, 3):
            raise ValueError("Only 2D and 3D spatial shapes are supported.")

        boxes = torch.as_tensor(boxes, device=device, dtype=torch.long)
        if boxes.dim() == 1:
            boxes = boxes.unsqueeze(0)
        if boxes.size(1) != 2 * dim:
            raise ValueError("boxes must have 2 * spatial_dim coordinates.")

        masks = torch.zeros((boxes.size(0), *spatial_shape), device=device, dtype=dtype)
        sizes = torch.as_tensor(spatial_shape, device=device, dtype=torch.long)

        for b, box in enumerate(boxes):
            lo = torch.clamp(box[:dim], min=0)
            hi = torch.minimum(torch.clamp(box[dim:], min=0), sizes)
            lo = torch.minimum(lo, sizes)
            hi = torch.maximum(hi, lo + 1)
            hi = torch.minimum(hi, sizes)

            exp_lo = torch.clamp(lo - epsilon, min=0)
            exp_hi = torch.minimum(hi + epsilon, sizes)
            shr_lo = torch.minimum(lo + epsilon, hi)
            shr_hi = torch.maximum(hi - epsilon, shr_lo)

            expanded = tuple(slice(int(exp_lo[d]), int(exp_hi[d])) for d in range(dim))
            masks[(b, *expanded)] = 1.0

            if torch.all(shr_hi > shr_lo):
                inner = tuple(slice(int(shr_lo[d]), int(shr_hi[d])) for d in range(dim))
                masks[(b, *inner)] = 0.0

        return masks

    def _normalize_target(self, target):
        if target.dim() in (4, 5) and target.size(1) == 1:
            target = target.squeeze(1)
        return target.long()

    def _one_hot(self, target):
        target = torch.clamp(target, min=0, max=self.n_classes - 1)
        return F.one_hot(target, num_classes=self.n_classes).movedim(-1, 1).float()

    def _local_heterogeneity(self, logits):
        pred = torch.argmax(logits, dim=1)
        pred_one_hot = self._one_hot(pred)
        pad = self.window_size // 2

        if pred.dim() == 3:
            agreement_per_class = F.avg_pool2d(
                pred_one_hot,
                kernel_size=self.window_size,
                stride=1,
                padding=pad,
                count_include_pad=False,
            )
        elif pred.dim() == 4:
            agreement_per_class = F.avg_pool3d(
                pred_one_hot,
                kernel_size=self.window_size,
                stride=1,
                padding=pad,
                count_include_pad=False,
            )
        else:
            raise ValueError("logits must be 4D or 5D.")

        center_agreement = agreement_per_class.gather(1, pred.unsqueeze(1)).squeeze(1)
        return (1.0 - center_agreement).clamp(0.0, 1.0)

    def _masked_ce(self, logits, target, weights, denom_weights=None):
        ce_map = self.ce_loss(logits, target)
        if denom_weights is None:
            denom_weights = weights
        denom = denom_weights.sum().clamp_min(self.smooth)
        return (ce_map * weights).sum() / denom

    def _masked_dice(self, probs, target_one_hot, weights):
        weights = weights.unsqueeze(1)
        dims = tuple(range(2, probs.dim()))
        numerator = 2.0 * torch.sum(weights * probs * target_one_hot, dim=dims)
        denominator = torch.sum(weights * (probs + target_one_hot), dim=dims)
        dice = (numerator + self.smooth) / (denominator + self.smooth)
        return 1.0 - dice.mean()

    def forward(self, logits, target, boundary_mask=None, boxes=None, return_components=False):
        if logits.dim() not in (4, 5):
            raise ValueError("logits must have shape [B,C,H,W] or [B,C,D,H,W].")

        target = self._normalize_target(target)
        spatial_shape = logits.shape[2:]
        if target.shape != (logits.shape[0], *spatial_shape):
            raise ValueError("target spatial shape does not match logits.")

        if boundary_mask is None:
            if boxes is None:
                raise ValueError("Either boundary_mask or boxes must be provided.")
            boundary_mask = self.boundary_band_from_boxes(
                spatial_shape,
                boxes,
                epsilon=self.epsilon,
                device=logits.device,
                dtype=logits.dtype,
            )
        else:
            if boundary_mask.dim() == logits.dim() and boundary_mask.size(1) == 1:
                boundary_mask = boundary_mask.squeeze(1)
            boundary_mask = boundary_mask.to(device=logits.device, dtype=logits.dtype)

        if boundary_mask.shape != (logits.shape[0], *spatial_shape):
            raise ValueError("boundary_mask spatial shape does not match logits.")

        probs = torch.softmax(logits, dim=1)
        target_one_hot = self._one_hot(target)
        boundary_mask = (boundary_mask > 0).to(dtype=logits.dtype)
        non_boundary_mask = 1.0 - boundary_mask

        mu = self._local_heterogeneity(logits)
        boundary_weights = (1.0 + mu) * boundary_mask

        boundary_ce = self._masked_ce(
            logits, target, boundary_weights, denom_weights=boundary_mask
        )
        boundary_dice = self._masked_dice(probs, target_one_hot, boundary_weights)
        seg_ce = self._masked_ce(logits, target, non_boundary_mask)
        seg_dice = self._masked_dice(probs, target_one_hot, non_boundary_mask)
        total = boundary_ce + boundary_dice + seg_ce + seg_dice

        if return_components:
            components = {
                "boundary_ce": boundary_ce.detach(),
                "boundary_dice": boundary_dice.detach(),
                "seg_ce": seg_ce.detach(),
                "seg_dice": seg_dice.detach(),
                "mean_mu": (mu * boundary_mask).sum().detach()
                / boundary_mask.sum().clamp_min(self.smooth),
            }
            return total, components
        return total

from torch.nn.modules.loss import CrossEntropyLoss
class DiceLoss_V1(nn.Module):
    def __init__(self, n_classes):
        super(DiceLoss_V1, self).__init__()
        self.n_classes = n_classes
        self.ce_loss = nn.CrossEntropyLoss(reduction='none')

    def _one_hot_encoder(self, input_tensor):
        tensor_list = []
        for i in range(self.n_classes):
            temp_prob = input_tensor == i * torch.ones_like(input_tensor)
            tensor_list.append(temp_prob)
        output_tensor = torch.cat(tensor_list, dim=1)
        return output_tensor.float()

    def _dice_loss(self, score, target,equal_count):
        target = target.float()
        smooth = 1e-5
        intersect = torch.sum(score * target * equal_count)
        y_sum = torch.sum(target * target* equal_count)
        z_sum = torch.sum(score * score* equal_count)
        loss = (2 * intersect + smooth) / (z_sum + y_sum + smooth)
        loss = 1 - loss
        return loss

    def dice_batch_loss(self, inputs, target, smooth=1e-5):
        intersection = torch.sum(inputs * target, dim=(2, 3))
        cardinality = torch.sum(inputs + target, dim=(2, 3))

        dice = (2.0 * intersection + smooth) / (cardinality + smooth)
        dice_loss = 1.0 - dice

        return dice_loss

    def forward(self, inputs, target, weight=None, softmax=False, calculate_per_batch_loss=False):
        input_ce = inputs.detach().clone()
        inputs = torch.softmax(inputs,dim=1)

        B,C,H,W = target.size()
        pseudo = torch.argmax(inputs, dim=1)
        neighborhood_size = 3  # 3x3 的邻域
        padding = neighborhood_size // 2
        pseudo_padded = F.pad(pseudo.unsqueeze(1), (padding, padding, padding, padding), mode='constant', value=0)
        neighborhoods_pseudo = pseudo_padded.unfold(3, neighborhood_size, 1).unfold(2, neighborhood_size, 1)
        neighborhoods_pseudo = neighborhoods_pseudo.contiguous().view(B,C,H,W,-1)

        target_padded = F.pad(target, (padding, padding, padding, padding), mode='constant', value=0)
        neighborhoods_target = target_padded.unfold(3, neighborhood_size, 1).unfold(2, neighborhood_size, 1)
        neighborhoods_target = neighborhoods_target.contiguous().view(B, C, H, W, -1)

        equal_count =1+((neighborhood_size**2)- torch.sum(neighborhoods_pseudo == neighborhoods_target, dim=-1))/(neighborhood_size**2)


        if softmax:
            inputs = torch.softmax(inputs, dim=1)
        target = self._one_hot_encoder(target)
        if weight is None:
            weight = [1] * self.n_classes
        assert inputs.size() == target.size(), 'predict & target shape do not match'
        class_wise_dice = []
        loss = 0.0
        if calculate_per_batch_loss:
            return torch.mean(self.dice_batch_loss(inputs,target),dim=1)
        else:
            for i in range(0, self.n_classes):
                dice = self._dice_loss(inputs[:, i], target[:, i],equal_count.squeeze(1))
                class_wise_dice.append(1.0 - dice.item())
                loss += dice * weight[i]


            loss1 = self.ce_loss(input_ce, target.squeeze())
            loss_ce=torch.mean(loss1.squeeze(1) * equal_count) / torch.mean(equal_count)
            return loss / self.n_classes ,loss_ce

class DiceLoss_V1_3D(nn.Module):
    def __init__(self, n_classes):
        super(DiceLoss_V1_3D, self).__init__()
        self.n_classes = n_classes
        self.ce_loss = nn.CrossEntropyLoss(reduction='none')

    def _one_hot_encoder(self, input_tensor):
        tensor_list = []
        for i in range(self.n_classes):
            temp_prob = input_tensor == i * torch.ones_like(input_tensor)
            tensor_list.append(temp_prob)
        output_tensor = torch.cat(tensor_list, dim=1)
        return output_tensor.float()

    def _dice_loss(self, score, target,equal_count):
        target = target.float()
        smooth = 1e-5
        intersect = torch.sum(score * target * equal_count)
        y_sum = torch.sum(target * target* equal_count)
        z_sum = torch.sum(score * score* equal_count)
        loss = (2 * intersect + smooth) / (z_sum + y_sum + smooth)
        loss = 1 - loss
        return loss

    def dice_batch_loss(self, inputs, target, smooth=1e-5):
        intersection = torch.sum(inputs * target, dim=(2, 3))
        cardinality = torch.sum(inputs + target, dim=(2, 3))

        dice = (2.0 * intersection + smooth) / (cardinality + smooth)
        dice_loss = 1.0 - dice

        return dice_loss

    def forward(self, inputs, target, weight=None, softmax=False, calculate_per_batch_loss=False):
        input_ce = inputs.detach().clone()
        inputs = torch.softmax(inputs,dim=1)

        B,C,L,H,W = target.size()
        pseudo = torch.argmax(inputs, dim=1)
        neighborhood_size = 3  # 3x3 的邻域
        padding = neighborhood_size // 2

        pseudo_padded = F.pad(pseudo.unsqueeze(1), (padding, padding, padding, padding, padding, padding), mode='constant', value=0)
        neighborhoods_pseudo = pseudo_padded.unfold(4, neighborhood_size, 1).unfold(3, neighborhood_size, 1).unfold(2, neighborhood_size, 1)
        neighborhoods_pseudo = neighborhoods_pseudo.contiguous().view(B,C,L,H,W,-1)

        target_padded = F.pad(target, (padding, padding, padding, padding, padding, padding), mode='constant', value=0)
        neighborhoods_target = target_padded.unfold(4, neighborhood_size, 1).unfold(3, neighborhood_size, 1).unfold(2, neighborhood_size, 1)
        neighborhoods_target = neighborhoods_target.contiguous().view(B,C,L,H,W,-1)

        equal_count =1+((neighborhood_size**3)- torch.sum(neighborhoods_pseudo == neighborhoods_target, dim=-1))/(neighborhood_size**3)


        if softmax:
            inputs = torch.softmax(inputs, dim=1)
        target = self._one_hot_encoder(target)
        if weight is None:
            weight = [1] * self.n_classes
        assert inputs.size() == target.size(), 'predict & target shape do not match'
        class_wise_dice = []
        loss = 0.0
        if calculate_per_batch_loss:
            return torch.mean(self.dice_batch_loss(inputs,target),dim=1)
        else:
            for i in range(0, self.n_classes):
                dice = self._dice_loss(inputs[:, i], target[:, i],equal_count.squeeze(1))
                class_wise_dice.append(1.0 - dice.item())
                loss += dice * weight[i]

            loss1 = self.ce_loss(input_ce, target.squeeze())
            loss_ce=torch.mean(loss1.squeeze(1) * equal_count) / torch.mean(equal_count)
            return loss / self.n_classes ,loss_ce


def entropy_minmization(p):
    y1 = -1*torch.sum(p*torch.log(p+1e-6), dim=1)
    ent = torch.mean(y1)

    return ent


def entropy_map(p):
    ent_map = -1*torch.sum(p * torch.log(p + 1e-6), dim=1,
                           keepdim=True)
    return ent_map


def compute_kl_loss(p, q):
    p_loss = F.kl_div(F.log_softmax(p, dim=-1),
                      F.softmax(q, dim=-1), reduction='none')
    q_loss = F.kl_div(F.log_softmax(q, dim=-1),
                      F.softmax(p, dim=-1), reduction='none')

    # Using function "sum" and "mean" are depending on your task
    p_loss = p_loss.mean()
    q_loss = q_loss.mean()

    loss = (p_loss + q_loss) / 2
    return loss

if __name__ == '__main__':
    input = torch.randn(8,4,256,256)
    target = torch.argmax(torch.randn(8,4,256,256),dim=1)
    loss= DiceLoss_V1(4)
    a=loss(input,target.unsqueeze(dim=1))
    b=a
