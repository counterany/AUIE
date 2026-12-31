import torch
from torchmetrics.functional.image import structural_similarity_index_measure
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity


class PairedMetrics:
    def __init__(self):
        self.lpips = LearnedPerceptualImagePatchSimilarity(net_type="alex", normalize=True).cuda().eval()

    def __call__(self, pred, ref):
        psnr = -10 * (pred - ref).square().mean().log10()
        ssim = structural_similarity_index_measure(pred, ref, data_range=1.0)
        return torch.stack([psnr, ssim, self.lpips(pred, ref).squeeze()])
