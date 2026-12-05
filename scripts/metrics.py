import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
import torch


def evaluate_inpainting_metrics(model, loader, device):
    model.eval()

    maes = []
    masked_maes = []
    psnrs = []
    ssims = []

    with torch.no_grad():
        for batch in loader:
            x = batch["input"].to(device)     # [masked_img, mask]
            y = batch["target"].to(device)
            m = batch["mask"].to(device)

            masked_img = x[:, 0:1]
            raw_pred = model(x)
            completed_pred = masked_img * (1 - m) + raw_pred * m

            pred_np = completed_pred.cpu().numpy()
            y_np = y.cpu().numpy()
            m_np = m.cpu().numpy()

            for i in range(pred_np.shape[0]):
                p = pred_np[i, 0]
                t = y_np[i, 0]
                mask = m_np[i, 0]

                maes.append(np.mean(np.abs(p - t)))

                masked_mae = np.sum(np.abs(p - t) * mask) / (np.sum(mask) + 1e-8)
                masked_maes.append(masked_mae)

                psnrs.append(peak_signal_noise_ratio(t, p, data_range=1.0))
                ssims.append(structural_similarity(t, p, data_range=1.0))

    return {
        "mae": float(np.mean(maes)),
        "masked_mae": float(np.mean(masked_maes)),
        "psnr": float(np.mean(psnrs)),
        "ssim": float(np.mean(ssims)),
    }



def evaluate_metrics(model, loader, device):
    model.eval()

    maes = []
    masked_maes = []
    psnrs = []
    ssims = []

    with torch.no_grad():
        for batch in loader:
            x = batch["input"].to(device)
            y = batch["target"].to(device)
            m = batch["mask"].to(device)

            pred = model(x)

            pred_np = pred.cpu().numpy()
            y_np = y.cpu().numpy()
            m_np = m.cpu().numpy()

            for i in range(pred_np.shape[0]):
                p = pred_np[i, 0]
                t = y_np[i, 0]
                mask = m_np[i, 0]

                maes.append(np.mean(np.abs(p - t)))
                masked_mae = np.sum(np.abs(p - t) * mask) / (np.sum(mask) + 1e-8)
                masked_maes.append(masked_mae)
                psnrs.append(peak_signal_noise_ratio(t, p, data_range=1.0))
                ssims.append(structural_similarity(t, p, data_range=1.0))

    return {
        "mae": float(np.mean(maes)),
        "masked_mae": float(np.mean(masked_maes)),
        "psnr": float(np.mean(psnrs)),
        "ssim": float(np.mean(ssims)),
    }