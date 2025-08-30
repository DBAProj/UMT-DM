import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl
from torchmetrics.functional import accuracy
from model import MultiTaskUNetWithAttention


# ------------------------------
# GradDrop (from earlier)
# ------------------------------
def grad_drop(weighted_losses, weights):
    stacked = torch.stack(weighted_losses)
    probs = F.softmax(stacked.detach(), dim=0)
    mask = torch.bernoulli(probs).to(stacked.device)
    dropped = torch.sum(stacked * mask)
    return dropped


class MultiTaskLightningModule(pl.LightningModule):
    def __init__(self, hparams):
        super().__init__()
        self.save_hyperparameters(hparams)

        # Model
        self.model = MultiTaskUNetWithAttention(
            in_ch=3,
            base_ch=self.hparams.model.base_ch,
            num_heads=self.hparams.model.num_heads
        )

        # Task losses
        self.pose_loss_fn = nn.MSELoss(reduction="none")
        self.gaze_loss_fn = nn.MSELoss(reduction="none")
        self.drowsy_loss_fn = nn.BCEWithLogitsLoss(reduction="none")

        # Dynamic weights
        self.kpi_weights = {"pose": 1.0, "gaze": 1.0, "drowsy": 1.0}
        self.kpi_history = {"pose": [], "gaze": [], "drowsy": []}

    # ------------------------------
    # Training Step
    # ------------------------------
    def training_step(self, batch, batch_idx):
        imgs, labels, task_masks = batch
        pose_out, gaze_out, drowsy_out = self.model(imgs)

        # compute per-task loss (masked)
        pose_loss = self.pose_loss_fn(pose_out, labels["pose"]).mean() * task_masks["pose"]
        gaze_loss = self.gaze_loss_fn(gaze_out, labels["gaze"]).mean() * task_masks["gaze"]
        drowsy_loss = self.drowsy_loss_fn(drowsy_out, labels["drowsy"]).mean() * task_masks["drowsy"]

        task_losses = {"pose": pose_loss, "gaze": gaze_loss, "drowsy": drowsy_loss}

        total_loss = self.compute_total_loss(task_losses)

        self.log("train/loss", total_loss, prog_bar=True)
        return total_loss

    # ------------------------------
    # Validation Step
    # ------------------------------
    def validation_step(self, batch, batch_idx):
        imgs, labels, task_masks = batch
        pose_out, gaze_out, drowsy_out = self.model(imgs)

        # losses
        pose_loss = self.pose_loss_fn(pose_out, labels["pose"]).mean()
        gaze_loss = self.gaze_loss_fn(gaze_out, labels["gaze"]).mean()
        drowsy_loss = self.drowsy_loss_fn(drowsy_out, labels["drowsy"]).mean()

        # metrics (KPI)
        pose_kpi = -pose_loss.detach()     # lower MSE = better
        gaze_kpi = -gaze_loss.detach()
        drowsy_acc = accuracy(torch.sigmoid(drowsy_out), labels["drowsy"].long())

        self.log("val/pose_loss", pose_loss, prog_bar=False)
        self.log("val/gaze_loss", gaze_loss, prog_bar=False)
        self.log("val/drowsy_loss", drowsy_loss, prog_bar=False)
        self.log("val/drowsy_acc", drowsy_acc, prog_bar=True)

        return {
            "val_pose_loss": pose_loss.detach(),
            "val_gaze_loss": gaze_loss.detach(),
            "val_drowsy_loss": drowsy_loss.detach(),
            "val_drowsy_acc": drowsy_acc.detach(),
            "pose_kpi": pose_kpi,
            "gaze_kpi": gaze_kpi,
            "drowsy_kpi": drowsy_acc.detach()
        }

    # ------------------------------
    # Validation Epoch End
    # ------------------------------
    def validation_epoch_end(self, outputs):
        # aggregate
        pose_kpi = torch.stack([o["pose_kpi"] for o in outputs]).mean().item()
        gaze_kpi = torch.stack([o["gaze_kpi"] for o in outputs]).mean().item()
        drowsy_kpi = torch.stack([o["drowsy_kpi"] for o in outputs]).mean().item()

        current_kpis = {"pose": pose_kpi, "gaze": gaze_kpi, "drowsy": drowsy_kpi}

        # update dynamic weights
        self.update_kpi_weights(current_kpis)

        # log
        for k, v in self.kpi_weights.items():
            self.log(f"kpi_weight/{k}", v, prog_bar=True)

    # ------------------------------
    # KPI Weight Update
    # ------------------------------
    def update_kpi_weights(self, current_kpis):
        vals = torch.tensor(list(current_kpis.values()))
        vals = (vals - vals.min()) / (vals.max() - vals.min() + 1e-8)  # normalize 0-1

        inv = 1.0 - vals
        inv = inv / (inv.sum() + 1e-8)

        for i, k in enumerate(current_kpis.keys()):
            # EMA smoothing
            self.kpi_weights[k] = 0.7 * self.kpi_weights[k] + 0.3 * inv[i].item()

    # ------------------------------
    # Weighted + GradDrop Loss
    # ------------------------------
    def compute_total_loss(self, task_losses):
        raw_losses = [task_losses["pose"], task_losses["gaze"], task_losses["drowsy"]]
        weights = torch.tensor([self.kpi_weights["pose"], self.kpi_weights["gaze"], self.kpi_weights["drowsy"]],
                               device=self.device)
        weighted_losses = [l * w for l, w in zip(raw_losses, weights)]
        return grad_drop(weighted_losses, weights)

    # ------------------------------
    # Optimizer
    # ------------------------------
    def configure_optimizers(self):
        return torch.optim.AdamW(self.parameters(),
                                 lr=self.hparams.optim.lr,
                                 weight_decay=self.hparams.optim.weight_decay)
