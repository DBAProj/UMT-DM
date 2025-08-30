import hydra
from omegaconf import DictConfig, OmegaConf
import pytorch_lightning as pl
from pytorch_lightning.loggers import MLFlowLogger
import mlflow

from dataloader import get_dataloaders
from lightning_module import MultiTaskLightningModule


@hydra.main(config_path=".", config_name="hyperparams", version_base="1.3")
def main(cfg: DictConfig):
    print(OmegaConf.to_yaml(cfg))

    # MLflow autologging
    mlflow.pytorch.autolog(log_models=True)

    # Data
    train_loader, val_loader, test_loader = get_dataloaders(cfg)

    # Model
    model = MultiTaskLightningModule(cfg)

    # Logger
    mlf_logger = MLFlowLogger(experiment_name=cfg.logging.experiment_name,
                              run_name=cfg.logging.run_name)

    # Trainer
    trainer = pl.Trainer(
        max_epochs=cfg.train.max_epochs,
        accelerator="gpu" if cfg.train.gpus > 0 else "cpu",
        devices=cfg.train.gpus if cfg.train.gpus > 0 else None,
        precision=cfg.train.precision,
        logger=mlf_logger,
        log_every_n_steps=cfg.logging.log_every_n_steps,
        check_val_every_n_epoch=1
    )

    # Train
    trainer.fit(model, train_loader, val_loader)

    # Test
    trainer.test(model, test_loader)


if __name__ == "__main__":
    main()
