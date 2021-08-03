import torch
from wfe.datamodules.sentinel_datamodule import SentinelSupervisedDataModule
from pl_bolts.models.self_supervised.evaluator import SSLEvaluator
from pytorch_lightning import Callback
from sklearn.metrics import average_precision_score
from torch import nn
from tqdm import trange, tqdm



class SSLOnlineEvaluator(Callback):

    def __init__(self, datamodule, z_dim, max_epochs=10, check_val_every_n_epoch=1):
        self.z_dim = z_dim
        self.max_epochs = max_epochs
        self.check_val_every_n_epoch = check_val_every_n_epoch
        self.datamodule = datamodule

        self.criterion = nn.L1Loss()
        #self.metric = lambda output, target: average_precision_score(target, output, average='micro') * 100.0
        self.metric = lambda output, target: self.criterion(target, output)

    def on_pretrain_routine_start(self, trainer, pl_module):
        self.linear_probe = SSLEvaluator(
            n_input=self.z_dim,
            n_classes=1,  # self.datamodule.num_classes,
            n_hidden=None,
        ).to(pl_module.device)

        self.optimizer = torch.optim.Adam(self.linear_probe.parameters(), lr=1e-3)

    def on_epoch_end(self, trainer, pl_module):
        if (trainer.current_epoch + 1) % self.check_val_every_n_epoch != 0:
            return

        encoder = pl_module.encoder_q

        self.linear_probe.train()
        #for _ in range(self.max_epochs):
        loss = 0
        for _ in trange(self.max_epochs, unit="epochs"):
            #for inputs, targets in self.datamodule.train_dataloader():
            for inputs, targets in tqdm(self.datamodule.train_dataloader(), desc=f'{loss:.3f}'):
                inputs = inputs.to(pl_module.device)
                targets = targets.to(pl_module.device)

                with torch.no_grad():
                    representations = encoder(inputs)
                representations = representations.detach()

                preds = self.linear_probe(representations)
                loss = self.criterion(preds, targets)

                loss.backward()
                self.optimizer.step()
                self.optimizer.zero_grad()

        self.linear_probe.eval()
        metrics_per_batch = []
        for inputs, targets in self.datamodule.val_dataloader():
            inputs = inputs.to(pl_module.device)

            with torch.no_grad():
                representations = encoder(inputs)
            representations = representations.detach()

            preds = self.linear_probe(representations).detach().cpu()
            #preds = torch.sigmoid(logits).detach().cpu()
            batch_metric = self.metric(preds, targets)
            metrics_per_batch.append(batch_metric)
        total_metric = torch.mean(torch.tensor(metrics_per_batch))

        metrics = {'online_val_acc': total_metric}
        trainer.logger_connector.log_metrics(metrics, {})
        trainer.logger_connector.add_progress_bar_metrics(metrics)
