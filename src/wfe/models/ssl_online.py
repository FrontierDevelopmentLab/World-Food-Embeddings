import torch
from wfe.datamodules.sentinel_datamodule import SentinelSupervisedDataModule
from pl_bolts.models.self_supervised.evaluator import SSLEvaluator
from pytorch_lightning import Callback
from sklearn.metrics import average_precision_score
from torch import nn
from tqdm import trange, tqdm



class SSLOnlineEvaluator(Callback):

    def __init__(
        self,
        datamodule,
        z_dim,
        max_epochs: int = 10,
        check_val_every_n_epoch: int = 1,
        only_device: str = None,
        cache_embeddings: bool = True,
        limit_train_batches: int = None,
        limit_val_batches: int = None,
    ) -> None:
        self.z_dim = z_dim
        self.max_epochs = max_epochs
        self.check_val_every_n_epoch = check_val_every_n_epoch
        self.datamodule = datamodule
        self.train_dataloader = self.datamodule.train_dataloader()
        self.val_dataloader = self.datamodule.val_dataloader()
        self.only_device = only_device  # only this device will run the inner-loop
        self.cache_embeddings = cache_embeddings
        self.train_cache = []
        self.val_cache = []
        self.limit_train_batches = limit_train_batches
        self.limit_val_batches = limit_val_batches

        self.criterion = nn.L1Loss()
        #self.metric = lambda output, target: average_precision_score(target, output, average='micro') * 100.0
        self.metric = lambda output, target: self.criterion(target, output)

    def _cache_fn(self, pl_module):
        def _cache_dataloader(dataloader, limit_batches, desc: str) -> list:
            f = pl_module.encoder_q
            cache = []
            iter_dl = iter(dataloader)
            for i, (x, _) in enumerate(tqdm(dataloader, desc=desc)):
                x = next(iter_dl)
                x = x.to(pl_module.device)
                with torch.no_grad():
                    z = f(x).detach()
                cache.append(z)
                if limit_batches is not None and i + 1 == limit_batches:
                    break
            return cache
        self.train_cache = _cache_dataloader(self.train_dataloader,
                                             limit_batches=self.limit_train_batches,
                                             desc=f'Caching train embeddings...')
        self.val_cache = _cache_dataloader(self.val_dataloader,
                                           limit_batches=self.limit_val_batches,
                                           desc=f'Caching val embeddings...')

    def on_pretrain_routine_start(self, trainer, pl_module):

        if self.only_device is None or pl_module.device == torch.device(self.only_device):

            self.linear_probe = SSLEvaluator(
                n_input=self.z_dim,
                n_classes=1,  # self.datamodule.num_classes,
                n_hidden=None,
            ).to(pl_module.device)
            self.optimizer = torch.optim.Adam(self.linear_probe.parameters(), lr=1e-3)

    def on_epoch_end(self, trainer, pl_module):

        if self.only_device is None or pl_module.device == torch.device(self.only_device):

            if (trainer.current_epoch + 1) % self.check_val_every_n_epoch != 0:
                return

            f = pl_module.encoder_q

            if self.cache_embeddings:
                self._cache_fn(pl_module)  # cache train and val embeddings
                print(len(self.train_cache))
                print(len(self.val_cache))

            self.linear_probe.train()
            loss = 0

            for _ in trange(self.max_epochs, unit=" epochs"):
                for i, (x, y) in enumerate(tqdm(self.train_dataloader, desc=f'{loss:.3f}')):

                    y = y.to(pl_module.device)

                    if self.cache_embeddings:
                        z = self.train_cache[i]
                    else:
                        x = x.to(pl_module.device)
                        with torch.no_grad():
                            z = f(x)
                        z = z.detach()

                    preds = self.linear_probe(z)
                    loss = self.criterion(preds, y)

                    loss.backward()
                    self.optimizer.step()
                    self.optimizer.zero_grad()

            self.linear_probe.eval()
            metrics_per_batch = []
            for i, (x, y) in enumerate(self.val_dataloader):

                if self.cache_embeddings:
                    z = self.val_cache[i]
                else:
                    x = x.to(pl_module.device)
                    with torch.no_grad():
                        z = f(x)
                    z = z.detach()

                preds = self.linear_probe(z).detach().cpu()
                #preds = torch.sigmoid(logits).detach().cpu()
                batch_metric = self.metric(preds, y)
                metrics_per_batch.append(batch_metric)

            total_metric = torch.mean(torch.tensor(metrics_per_batch))

            metrics = {
                'val/online_metric': total_metric,
            }
            trainer.logger_connector.log_metrics(metrics, {})
            trainer.logger_connector.add_progress_bar_metrics(metrics)
