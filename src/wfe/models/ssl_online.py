from collections import OrderedDict
from typing import Iterator
from typing import List
from typing import Optional
from typing import Tuple
from tqdm import tqdm
from tqdm import trange
import torch
from torch import nn
from torch import Tensor
from torch.utils.data import DataLoader

import pytorch_lightning as pl
from pytorch_lightning import Callback
from pl_bolts.models.self_supervised.evaluator import SSLEvaluator
#from sklearn.metrics import average_precision_score


class SSLOnlineEvaluator(pl.Callback):

    def __init__(
        self,
        datamodule: pl.LightningDataModule,
        z_dim: int,
        batch_size: int = 1,
        num_workers: int = 0,
        max_epochs: int = 10,
        check_val_every_n_epoch: int = 1,
        only_device: Optional[str] = None,
        cache_embeddings: bool = True,
        limit_train_batches: Optional[int] = None,
        limit_val_batches: Optional[int] = None,
    ) -> None:

        self.z_dim = z_dim
        self.max_epochs = max_epochs
        self.check_val_every_n_epoch = check_val_every_n_epoch
        self.datamodule = datamodule
        self.train_dataloader = self.datamodule.train_dataloader(batch_size=batch_size, num_workers=num_workers, shuffle=True)
        self.val_dataloader = self.datamodule.val_dataloader(batch_size=batch_size, num_workers=num_workers, shuffle=False)
        self.only_device = only_device  # only this device will run the inner-loop
        self.cache_embeddings = cache_embeddings
        self.train_cache: List = []
        self.val_cache: List = []
        self.limit_train_batches = limit_train_batches
        self.limit_val_batches = limit_val_batches

        self.criterion = nn.L1Loss()
        self.metric = self.criterion
        #self.metric = lambda output, target: average_precision_score(target, output, average='micro') * 100.0


    def process_batch(self, batch: dict, pl_module: pl.LightningModule) -> Tuple[Tensor, Tensor]:
        ''' Encodes chips and moves embeddings and label to device. '''
        x = batch['chip'].to(pl_module.device)
        y = batch['label'][:, None].to(pl_module.device)
        with torch.no_grad():
            z = pl_module.encoder_q(x).detach()
        return (z, y)


    def cache_func(self, pl_module: pl.LightningModule) -> None:
        ''' Caches data from the train and validation dataloaders. '''

        def _cache_dataloader(dataloader: DataLoader, limit_batches: Optional[int], desc: str) -> List[Tensor]:
            cache = OrderedDict()  # order of insertion matters
            for i, batch in enumerate(tqdm(dataloader, desc=desc, total=limit_batches)):
                cache[i] = self.process_batch(batch, pl_module)
                if limit_batches is not None and i + 1 == limit_batches:
                    break
            return cache

        self.train_cache = _cache_dataloader(dataloader=self.train_dataloader,
                                             limit_batches=self.limit_train_batches,
                                             desc=f'Caching train embeddings...')
        self.val_cache = _cache_dataloader(dataloader=self.val_dataloader,
                                           limit_batches=self.limit_val_batches,
                                           desc=f'Caching val embeddings...')


    def on_pretrain_routine_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        if self.only_device is None or pl_module.device == torch.device(self.only_device):
            self.linear_probe = SSLEvaluator(n_input=self.z_dim,
                                             n_classes=1,  # self.datamodule.num_classes,
                                             n_hidden=None).to(pl_module.device)
            #self.optimizer = torch.optim.Adam(self.linear_probe.parameters(), lr=1e-3)
            self.optimizer = torch.optim.SGD(self.linear_probe.parameters(), lr=1e-3, momentum=0.9, weight_decay=1e-4)


    def on_epoch_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:

        if (self.only_device is not None) and (pl_module.device != torch.device(self.only_device)):
            return

        if (trainer.current_epoch + 1) % self.check_val_every_n_epoch != 0:
            return

#         def _get_processed_batch(
#             index: int,
#             cache: OrderedDict,
#             batch: dict,
#         ) -> Tuple[Tensor, Tensor]:
#             ''' Get processed batch (encoded chip, and its label), from cache if it exists. '''
#             if self.cache_embeddings and (i in cache):
#                 return cache[i]
#             else:
#                 return process_batch(batch, pl_module)

        def _yield_processed_batch(
            dataloader: DataLoader,
            cache: OrderedDict,
        ) -> Tuple[Tensor, Tensor]:
            ''' Yields processed batch (encoded chip, and its label), from cache if it exists. '''
            iter_dl = iter(dataloader)
            iter_cache = iter(cache.values())
            while True:
                if self.cache_embeddings:
                    z, y = next(iter_cache)
                else:
                    batch = next(iter_dataloader)
                    z, y = self.process_batch(batch, pl_module)
                yield z, y

        def _epoch(dataloader: DataLoader, limit_batches: int, cache: dict, train: bool) -> None:
            ''' Runs a train or validation epoch of the online evaluator. '''

            loss = 0
            metrics = []

            #for i, batch in enumerate(tqdm(dataloader, desc=f'{loss:.3f}', total=limit_batches)):
            max_batches = len(dataloader) // dataloader.batch_size
            for i in tqdm(range(limit_batches or max_batches)):
                if (limit_batches is not None) and (i == limit_balimit_batches or tches):
                    break
                #z, y = _get_processed_batch(i, cache, batch)
                z, y = next(_yield_processed_batch(dataloader, cache))
                logits = self.linear_probe(z)
                y_hat = torch.sigmoid(logits)

                loss = self.criterion(y_hat, y)
                metrics.append(self.metric(y_hat, y))
                print(f'loss={loss:.2f}')

                if train:
                    loss.backward()
                    self.optimizer.step()
                    self.optimizer.zero_grad()

            metric = torch.tensor(metrics).mean()
            logged_metrics = {('train' if train else 'val') +'/online_metric': metric,}
            trainer.logger_connector.log_metrics(logged_metrics, {})
            trainer.logger_connector.add_progress_bar_metrics(logged_metrics)

        if self.cache_embeddings:
            self.cache_func(pl_module)  # cache the train and val embeddings

        self.linear_probe.train()
        for _ in trange(self.max_epochs, unit=" epochs"):
            _epoch(dataloader=self.train_dataloader,
                   limit_batches=self.limit_train_batches,
                   cache=self.train_cache,
                   train=True)

        self.linear_probe.eval()
        _epoch(dataloader=self.val_dataloader,
               limit_batches=self.limit_val_batches,
               cache=self.val_cache,
               train=False)
