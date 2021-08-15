from typing import Tuple
from typing import Union

import torch
import torch.nn.functional as F
from torch import nn
from torch import Tensor
from torch import optim
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.optim.lr_scheduler import ExponentialLR

from pytorch_lightning import LightningModule



class KroneckerTwin(nn.Module):

    def __init__(
        self,
        space_encoder: nn.Module,
        time_encoder: nn.Module,
    ):
        '''
        Args:
            space_encoder: backbone to encode an image.
            time_encoder: backbone to encode a time-series of one pixel.
        '''
        super().__init__()

        self.space_encoder = space_encoder
        self.time_encoder = time_encoder

    def encode_space(self, x: Tensor, dim: Union[int, Tuple[int]] = (2, 3, 4)) -> Tensor:
        '''
        Args:
            x: (..., C, H, W) tensor, with the spatial dimensions being last.
            dim: spatial dimensions.
        Returns:
            (..., d) embedding, with the spatial embedding dimensions being last.
        '''
        ndim = len(dim)
        othershape, shape = x.shape[:-ndim], x.shape[-ndim:]
        x = x.reshape(-1, *shape)  # non-spatial dims as batch-instances; (., C, H, W)
        s = self.space_encoder(x)  # spatial embedding; (., d)
        d = s.shape[-1]
        s = s.view(*othershape, d)  # (..., d)
        return s

    def encode_time(self, x: Tensor, dim: Union[int, Tuple[int]] = (-1,)) -> Tensor:
        '''
        Args:
            x: (..., T) tensor, with the temporal dimension being last.
            dim: temporal dimensions.
        Returns:
            (..., L) embedding, with the temporal embedding dimensions being last.
        '''
        ndim = len(dim)
        othershape, shape = x.shape[:-ndim], x.shape[-ndim:]
        x = x.view(-1, *shape)  # non-temporal dims as batch-instances; (., T)
        t = self.time_encoder(x)  # temporal embedding; (., L)
        L = t.shape[-1]
        t = t.view(*othershape, L)  # (..., L)
        return t

#     def forward(self, x: Tensor):
#         '''
#         Args:
#             x: (B, C, T, H, W) tensor.
#         Returns:
#             z1, z2: spatio-temporal encodings that differ by permuting the order
#             of spatial and temporal encoding operators.
#         '''
#         B, C, T, H, W = x.shape

#         ## f(x)
#         x1 = x.permute(0, 2, 1, 3, 4).clone()  # move band/spatial dims to the end; (B, T, C, H, W)
#         s = self.encode_space(x1)  # (B, T, d)

#         ## h(f(x))
#         s = s.permute(0, 2, 1)  # move temporal dim to the end; (B, d, T)
#         z1 = self.encode_time(s)  # spatio-temporal embedding; (B, d, L)
#         z1 = z1.permute(0, 2, 1)  # (B, L, d)

#         ## h(x)
#         x2 = x.permute(0, 1, 3, 4, 2).clone()  # move temporal dim to the end; (B, C, H, W, T)
#         t = self.encode_time(x2)  # (B, C, H, W, L)

#         ## f(h(x))
#         _h = (_h.view(B, C, H, W, L)
#               .permute(0, 4, 1, 2, 3)  # swap latent dim with bands-space; (B, L, C, H, W)
#               .reshape(B * L, C, H, W))  # latent dim as batch-instances; (BL, C, H, W)
#         z2 = f(_h)  # spatio-temporal embedding; (BL, d)
#         z2 = z2.view(B, L, d)

#         z1 = z1.reshape(B, L*d)
#         z2 = z2.reshape(B, L*d)

#         return z1, z2

    def forward(self, x: Tensor):
        '''
        Args:
            x: (B, C, T, H, W) tensor.
        Returns:
            z1, z2: spatio-temporal encodings that differ by permuting the order
            of spatial and temporal encoding.
        '''
        f = self.space_encoder
        h = self.time_encoder

        B, C, T, H, W = x.shape

        ## Branch h(f(x))

        x1 = (x.permute(0, 2, 1, 3, 4)  # swap channels with time; (B, T, C, H, W)
              .reshape(B * T, C, H, W))  # revisits as batch-instances; (BT, C, H, W)
        _f = f(x1)  # spatial embedding; (BT, d)

        d = _f.shape[-1]
        _f = (_f.view(B, T, d)
              .permute(0, 2, 1)  # swap latent dim with time; (B, d, T)
              .reshape(B * d, T))  # latent dim as batch-instances; (Bd, T)
        z1 = h(_f)  # spatio-temporal embedding; (Bd, L)
        L = z1.shape[-1]
        z1 = (z1.view(B, d, L)
              .permute(0, 2, 1))  # (B, L, d)

        ## Branch f(h(x))

        x2 = (x.permute(0, 1, 3, 4, 2)  # swap space with time; (B, C, H, W, T)
              .reshape(B * C * H * W, T))  # pixels as batch-instances; (BCHW, T)
        _h = h(x2)  # (BCHW, L)

        L = _h.shape[-1]
        _h = (_h.view(B, C, H, W, L)
              .permute(0, 4, 1, 2, 3)  # swap latent dim with bands-space; (B, L, C, H, W)
              .reshape(B * L, C, H, W))  # latent dim as batch-instances; (BL, C, H, W)
        z2 = f(_h)  # spatio-temporal embedding; (BL, d)
        z2 = z2.view(B, L, d)

        z1 = z1.reshape(B, L*d)
        z2 = z2.reshape(B, L*d)

        return z1, z2



class KroneckerTwinLightning(LightningModule):
    def __init__(
        self,
        space_encoder: nn.Module,
        time_encoder: nn.Module,
        *args,
        **kwargs,
    ):
        super().__init__()

        self.save_hyperparameters()
        self.kroneckertwin = KroneckerTwin(space_encoder, time_encoder)

    def forward(self, x):
        '''
        Args:
            x: (B, C, T, H, W) tensor.
        Returns:
            z1, z2: (B, L*d), spatio-temporal encodings that differ by
                permuting the order of spatial and temporal encoding.
        '''
        return self.kroneckertwin(x)

    def _step(self, batch, batch_idx: int, prefix: str):
        z1, z2 = self(batch['chip'])
        norm_z1, norm_z2 = z1.norm(dim=1).mean(), z2.norm(dim=1).mean()
        # Loss
        z1, z2 = F.normalize(z1, dim=1), F.normalize(z2, dim=1)
        dot_z1z2 = (z1 * z2).sum(dim=1)  # (B,)
        loss = -dot_z1z2.mean()
        # Other metrics
        rmse_z1z2 = ((z1 - z2)**2).mean(dim=1).sqrt().mean()
        std_z1, std_z2 = z1.std(dim=0).mean(), z2.std(dim=0).mean()
        log = {
            f'{prefix}/loss': loss,
            f'{prefix}/rmse_z1z2': rmse_z1z2,
            f'{prefix}/norm_z1': norm_z1,
            f'{prefix}/norm_z2': norm_z2,
            f'{prefix}/std_z1': std_z1,
            f'{prefix}/std_z2': std_z2,
        }
        return loss, log

    def training_step(self, batch, batch_idx):
        loss, log = self._step(batch, batch_idx, prefix='train')
        self.log_dict(log, on_step=True, on_epoch=False, prog_bar=False)
        return loss

    def validation_step(self, batch, batch_idx):
        loss, log = self._step(batch, batch_idx, prefix='val')
        self.log_dict(log, on_step=False, on_epoch=True, prog_bar=True)
        return loss

    def configure_optimizers(self):
        # self.hparams available because we called self.save_hyperparameters()
        params = self.kroneckertwin.parameters()

        #optimizer = torch.optim.Adam(params, lr=self.hparams.learning_rate)
        optimizer = optim.SGD(params, self.hparams.learning_rate,
                              momentum=self.hparams.momentum,
                              weight_decay=self.hparams.weight_decay,)

        #scheduler = ReduceLROnPlateau(optimizer, mode='min', verbose=True,
        #                              factor=self.hparams.learning_rate_decay,
        #                              patience=self.hparams.learning_rate_patience,)
        scheduler = CosineAnnealingWarmRestarts(optimizer, T_0=10)

        return {'optimizer': optimizer, 'lr_scheduler': scheduler, 'monitor': 'val/loss'}

#     @staticmethod
#     def add_model_specific_args(parent_parser):
#         parser = ArgumentParser(parents=[parent_parser], add_help=False)
#         parser.add_argument('--base_encoder', type=str, default='resnet18')
#         parser.add_argument('--num_workers', type=int, default=32)
#         parser.add_argument('--softmax_temperature', type=float, default=0.07)
#         parser.add_argument('--learning_rate', type=float, default=0.0001)  # 0.03
#         parser.add_argument('--learning_rate_decay', type=float, default=0.5)
#         parser.add_argument('--learning_rate_patience', type=int, default=5)
#         parser.add_argument('--momentum', type=float, default=0.9)
#         parser.add_argument('--weight_decay', type=float, default=1e-4)
#         parser.add_argument('--batch_size', type=int, default=256)
#         return parser


# # utils
# @torch.no_grad()
# def concat_all_gather(tensor):
#     """
#     Performs all_gather operation on the provided tensors.
#     *** Warning ***: torch.distributed.all_gather has no gradient.
#     """
#     tensors_gather = [
#         torch.ones_like(tensor) for _ in range(torch.distributed.get_world_size())
#     ]
#     torch.distributed.all_gather(tensors_gather, tensor, async_op=False)

#     output = torch.cat(tensors_gather, dim=0)
#     return output


# @torch.no_grad()
# def batch_shuffle_ddp(x):  # pragma: no-cover
#     """
#     Batch shuffle, for making use of BatchNorm.
#     *** Only support DistributedDataParallel (DDP) model. ***
#     """
#     # gather from all gpus
#     batch_size_this = x.shape[0]
#     x_gather = concat_all_gather(x)
#     batch_size_all = x_gather.shape[0]

#     num_gpus = batch_size_all // batch_size_this

#     # random shuffle index
#     idx_shuffle = torch.randperm(batch_size_all).cuda()

#     # broadcast to all gpus
#     torch.distributed.broadcast(idx_shuffle, src=0)

#     # index for restoring
#     idx_unshuffle = torch.argsort(idx_shuffle)

#     # shuffled index for this gpu
#     gpu_idx = torch.distributed.get_rank()
#     idx_this = idx_shuffle.view(num_gpus, -1)[gpu_idx]

#     return x_gather[idx_this], idx_unshuffle


# @torch.no_grad()
# def batch_unshuffle_ddp(x, idx_unshuffle):  # pragma: no-cover
#     """
#     Undo batch shuffle.
#     *** Only support DistributedDataParallel (DDP) model. ***
#     """
#     # gather from all gpus
#     batch_size_this = x.shape[0]
#     x_gather = concat_all_gather(x)
#     batch_size_all = x_gather.shape[0]

#     num_gpus = batch_size_all // batch_size_this

#     # restored index for this gpu
#     gpu_idx = torch.distributed.get_rank()
#     idx_this = idx_unshuffle.view(num_gpus, -1)[gpu_idx]

#     return x_gather[idx_this]