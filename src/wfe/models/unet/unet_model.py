""" 
Full assembly of the parts to form the complete network 
from https://github.com/milesial/Pytorch-UNet
"""

import torch.nn.functional as F
import logging
import torch
import os
from tqdm import tqdm
from .unet_parts import *
from torch import Tensor
from .dice_loss import dice_coeff
from torch.utils.tensorboard import SummaryWriter
from torch import optim

class UNet(nn.Module):
    def __init__(self, 
                 n_channels, n_classes, 
                 bilinear=True, 
                 dir_checkpoint = 'unet_checkpoints/',
                 image_key = 'image',
                 mask_key = 'mask',
                 lr = 0.0001
                 ):

        super(UNet, self).__init__()

        assert n_classes>1, "must have 2 or more classes"

        self.hparams = {'lr': lr}

        self.n_channels = n_channels
        self.n_classes = n_classes
        self.bilinear = bilinear

        self.inc = DoubleConv(n_channels, 64)
        self.down1 = Down(64, 128)
        self.down2 = Down(128, 256)
        self.down3 = Down(256, 512)
        factor = 2 if bilinear else 1
        self.down4 = Down(512, 1024 // factor)
        self.up1 = Up(1024, 512 // factor, bilinear)
        self.up2 = Up(512, 256 // factor, bilinear)
        self.up3 = Up(256, 128 // factor, bilinear)
        self.up4 = Up(128, 64, bilinear)
        self.outc = OutConv(64, n_classes)
        self.dir_checkpoint = dir_checkpoint

        self.image_key = image_key
        self.mask_key = mask_key

        self.loss = nn.CrossEntropyLoss()

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        logits = self.outc(x)
        return nn.Softmax2d()(logits)

    ## legacy ----

    def configure_optimizers(self) -> dict:
        # self.hparams available because we called self.save_hyperparameters()

        optimizer = optim.RMSprop(self.parameters(), lr=self.hparams['lr'], weight_decay=1e-8, momentum=0.9)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min' if self.n_classes > 1 else 'max', patience=2)

        return {"optimizer": optimizer, "lr_scheduler": scheduler, "monitor": "val/loss"}



    def training_step(self, batch: tuple, batch_idx: int) -> Tensor:

        imgs = batch[self.image_key]
        true_masks = batch[self.mask_key]
        assert imgs.shape[1] == self.n_channels, \
            f'Network has been defined with {neselft.n_channels} input channels, ' \
            f'but loaded images have {self.shape[1]} channels. Please check that ' \
            'the images are loaded correctly.'

        imgs       = imgs.type(torch.float32)
        true_masks = true_masks.type(torch.long)

        if len(true_masks.shape)==4:
            assert true_masks.shape[1] == 1, "4D masks must have only one channel"
            true_masks = true_masks[:,0,:,:]

        masks_pred = self(imgs)
        loss = self.loss(masks_pred, true_masks)
        return {'loss': loss}

    def validation_step(self, batch: tuple, batch_idx: int) -> Tensor:
        return self.training_step(batch, batch_idx)


    def train_net(self,
                train_loader,
                val_loader,
                epochs=5,
                lr=0.001,
                save_cp=True):

        batch_size = train_loader.batch_size
        n_train = len(train_loader)*batch_size
        writer = SummaryWriter(comment=f'LR_{lr}_BS_{batch_size}')
        global_step = 0

        logging.info(f'''Starting training:
            Epochs:              {epochs}
            Batch size:          {batch_size}
            Learning rate:       {lr}
            Training batches:    {len(train_loader)}
            Validation bataches: {len(val_loader)}
            Checkpoints:         {save_cp}
        ''')

        optimizers = self.configure_optimizers()
        optimizer = optimizers['optimizer']
        scheduler = optimizers['lr_scheduler']

        loss_fn = nn.CrossEntropyLoss()
        self.loss_hist = []
        for epoch in range(epochs):
            self.train()

            epoch_loss = 0
            with tqdm(total=n_train, desc=f'Epoch {epoch + 1}/{epochs}', unit='img') as pbar:
                for batch_idx, batch in enumerate(train_loader):

                    ts = self.training_step(batch, batch_idx)
                    loss = ts['loss']

                    epoch_loss += loss.item()
                    writer.add_scalar('Loss/train', loss.item(), global_step)

                    pbar.set_postfix(**{'loss (batch)': loss.item()})
                    self.loss_hist.append(loss)
                    optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_value_(self.parameters(), 0.1)
                    optimizer.step()

                    pbar.update(len(batch[self.image_key]))
                    global_step += 1


            # log validation after each epoch
            for tag, value in self.named_parameters():
                tag = tag.replace('.', '/')
                writer.add_histogram('weights/' + tag, value.data.cpu().numpy(), global_step)
                writer.add_histogram('grads/' + tag, value.grad.data.cpu().numpy(), global_step)
            val_loss = self.eval_net(val_loader)
            scheduler.step(val_loss)
            writer.add_scalar('learning_rate', optimizer.param_groups[0]['lr'], global_step)

            logging.info('Validation cross entropy: {}'.format(val_loss))
            writer.add_scalar('Loss/test', val_loss, global_step)
            writer.add_images('images', imgs, global_step)
            # image with mask
            writer.add_images('masks/true', batch[self.mask_key], global_step)                
            # image class with highest prob
            writer.add_images('masks/pred', masks_pred.argmax(axis=1)[:,None,:,:], global_step)    
                        
            if save_cp:
                try:
                    os.mkdir(self.dir_checkpoint)
                    logging.info('Created checkpoint directory '+self.dir_checkpoint)
                except OSError:
                    pass
                torch.save(self.state_dict(),
                        self.dir_checkpoint + f'CP_epoch{epoch + 1}.pth')
                logging.info(f'Checkpoint {epoch + 1} saved !')

        writer.close()



    def eval_net(self, loader):
        """Evaluation without the densecrf with the dice coefficient"""
        self.eval()
        mask_type = torch.float32 if self.n_classes == 1 else torch.long
        n_val = len(loader)  # the number of batch
        tot = 0
        loss_fn = nn.CrossEntropyLoss()

        with tqdm(total=n_val, desc='Validation round', unit='batch', leave=False) as pbar:
            for batch in loader:
                imgs, true_masks = batch[self.image_key], batch[self.mask_key]

                imgs       = imgs.type(torch.float32)
                true_masks = true_masks.type(torch.long)

                if len(true_masks.shape)==4:
                    assert true_masks.shape[1] == 1, "4D masks must have only one channel"
                    true_masks = true_masks[:,0,:,:]

                with torch.no_grad():
                    masks_pred = self(imgs)

                loss = loss_fn(masks_pred, true_masks)

                tot += loss

                pbar.update()

        self.train()
        return tot / n_val