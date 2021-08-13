
from wfe.models.unet.unet_parts import *
from torch import nn, Tensor
from wfe.models.xblock.xblock import XBlockWFE

class Seco_Encoder_01(nn.Module):
    
    def __init__(self, chip_size, n_channels, num_classes=2, transition_fc_dim=128):
        super().__init__()
        self.chip_size = chip_size
        self.num_classes = num_classes
        self.inc = DoubleConv(n_channels, 64)
        self.down1 = Down(64, 128)
        self.down2 = Down(128, 256)
        self.down3 = Down(256, 512)
        self.down4 = Down(512, 16)
        self.transition_fc_dim = transition_fc_dim
        
        self.flat = nn.Flatten()
        
        # compute output shape from convolutions
        xs = chip_size
        for i in range(4):
            xs = xs//2
        
        self.fc1  = nn.Linear(16*xs**2, transition_fc_dim)
        self.fc2  = nn.Linear(transition_fc_dim, num_classes)

        # print (f"XX created encoder with {num_classes} classes, {n_channels} channels, {chip_size} chip_size" )

    def forward_features(self, x):
        assert x.shape[2]==x.shape[3]==self.chip_size, f"input shape must be {self.chip_size} x {self.chip_size}"
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)

        return x1, x2, x3, x4, x5

    def forward(self, x):      

        x1, x2, x3, x4, x5 = self.forward_features(x)

        x6 = self.flat(x5)
        x7 = self.fc1(x6)
        x8 = self.fc2(x7)
        
        return x8


class Seco_Encoder_XBlockWFE(nn.Module):
    def __init__(self, n_channels, chip_size, output_size = 2, transition_fc_dim = 128 ):
        super().__init__()

        self.n_channels = n_channels
        self.chip_size = chip_size
        self.output_size = output_size
        self.transition_fc_dim = transition_fc_dim

        self.xblock_config = dict(
            in_channels=self.n_channels,
            out_channels=64,
            bypass_channels=48,
            stem_channels=64,
            block_channels=[64, 64, 64, 64, 64],
            block_n_channels=32,
            pool=16,
            flatten=True,
        )

        self.xblock_encoder = XBlockWFE(**self.xblock_config)
        
        # asumes config above with 64 output channels
        # according to Wout,Hout in https://pytorch.org/docs/stable/generated/torch.nn.AvgPool2d.html
        self.xblock_output_size = int((self.chip_size - 16) / 16 + 1) ** 2 * 64
        self.fc1  = nn.Linear(self.xblock_output_size, self.transition_fc_dim)
        self.fc2  = nn.Linear(transition_fc_dim, output_size)

        
    def forward(self, x):
        
        x = self.xblock_encoder(x)
        x = self.fc1(x)
        x = self.fc2(x)
        
        return x


class UNet_With_SecoEncoder_01(nn.Module):
    def __init__(self, 
                 chip_size,n_channels, n_classes, 
                 transition_fc_dim = 128,
                 image_key = 'image',
                 mask_key = 'mask',
                 lr = 0.0001
                 ):

        super().__init__()

        assert n_classes>1, "must have 2 or more classes"

        self.hparams = {'lr': lr}

        self.n_channels = n_channels
        self.n_classes = n_classes
        self.bilinear = True
        self.transition_fc_dim = transition_fc_dim
        
        self.encoder = Seco_Encoder_01(chip_size   = chip_size, 
                                       n_channels  = n_channels, 
                                       num_classes = n_classes,
                                       transition_fc_dim = transition_fc_dim)        
        self.up1 = Up(528, 512 )
        self.up2 = Up(768, 256 )
        self.up3 = Up(384, 128)
        self.up4 = Up(192, 64)
        self.outc = OutConv(64, n_classes)

        self.image_key = image_key
        self.mask_key = mask_key

        self.loss = nn.CrossEntropyLoss()

    def forward(self, x):
        
        x1,x2,x3,x4,x5 = self.encoder.forward_features(x)
        
        xu1 = self.up1(x5, x4)
        xu2 = self.up2(xu1, x3)
        xu3 = self.up3(xu2, x2)
        xu4 = self.up4(xu3, x1)
        logits = self.outc(xu4)
        return nn.Softmax2d()(logits)
