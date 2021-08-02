
from wfe.models.unet.unet_parts import *
from torch import nn, Tensor

class Seco_Encoder_01(nn.Module):
    
    def __init__(self, chip_size, n_channels, num_classes=2):
        super().__init__()
        self.chip_size = chip_size
        self.num_classes = num_classes
        self.inc = DoubleConv(n_channels, 64)
        self.down1 = Down(64, 128)
        self.down2 = Down(128, 256)
        self.down3 = Down(256, 512)
        self.down4 = Down(512, 16)
        
        self.flat = nn.Flatten()
        
        # compute output shape from convolutions
        xs = chip_size
        for i in range(4):
            xs = xs//2
        
        self.fc1  = nn.Linear(16*xs**2, 128)
        self.fc2  = nn.Linear(128, num_classes)

        # print (f"XX created encoder with {num_classes} classes, {n_channels} channels, {chip_size} chip_size" )

    def forward(self, x):      
        assert x.shape[2]==x.shape[3]==self.chip_size, f"input shape must be {self.chip_size} x {self.chip_size}"
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        
        x6 = self.flat(x5)
        x7 = self.fc1(x6)
        x8 = self.fc2(x7)
        
        return x8