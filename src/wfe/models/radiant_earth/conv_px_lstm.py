import torch
from torch import nn

from wfe.models.xblock.xblock import XBlockWFE

import GPUtil



class ConvPxLSTM(nn.Module):
    
    """
    A model that does some 1:1 convolution, then pixel-wise LSTM, and then some final convolution.
    """

    def __init__(self, params):
        super().__init__()
        
        self.params = params
        
        """
        self.encodings = torch.nn.Parameter(
            torch.zeros(
                params['batch_size'],
                params['timestep'],
                params['encoder']['out_channels'],
                params['pixel_dim'],
                params['pixel_dim'],
                dtype=torch.float32
            ),
            requires_grad=False
        )"""
        
        # convolutional encoder
        self.conv_encoder = XBlockWFE(**params['encoder'])
        
        self.rnn = nn.LSTM(input_size=params['encoder']['out_channels'],**params['LSTM'])
        
        self.conv_header = nn.Sequential(
            nn.Conv2d(params['LSTM']['hidden_size'], params['header']['hidden_dim'], padding=1, kernel_size=3),
            nn.Conv2d(params['header']['hidden_dim'], params['header']['out_dim'], padding=0, kernel_size=1)
        )
        
        if params['activation'] == 'sigmoid':
            self.activation = nn.functional.sigmoid
        elif params['activation']=='softmax':
            self.activation = nn.functional.softmax
        else:
            self.activation=None

    def forward(self, x):
        
        encodings = torch.stack(
            [self.conv_encoder(x[:,t,...]) for t in range(x.shape[1])],
            dim=1
        )
        # encodings: B, T, C, X, Y
        
        encodings = encodings.permute(0,3,4,1,2)
        
        # encodings: B, X, Y, T, C
        encodings = torch.reshape(encodings, (-1, encodings.shape[-2], encodings.shape[-1])) 
        # encodings: batch*X*Y, L, H
        
        
        _, (h_n, c_n) = self.rnn(encodings) # or do we want the activations???
        
        # revert to 2D... get top layer first
        h_n = h_n[self.params['LSTM']['num_layers']-1,...]
        
        h_n = torch.reshape(
            h_n, 
            (
                self.params['batch_size'], 
                self.params['pixel_dim'], 
                self.params['pixel_dim'], 
                self.params['LSTM']['hidden_size']
            )
        )
        
        # h_n: B,X,Y,C
        h_n = h_n.permute(0,3,1,2)

        
        logits = self.conv_header(h_n)
        
        
        if self.activation is not None:
            logits = self.activation(logits, dim=1)
            
        return logits

    
if __name__=="__main__":
    params = dict(
        encoder=dict(
            in_channels = 12,
            out_channels = 64,
            bypass_channels = 32,
            stem_channels = 32,
            block_channels = [32],
            block_n_channels = 64,
            pool=None,
            flatten=False
        ),
        LSTM = dict(
            hidden_size=32, 
            num_layers = 2, 
            dropout=0.5, 
            batch_first=True
        ),
        header= dict(
            hidden_dim=32,
            out_dim=8,
        ),
        activation='softmax'
    )
    
    model = ConvPxLSTM(params)
    
    test_batch = torch.rand(16,6,12,32,32)
    
    Y_hat = model(test_batch)