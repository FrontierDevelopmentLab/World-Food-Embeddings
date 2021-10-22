from torch import nn
import numpy as np
from loguru import logger
import torch
from progressbar import progressbar as pbar
from wfe.utils import cross_entropy
import pandas as pd
import matplotlib.pyplot as plt
T = torch.Tensor
N = lambda x: x.cpu().detach().numpy()

class MLPBase(nn.Module):

    def __init__(self, learning_rate = 0.001, L2coef = 0.0005):
        super().__init__()

        self.softmax = nn.Softmax(dim=1)
        self.learning_rate = learning_rate
        self.L2coef = L2coef
        self.optim = None

    def optimizer(self):
        if self.optim is None:
            self.optim = torch.optim.AdamW(self.parameters(), lr=self.learning_rate, weight_decay=0.001)

        return self.optim

    def predict_proba(self, x):
        if type(x)!=T:
            device = self.device()
            x = T(x).to(device)

        return self.softmax(self.forward(x))

    def forward(self, x):
        raise NotImplementedError

    def device(self):
        return list(self.parameters())[0].device

    def compute_loss(self, x, y):
        loss = self.loss_fn(self.forward(x), y)
        loss += self.L2coef * torch.stack([(i).abs().sum() for i in self.fc.parameters()]).mean()
        return loss        

    def fit(self, x, y, valx=None, valy=None, batch_size=50, epochs=10, shuffle=True, use_pbar=False, verbose=0):

        optim = self.optimizer()

        if type(x)!=T:
            device = self.device()
            x = T(x).to(device)
            y = T(y).to(device).long()

        if valx is not None and type(valx)!=T:
            device = self.device()
            valx = T(valx).to(device)
            valy = T(valy).to(device).long()

        ipbar = pbar if use_pbar else lambda x: x


        self.tloss = []
        self.vloss = []
        step = 1
        for epoch in range(epochs):
            if verbose>0:
                print (f"epoch {epoch+1:3d}",end=" ", flush=True)

            if shuffle:
                idxs = np.array_split(np.random.permutation(len(x)),len(x)//batch_size)
            else:
                idxs = np.array_split(range(len(x)),len(x)//batch_size)

            for i in ipbar(range(len(idxs))):
                idx = T(idxs[i]).long()
                bx, by = x[idx], y[idx]

                optim.zero_grad()
                loss = self.compute_loss(bx, by)
                loss.backward()
                optim.step()
                self.tloss.append([epoch, step, N(loss)])
                step += 1

            logs = f"loss {np.mean([i[-1] for i in self.tloss[-len(x)//batch_size:]]):.5f} "\
                    +f" params sum {N(torch.stack([i.abs().sum() for i in self.parameters()]).sum()):.6f} "

            if verbose>1:
                logs += "grads "+" ".join([f"{(N(torch.abs(i.grad).mean())):.5f}" for i in self.parameters()])

            if valx is not None and valy is not None:
                with torch.no_grad():
                    val_loss = self.compute_loss(valx, valy)
                self.vloss.append([epoch, step, N(val_loss)])
                logs  += f" val_loss {val_loss:.5f}"

            if verbose>0:
                print (logs)

        self.tloss = np.r_[self.tloss]
        self.vloss = np.r_[self.vloss]

    def plot_losses(self):
        vloss = pd.DataFrame(self.vloss, columns=['epoch', 'step', 'loss'])
        tloss = pd.DataFrame(self.tloss, columns=['epoch', 'step', 'loss']).rolling(100).mean()
        plt.plot(vloss.step, vloss.loss, label="val")
        plt.plot(tloss.step, tloss.loss, label="train")
        plt.legend();
        plt.ylim(0.9,1.5)
        plt.grid()

class MLP_Field_Aggregation_GPUBuffer_Base(MLPBase):

    def __repr__(self):
        return f"input {self.input_features}, hidden {self.hidden_layer_sizes}, " +\
               f"nclasses {self.num_classes}, " +\
               f"lr {self.learning_rate}, L2 {self.L2coef}, "+\
               f"device {self.device()}"  

    def __init__(self, input_features, num_classes, hidden_layer_sizes,
                 *args, **kwargs):
        super().__init__(*args, **kwargs)

        self.input_features = input_features
        self.num_classes = num_classes
        self.hidden_layer_sizes = hidden_layer_sizes


        #self.lagg = nn.ModuleList([
        #                nn.Linear(input_features, input_features//2),
        #                nn.Linear(input_features//2, input_features//2),
        #                nn.Linear(input_features//2, input_features//4),
        #                nn.Linear(input_features//2, input_features//2),
        #                nn.Linear(input_features//2, input_features)
        #            ]
        #            )



        self.fc = [nn.Linear(input_features, hidden_layer_sizes[0])] + \
                  [nn.Linear(hidden_layer_sizes[i], hidden_layer_sizes[i+1]) \
                   for i in range(len(hidden_layer_sizes)-1)] + \
                  [nn.Linear(hidden_layer_sizes[-1], num_classes)]

        self.fc = nn.ModuleList(self.fc)



        self.act = nn.ReLU()
        
        self.loss_fn = nn.CrossEntropyLoss()
            
    def forward(self, x):
        for f in self.fc[:-1]:
            x = self.act(f(x))        
        logits = self.fc[-1](x)
        return logits

    def aggregate_group(self, x):
        #for f in self.lagg:
        #    x = f(x)
        #    x = self.act(x)
        r = x.mean(axis=0)
        return r
        
    def step(self, X,y,groups):
        with torch.no_grad():        
            group_ids = torch.unique(groups)
            tX, ty = [], []

            for group_id in group_ids:
                gidxs = torch.nonzero(groups == group_id).flatten()

                # aggregate
                gX = self.aggregate_group(X[gidxs])
            
                # store
                tX.append(gX.flatten())
                ty.append(y[gidxs][0])

            tX = torch.stack(tX)
            ty = torch.stack(ty)

        loss = self.compute_loss(tX, ty-1)     
        return loss

    def fit(self, bs_tr, bs_val=None, epochs=10):
        step = 1
        self.h_train, self.h_val = [], []
        optim = self.optimizer()
        for epoch in range(epochs):

            for bX, by, bg in pbar(bs_tr):
                
                optim.zero_grad()    
                loss = self.step(bX, by, bg)      
                loss.backward()
                optim.step()
                
                step += 1
                self.h_train.append({'step':step, 'loss':loss})

            with torch.no_grad():
                val_loss = np.mean([float(self.step(vbX, vby, vbg).detach().cpu().numpy()) for vbX, vby, vbg in pbar(bs_val)])
                self.h_val.append({'step': step, 'loss': val_loss})

            print (f"epoch {epoch:3d} loss {loss:.5f} val_loss {val_loss:.5f}", flush=True)
            

class MLPonFieldsAggregation(MLPBase):

    def __repr__(self):
        return f"input {self.input_features}, hidden {self.hidden_layer_sizes}, " +\
               f"nclasses {self.num_classes}, " +\
               f"lr {self.learning_rate}, L2 {self.L2coef}, "+\
               f"device {self.device()}"  

    def __init__(self, input_features, num_classes, hidden_layer_sizes,
                batch_normalization = True,
                 *args, **kwargs):
        super().__init__(*args, **kwargs)

        self.input_features = input_features
        self.num_classes = num_classes
        self.hidden_layer_sizes = hidden_layer_sizes
        self.batch_normalization = batch_normalization

        self.fc = [nn.Linear(input_features, hidden_layer_sizes[0])] + \
                  [nn.Linear(hidden_layer_sizes[i], hidden_layer_sizes[i+1]) \
                   for i in range(len(hidden_layer_sizes)-1)] + \
                  [nn.Linear(hidden_layer_sizes[-1], num_classes)]

        self.fc = nn.ModuleList(self.fc)

        if batch_normalization:
            self.bn = nn.ModuleList([nn.BatchNorm1d(i.out_features) for i in self.fc[:-1]])
        else:
            self.bn = [lambda x: x]*(len(self.fc)-1)

        self.act = nn.ReLU()
        
        self.loss_fn = nn.CrossEntropyLoss()
            
    def forward(self, x):
        for f,b in zip(self.fc[:-1], self.bn):
            x = self.act(b(f(x)))

        logits = self.fc[-1](x)
        return logits
    
class MLPLatlonOnFieldsAggregation(MLPonFieldsAggregation):

    def compute_loss(self, x, y):
        loss = self.loss_fn(self.forward(x), y)
        loss += self.L2coef * torch.stack([(i).abs().sum() for i in self.fc.parameters()]).mean()
        return loss   

class PixelConvolutionsClassifier(MLPBase):
    
    def __init__(self, h=16, w=12, *args, **kwargs):
        super().__init__( *args, **kwargs)
                
        n_channels = 1
        
        p1_channels = 16
        p1_kernel = 5
        p1_nlayers = 3

        p2_channels = 10
        p2_kernel  = 3
        p2_nlayers  = 2

        fc_layer_size = 256
        fc_nlayers = 2
                
        num_classes = 9
            
        self.activation = nn.ReLU()
        self.activation = nn.LeakyReLU()
        self.flat = nn.Flatten()
        
        self.p1 = nn.ModuleList([nn.Conv2d(in_channels=(n_channels if i==0 else p1_channels), 
                                      out_channels=p1_channels, 
                                      kernel_size=p1_kernel, 
                                      padding=p1_kernel//2) \
                            for i in range(p1_nlayers)] )

        self.p2 = nn.ModuleList([nn.Conv2d(in_channels=(p1_channels if i==0 else p2_channels), 
                                      out_channels=p2_channels, 
                                      kernel_size=p2_kernel, 
                                      padding = p1_kernel//2,
                                      stride=2) \
                            for i in range(p2_nlayers)] )

        # forward some sample to obtain the shape of the output of the conv layers
        x = torch.rand((10,n_channels, h, w))
        coutput_shape = self.forward_convs(T(x)).shape
        input_features = np.product(coutput_shape[1:])

        self.fc = nn.ModuleList([nn.Linear(in_features = input_features if i==0 else fc_layer_size, out_features=fc_layer_size ) \
                            for i in range(fc_nlayers)])
        
        self.fc_out = nn.Linear(fc_layer_size, num_classes)

        self.optim = torch.optim.AdamW(self.parameters(), lr=self.learning_rate, weight_decay=0.001)
        self.loss_fn = nn.CrossEntropyLoss()        
        
    def forward_convs(self, x):
        
        for p in self.p1:
            x = self.activation(p(x))

        for p in self.p2:
            x = self.activation(p(x))
        
        return x
    
    def forward(self, x):
        x = self.forward_convs(x)
        x = self.flat(x)

        for f in self.fc:
            x = self.activation(f(x))
        logits = self.fc_out(x)
        return logits