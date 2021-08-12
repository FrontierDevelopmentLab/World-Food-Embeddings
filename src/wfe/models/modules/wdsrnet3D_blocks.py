import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import Parameter


class WeightNorm(nn.Module):
    append_g = '_g'
    append_v = '_v'

    def __init__(self, module, weights=['weight']):
        super().__init__()
        self.module = module
        self.weights = weights
        self._reset()

    def _reset(self):
        for name_w in self.weights:
            w = getattr(self.module, name_w)

            # construct g,v such that w = g/||v|| * v
            g = torch.norm(w)
            v = w/g.expand_as(w)
            g = Parameter(g.data)
            v = Parameter(v.data)
            name_g = name_w + self.append_g
            name_v = name_w + self.append_v

            # remove w from parameter list
            del self.module._parameters[name_w]

            # add g and v as new parameters
            self.module.register_parameter(name_g, g)
            self.module.register_parameter(name_v, v)

    def _setweights(self):
        for name_w in self.weights:
            name_g = name_w + self.append_g
            name_v = name_w + self.append_v
            g = getattr(self.module, name_g)
            v = getattr(self.module, name_v)
            w = v*(g/torch.norm(v)).expand_as(v)
            setattr(self.module, name_w, w)

    def forward(self, *args):
        self._setweights()
        return self.module.forward(*args)


def conv3d_weightnorm(in_channels, out_channels, kernel_size, padding=(1, 1, 1), **kwargs):
    return WeightNorm(
        nn.Conv3d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            padding=padding,
            **kwargs,
        ),
    )


def conv2d_weightnorm(in_channels, out_channels, kernel_size, padding=(1, 1), **kwargs):
    return WeightNorm(
        nn.Conv2d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            padding=padding,
            **kwargs,
        ),
    )


class LambdaLayer(nn.Module):
    def __init__(self, lambd):
        super().__init__()
        self.lambd = lambd

    def forward(self, x):
        return self.lambd(x)


def replicate_padding(pad=(1, 1, 1, 1, 1, 1)):
    return LambdaLayer(lambda x: F.pad(x, pad, mode='replicate'))


class ResBlockB(nn.Module):
    def __init__(self, in_channels, num_filters, expansion, kernel_size, linear=0.8):
        super().__init__()
        expansion = num_filters * expansion
        self.conv3d_1 = conv3d_weightnorm(
            in_channels, expansion, 1, padding=(0, 0, 0),
        )
        self.conv3d_2 = conv3d_weightnorm(
            expansion, int(num_filters * linear), 1, padding=(0, 0, 0),
        )
        self.conv3d_3 = conv3d_weightnorm(
            int(num_filters * linear), num_filters, kernel_size, padding=(1, 1, 1),
        )
        self.relu = nn.ReLU()

    def forward(self, x_in):
        x = self.conv3d_1(x_in)
        x = self.relu(x)
        x = self.conv3d_2(x)
        x = self.conv3d_3(x)
        return x_in + x
