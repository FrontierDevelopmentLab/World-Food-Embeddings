import torch
from torchsummary import summary
from wfe.models.hrnet.hrnet_seg import HighResolutionNet
from wfe.models.xblock.xblock import XBlockWFE


def main():

    x = torch.rand(4, 11, 256, 256)

    # HRNet
    config = {}
    config['NUM_CLASSES'] = 11
    config['PRETRAINED'] = None

    config['MODEL'] = {
        'EXTRA': {
            'FINAL_CONV_KERNEL': 1,
            'STAGE1': {
                'BLOCK': 'BOTTLENECK',
                'FUSE_METHOD': 'SUM',
                'NUM_BLOCKS': [1],
                'NUM_CHANNELS': [32],
                'NUM_MODULES': 1,
                'NUM_BRANCHES': 1,
            },
            'STAGE2': {
                'BLOCK': 'BASIC',
                'FUSE_METHOD': 'SUM',
                'NUM_BLOCKS': [2, 2],
                'NUM_BRANCHES': 2,
                'NUM_CHANNELS': [16, 32],
                'NUM_MODULES': 1,
            },
            'STAGE3': {
                'BLOCK': 'BASIC',
                'FUSE_METHOD': 'SUM',
                'NUM_BLOCKS': [2, 2, 2],
                'NUM_BRANCHES': 3,
                'NUM_CHANNELS': [16, 32, 64],
                'NUM_MODULES': 1,
            },
            'STAGE4': {
                'BLOCK': 'BASIC',
                'FUSE_METHOD': 'SUM',
                'NUM_BLOCKS': [2, 2, 2, 2],
                'NUM_BRANCHES': 4,
                'NUM_CHANNELS': [16, 32, 64, 128],
                'NUM_MODULES': 1,
            },
        },
    }

    model = HighResolutionNet(config)

    model = HighResolutionNet(config)

    summary(model)

    y = model(x)

    print('HRNet output shape:', y.shape)

    # XBlock
    config = dict(
        in_channels=11,
        out_channels=11,
        bypass_channels=48,
        stem_channels=64,
        block_channels=[64, 64, 64, 64, 64],
        block_n_channels=32,
    )

    model = XBlockWFE(**config)

    summary(model)

    y = model(x)

    print('XBlock output shape:', y.shape)


if __name__ == '__main__':
    main()
