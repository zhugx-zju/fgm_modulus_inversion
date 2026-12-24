"""Fully convolutional U-Net for dimensionless Young's modulus reconstruction."""
import torch
import torch.nn.functional as F
from torch.nn import Conv2d, GroupNorm, Identity, MaxPool2d, Module, Upsample, init


class UNet(Module):
    def __init__(self, nfilters, kernel_size, use_batch_norm=False, layer_type=Conv2d):
        super().__init__()
        self.nfilters = nfilters
        self.kernel_size = kernel_size
        self.use_batch_norm = use_batch_norm
        self.layer_type = layer_type
        if nfilters[0] != 2 or kernel_size < 1 or kernel_size % 2 != 1:
            raise ValueError('Use two displacement channels and an odd positive kernel size')
        n_pools = len(nfilters) - 2
        self.minimum_grid_shape = (2**n_pools, 2**n_pools)

        for i in range(1, len(self.nfilters)):
            in_channels = self.nfilters[i - 1]
            out_channels = self.nfilters[i]

            if i != 1:
                setattr(self, f'encoder_maxpool_{i}', MaxPool2d(kernel_size=2, stride=2))

            for step, c_in in ((1, in_channels), (2, out_channels)):
                conv = self.layer_type(
                    c_in,
                    out_channels,
                    kernel_size=self.kernel_size,
                    padding=self.kernel_size // 2,
                )
                init.kaiming_normal_(conv.weight, nonlinearity='relu')
                init.constant_(conv.bias, 0)
                setattr(self, f'encoder_conv_{step}_{i}', conv)
                setattr(self, f'encoder_bn_{step}_{i}', self._build_norm_layer(out_channels))

        for i in range(len(self.nfilters) - 1, 1, -1):
            combined_channels = self.nfilters[i] + self.nfilters[i - 1]
            out_channels = self.nfilters[i - 1]

            setattr(
                self,
                f'decoder_upsample_{i}',
                Upsample(scale_factor=2, mode='bilinear', align_corners=True),
            )
            for step, c_in in ((1, combined_channels), (2, out_channels)):
                conv = self.layer_type(
                    c_in,
                    out_channels,
                    kernel_size=self.kernel_size,
                    padding=self.kernel_size // 2,
                )
                init.kaiming_normal_(conv.weight, nonlinearity='relu')
                init.constant_(conv.bias, 0)
                setattr(self, f'decoder_conv_{step}_{i}', conv)
                setattr(self, f'decoder_bn_{step}_{i}', self._build_norm_layer(out_channels))

        self.final_conv = Conv2d(self.nfilters[1], 1, kernel_size=1, padding=0)
        init.kaiming_normal_(self.final_conv.weight, nonlinearity='linear')
        init.constant_(self.final_conv.bias, 0)

    def _build_norm_layer(self, num_channels):
        if not self.use_batch_norm:
            return Identity()
        num_groups = min(8, num_channels)
        while num_channels % num_groups != 0:
            num_groups -= 1
        return GroupNorm(num_groups=num_groups, num_channels=num_channels)

    def _match_spatial_size(self, x, ref_tensor):
        if x.shape[-2:] != ref_tensor.shape[-2:]:
            x = F.interpolate(
                x,
                size=ref_tensor.shape[-2:],
                mode='bilinear',
                align_corners=True,
            )
        return x

    def forward(self, x):
        if x.ndim != 4 or x.shape[1] != 2 or not torch.isfinite(x).all():
            raise ValueError('Expected finite U[B,2,Ny,Nx]')
        if any(size < minimum for size, minimum in zip(x.shape[-2:], self.minimum_grid_shape)):
            raise ValueError('Spatial dimensions are too small for the configured pooling depth')

        encoder_outputs = []
        for i in range(1, len(self.nfilters)):
            if i != 1:
                x = getattr(self, f'encoder_maxpool_{i}')(x)
            x = F.relu(getattr(self, f'encoder_bn_1_{i}')(getattr(self, f'encoder_conv_1_{i}')(x)))
            x = F.relu(getattr(self, f'encoder_bn_2_{i}')(getattr(self, f'encoder_conv_2_{i}')(x)))
            encoder_outputs.append(x)

        for idx, i in enumerate(range(len(self.nfilters) - 1, 1, -1)):
            x = getattr(self, f'decoder_upsample_{i}')(x)
            skip_input = encoder_outputs[-(idx + 2)]
            x = self._match_spatial_size(x, skip_input)
            x = torch.cat([x, skip_input], dim=1)
            x = F.relu(getattr(self, f'decoder_bn_1_{i}')(getattr(self, f'decoder_conv_1_{i}')(x)))
            x = F.relu(getattr(self, f'decoder_bn_2_{i}')(getattr(self, f'decoder_conv_2_{i}')(x)))

        prediction = torch.exp(self.final_conv(x))
        if not torch.isfinite(prediction).all() or torch.any(prediction <= 0):
            raise FloatingPointError('Non-finite or underflowed positive modulus output')
        return prediction
