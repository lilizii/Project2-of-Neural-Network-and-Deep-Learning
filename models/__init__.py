"""Model package."""

from .vgg import (
    VGG_A,
    VGG_A_BatchNorm,
    VGG_BatchNorm,
    VGG_A_Dropout,
    VGG_A_ResidualBNDropout,
    VGG_A_ResidualSE,
    CIFARConvNet,
    CIFARInceptionLite,
    get_number_of_parameters,
)
