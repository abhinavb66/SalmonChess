#Converts DeepSalmon's network between the trainer's weights file (see
#nnue/training/deep/) and the .npz the engine loads, whichever way the names say:
#
#  python3 -m nnue.training.deep_weights weights.bin nets/deep_salmon_dev.npz
#  python3 -m nnue.training.deep_weights nets/deep_salmon_v1.npz weights.bin

import sys

import numpy as np

from nnue.valuenet import HIDDEN, INPUTS, OUTPUTS, ValueNet

LAYOUT = np.dtype([("inputs", "<i2", (INPUTS, HIDDEN)), ("bias", "<i2", (HIDDEN,)),
                   ("outputs", "<i2", (OUTPUTS, 2 * HIDDEN)), ("output_bias", "<i8", (OUTPUTS,))])


def read(path):
    weights = np.fromfile(path, dtype=LAYOUT)
    if len(weights) != 1:
        raise ValueError(f"{path} is not a weights file")
    return ValueNet(*(weights[0][name] for name in LAYOUT.names))


def write(net, path):
    weights = np.zeros(1, dtype=LAYOUT)
    for name in LAYOUT.names:
        weights[0][name] = getattr(net, name)
    weights.tofile(path)


if __name__ == "__main__":
    source, target = sys.argv[1:]
    if source.endswith(".npz"):
        write(ValueNet.load(source), target)
    else:
        read(source).save(target)
