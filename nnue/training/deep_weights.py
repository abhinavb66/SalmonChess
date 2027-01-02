#Converts DeepSalmon's network between the trainer's weights file (see
#nnue/training/deep/) and the .npz the engine loads, whichever way the names say:
#
#  python3 -m nnue.training.deep_weights weights.bin nets/deep_salmon_dev.npz
#  python3 -m nnue.training.deep_weights nets/deep_salmon_v1.npz weights.bin

import sys

from nnue.valuenet import ValueNet

if __name__ == "__main__":
    source, target = sys.argv[1:]
    if source.endswith(".npz"):
        with open(target, "wb") as f:
            f.write(ValueNet.load(source).to_bytes())
    else:
        with open(source, "rb") as f:
            ValueNet.from_bytes(f.read()).save(target)
