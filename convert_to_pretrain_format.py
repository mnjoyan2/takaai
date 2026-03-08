"""Convert vectorizer output (train_codes_0.npy + index) to pre-training format.

Pre-training expects a flat stream: train_pretraining_codes.npy
The vectorizer produces: train_codes_0.npy (concatenated codes) + train_codes_index_0.npy
We just need to rename/copy since the vectorizer already concatenates codes into a flat array.
"""
import os
import shutil
import numpy as np
from absl import app, flags, logging

FLAGS = flags.FLAGS
_DATA_DIR = flags.DEFINE_string("data_dir", None, "Path to vectorized data directory")


def main(argv):
    del argv
    data_dir = _DATA_DIR.value

    for split in ["train", "val"]:
        src = os.path.join(data_dir, f"{split}_codes_0.npy")
        dst = os.path.join(data_dir, f"{split}_pretraining_codes.npy")

        if not os.path.exists(src):
            logging.warning("Source file %s not found, skipping", src)
            continue

        if os.path.exists(dst):
            logging.info("Destination %s already exists, skipping", dst)
            continue

        codes = np.memmap(src, dtype=np.int32, mode="r")
        logging.info("%s: %d codes (%.1f hours of audio)",
                     split, len(codes), len(codes) / 50 / 3600)

        out = np.memmap(dst, dtype=np.int32, mode="w+", shape=codes.shape)
        out[:] = codes[:]
        out.flush()
        logging.info("Saved %s", dst)

    logging.info("Done!")


if __name__ == "__main__":
    flags.mark_flag_as_required("data_dir")
    app.run(main)
