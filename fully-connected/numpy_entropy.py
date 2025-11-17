#!/usr/bin/env python3

# 1ac5d633-f96f-42a3-846d-31bcb01d041f
# dcccc1fa-279b-4457-982e-6d6df14fee2f
# 20063eb1-5209-456f-85a3-34b6aa4ff9da

import argparse
import numpy as np

parser = argparse.ArgumentParser()
# These arguments will be set appropriately by ReCodEx, even if you change them.
parser.add_argument("--data_path", default="numpy_entropy_data.txt", type=str, help="Data distribution path.")
parser.add_argument("--model_path", default="numpy_entropy_model.txt", type=str, help="Model distribution path.")
parser.add_argument("--recodex", default=False, action="store_true", help="Evaluation in ReCodEx.")
# If you add more arguments, ReCodEx will keep them with your default values.


def main(args: argparse.Namespace) -> tuple[float, float, float]:
    # TODO: Load data distribution, each line containing a datapoint -- a string.
    data_dict = dict()
    with open(args.data_path, "r") as data:
        for line in data:
            line = line.rstrip("\n")
            # TODO: Process the line, aggregating data with built-in Python
            # data structures (not NumPy, which is not suitable for incremental
            # addition and string mapping).
            if line not in data_dict:
                data_dict[line] = 1
            else:
                data_dict[line] += 1


    # TODO: Create a NumPy array containing the data distribution. The
    # NumPy array should contain only data, not any mapping. Alternatively,
    # the NumPy array might be created after loading the model distribution.
    
    d_keys = np.array(list(data_dict.keys()))
    d_values = np.array(list(data_dict.values()))
    data_distribution = d_values / d_values.sum()

    # TODO: Load model distribution, each line `string \t probability`.

    model_dict = dict()
    with open(args.model_path, "r") as model:
        for line in model:
            line = line.rstrip("\n")
            k, v = line.split("\t")
            # TODO: Process the line, aggregating using Python data structures.
            if k in d_keys:
                model_dict[k] = float(v)
            else:
                model_dict[k] = 0


    arr = []
    for key in d_keys:
        val = model_dict.get(key, 0)
        arr.append(val)
    model_distribution = np.array(arr)  

    # TODO: Create a NumPy array containing the model distribution.
    #model_dict = sorted(model_dict)
    #m_keys = np.array(list(model_dict.keys()))
    #model_distribution = np.array(list(model_dict.values()))    
    
    # TODO: Compute the entropy H(data distribution). You should not use
    # manual for/while cycles, but instead use the fact that most NumPy methods
    # operate on all elements (for example `*` is vector element-wise multiplication).

    entropy = - np.sum(data_distribution * np.log(data_distribution))

    # TODO: Compute cross-entropy H(data distribution, model distribution).
    # When some data distribution elements are missing in the model distribution,
    # return `np.inf`.

    if not 0 in model_distribution:
        crossentropy = - np.sum(data_distribution * np.log(model_distribution))
    else:
        crossentropy = np.inf

    # TODO: Compute KL-divergence D_KL(data distribution, model_distribution),
    # again using `np.inf` when needed.
    if crossentropy == np.inf:
        kl_divergence = np.inf
    else:
        kl_divergence = crossentropy - entropy

    # Return the computed values for ReCodEx to validate.
    return entropy, crossentropy, kl_divergence


if __name__ == "__main__":
    main_args = parser.parse_args([] if "__file__" not in globals() else None)
    entropy, crossentropy, kl_divergence = main(main_args)
    print("Entropy: {:.2f} nats".format(entropy))
    print("Crossentropy: {:.2f} nats".format(crossentropy))
    print("KL divergence: {:.2f} nats".format(kl_divergence))
