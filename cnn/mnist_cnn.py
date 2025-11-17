#!/usr/bin/env python3

# 1ac5d633-f96f-42a3-846d-31bcb01d041f
# dcccc1fa-279b-4457-982e-6d6df14fee2f
# 20063eb1-5209-456f-85a3-34b6aa4ff9da

import argparse
import datetime
import os
import re

import torch
import torchmetrics

import npfl138
npfl138.require_version("2425.4")
from npfl138.datasets.mnist import MNIST

parser = argparse.ArgumentParser()
# These arguments will be set appropriately by ReCodEx, even if you change them.
parser.add_argument("--batch_size", default=50, type=int, help="Batch size.")
parser.add_argument("--cnn", default=None, type=str, help="CNN architecture.")
parser.add_argument("--epochs", default=10, type=int, help="Number of epochs.")
parser.add_argument("--recodex", default=False, action="store_true", help="Evaluation in ReCodEx.")
parser.add_argument("--seed", default=42, type=int, help="Random seed.")
parser.add_argument("--threads", default=1, type=int, help="Maximum number of threads to use.")
# If you add more arguments, ReCodEx will keep them with your default values.


class Dataset(npfl138.TransformedDataset):
    def transform(self, example):
        image = example["image"]  # a torch.Tensor with torch.uint8 values in [0, 255] range
        image = image.to(torch.float32) / 255  # image converted to float32 and rescaled to [0, 1]
        label = example["label"]  # a torch.Tensor with a single integer representing the label
        return image, label  # return an (input, target) pair


class ResidualConnection(torch.nn.Module):
    def __init__(self, inner_model):
        super().__init__()
        self.inner_model = inner_model
    
    def forward(self, input):
        return input + self.inner_model(input)

class Model(npfl138.TrainableModule):
    def __init__(self, args: argparse.Namespace) -> None:
        # TODO: Add CNN layers specified by `args.cnn`, which contains
        # a comma-separated list of the following layers:
        # - `C-filters-kernel_size-stride-padding`: Add a convolutional layer with ReLU
        #   activation and specified number of filters, kernel size, stride and padding.
        # - `CB-filters-kernel_size-stride-padding`: Same as `C`, but use batch normalization.
        #   In detail, start with a convolutional layer **without bias** and activation,
        #   then add a batch normalization layer, and finally the ReLU activation.
        # - `M-pool_size-stride`: Add max pooling with specified size and stride, using
        #   the default padding of 0 (the "valid" padding).
        # - `R-[layers]`: Add a residual connection. The `layers` contain a specification
        #   of at least one convolutional layer (but not a recursive residual connection `R`).
        #   The input to the `R` layer should be processed sequentially by `layers`, and the
        #   produced output (after the ReLU nonlinearity of the last layer) should be added
        #   to the input (of this `R` layer).
        # - `F`: Flatten inputs. Must appear exactly once in the architecture.
        # - `H-hidden_layer_size`: Add a dense layer with ReLU activation and the specified size.
        # - `D-dropout_rate`: Apply dropout with the given dropout rate.
        # You can assume the resulting network is valid; it is fine to crash if it is not.
        #
        # To implement the residual connections, you can use various approaches, for example:
        # - you can create a specialized `torch.nn.Module` subclass representing a residual
        #   connection that gets the inside layers as an argument, and implement its forward call.
        #   This allows you to have the whole network in a single `torch.nn.Sequential`.
        # - you could represent the model module as a `torch.nn.ModuleList` of `torch.nn.Sequential`s,
        #   each representing one user-specified layer, keep track of the positions of residual
        #   connections, and manually perform them in the forward pass.
        #
        # It might be difficult to compute the number of features after the `F` layer. You can
        # nevertheless use the `torch.nn.LazyLinear` and `torch.nn.LazyConv2d` layers, which
        # do not require the number of input features to be specified in the constructor.
        # However, after the whole model is constructed, you must call the model once on a dummy input
        # so that the number of features is computed and the model parameters are initialized.
        # To that end, you can use for example
        #   self.eval()(torch.zeros(1, MNIST.C, MNIST.H, MNIST.W))
        # where the `self.eval()` is necessary to avoid the batchnorms to update their running statistics.

        # TODO: Finally, add the final Linear output layer with `MNIST.LABELS` units.
        super().__init__()

        # Load args and params
        # Regular expression
        pattern = r',(?!(?:[^\[]*\]))'

        cnn_splited = re.split(pattern, args.cnn)

        # Create the layers
        self.layers = []
        
        for line in cnn_splited:
            layer = line.split("-")
            if layer[0] == 'F':
                # Flatten inputs
                self.layers.append(torch.nn.Flatten())
            elif layer[0] == 'H':
                # Add a dense layer with ReLU activation and specified size.
                hidden_layer_size = int(layer[1])
                self.layers.append(torch.nn.LazyLinear(hidden_layer_size))
                self.layers.append(torch.nn.ReLU())
            elif layer[0] == 'D':
                dropout_rate = float(layer[1])
                self.layers.append(torch.nn.Dropout(dropout_rate))
            elif layer[0] == 'C':
                filters = int(layer[1])
                kernel_size = int(layer[2])
                stride = int(layer[3])
                padding = layer[4]
                self.layers.append(torch.nn.LazyConv2d(out_channels=filters, kernel_size=kernel_size, stride=stride, padding=padding))
                self.layers.append(torch.nn.ReLU())
            elif layer[0] == 'CB':
                filters = int(layer[1])
                kernel_size = int(layer[2])
                stride = int(layer[3])
                padding = layer[4]
                self.layers.append(torch.nn.LazyConv2d(out_channels=filters, kernel_size=kernel_size, stride=stride, padding=padding, bias=False))
                self.layers.append(torch.nn.BatchNorm2d(num_features=filters))
                self.layers.append(torch.nn.ReLU())
            elif layer[0] == 'M':
                pool_size = int(layer[1])
                stride = int(layer[2])
                self.layers.append(torch.nn.MaxPool2d(kernel_size=pool_size, stride=stride))
            elif layer[0] == 'R':
                inner_str = line[len("R-"):]  # odstraníme "R-"
                if inner_str.startswith("[") and inner_str.endswith("]"):
                    inner_str = inner_str[1:-1]  # odstraníme první '[' a poslední ']'
                inner_lines = inner_str.split(",")

                inner_layers = []
                for inner_line in inner_lines:
                    inner_layer = inner_line.split("-")
                    if inner_layer[0] == 'C':
                        filters = int(inner_layer[1])
                        kernel_size = int(inner_layer[2])
                        stride = int(inner_layer[3])
                        padding = inner_layer[4]
                        inner_layers.append(torch.nn.LazyConv2d(out_channels=filters, kernel_size=kernel_size, stride=stride, padding=padding))
                        inner_layers.append(torch.nn.ReLU())
                    elif inner_layer[0] == 'CB':
                        filters = int(inner_layer[1])
                        kernel_size = int(inner_layer[2])
                        stride = int(inner_layer[3])
                        padding = inner_layer[4]
                        inner_layers.append(torch.nn.LazyConv2d(out_channels=filters, kernel_size=kernel_size, stride=stride, padding=padding, bias=False))
                        inner_layers.append(torch.nn.BatchNorm2d(num_features=filters))
                        inner_layers.append(torch.nn.ReLU())
                
                inner_model = torch.nn.Sequential(*inner_layers)

                R_block = ResidualConnection(inner_model)
                self.layers.append(R_block)

        
        # Finally, add the final Linear output layer with `MNIST.LABELS` units.
        self.layers.append(torch.nn.LazyLinear(MNIST.LABELS))
            
        self.model = torch.nn.Sequential(*self.layers)

        # Initialize lazy layers with dummy input
        self.eval()(torch.zeros(1, MNIST.C, MNIST.H, MNIST.W))

    def forward(self, x):
        return self.model(x)





def main(args: argparse.Namespace) -> dict[str, float]:
    # Set the random seed and the number of threads.
    npfl138.startup(args.seed, args.threads)
    npfl138.global_keras_initializers()

    # Create logdir name.
    args.logdir = os.path.join("logs", "{}-{}-{}".format(
        os.path.basename(globals().get("__file__", "notebook")),
        datetime.datetime.now().strftime("%Y-%m-%d_%H%M%S"),
        ",".join(("{}={}".format(re.sub("(.)[^_]*_?", r"\1", k), v) for k, v in sorted(vars(args).items())))
    ))

    # Load the data and create dataloaders.
    mnist = MNIST()

    train = torch.utils.data.DataLoader(Dataset(mnist.train), batch_size=args.batch_size, shuffle=True)
    dev = torch.utils.data.DataLoader(Dataset(mnist.dev), batch_size=args.batch_size)

    # Create the model and train it
    model = Model(args)

    model.configure(
        optimizer=torch.optim.Adam(model.parameters()),
        loss=torch.nn.CrossEntropyLoss(),
        metrics={"accuracy": torchmetrics.Accuracy("multiclass", num_classes=MNIST.LABELS)},
        logdir=args.logdir,
    )

    logs = model.fit(train, dev=dev, epochs=args.epochs)

    # Return development metrics for ReCodEx to validate.
    return {metric: value for metric, value in logs.items() if metric.startswith("dev_")}


if __name__ == "__main__":
    main_args = parser.parse_args([] if "__file__" not in globals() else None)
    main(main_args)