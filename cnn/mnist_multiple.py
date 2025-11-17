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
parser.add_argument("--epochs", default=5, type=int, help="Number of epochs.")
parser.add_argument("--recodex", default=False, action="store_true", help="Evaluation in ReCodEx.")
parser.add_argument("--seed", default=42, type=int, help="Random seed.")
parser.add_argument("--threads", default=1, type=int, help="Maximum number of threads to use.")
# If you add more arguments, ReCodEx will keep them with your default values.

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Create a dataset from consecutive _pairs_ of original examples, assuming
# that the size of the original dataset is even.
class DatasetOfPairs(torch.utils.data.Dataset):
    def __init__(self, dataset: torch.utils.data.Dataset):
        self._dataset = dataset

    def __len__(self):
        # TODO: The new dataset has half the size of the original one.
        return len(self._dataset) // 2

    def __getitem__(self, index: int) -> tuple[tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]:
        # TODO: Given an `index`, generate an example composed of two input examples.
        # Notably, considering examples `self._dataset[2 * index]` and `self._dataset[2 * index + 1]`,
        # each being a dictionary with keys "image" and "label", return a pair `(input, output)` with
        # - `input` being a pair of images, each converted to `torch.float32` and divided by 255,
        # - `output` being a pair of labels.

        example1_image = self._dataset[2 * index]["image"]
        example1_label = self._dataset[2 * index]["label"]
        example2_image = self._dataset[2 * index + 1]["image"]
        example2_label = self._dataset[2 * index + 1]["label"]

        example1_image = example1_image.to(torch.float32) / 255
        example2_image = example2_image.to(torch.float32) / 255
        return (example1_image, example2_image), (example1_label, example2_label)


class Model(npfl138.TrainableModule):
    def __init__(self, args: argparse.Namespace) -> None:
        super().__init__()
        # TODO: Create all layers required to implement the forward pass.


        # input:                    torch.Size([50, 1, 28, 28])
        # after self.linear200:     torch.Size([50, 200])

        # Lazy Lin
        self.conv10 = torch.nn.LazyConv2d(out_channels=10, kernel_size=3, stride=2, padding="valid")
        self.LazyLinear200 = torch.nn.LazyLinear(200) # 20*6*6 = 720

        # Activation layers
        self.ReLU = torch.nn.ReLU()
        self.Sigmoid = torch.nn.Sigmoid()

        # Linear
        self.conv20 = torch.nn.Conv2d(in_channels=10, out_channels=20, kernel_size=3, stride=2, padding="valid")
        self.digit_classifier = torch.nn.Linear(200, 10)
        self.direct_output = torch.nn.Linear(200, 1)
        self.direct_linear = torch.nn.Linear(400, 200)

        # Other
        self.Flatten = torch.nn.Flatten()

        self._layers = torch.nn.Sequential(self.conv10, self.ReLU, self.conv20, self.ReLU, self.Flatten, self.LazyLinear200, self.ReLU)



    def forward(
        self, first: torch.Tensor, second: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        # TODO: Implement the forward pass of the model using the layers created in the constructor.
        #
        # The model starts by passing each input image through the same
        # module (with shared weights), which should perform
        # - convolution with 10 filters, 3x3 kernel size, stride 2, "valid" padding, ReLU activation,
        # - convolution with 20 filters, 3x3 kernel size, stride 2, "valid" padding, ReLU activation,
        # - flattening layer,
        # - fully connected layer with 200 neurons and ReLU activation,
        # obtaining a 200-dimensional feature vector of each image.
        #
        # Using the computed representations, the model should produce four outputs:
        # - first, compute _direct comparison_ whether the first digit is
        #   greater than the second, by
        #   - concatenating the two 200-dimensional image feature vectors,
        #   - processing them using another 200-neuron ReLU linear layer,
        #   - computing one output using a linear layer and the **sigmoid** activation;
        # - then, classify the computed representation FV of the first image using
        #   a linear layer into 10 classes;
        # - then, classify the computed representation FV of the second image using
        #   the same layer (identical, i.e., with shared weights) into 10 classes;
        # - finally, compute _indirect comparison_ whether the first digit
        #   is greater than second, by comparing the predictions from the above
        #   two outputs.

        #print(first.shape, second.shape)
        # torch.Size([50, 1, 28, 28]) torch.Size([50, 1, 28, 28])
        
        ## Direct Comparison
        seq1 = self._layers(first)
        seq2 = self._layers(second)

        #print(seq1.shape)
        #print(seq2.shape)
        #torch.Size([50, 200]) torch.Size([50, 200])

        seq_concat = torch.cat((seq1, seq2), 1)
        #print(seq_concat.shape) # torch.Size([50, 400])
        direct_output = self.direct_output( self.ReLU( self.direct_linear(seq_concat) ) )
        direct_comparison = self.Sigmoid(direct_output)

        ## Digits
        digit_1_logits = self.digit_classifier(seq1)    ## Digit 1
        digit_2_logits = self.digit_classifier(seq2)    ## Digit 2

        #softmax1 = torch.softmax(digit_1_logits, dim=1)
        #softmax2 = torch.softmax(digit_2_logits, dim=1)

        #print(digit_1_logits, digit_2_logits)
        #print(digit_1_logits.shape, digit_2_logits.shape)

        digit_1 = torch.argmax(digit_1_logits, dim=1)
        digit_2 = torch.argmax(digit_2_logits, dim=1)

        #print(digit_2)
        # SHAPE: torch.Size([50])
        # tensor([
        #         6, 4, 8, 9, 3, 6, 3, 3, 6, 4, 3, 3, 5, 5, 3, 3, 3, 3, 9, 3, 3, 3, 3, 7, 3,
        #         4, 3, 3, 7, 3, 9, 1, 3, 3, 3, 3, 3, 3, 3, 3, 3, 6, 9, 4, 9, 3, 3, 3, 9, 6],
        #        device='cuda:0'
        #       )
        
        ## Indirect Comparison
        indirect_comparison = (digit_1 > digit_2).float()
        #direct_comparison.unsqueeze(dim=1)
        return direct_comparison, digit_1_logits, digit_2_logits, indirect_comparison

    def compute_loss(self, y_pred, y_true, *inputs):
        # The `compute_loss` method can override the loss computation of the model.
        direct_comparison_pred, digit_1_pred, digit_2_pred, indirect_comparison_pred = y_pred
        digit_1_true, digit_2_true = y_true

        # TODO: Compute the required losses. Note that the `direct_comparison_pred` is
        # really a probability (sigmoid was applied), while the `digit_1_pred` and
        # `digit_2_pred` are logits of 10-class classification.
        loss = torch.nn.BCELoss()
        comp = (digit_1_true > digit_2_true).float().view_as(direct_comparison_pred)
        #print("comp:", comp.shape) # comp: torch.Size([50, 1])
        direct_comparison_loss = loss(direct_comparison_pred, comp)

        # indirect_comparison_pred = indirect_comparison_pred.view_as(direct_comparison_pred)
        # indirect_loss = loss(indirect_comparison_pred, comp)
        # print(indirect_loss)


        loss = torch.nn.CrossEntropyLoss()
        digit_1_loss = loss(digit_1_pred, digit_1_true)
        digit_2_loss = loss(digit_2_pred, digit_2_true)

        #print("direct:", direct_comparison_loss.mean().item())
        #print("digit_1_loss:", digit_1_loss.mean().item())
        #print("digit_2_pred:", digit_2_loss.mean().item())

        return direct_comparison_loss + digit_1_loss + digit_2_loss

    def compute_metrics(self, y_pred, y_true, *inputs):
        direct_comparison_pred, digit_1_pred, digit_2_pred, indirect_comparison_pred = y_pred
        digit_1_true, digit_2_true = y_true

        y = (digit_1_true > digit_2_true).float()
        # Convert predictions to appropriate format for metrics
        # Use squeeze() to make dimensions match (from [batch_size, 1] to [batch_size])
        direct_comparison_pred_binary = (direct_comparison_pred > 0.5).float().squeeze()
        
        self.metrics["direct_comparison"].update(direct_comparison_pred_binary, y)
        self.metrics["indirect_comparison"].update(indirect_comparison_pred, y)
        # Finally, we return the dictionary of all the metric values.
        return {name: metric.compute() for name, metric in self.metrics.items()}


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

    train = torch.utils.data.DataLoader(DatasetOfPairs(mnist.train), batch_size=args.batch_size, shuffle=True)
    dev = torch.utils.data.DataLoader(DatasetOfPairs(mnist.dev), batch_size=args.batch_size)

    # Create the model and train it
    model = Model(args).to(device)

    model.configure(
        optimizer=torch.optim.Adam(model.parameters()),
        metrics={
            # TODO: Create two binary accuracy metrics using `torchmetrics.Accuracy`:
            "direct_comparison":    torchmetrics.Accuracy('binary'),
            "indirect_comparison":  torchmetrics.Accuracy('binary'),
        },
        logdir=args.logdir,
    )

    logs = model.fit(train, dev=dev, epochs=args.epochs)

    # Return development metrics for ReCodEx to validate.
    return {metric: value for metric, value in logs.items() if metric.startswith("dev_")}


if __name__ == "__main__":
    main_args = parser.parse_args([] if "__file__" not in globals() else None)
    main(main_args)