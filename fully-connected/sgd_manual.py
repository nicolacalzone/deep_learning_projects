#!/usr/bin/env python3


# 1ac5d633-f96f-42a3-846d-31bcb01d041f
# dcccc1fa-279b-4457-982e-6d6df14fee2f
# 20063eb1-5209-456f-85a3-34b6aa4ff9da


import argparse
import datetime
import os
import re

import numpy as np
import torch
import torch.utils.tensorboard

import npfl138
npfl138.require_version("2425.2")
from npfl138 import MNIST


parser = argparse.ArgumentParser()
# These arguments will be set appropriately by ReCodEx, even if you change them.
parser.add_argument("--batch_size", default=50, type=int, help="Batch size.")
parser.add_argument("--epochs", default=10, type=int, help="Number of epochs.")
parser.add_argument("--hidden_layer", default=100, type=int, help="Size of the hidden layer.")
parser.add_argument("--learning_rate", default=0.1, type=float, help="Learning rate.")
parser.add_argument("--recodex", default=False, action="store_true", help="Evaluation in ReCodEx.")
parser.add_argument("--seed", default=42, type=int, help="Random seed.")
parser.add_argument("--threads", default=1, type=int, help="Maximum number of threads to use.")
# If you add more arguments, ReCodEx will keep them with your default values.


class Model(torch.nn.Module):
    def __init__(self, args: argparse.Namespace) -> None:
        super().__init__()
        self._args = args

        self._W1 = torch.nn.Parameter(
            torch.randn(MNIST.C * MNIST.H * MNIST.W, args.hidden_layer) * 0.1,
            requires_grad=True,  # This is the default.
        )
        self._b1 = torch.nn.Parameter(torch.zeros(args.hidden_layer))

        # TODO(sgd_backpropagation): Create the rest of the parameters:
        # - _W2, which is a parameter of size `[args.hidden_layer, MNIST.LABELS]`,
        #   initialized to `torch.randn` value with standard deviation 0.1,
        # - _b2, which is a parameter of size `[MNIST.LABELS]` initialized to zeros.
        self._W2 = torch.nn.Parameter(
            torch.randn(args.hidden_layer, MNIST.LABELS) * 0.1,
            requires_grad=True,
        )
        self._b2 = torch.nn.Parameter(torch.zeros(MNIST.LABELS))

    def forward(self, inputs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # TODO(sgd_backpropagation): Define the computation of the network. Notably:
        # - start by casting the input uint8 images to float32 using `.to(torch.float32)`,
        # - then divide the tensor by 255 to normalize it to the `[0, 1]` range,
        # - then reshape it to the shape `[inputs.shape[0], -1]`;
        #   the -1 is a wildcard which is computed so that the number
        #   of elements before and after the reshape is preserved,
        # - then multiply it by `self._W1` and then add `self._b1`,
        # - apply `torch.tanh`,
        # - finally, multiply the result by `self._W2` and then add `self._b2`.
        inputs          = inputs.to(torch.float32)                       # Conversion to Float
        inputs          = inputs / 255                                   # Normalization
        input_layer     = inputs.reshape(inputs.shape[0], -1)            # Reshape
        inputs          = input_layer @ self._W1 + self._b1              # Linear-Affine Transformation
        hidden_layer    = inputs.tanh()                                  # Non Linear layer
        outputs          = hidden_layer @ self._W2 + self._b2             # Linear-Affine Transformation

        # TODO: In order to support manual gradient computation, you should
        # return not only the output layer, but also the hidden layer after applying
        # tanh, and the input layer after reshaping.
        return outputs, hidden_layer, input_layer

    def train_epoch(self, dataset: MNIST.Dataset) -> None:
        self.train()
        for batch in dataset.batches(self._args.batch_size):
            # The batch contains
            # - batch["images"] with shape [?, MNIST.C, MNIST.H, MNIST.W]
            # - batch["labels"] with shape [?]
            # Size of the batch is `self._args.batch_size`, except for the last, which
            # might be smaller.
            # TODO(sgd_backpropagation): Start by moving the batch data to the device where the model is.
            # This is needed, because the data is currently on CPU, but the model might
            # be on a GPU. You can move the data using the `.to(device)` method, and you
            # can obtain the device of the model using for example `self._W1.device`.
            images = batch["images"].to(self._W1.device)
            labels = batch["labels"].to(self._W1.device)


            # TODO: Contrary to `sgd_backpropagation`, the goal here is to compute
            # the gradient manually, without calling `.backward()`. ReCodEx disables
            # PyTorch automatic differentiation during evaluation.
            #
            # Start by computing the input layer, the hidden layer, and the output layer
            # of the batch images using `self(...)`.
            logits, hidden, input = self.forward(images)

            # TODO(sgd_backpropagation): Compute the probabilities of the batch images using `torch.softmax`.
            probabilities = torch.softmax(logits, dim=1)

            # TODO: Compute the gradient of the loss with respect to all
            # parameters. The loss is computed as in `sgd_backpropagation`. 
            labels = labels.to(torch.long).squeeze(dim=-1)  # Ensure labels are valid for indexing
            correct_probs = probabilities[torch.arange(labels.shape[0]), labels]  # Extract correct class probs
            loss = -torch.mean(torch.log(correct_probs))  # Compute negative log likelihood
            parameters = list(self.parameters())

            # During the gradient computation, you will need to compute
            # a batched version of a so-called outer product
            #   `C[a, i, j] = A[a, i] * B[a, j]`,
            # which you can achieve by using for example
            #   `A[:, :, torch.newaxis] * B[:, torch.newaxis, :]`
            # or with
            #   `torch.einsum("bi,bj->bij", A, B)`.
            # Compute the gradient of the loss with respect to the hidden layer
            # using the formula for the derivative of the negative log likelihood
            # with respect to the hidden layer.

            # derivative of Loss and Softmax
            # one_hot_labels = torch.nn.functional.one_hot(labels, 10)
            # print(probabilities.shape, one_hot_labels.shape)
            #dLoss_dlogits = probabilities - one_hot_labels

            ## D1: dLoss/dlogits
            batch_size = labels.shape[0]
            dLoss_dlogits = probabilities.clone()
            dLoss_dlogits[torch.arange(batch_size), labels] -= 1
            dLoss_dlogits = dLoss_dlogits/batch_size


            ## D2
                ## D2.1: dLoss/dW2
            dLoss_dW2 = hidden.t() @ dLoss_dlogits
                ## D2.2: dLoss/db2
            dLoss_db2 = torch.sum(dLoss_dlogits, dim = 0)
                ## D2.3: dLoss/dhidden
            dLoss_dhidden = dLoss_dlogits @ self._W2.t()

            ## D3
                ## D3.1: dHidden/dinput
            dHidden_dinput = 1 - hidden**2
                ## D3.2: dLoss/dinput
            dLoss_dinput = dLoss_dhidden * dHidden_dinput

            ## D4
                ## D4.1: dLoss/dW1
            dLoss_dW1 = input.t() @ dLoss_dinput
                ## D4.2: dLoss/db1
            dLoss_db1 = torch.sum(dLoss_dinput, dim = 0)

            # TODO: Perform the SGD update with learning rate `self._args.learning_rate`
            # for all model parameters.
            with torch.no_grad():
                self._W1 -= self._args.learning_rate * dLoss_dW1            
                self._W2 -= self._args.learning_rate * dLoss_dW2
                self._b1 -= self._args.learning_rate * dLoss_db1
                self._b2 -= self._args.learning_rate * dLoss_db2


    def evaluate(self, dataset: MNIST.Dataset) -> float:
        self.eval()
        with torch.no_grad():
            # Compute the accuracy of the model prediction
            correct = 0
            for batch in dataset.batches(self._args.batch_size):
                # TODO: Compute the logits of the batch images as in the training,
                # and then convert them to Numpy with `.numpy(force=True)`.
                logits, _, _ = self.forward(batch["images"].to(self._W1.device))
                logits = logits.to("cpu").numpy(force=True)
                labels = (batch["labels"]).numpy(force=True)

                # TODO(sgd_backpropagation): Evaluate how many batch examples were predicted
                # correctly and increase `correct` variable accordingly, assuming
                # the model predicts the class with the highest logit/probability.
                predicted_values = np.argmax(logits, axis = 1)
                correct += np.sum(predicted_values == labels)

        return correct / len(dataset)


def main(args: argparse.Namespace) -> tuple[float, float]:
    # Set the random seed and the number of threads.
    npfl138.startup(args.seed, args.threads)
    npfl138.global_keras_initializers()

    # Create logdir name.
    args.logdir = os.path.join("logs", "{}-{}-{}".format(
        os.path.basename(globals().get("__file__", "notebook")),
        datetime.datetime.now().strftime("%Y-%m-%d_%H%M%S"),
        ",".join(("{}={}".format(re.sub("(.)[^_]*_?", r"\1", k), v) for k, v in sorted(vars(args).items())))
    ))

    # Load raw data.
    mnist = MNIST()

    # Create the TensorBoard writer
    writer = torch.utils.tensorboard.SummaryWriter(args.logdir)

    # Create the model
    model = Model(args)

    # Try using an accelerator if available.
    if torch.cuda.is_available():
        model = model.to(device="cuda")
    elif torch.mps.is_available():
        model = model.to(device="mps")
    elif torch.xpu.is_available():
        model = model.to(device="xpu")

    for epoch in range(args.epochs):
        # TODO(sgd_backpropagation): Run the `train_epoch` with `mnist.train` dataset
        model.train_epoch(mnist.train)

        # TODO(sgd_backpropagation): Evaluate the dev data using `evaluate` on `mnist.dev` dataset
        dev_accuracy = model.evaluate(mnist.dev)
        print("Dev accuracy after epoch {} is {:.2f}".format(epoch + 1, 100 * dev_accuracy), flush=True)
        writer.add_scalar("dev/accuracy", 100 * dev_accuracy, epoch + 1)

    # TODO(sgd_backpropagation): Evaluate the test data using `evaluate` on `mnist.test` dataset
    test_accuracy = model.evaluate(mnist.test)
    print("Test accuracy after epoch {} is {:.2f}".format(epoch + 1, 100 * test_accuracy), flush=True)
    writer.add_scalar("test/accuracy", 100 * test_accuracy, epoch + 1)

    # Return dev and test accuracies for ReCodEx to validate.
    return dev_accuracy, test_accuracy


if __name__ == "__main__":
    main_args = parser.parse_args([] if "__file__" not in globals() else None)
    main(main_args)
