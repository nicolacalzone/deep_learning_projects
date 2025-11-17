#!/usr/bin/env python3

# 1ac5d633-f96f-42a3-846d-31bcb01d041f
# dcccc1fa-279b-4457-982e-6d6df14fee2f
# 20063eb1-5209-456f-85a3-34b6aa4ff9da

import argparse

import numpy as np
import torch

import npfl138
npfl138.require_version("2425.5")
from npfl138.datasets.mnist import MNIST

parser = argparse.ArgumentParser()
# These arguments will be set appropriately by ReCodEx, even if you change them.
parser.add_argument("--batch_size", default=50, type=int, help="Batch size.")
parser.add_argument("--cnn", default="5-3-2,10-3-2", type=str, help="CNN architecture.")
parser.add_argument("--epochs", default=5, type=int, help="Number of epochs.")
parser.add_argument("--learning_rate", default=0.1, type=float, help="Learning rate.")
parser.add_argument("--recodex", default=False, action="store_true", help="Evaluation in ReCodEx.")
parser.add_argument("--seed", default=42, type=int, help="Random seed.")
parser.add_argument("--threads", default=1, type=int, help="Maximum number of threads to use.")
parser.add_argument("--verify", default=False, action="store_true", help="Verify the implementation.")
# If you add more arguments, ReCodEx will keep them with your default values.


class Convolution:
    def __init__(
        self, filters: int, kernel_size: int, stride: int, input_shape: list[int], verify: bool,
    ) -> None:
        # Create a convolutional layer with the given arguments and given input shape.
        # Note that we use NHWC format, so the MNIST images have shape [28, 28, 1].
        self._filters = filters             # num. output channels
        self._kernel_size = kernel_size     
        self._stride = stride               
        self._verify = verify

        # Here the kernel and bias variables are created, the kernel has shape
        # [kernel_height, kernel_width, input_channels, output_channels], bias [output_channels].
        self._kernel = torch.nn.Parameter(torch.randn(kernel_size, kernel_size, input_shape[2], filters) * 0.1)
        self._bias = torch.nn.Parameter(torch.zeros(filters))


    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        # TODO: Compute the forward propagation through the convolution
        # with ReLU activation, and return the result.
        #
        # In order for the computation to be reasonably fast, you cannot
        # manually iterate through the individual pixels, batch examples,
        # input filters, or output filters. However, you can manually
        # iterate through the kernel size.

        # Input shape, it is NHWC format!
        # print(inputs.shape) # torch.Size([50, 28, 28, 1])
        batch_size, in_H, in_W, in_channels = inputs.shape

        # stride
        S = self._stride
        # kernel size
        K = self._kernel_size
        # padding
        P = 0

        # Output shape
        out_H = ((in_H - K + 2*P)//S) + 1
        out_W = ((in_W - K + 2*P)//S) + 1
        out_channels = self._filters

        # Prepare output tensor
        output = torch.zeros(batch_size, out_H, out_W, out_channels, dtype=inputs.dtype)

        # Collect all input patches affected by each kernel position
        patch_list = []
        for i in range(K):
            for j in range(K):
                # Extract spatially strided patches for kernel position (i, j)
                patch_ij = inputs[
                    :,
                    i : i + S * out_H : S, # Od indexu i do indexu i + S * out_H s krokem S
                    j : j + S * out_W : S,
                    :
                ]  # shape: [batch_size, out_H, out_W, in_channels]
                patch_list.append(patch_ij)

        # Stack into one 5D tensor: [K*K, batch_size, out_H, out_W, in_channels]
        patches = torch.stack(patch_list, dim=0)

        # Permute and flatten into shape
        patches = patches.permute(1, 2, 3, 0, 4)  # [N, out_H, out_W, K*K, in_C]
        patches = patches.reshape(-1, K*K*in_channels)   # [N*out_H*out_W, K*K*in_C]

        # Flatten kernel to shape [K*K * in_channels, out_channels]
        kernel_2d = self._kernel.reshape(-1, out_channels)

        # Matrix multiplication: apply all kernels to all patches at once
        output = patches @ kernel_2d

        # Reshape output to NHWC format
        output = output.reshape(batch_size, out_H, out_W, out_channels)

        # bias
        output += self._bias

        # activation function
        output = torch.relu(output)         
                
        # If requested, verify that `output` contains a correct value.
        if self._verify:
            reference = torch.relu(torch.nn.functional.conv2d(inputs.movedim(-1, 1), self._kernel.permute(3, 2, 0, 1), self._bias, self._stride)).movedim(1, -1)
            np.testing.assert_allclose(output.detach().numpy(), reference.detach().numpy(), atol=1e-4, err_msg="Forward pass differs!")
            #print("Testing DONE!")

        return output


    def backward(
        self, inputs: torch.Tensor, outputs: torch.Tensor, outputs_gradient: torch.Tensor
    ) -> tuple[torch.Tensor, list[torch.Tensor], list[torch.Tensor]]:

        # Apply ReLU mask: ReLU'(x) = 1 if x > 0, else 0
        relu_mask = (outputs > 0)
        activation_grad = outputs_gradient * relu_mask

        # Initialize gradient tensors
        inputs_gradient = torch.zeros_like(inputs)
        kernel_gradient = torch.zeros_like(self._kernel)
        bias_gradient = torch.zeros_like(self._bias)

        #
        batch_size, in_H, in_W, in_channels = inputs.shape
        K = self._kernel_size
        S = self._stride
        out_channels = self._filters

        # Out shape
        _, out_H, out_W, _ = outputs.shape

        # Compute bias gradient by summing over batch, height, width
        bias_gradient = activation_grad.sum(dim=(0,1,2))  # [out_channels]

        # Extract input patches affected by each kernel position
        patch_list = []
        for i in range(K):
            for j in range(K):
                patch_ij = inputs[:, i : i + S*out_H : S, j : j + S*out_W : S, :]
                patch_list.append(patch_ij)

        # Stack patches into a single tensor: [K*K, batch_size, out_H, out_W, in_channels]
        patches_5d = torch.stack(patch_list, dim=0)

        patches_5d = patches_5d.permute(1, 2, 3, 0, 4) # [N, out_H, out_W, K*K, in_C]

        patches_2d = patches_5d.reshape(-1, K*K*in_channels) # Flatten to [N*out_H*out_W, K*K*in_C]

        activation_grad_2d = activation_grad.reshape(-1, out_channels) # Flatten to [batch_size * out_H * out_W, out_channels]

        # Compute kernel gradient using matrix multiplication
        # kernel_gradient: [K, K, in_channels, out_channels]
        kernel_grad_2d = patches_2d.t() @ activation_grad_2d
        kernel_gradient = kernel_grad_2d.reshape(K, K, in_channels, out_channels)

        # Compute gradient with respect to inputs
        kernel_2d = self._kernel.reshape(-1, out_channels) # [K*K * in_channels, out_channels]
        grad_patches_2d = activation_grad_2d @ kernel_2d.t()
        # Reshape
        grad_patches_5d = grad_patches_2d.reshape(batch_size, out_H, out_W, K*K, in_channels)

        # # Scatter gradient back to corresponding input positions
        idx = 0
        for i in range(K):
            for j in range(K):
                # grad_patches_5d[:,:,:,idx,:] má tvar [N, out_H, out_W, in_C]
                inputs_gradient[:, i : i + S*out_H : S, j : j + S*out_W : S, :] \
                    += grad_patches_5d[:, :, :, idx, :]
                idx += 1

        if self._verify:
            with torch.enable_grad():
                inputs.requires_grad_(True)
                inputs.grad = self._kernel.grad = self._bias.grad = None
                reference = (outputs > 0) * torch.nn.functional.conv2d(
                    inputs.movedim(-1, 1), self._kernel.permute(3, 2, 0, 1), self._bias, self._stride).movedim(1, -1)
                reference.backward(gradient=outputs_gradient, inputs=[inputs, self._kernel, self._bias])
                for name, computed, reference in zip(
                        ["Bias", "Kernel", "Inputs"], [bias_gradient, kernel_gradient, inputs_gradient],
                        [self._bias.grad, self._kernel.grad, inputs.grad]):
                    np.testing.assert_allclose(computed.detach().numpy(), reference.detach().numpy(),
                                            atol=2e-4, err_msg=name + " gradient differs!")

        return inputs_gradient, [self._kernel, self._bias], [kernel_gradient, bias_gradient]


class Model:
    def __init__(self, args: argparse.Namespace) -> None:
        self._args = args

        # Create the convolutional layers according to `args.cnn`.
        input_shape = [MNIST.H, MNIST.W, MNIST.C]
        self._convs = []
        for layer in args.cnn.split(","):
            filters, kernel_size, stride = map(int, layer.split("-"))
            self._convs.append(Convolution(filters, kernel_size, stride, input_shape, args.verify))
            input_shape = [(input_shape[0] - kernel_size) // stride + 1,
                           (input_shape[1] - kernel_size) // stride + 1, filters]

        # Create the classification head.
        self._classifier = torch.nn.Linear(np.prod(input_shape), MNIST.LABELS)

    def train_epoch(self, dataset: MNIST.Dataset) -> None:
        for batch in dataset.batches(self._args.batch_size, shuffle=True):
            # Forward pass through the convolutions.
            hidden = batch["images"].to(torch.float32).movedim(1, -1) / 255
            conv_values = [hidden]
            for conv in self._convs:
                hidden = conv.forward(hidden)
                conv_values.append(hidden)

            # Run the classification head.
            hidden_flat = torch.flatten(hidden, 1)
            predictions = self._classifier(hidden_flat).softmax(dim=-1)

            # Compute the gradients of the classifier and the convolution output.
            one_hot_labels = torch.nn.functional.one_hot(batch["labels"].to(torch.int64), MNIST.LABELS)
            d_logits = (predictions - one_hot_labels) / len(batch["images"])
            variables = [self._classifier.bias, self._classifier.weight]
            gradients = [d_logits.sum(dim=0), d_logits.T @ hidden_flat]
            hidden_gradient = (d_logits @ self._classifier.weight).reshape(hidden.shape)

            # Backpropagate the gradient through the convolutions.
            for conv, inputs, outputs in reversed(list(zip(self._convs, conv_values[:-1], conv_values[1:]))):
                hidden_gradient, conv_variables, conv_gradients = conv.backward(inputs, outputs, hidden_gradient)
                variables.extend(conv_variables)
                gradients.extend(conv_gradients)

            # Update the weights using a manual SGD.
            for variable, gradient in zip(variables, gradients):
                variable -= self._args.learning_rate * gradient

    def evaluate(self, dataset: MNIST.Dataset) -> float:
        total = correct = 0
        for batch in dataset.batches(self._args.batch_size):
            hidden = batch["images"].to(torch.float32).movedim(1, -1) / 255
            for conv in self._convs:
                hidden = conv.forward(hidden)
            hidden = torch.flatten(hidden, 1)
            predictions = self._classifier(hidden)
            correct += torch.sum(predictions.argmax(dim=-1) == batch["labels"])
            total += len(batch["labels"])
        return correct / total


def main(args: argparse.Namespace) -> tuple[float, float]:
    # Set the random seed and the number of threads.
    npfl138.startup(args.seed, args.threads)
    npfl138.global_keras_initializers()

    # Do not compute gradients in this assignment.
    torch.set_grad_enabled(False)

    # Load data, using only 5 000 training images, and create the dataloaders.
    mnist = MNIST(sizes={"train": 5_000})

    # Create the model.
    model = Model(args)

    for epoch in range(args.epochs):
        model.train_epoch(mnist.train)

        dev_accuracy = model.evaluate(mnist.dev)
        print("Dev accuracy after epoch {} is {:.2f}".format(epoch + 1, 100 * dev_accuracy))

    test_accuracy = model.evaluate(mnist.test)
    print("Test accuracy after epoch {} is {:.2f}".format(epoch + 1, 100 * test_accuracy))

    # Return dev and test accuracies for ReCodEx to validate.
    return dev_accuracy, test_accuracy


if __name__ == "__main__":
    main_args = parser.parse_args([] if "__file__" not in globals() else None)
    main(main_args)
