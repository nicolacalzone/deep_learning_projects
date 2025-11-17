#!/usr/bin/env python3

# 1ac5d633-f96f-42a3-846d-31bcb01d041f
# dcccc1fa-279b-4457-982e-6d6df14fee2f
# 20063eb1-5209-456f-85a3-34b6aa4ff9da

import argparse

import torch
import torchmetrics

import npfl138
npfl138.require_version("2425.3")
from npfl138.datasets.mnist import MNIST

parser = argparse.ArgumentParser()
# These arguments will be set appropriately by ReCodEx, even if you change them.
parser.add_argument("--batch_size", default=50, type=int, help="Batch size.")
parser.add_argument("--epochs", default=10, type=int, help="Number of epochs.")
parser.add_argument("--hidden_layer_size", default=100, type=int, help="Size of the hidden layer.")
parser.add_argument("--models", default=3, type=int, help="Number of models.")
parser.add_argument("--recodex", default=False, action="store_true", help="Evaluation in ReCodEx.")
parser.add_argument("--seed", default=43, type=int, help="Random seed.")
parser.add_argument("--threads", default=1, type=int, help="Maximum number of threads to use.")
# If you add more arguments, ReCodEx will keep them with your default values.

TESTING = False

class Dataset(npfl138.TransformedDataset):
    def transform(self, example):
        image = example["image"]  # a torch.Tensor with torch.uint8 values in [0, 255] range
        image = image.to(torch.float32) / 255  # image converted to float32 and rescaled to [0, 1]
        label = example["label"]  # a torch.Tensor with a single integer representing the label
        return image, label  # return an (input, target) pair


def main(args: argparse.Namespace) -> tuple[list[float], list[float]]:

    # Set the random seed and the number of threads.
    npfl138.startup(args.seed, args.threads)
    npfl138.global_keras_initializers()

    # Load the data and create dataloaders.
    mnist = MNIST()

    train = torch.utils.data.DataLoader(Dataset(mnist.train), batch_size=args.batch_size, shuffle=True)
    dev = torch.utils.data.DataLoader(Dataset(mnist.dev), batch_size=args.batch_size)

    print("len(train):", len(train), "len(dev):",len(dev))

    # Create the models.
    models = []
    for model in range(args.models):
        models.append(npfl138.TrainableModule(torch.nn.Sequential(
            torch.nn.Flatten(),
            torch.nn.Linear(MNIST.H * MNIST.W * MNIST.C, args.hidden_layer_size),
            torch.nn.ReLU(),
            torch.nn.Linear(args.hidden_layer_size, MNIST.LABELS),
        )))

        models[-1].configure(
            optimizer=torch.optim.Adam(models[-1].parameters()),
            loss=torch.nn.CrossEntropyLoss(),
            metrics={"accuracy": torchmetrics.Accuracy("multiclass", num_classes=MNIST.LABELS)},
        )

        print("Training model {}: ".format(model + 1), end="", flush=True)
        models[-1].fit(train, epochs=args.epochs, console=0)
        print("Done")

    gold_labels = []
    for batch in dev:
        ## BATCH is divided into 
        # batch[0]: tensor with test image  --> batch[0].shape = torch.Size([50, 1, 28, 28])
        # batch[1]: label                   --> batch[1].shape = torch.Size([50])
        gold_labels.append(batch[-1].to(models[-1].device))
    gold_labels = torch.cat(gold_labels)
    if(TESTING): print("Gold_lables = ", gold_labels.shape) # torch.Size([5000])

    individual_accuracies, ensemble_accuracies = [], []
    all_preds = []
    for model in range(args.models):
        
        # TODO: Compute the accuracy on the dev set for the individual `models[model]`.
        preds_list = models[model].predict(dev, data_with_labels=True, as_numpy=False)
        preds_tensor = torch.stack(preds_list).to(models[-1].device)
        if(TESTING): print("preds_tensor = ", preds_tensor.shape) # torch.Size([5000, 10])

        probab_distribution = torch.nn.functional.softmax(preds_tensor, dim=1)
        if(TESTING): print("probab_distribution = ", probab_distribution.shape) # torch.Size([5000, 10])

        # save all predictions
        all_preds.append(probab_distribution)

        # Check shapes
        assert preds_tensor.shape[0] == gold_labels.shape[0]

        # Number of classes = MNIST.LABELS = preds_tensor.shape[1] = 10
        accuracy = torchmetrics.Accuracy(task="multiclass", num_classes=MNIST.LABELS).to(models[-1].device)
        individual_accuracy = accuracy(preds_tensor, gold_labels)
        accuracy.reset()
        print(f"Model {model+1} Accuracy: {individual_accuracy.item():.4f}")

        # TODO: Compute the accuracy on the dev set for the ensemble `models[0:model+1]`.
        #
        # Generally you can choose one of the following approaches:
        # 1) Create a `npfl138.TrainableModule` subclass that gets several models to
        #    ensemble during its constructions, and in `forward` it runs them on the given
        #    batch and averages the predicted distributions. Then you can configure the
        #    ensemble with the required metric (and a loss) and use its `evaluate` method.
        # 2) Manually perform the averaging (using PyTorch or NumPy). In this case you do not
        #    need to construct the ensemble model at all; instead, call `model.predict`
        #    on the `dev` dataloader (with `data_with_labels=True` to indicate the dataloader
        #    also contains the labels) and average the predicted distributions. To measure
        #    accuracy, either do it completely manually or use `torchmetrics.Accuracy`.
        ensemble_accuracy = 0

        ensemble_preds = torch.stack(all_preds[:model+1])
        if(TESTING): print(ensemble_preds.shape) # např.: torch.Size([2, 5000, 10])
        ensemble_preds = torch.mean(ensemble_preds, dim=0)
        if(TESTING): print(ensemble_preds.shape) # např.: torch.Size([5000, 10])
        ensemble_accuracy = accuracy(ensemble_preds, gold_labels)
        accuracy.reset()
        print(f"Ensemble {model+1} Accuracy: {ensemble_accuracy.item():.4f}")

        # Store the accuracies
        individual_accuracies.append(individual_accuracy)
        ensemble_accuracies.append(ensemble_accuracy)
    return individual_accuracies, ensemble_accuracies


if __name__ == "__main__":
    main_args = parser.parse_args([] if "__file__" not in globals() else None)
    individual_accuracies, ensemble_accuracies = main(main_args)
    for model, (individual_accuracy, ensemble_accuracy) in enumerate(zip(individual_accuracies, ensemble_accuracies)):
        print("Model {}, individual accuracy {:.2f}, ensemble accuracy {:.2f}".format(
            model + 1, 100 * individual_accuracy, 100 * ensemble_accuracy))
