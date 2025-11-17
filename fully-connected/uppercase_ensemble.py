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
npfl138.require_version("2425.3")
from npfl138.datasets.uppercase_data import UppercaseData

# TODO: Set reasonable values for the hyperparameters, especially for
# `alphabet_size`, `batch_size`, `epochs`, and `window`.
# Also, you can set the number of threads to 0 to use all your CPU cores.
parser = argparse.ArgumentParser()
parser.add_argument("--alphabet_size", default=80, type=int, help="If given, use this many most frequent chars.")
parser.add_argument("--batch_size", default=2180, type=int, help="Batch size.")
parser.add_argument("--epochs", default=7, type=int, help="Number of epochs.")
parser.add_argument("--seed", default=14, type=int, help="Random seed.")
parser.add_argument("--threads", default=0, type=int, help="Maximum number of threads to use.")
parser.add_argument("--window", default=8, type=int, help="Window size to use.")
parser.add_argument("--model", default="uppercase_model_ensemble.pt", type=str, help="Output model path.")
parser.add_argument("--models", default=7, type=int, help="Number of models.")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class BatchGenerator:
    """A simple batch generator, optionally with suffling.

    The functionality of this batch generator is very similar to
        torch.utils.data.DataLoader(
            torch.utils.data.StackDataset(inputs, outputs),
            batch_size=batch_size, shuffle=shuffle,
        )
    but if the data is stored in a single tensor, it is much faster.
    """
    def __init__(self, inputs: torch.Tensor, outputs: torch.Tensor, batch_size: int, shuffle: bool):
        self._inputs = inputs
        self._outputs = outputs
        self._batch_size = batch_size
        self._shuffle = shuffle

    def __len__(self):
        return (len(self._inputs) + self._batch_size - 1) // self._batch_size

    def __iter__(self):
        indices = torch.randperm(len(self._inputs)) if self._shuffle else torch.arange(len(self._inputs))
        while len(indices):
            batch = indices[:self._batch_size]
            indices = indices[self._batch_size:]
            yield self._inputs[batch], self._outputs[batch]


class Model(npfl138.TrainableModule):
    def __init__(self, args: argparse.Namespace, embedding_dim=60): #48
        super().__init__()
        self._args = args

        # TODO: Implement a suitable model. The inputs are _windows_ of fixed size
        # (`args.window` characters on the left, the character in question, and
        # `args.window` characters on the right), where each character is
        # represented by a `torch.int64` index. To suitably represent the
        # characters, you can:
        # - Convert the character indices into _one-hot encoding_, which you can
        #   achieve by using `torch.nn.functional.one_hot` on the characters,
        #   and then concatenate the one-hot encodings of the window characters.
        # - Alternatively, you can experiment with `torch.nn.Embedding`s (an
        #   efficient implementation of one-hot encoding followed by a Dense layer)
        #   and flattening afterwards, or suitably using `torch.nn.EmbeddingBag`.
        

        self.embedding = torch.nn.Embedding(args.alphabet_size, embedding_dim)
        input_dim = embedding_dim * (2 * args.window + 1)  # Celkový vstupní rozměr

        h1 = 1280
        h2 = 1024
        h3 = 1280
        dropout = 0.3

        self.model = torch.nn.Sequential(
            torch.nn.Flatten(),
            torch.nn.Dropout(dropout),
            torch.nn.Linear(input_dim, h1),
            torch.nn.ReLU(),
            torch.nn.Dropout(dropout),
            torch.nn.Linear(h1, h2),
            torch.nn.ReLU(),
            torch.nn.Dropout(dropout),
            torch.nn.Linear(h2, h3),
            torch.nn.ReLU(),
            torch.nn.Dropout(dropout),
            torch.nn.Linear(h3, 2),
            #torch.nn.Sigmoid()
        )
        
    def forward(self, windows: torch.Tensor) -> torch.Tensor:
        # TODO: Implement the forward pass.
        x = self.embedding(windows)  # (batch_size, window_size*2+1, embedding_dim)
        return self.model(x)

def main(args: argparse.Namespace) -> None:
    # Set the random seed and the number of threads.
    npfl138.startup(args.seed, args.threads)
    npfl138.global_keras_initializers()

    # Create logdir name.
    args.logdir = os.path.join("logs", "{}-{}-{}".format(
        os.path.basename(globals().get("__file__", "notebook")),
        datetime.datetime.now().strftime("%Y-%m-%d_%H%M%S"),
        ",".join(("{}={}".format(re.sub("(.)[^_]*_?", r"\1", k), v) for k, v in sorted(vars(args).items())))
    ))

    # Load the data.
    uppercase_data = UppercaseData(args.window, args.alphabet_size)

    # Instead of using
    #   train = torch.utils.data.DataLoader(
    #     torch.utils.data.StackDataset(uppercase_data.train.windows, uppercase_data.train.labels),
    #     batch_size=args.batch_size, shuffle=True)
    # we use the BatchGenerator, which is about an order of magnitude faster.
    train = BatchGenerator(uppercase_data.train.windows.long(), uppercase_data.train.labels.long(), args.batch_size, shuffle=True)
    dev = BatchGenerator(uppercase_data.dev.windows.long(), uppercase_data.dev.labels.long(), args.batch_size, shuffle=False)
    test = BatchGenerator(uppercase_data.test.windows.long(), uppercase_data.test.labels.long(), args.batch_size, shuffle=False)


    gold_labels = uppercase_data.dev.labels.long().to(device)
    print("Gold_lables = ", gold_labels.shape)

    # `train._inputs` - For n = 6111990, window = 20 its shape is (torch.Size([6111990, 41])) - For each character we have window+1+window characters on the input
    # `train._outputs` - gold lables, shape is (torch.Size([6111990]))
    # `train._batch_size` - batch size


    # TODO: Implement a suitable model, optionally including regularization, select
    # good hyperparameters, and train the model.
    models = []


    for model in range(args.models):
        models.append(Model(args))

        optimizer = torch.optim.Adam(models[-1].parameters(), lr=0.0008, weight_decay=0.0001)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, 
                                                           T_max = len(train)*args.epochs,
                                                           eta_min = 0.0001)
    
        # TODO: Configure the model for training.
        models[-1].configure(
            optimizer = optimizer,
            scheduler = scheduler,
            loss=torch.nn.CrossEntropyLoss(),
            metrics={"accuracy": torchmetrics.Accuracy("multiclass", num_classes = 2)},
            logdir=args.logdir,
        )

        name = f"{model}_{args.model}.json"
        if name in os.listdir():
            models[-1].load_config(name)
            models[-1].load_weights(f"{model}_{args.model}")
        else:
            #evaluate_callback = EvaluateCallback(model, dev, uppercase_data)
            models[-1].fit(train, epochs=args.epochs, dev=dev, callbacks=[])
            models[-1].save_config(name, args=args)
            models[-1].save_weights(f"{model}_{args.model}")

    # TODO: Generate correctly capitalized test set. Use `uppercase_data.test.text`
    # as input, capitalize suitable characters, and write the result to `predictions_file`
    # (which is by default `uppercase_test.txt` in the `args.logdir` directory).
    os.makedirs(args.logdir, exist_ok=True)

    all_preds = []
    with open(os.path.join(args.logdir, "uppercase_test_ensmebled.txt"), "w", encoding="utf-8") as predictions_file:

        for i, model in enumerate(models):
            o = model.predict(test, data_with_labels=True, as_numpy=False)
            #print(o[0].shape)

            preds_tensor = torch.stack(o).to(device)
            #print(preds_tensor.shape)

            probab_distribution = torch.nn.functional.softmax(preds_tensor, dim=1)
            #print(probab_distribution.shape)

            all_preds.append(probab_distribution)
            
            # accuracy = torchmetrics.Accuracy(task="multiclass", num_classes=2).to(device)
            #individual_accuracy = accuracy(preds_tensor, gold_labels)
            #accuracy.reset()
            #print(f"Individual Accuracy of Model {i+1}: {individual_accuracy.item():.4f}")

            #accuracy = torchmetrics.Accuracy(task="multiclass", num_classes=2).to(device)
            #ensemble_accuracy = 0
            ensemble_preds = torch.stack(all_preds[:i+1]).to(device)
            ensemble_preds = torch.mean(ensemble_preds, dim=0).to(device)
            #ensemble_accuracy = accuracy(ensemble_preds, gold_labels)
            #accuracy.reset()
            #print(f"Ensemble Accuracy of Model {i+1}: {ensemble_accuracy.item():.4f}")



        capitalized = []
        for i, tens in enumerate(ensemble_preds):
            tensor = torch.Tensor(tens)
            argmax = torch.argmax(tensor, dim=-1)
            if argmax.item() == 1:
                 capitalized.append(uppercase_data.test.text[i].upper())
            elif argmax.item() == 0:
                capitalized.append(uppercase_data.test.text[i].lower())
            else:
                raise ValueError("Invalid value in tensor")
        predictions_file.write("".join(capitalized))
        
                



if __name__ == "__main__":
    main_args = parser.parse_args([] if "__file__" not in globals() else None)
    main(main_args)