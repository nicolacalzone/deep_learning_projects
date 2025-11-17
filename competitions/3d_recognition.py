#!/usr/bin/env python3

# 1ac5d633-f96f-42a3-846d-31bcb01d041f
# dcccc1fa-279b-4457-982e-6d6df14fee2f
# 20063eb1-5209-456f-85a3-34b6aa4ff9da

import argparse
import datetime
import os
import re

import torchio as tio

import numpy as np
import torch
import torchmetrics

import npfl138
npfl138.require_version("2425.11")
from npfl138.datasets.modelnet import ModelNet

# TODO: Define reasonable defaults and optionally more parameters.
# Also, you can set the number of threads to 0 to use all your CPU cores.
parser = argparse.ArgumentParser()
parser.add_argument("--batch_size", default=16, type=int, help="Batch size.")
parser.add_argument("--epochs", default=30, type=int, help="Number of epochs.")
parser.add_argument("--modelnet", default=32, type=int, help="ModelNet dimension.")
parser.add_argument("--seed", default=43, type=int, help="Random seed.")
parser.add_argument("--threads", default=1, type=int, help="Maximum number of threads to use.")
parser.add_argument("--lr", default=5e-4, type=float, help="Learning rate.")
parser.add_argument("--eta", default=0, type=float, help="Eta min.")
parser.add_argument("--model", default="3d_recognition_test7.pt", type=str, help="Output model path.")
    
class Model(npfl138.TrainableModule):
    def __init__(self, args: argparse.Namespace, in_channels, out_classes) -> None:
        super().__init__()

        self.features = torch.nn.Sequential(
            torch.nn.Conv3d(in_channels, 32, kernel_size=3, padding=1),
            torch.nn.BatchNorm3d(32), 
            torch.nn.ReLU(inplace=True),
            torch.nn.MaxPool3d(2),  # z 20→10 (nebo 32→16)
            
            torch.nn.Conv3d(32, 64, kernel_size=3, padding=1),
            torch.nn.BatchNorm3d(64), 
            torch.nn.ReLU(inplace=True),
            torch.nn.MaxPool3d(2),  # 10→5 (16→8)
            
            torch.nn.Conv3d(64, 128, kernel_size=3, padding=1),
            torch.nn.BatchNorm3d(128), 
            torch.nn.ReLU(inplace=True),
            torch.nn.AdaptiveAvgPool3d(1),
        )

        self.classifier = torch.nn.Linear(128, out_classes)

        self.classifier = torch.nn.Sequential(
            torch.nn.Linear(128, 256),
            torch.nn.ReLU(),
            torch.nn.Dropout(0.3),
            torch.nn.Linear(256, out_classes),
        )
    
    def forward(self, input_grid: torch.Tensor) -> torch.Tensor:
        x = self.features(input_grid)          # (B,128,1,1,1)
        x = x.flatten(start_dim = 1)     # (B,128)
        return self.classifier(x)     # (B,10)

class PrepareDataset(torch.utils.data.Dataset):
    def __init__(self, dataset: ModelNet.Dataset, augmentation_fn=None):
        self._dataset = dataset
        self._augmentation_fn = augmentation_fn
    
    def __len__(self):
        return len(self._dataset)
    
    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        grid = self._dataset[index]["grid"]
        label = self._dataset[index]["label"]

        grid = grid.to(dtype=torch.float32)

        if self._augmentation_fn is not None:
            grid = self._augmentation_fn(grid)

        return (grid, label)

ensamble = False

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
    modelnet = ModelNet(args.modelnet)

    train = torch.utils.data.DataLoader(PrepareDataset(modelnet.train, None), batch_size=args.batch_size, shuffle=True)
    dev = torch.utils.data.DataLoader(PrepareDataset(modelnet.dev, None), batch_size=args.batch_size)
    test = torch.utils.data.DataLoader(PrepareDataset(modelnet.test, None), batch_size=args.batch_size)

    if not ensamble:
        # TODO: Create the model and train it
        model = Model(args, modelnet.C, modelnet.LABELS)

        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=0.0001)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, 
                                                        T_max = len(train)*args.epochs,
                                                        eta_min = args.eta)

        # TODO: Configure the model for training.
        model.configure(
            optimizer=optimizer,
            scheduler=scheduler,
            loss=torch.nn.CrossEntropyLoss(),
            metrics={
                "accuracy": torchmetrics.Accuracy(task="multiclass", num_classes=modelnet.LABELS),
            },
            logdir=args.logdir,
        )

        class EarlyStopping:
            def __init__(self, metric):
                self.metric = metric
                self.best = float("-inf")
                self.state_dict = None
            def __call__(self, model, epoch, logs):
                if logs[self.metric] >= self.best:
                    self.best = logs[self.metric]
                    torch.save(model.state_dict(), os.path.join(args.logdir, "model.pt"))

        os.makedirs(args.logdir, exist_ok=True)

        early_stopping = EarlyStopping("dev_accuracy")
        logs = model.fit(train, dev=dev, epochs=args.epochs,callbacks=[early_stopping])
        model.load_state_dict(torch.load(os.path.join(args.logdir, "model.pt"), map_location="cpu"))

        # Generate test set annotations, but in `args.logdir` to allow parallel execution.
        with open(os.path.join(args.logdir, "3d_recognition.txt"), "w", encoding="utf-8") as predictions_file:
            # TODO: Perform the prediction on the test data. The line below assumes you have
            # a dataloader `test` where the individual examples are `(grid, target)` pairs.
            for prediction in model.predict(test, data_with_labels=True):
                print(np.argmax(prediction), file=predictions_file)

    else:
        ensemble_paths = [os.path.join("/home/vondras/Documents/DeepLearning/labs/11/logs", f"model{i}.pt") for i in range(1,8)]
        ensemble_models = []

        for path in ensemble_paths:
            model = Model(args, modelnet.C, modelnet.LABELS)
            model.load_state_dict(torch.load(path, map_location="cpu"))
            model.eval()
            ensemble_models.append(model)
        
        os.makedirs(args.logdir, exist_ok=True)
        with open(os.path.join(args.logdir, "3d_recognition_ensamble.txt"), "w", encoding="utf-8") as predictions_file:
            for batch in test:
                inputs, _ = batch
                inputs = inputs.to(dtype=torch.float32)

                with torch.no_grad():
                    preds = [torch.softmax(m(inputs), dim=1) for m in ensemble_models]
                    avg_preds = torch.stack(preds).mean(dim=0)
                    final_preds = torch.argmax(avg_preds, dim=1)

                for p in final_preds:
                    print(p.item(), file=predictions_file)
            
            correct, total = 0, 0
            for batch in dev:
                inputs, targets = batch
                inputs = inputs.to(dtype=torch.float32)

                with torch.no_grad():
                    preds = [torch.softmax(m(inputs), dim=1) for m in ensemble_models]
                    avg_preds = torch.stack(preds).mean(dim=0)
                    final_preds = torch.argmax(avg_preds, dim=1)

                correct += (final_preds == targets).sum().item()
                total += targets.size(0)

            accuracy = correct / total
            print(f"Ensemble dev accuracy: {accuracy * 100:.2f}%")

if __name__ == "__main__":
    main_args = parser.parse_args([] if "__file__" not in globals() else None)
    main(main_args)
