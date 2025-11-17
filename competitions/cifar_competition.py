#!/usr/bin/env python3

# 1ac5d633-f96f-42a3-846d-31bcb01d041f
# dcccc1fa-279b-4457-982e-6d6df14fee2f
# 20063eb1-5209-456f-85a3-34b6aa4ff9da

import argparse
import datetime
import os
import re

import torchmetrics
import numpy as np
import torch
import torchvision.transforms.v2 as v2

import npfl138
npfl138.require_version("2425.4")
from npfl138.datasets.cifar10 import CIFAR10

# TODO: Define reasonable defaults and optionally more parameters.
# Also, you can set the number of threads to 0 to use all your CPU cores.
parser = argparse.ArgumentParser()
parser.add_argument("--batch_size", default=128, type=int, help="Batch size.")
parser.add_argument("--epochs", default=20, type=int, help="Number of epochs.")
parser.add_argument("--seed", default=42, type=int, help="Random seed.")
parser.add_argument("--threads", default=1, type=int, help="Maximum number of threads to use.")
parser.add_argument("--label_smoothing", default=0.1, type=float, help="Label smoothing.")
parser.add_argument("--cutmix_prob", default=0.5, type=float, help="CutMix probability.")
parser.add_argument("--model", default="cifar_resnet_cutmix5", type=str, help="Output model path.")

class PrepareDataset(torch.utils.data.Dataset):
    def __init__(self, dataset: CIFAR10.Dataset, augmentation_fn=None):
        self._dataset = dataset
        self._augmentation_fn = augmentation_fn
    
    def __len__(self):
        return len(self._dataset)
    
    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        image_data = self._dataset[index]["image"]
        label_data = self._dataset[index]["label"]

        image_data = image_data.to(torch.float32) / 255

        if self._augmentation_fn is not None:
            image_data = self._augmentation_fn(image_data)
        
        return (image_data, label_data)

# https://medium.com/depurr/cutmix-augmentation-in-python-bf099a97afac
class CutMix(torch.utils.data.Dataset):
    def __init__(self, dataset, probability = 0.5):
        self._dataset = dataset
        self._probability = probability

    def __len__(self):
        return len(self._dataset)

    def __getitem__(self, index):
        image1, label1 = self._dataset[index]

        image1 = image1.clone()
        label1 = label1.clone()

        if np.random.rand() < self._probability:
            lamb = np.random.beta(1,1)
            rand_index = np.random.randint(len(self._dataset))
            image2, label2 = self._dataset[rand_index]

            image2 = image2.clone()
            label2 = label2.clone()

            bbx1, bby1, bbx2, bby2 = self._rand_bbox(image2.size(), lamb)
            image1[:, bby1:bby2, bbx1:bbx2] = image2[:, bby1:bby2, bbx1:bbx2]

            lamb = 1 - ((bbx2 - bbx1) * (bby2 - bby1) / (image1.size(-1) * image1.size(-2)))
            new_label = (label1, label2, lamb)
        else:
            new_label = (label1, label1, 1.0)

        return image1, new_label


    def _rand_bbox(self, size, lamb):
        W = size[2]
        H = size[1]
        cut_rat = np.sqrt(1. - lamb)
        cut_w = int(W * cut_rat)
        cut_h = int(H * cut_rat)

        cx = np.random.randint(W)
        cy = np.random.randint(H)

        bbx1 = np.clip(cx - cut_w // 2, 0, W)
        bby1 = np.clip(cy - cut_h // 2, 0, H)
        bbx2 = np.clip(cx + cut_w // 2, 0, W)
        bby2 = np.clip(cy + cut_h // 2, 0, H)

        return bbx1, bby1, bbx2, bby2

class ResidualBlock(torch.nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.convolution1 = torch.nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.batch_norm1 = torch.nn.BatchNorm2d(out_channels)
        self.relu = torch.nn.ReLU()
        self.convolution2 = torch.nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.batch_norm2 = torch.nn.BatchNorm2d(out_channels)

        self.shortcut = torch.nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = torch.nn.Sequential(
                torch.nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                torch.nn.BatchNorm2d(out_channels))

    def forward(self, x):
        identity = self.shortcut(x)

        out = self.relu(self.batch_norm1(self.convolution1(x)))
        out = self.batch_norm2(self.convolution2(out))

        out += identity
        out = self.relu(out)
        return out
    
class Model(npfl138.TrainableModule):
    def __init__(self, args: argparse.Namespace) -> None:
        super().__init__()
        self.args = args

        self.in_channels = 64
        self.init_convolution = torch.nn.Conv2d(3, self.in_channels, kernel_size=3, stride=1, padding="same")
        self.batch_norm = torch.nn.BatchNorm2d(self.in_channels)
        self.relu = torch.nn.ReLU()

        self.stage1 = self.create_stage(self.in_channels, stride=1)
        self.stage2 = self.create_4_stage(128, stride=2)
        self.stage3 = self.create_stage(256, stride=2)

        self.avg_pool = torch.nn.AdaptiveAvgPool2d((1, 1))
        self.final_linear = torch.nn.Linear(256, 10)

    def create_stage(self, out_channels, stride):
        layers = []
        layers.append(ResidualBlock(self.in_channels, out_channels, stride))
        self.in_channels = out_channels
        layers.append(ResidualBlock(out_channels, out_channels))
        layers.append(ResidualBlock(out_channels, out_channels))
        return torch.nn.Sequential(*layers)

    def create_4_stage(self, out_channels, stride):
        layers = []
        layers.append(ResidualBlock(self.in_channels, out_channels, stride))
        self.in_channels = out_channels
        layers.append(ResidualBlock(out_channels, out_channels))
        layers.append(ResidualBlock(out_channels, out_channels))
        layers.append(ResidualBlock(out_channels, out_channels))
        return torch.nn.Sequential(*layers)        

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        x = self.relu(self.batch_norm(self.init_convolution(image)))
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.avg_pool(x)
        x = torch.flatten(x, 1)
        logits = self.final_linear(x)
        return logits
    
    def compute_loss(self, logits: torch.Tensor, y_true: torch.Tensor, *xs) -> torch.Tensor:
        loss = torch.nn.CrossEntropyLoss(label_smoothing = self.args.label_smoothing)
        if isinstance(y_true, tuple):
            y1, y2, lamb = y_true
            l = (lamb * loss(logits, y1) + (1-lamb) * loss(logits, y2)).mean()
        else:
            l = loss(logits, y_true)
        return l
    
    def compute_metrics(self, logits, y_true, *inputs):
        # The `compute_metrics` can override metric computation for the model. 
        prob = torch.nn.functional.softmax(logits, dim=1)
        if isinstance(y_true, tuple):
            y1, y2, lamb = y_true
            self.metrics["accuracy"].update(prob, y1)

        else:
            self.metrics["accuracy"].update(prob, y_true)

        # Finally, we return the dictionary of all the metric values.
        return {name: metric.compute() for name, metric in self.metrics.items()}


def main(args: argparse.Namespace) -> None:
    # Set the random seed and the number of threads.
    npfl138.startup(args.seed, args.threads)
    npfl138.global_keras_initializers()

    args.logdir = os.path.join("logs", "{}-{}-{}".format(
        os.path.basename(globals().get("__file__", "notebook")),
        datetime.datetime.now().strftime("%Y-%m-%d_%H%M%S"),
        ",".join(("{}={}".format(re.sub("(.)[^_]*_?", r"\1", k), v) for k, v in sorted(vars(args).items())))
    ))


    augmentation_fn = v2.Compose([
            v2.RandomResize(CIFAR10.W-4, CIFAR10.W+4),
            v2.Pad(padding=4, padding_mode="constant"),
            v2.RandomCrop(CIFAR10.W),
            v2.RandomHorizontalFlip(p=0.5),
            #v2.RandomErasing(p=0.1), 
            #v2.RandomApply([v2.GaussianBlur(kernel_size=3)], p=0.28),  # 28% chance to apply blur
            v2.RandomApply([v2.ColorJitter(brightness=0.2, contrast=[0.2, 0.4], 
                                          saturation=0.2, hue=[0.2, 0.4])], p=0.4),  # 40% chance for color jitter
    ])

    # Load the data.
    cifar = CIFAR10()

    train = torch.utils.data.DataLoader(CutMix(PrepareDataset(cifar.train, augmentation_fn=augmentation_fn), probability=args.cutmix_prob), batch_size=args.batch_size, shuffle=True)
    dev = torch.utils.data.DataLoader(PrepareDataset(cifar.dev), batch_size=args.batch_size)
    test = torch.utils.data.DataLoader(PrepareDataset(cifar.test), batch_size=args.batch_size)

    # TODO: Create the model and train it.
    model = Model(args)

    optimizer = torch.optim.Adam(model.parameters(), lr=0.0005, weight_decay=0.0001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, 
                                                           T_max = len(train)*args.epochs,
                                                           eta_min = 0.000007)

    model.configure(
        optimizer = optimizer,
        scheduler = scheduler,
        metrics={
            "accuracy": torchmetrics.Accuracy(task="multiclass", num_classes=10),
        },
        logdir=args.logdir,
    )

    class EarlyStopping:
        def __init__(self, metric: str):
            self.metric = metric
            self.best = float("-inf")
            self.state_dict = None
        def __call__(self, model: npfl138.TrainableModule, epoch: int, logs: dict[str, float]):
            if logs[self.metric] > self.best:
                self.best = logs[self.metric]
                torch.save(model.state_dict(), os.path.join(args.logdir, "model.pt"))


    os.makedirs(args.logdir, exist_ok=True)
    if f"{args.model}.json" in os.listdir():
        model.load_config(f"{args.model}.json")
        model.load_weights(f"{args.model}.pt.json")
    else:
        early_stopping = EarlyStopping("dev_accuracy")
        logs = model.fit(train, dev=dev, epochs=args.epochs, callbacks=[early_stopping])
        model.load_state_dict(torch.load(os.path.join(args.logdir, "best-model.pt"), map_location="cpu"))

        # model.fit(train, dev=dev, epochs=args.epochs, callbacks=[callback_save_best_model])
        # model.save_config(f"{args.model}.json", args=args)
        # model.save_weights(f"{args.model}.pt.json")

    # Generate test set annotations, but in `args.logdir` to allow parallel execution.
    with open(os.path.join(args.logdir, "cifar_competition_test.txt"), "w", encoding="utf-8") as predictions_file:
        # TODO: Perform the prediction on the test data. The line below assumes you have
        # a dataloader `test` where the individual examples are `(image, target)` pairs.
        for logits in model.predict(test, data_with_labels=True):
            print(np.argmax(logits), file=predictions_file)


if __name__ == "__main__":
    main_args = parser.parse_args([] if "__file__" not in globals() else None)
    main(main_args)

