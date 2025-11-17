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
import timm
import torch
import torchvision.transforms.v2 as v2

import npfl138
npfl138.require_version("2425.5")
from npfl138.datasets.cags import CAGS

# TODO: Define reasonable defaults and optionally more parameters.
# Also, you can set the number of threads to 0 to use all your CPU cores.
parser = argparse.ArgumentParser()
parser.add_argument("--batch_size", default=32, type=int, help="Batch size.")
parser.add_argument("--epochs", default=12, type=int, help="Number of epochs.")
parser.add_argument("--seed", default=42, type=int, help="Random seed.")
parser.add_argument("--threads", default=1, type=int, help="Maximum number of threads to use.")
parser.add_argument("--model", default="cags_classification.pt", type=str, help="Output model path.")


class PrepareDataset(torch.utils.data.Dataset):
    def __init__(self, dataset: CAGS.Dataset, augmentation_fn=None):
        self._dataset = dataset
        self._augmentation_fn = augmentation_fn
    
    def __len__(self):
        return len(self._dataset)
    
    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        image_data = self._dataset[index]["image"]
        label_data = self._dataset[index]["label"]

        if self._augmentation_fn is not None:
            image_data = self._augmentation_fn(image_data)
        
        return (image_data, label_data)

class Model(npfl138.TrainableModule):
    def __init__(self, args: argparse.Namespace, pretrained_model) -> None:
        super().__init__()
        self.args = args
        self.feature_extractor = pretrained_model
        self.linnear_classifier = torch.nn.Linear(1024, CAGS.LABELS) #1280

        self.linear_classifier_nic = torch.nn.Sequential(
                            torch.nn.LazyLinear(512),
                            torch.nn.ReLU(),
                            torch.nn.Dropout(p=0.5),
                            torch.nn.LazyLinear(CAGS.LABELS),
        )
    
    def forward(self, x):
        if (self.epoch <= 8):
            with torch.no_grad():
                features = self.feature_extractor(x)
        else:
            features = self.feature_extractor(x)
        return self.linear_classifier_nic(features)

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

    # Load the data. The individual examples are dictionaries with the keys:
    # - "image", a `[3, 224, 224]` tensor of `torch.uint8` values in [0-255] range,
    # - "mask", a `[1, 224, 224]` tensor of `torch.float32` values in [0-1] range,
    # - "label", a scalar of the correct class in `range(CAGS.LABELS)`.
    # The `decode_on_demand` argument can be set to `True` to save memory and decode
    # each image only when accessed, but it will most likely slow down training.
    cags = CAGS(decode_on_demand=False)

    # Load the EfficientNetV2-B0 model without the classification layer. For an
    # input image, the model returns a tensor of shape `[batch_size, 1280]`.
    efficientnetv2_b0 = timm.create_model("convnextv2_base.fcmae_ft_in22k_in1k_384", pretrained=True, num_classes=0)

    # Create a simple preprocessing performing necessary normalization.
    preprocessing = v2.Compose([
        v2.ToDtype(torch.float32, scale=True),  # The `scale=True` also rescales the image to [0, 1].
        v2.Normalize(mean=efficientnetv2_b0.pretrained_cfg["mean"], std=efficientnetv2_b0.pretrained_cfg["std"]),
    ])

    train = torch.utils.data.DataLoader(PrepareDataset(cags.train, preprocessing), batch_size=args.batch_size)
    dev = torch.utils.data.DataLoader(PrepareDataset(cags.dev, preprocessing), batch_size=args.batch_size)
    test = torch.utils.data.DataLoader(PrepareDataset(cags.test, preprocessing), batch_size=args.batch_size)
    
    # TODO: Create the model and train it.
    model = Model(args, efficientnetv2_b0)

    optimizer = torch.optim.Adam(model.parameters(), lr=0.0001, weight_decay=0.0001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, 
                                                    T_max = len(train)*args.epochs,
                                                    eta_min = 0.00001)

    # TODO: Configure the model for training.
    model.configure(
        optimizer=optimizer,
        scheduler=scheduler,
        loss=torch.nn.CrossEntropyLoss(),
        metrics={
            "accuracy": torchmetrics.Accuracy(task="multiclass", num_classes=CAGS.LABELS),
        },
        logdir=args.logdir,
    )

    class EarlyStopping:
        def __init__(self, metric):
            self.metric = metric
            self.best = float("-inf")
            self.state_dict = None
        def __call__(self, model, epoch, logs):
            if logs[self.metric] > self.best:
                self.best = logs[self.metric]
                torch.save(model.state_dict(), os.path.join(args.logdir, "model.pt"))

    os.makedirs(args.logdir, exist_ok=True)

    if f"{args.model}.json" in os.listdir():
        model.load_config(f"{args.model}.json")
        model.load_weights(args.model)
    else:
        early_stopping = EarlyStopping("dev_accuracy")
        model.fit(train, dev=dev, epochs=args.epochs,callbacks=[early_stopping])
        model.load_state_dict(torch.load(os.path.join(args.logdir, "model.pt"), map_location="cpu"))
        model.save_config(f"{args.model}.json", args=args)
        model.save_weights(args.model)

    # Generate test set annotations, but in `args.logdir` to allow parallel execution.
    os.makedirs(args.logdir, exist_ok=True)
    with open(os.path.join(args.logdir, "cags_classification.txt"), "w", encoding="utf-8") as predictions_file:
        # TODO: Perform the prediction on the test data. The line below assumes you have
        # a dataloader `test` where the individual examples are `(image, target)` pairs.
        for prediction in model.predict(test, data_with_labels=True):
            print(np.argmax(prediction), file=predictions_file)


if __name__ == "__main__":
    main_args = parser.parse_args([] if "__file__" not in globals() else None)
    main(main_args)