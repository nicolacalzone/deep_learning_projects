#!/usr/bin/env python3
import argparse
import datetime
import os
import re

import numpy as np
import timm
import torch
import torchvision.transforms.v2 as v2

import npfl138
npfl138.require_version("2425.5")
from npfl138.datasets.cags import CAGS

import torchmetrics



# TODO: Define reasonable defaults and optionally more parameters.
# Also, you can set the number of threads to 0 to use all your CPU cores.
parser = argparse.ArgumentParser()
parser.add_argument("--batch_size", default=32, type=int, help="Batch size.")
parser.add_argument("--epochs", default=30, type=int, help="Number of epochs.")
parser.add_argument("--seed", default=42, type=int, help="Random seed.")
parser.add_argument("--threads", default=1, type=int, help="Maximum number of threads to use.")
parser.add_argument("--model", default="cags_segmentation_model", type=str, help="Model name.")



class PrepareDataset(torch.utils.data.Dataset):
    def __init__(self, dataset: CAGS.Dataset, augmentation_fn=None):
        self._dataset = dataset
        self._augmentation_fn = augmentation_fn
    
    def __len__(self):
        return len(self._dataset)
    
    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        image_data = self._dataset[index]["image"]
        mask_data = self._dataset[index]["mask"]

        if self._augmentation_fn is not None:
            image_data = self._augmentation_fn(image_data)
        
        return (image_data, mask_data)
    
class Decoder(torch.nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__()

        self.up1 = torch.nn.Sequential(
            torch.nn.ConvTranspose2d(1280, 640, kernel_size=2, stride=2), 
            torch.nn.BatchNorm2d(640),
            torch.nn.ReLU(),
            torch.nn.Conv2d(640, 384, kernel_size=3, padding=1),
            torch.nn.BatchNorm2d(384),
            torch.nn.ReLU(),
            torch.nn.Conv2d(384, 256, kernel_size=3, padding=1),
            torch.nn.BatchNorm2d(256),
            torch.nn.ReLU()
        )
        
        # 14×14 -> 28×28 
        self.up2 = torch.nn.Sequential(
            torch.nn.ConvTranspose2d(256 + 112, 240, kernel_size=2, stride=2), 
            torch.nn.BatchNorm2d(240),
            torch.nn.ReLU(),
            torch.nn.Conv2d(240, 180, kernel_size=3, padding=1),
            torch.nn.BatchNorm2d(180),
            torch.nn.ReLU(),
            torch.nn.Conv2d(180, 128, kernel_size=3, padding=1),
            torch.nn.BatchNorm2d(128),
            torch.nn.ReLU()
        )
        
        # 28×28 -> 56×56
        self.up3 = torch.nn.Sequential(
            torch.nn.ConvTranspose2d(128 + 48, 120, kernel_size=2, stride=2),  
            torch.nn.BatchNorm2d(120),
            torch.nn.ReLU(),
            torch.nn.Conv2d(120, 80, kernel_size=3, padding=1),
            torch.nn.BatchNorm2d(80),
            torch.nn.ReLU(),
            torch.nn.Conv2d(80, 64, kernel_size=3, padding=1),
            torch.nn.BatchNorm2d(64),
            torch.nn.ReLU()
        )

        # 56×56 -> 112×112
        self.up4 = torch.nn.Sequential(
            torch.nn.ConvTranspose2d(64 + 32, 64, kernel_size=2, stride=2),  
            torch.nn.BatchNorm2d(64),
            torch.nn.ReLU(),
            torch.nn.Conv2d(64, 48, kernel_size=3, padding=1),
            torch.nn.BatchNorm2d(48),
            torch.nn.ReLU(),
            torch.nn.Conv2d(48, 32, kernel_size=3, padding=1),
            torch.nn.BatchNorm2d(32),
            torch.nn.ReLU()
        )
        
        # 112×112 -> 224×224
        self.up5 = torch.nn.Sequential(
            torch.nn.ConvTranspose2d(32 + 16, 32, kernel_size=2, stride=2),  
            torch.nn.BatchNorm2d(32),
            torch.nn.ReLU(),
            torch.nn.Conv2d(32, 24, kernel_size=3, padding=1),
            torch.nn.BatchNorm2d(24),
            torch.nn.ReLU(),
            torch.nn.Conv2d(24, 16, kernel_size=3, padding=1),
            torch.nn.BatchNorm2d(16),
            torch.nn.ReLU()
        )
        
        # 1x1 conv for final output with one channel
        self.finalConv = torch.nn.Conv2d(16, 1, kernel_size=1)

    def forward(self, output, features):
       
        # output: [N, 1280, 7, 7]
        # features: list of intermediate features [112×112, 56×56, 28×28, 14×14, 7×7]
        
        f_112, f_56, f_28, f_14, f_7 = features
        
        x = self.up1(output)  # 7×7 -> 14×14
        x = torch.cat([x, f_14], dim=1)  
        
        x = self.up2(x)  # 14×14 -> 28×28
        x = torch.cat([x, f_28], dim=1)  
        
        x = self.up3(x)  # 28×28 -> 56×56
        x = torch.cat([x, f_56], dim=1)  
        
        x = self.up4(x)  # 56×56 -> 112×112
        x = torch.cat([x, f_112], dim=1)  

        x = self.up5(x)  # 112×112 -> 224×224
        return self.finalConv(x)  # [N, 1, 224, 224]


class Model(npfl138.TrainableModule):
    def __init__(self, args: argparse.Namespace, pretrained_model, _requires_grad=False) -> None:
        super().__init__()
        self.args = args
        self.feature_extractor = pretrained_model

        for param in self.feature_extractor.parameters():
                param.requires_grad = _requires_grad

        self.decoder = Decoder()
        
    
    def forward(self, x): # output: [N, 1280, 7, 7]
        
        self.eval()
        with torch.no_grad():
            output, features = self.feature_extractor.forward_intermediates(x)
            
        #print("output shape:", output.shape) # torch.Size([128, 1280, 7, 7])
        #print("features shape:", [f.shape for f in features])  # [torch.Size([128,  16, 112, 112]), 
                                                                #  torch.Size([128,  32,  56,  56]), 
                                                                #  torch.Size([128,  48,  28,  28]), 
                                                                #  torch.Size([128, 112,  14,  14]), 
                                                                #  torch.Size([128, 192,   7,   7])]

        output = self.train().decoder(output, features) 
        return output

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

    metric = cags.MaskIoUMetric()
    metric.update(torch.zeros(1, 224, 224), torch.ones(1, 224, 224))
    print("IoU metric:", metric.compute().item())

    metric.reset()

    # Load the EfficientNetV2-B0 model without the classification layer.
    # Apart from calling the model as in the classification task, you can call it using
    #   output, features = efficientnetv2_b0.forward_intermediates(batch_of_images)
    # obtaining (assuming the input images have 224x224 resolution):
    # - `output` is a `[N, 1280, 7, 7]` tensor with the final features before global average pooling,
    # - `features` is a list of intermediate features with resolution 112x112, 56x56, 28x28, 14x14, 7x7.
    efficientnetv2_b0 = timm.create_model("tf_efficientnetv2_b0.in1k", pretrained=True, num_classes=0)

    # Create a simple preprocessing performing necessary normalization.
    preprocessing = v2.Compose([
        v2.ToDtype(torch.float32, scale=True),  # The `scale=True` also rescales the image to [0, 1].
        v2.Normalize(mean=efficientnetv2_b0.pretrained_cfg["mean"], std=efficientnetv2_b0.pretrained_cfg["std"]),
    ])

    train_augmentation = v2.Compose([
        v2.ToDtype(torch.float32, scale=True),
        v2.RandomHorizontalFlip(p=0.5),
        v2.RandomRotation(degrees=15),
        #v2.RandomResizedCrop(size=(224, 224), scale=(0.8, 1.0)),
        #v2.RandomApply([v2.ColorJitter(brightness=0.2, contrast=0.35, saturation=0.1)], p=0.25),
        v2.Normalize(mean=efficientnetv2_b0.pretrained_cfg["mean"], std=efficientnetv2_b0.pretrained_cfg["std"]),
    ])

    train = torch.utils.data.DataLoader(PrepareDataset(cags.train, train_augmentation), batch_size=args.batch_size, shuffle=True)
    dev = torch.utils.data.DataLoader(PrepareDataset(cags.dev, preprocessing), batch_size=args.batch_size, shuffle=False)
    test = torch.utils.data.DataLoader(PrepareDataset(cags.test, preprocessing), batch_size=args.batch_size, shuffle=False)
    

    # TODO: Create the model and train it.
    model = Model(args, efficientnetv2_b0)

    optimizer = torch.optim.Adam([{'params': model.feature_extractor.parameters(), 'lr': 0.00001},
                                  {'params': model.decoder.parameters(), 'lr': 0.0015}], weight_decay=0.0001)    
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, 
                                                    T_max = len(train)*args.epochs,
                                                    eta_min = 0.0)

    # TODO: Configure the model for training.
    model.configure(
        optimizer=optimizer,
        scheduler=scheduler,
        loss = torch.nn.BCEWithLogitsLoss(),
        metrics={
            "accuracy": cags.MaskIoUMetric(from_logits=True),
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
                torch.save(model.state_dict(), os.path.join(args.logdir, "cags_segmentation_model.pt"))


    os.makedirs(args.logdir, exist_ok=True)
    if f"{args.model}.json" in os.listdir():
        model.load_config(f"{args.logdir}/{args.model}.json")
        model.load_weights(f"{args.logdir}/{args.model}.pt.json")
    else:
        early_stopping = EarlyStopping("dev_accuracy")
        logits = model.fit(train, dev=dev, epochs=args.epochs, callbacks=[early_stopping])
        model.save_weights(os.path.join(args.logdir, f"{args.model}.pt"))
        model.load_state_dict(torch.load(os.path.join(args.logdir, "cags_segmentation_model.pt"), map_location="cpu"))

    # Generate test set annotations, but in `args.logdir` to allow parallel execution.
    os.makedirs(args.logdir, exist_ok=True)
    with open(os.path.join(args.logdir, "cags_segmentation.txt"), "w", encoding="utf-8") as predictions_file:
        # TODO: Perform the prediction on the test data. The line below assumes you have
        # a dataloader `test` where the individual examples are `(image, target)` pairs.
        for mask in model.predict(test, data_with_labels=True):
            zeros, ones, runs = 0, 0, []
            for pixel in np.reshape(mask >= 0.0, [-1]):
                if pixel:
                    if zeros or (not zeros and not ones):
                        runs.append(zeros)
                        zeros = 0
                    ones += 1
                else:
                    if ones:
                        runs.append(ones)
                        ones = 0
                    zeros += 1
            runs.append(zeros + ones)
            print(*runs, file=predictions_file)


if __name__ == "__main__":
    main_args = parser.parse_args([] if "__file__" not in globals() else None)
    main(main_args)
