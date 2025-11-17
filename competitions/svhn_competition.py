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
import torchvision.ops as v2ops

import bboxes_utils
import npfl138
npfl138.require_version("2425.6.1")
from npfl138.datasets.svhn import SVHN

# TODO: Define reasonable defaults and optionally more parameters.
# Also, you can set the number of threads to 0 to use all your CPU cores.
parser = argparse.ArgumentParser()
parser.add_argument("--batch_size", default=16, type=int, help="Batch size.")
parser.add_argument("--epochs", default=2, type=int, help="Number of epochs.")
parser.add_argument("--seed", default=42, type=int, help="Random seed.")
parser.add_argument("--threads", default=1, type=int, help="Maximum number of threads to use.")
parser.add_argument("--model", default="svhn_0.pt", type=str, help="Output model path.")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class PrepareDataset(torch.utils.data.Dataset):
    def __init__(self, dataset: SVHN.Dataset, augmentation_fn=None):
        self._dataset = dataset
        self._augmentation_fn = augmentation_fn
    
    def __len__(self):
        return len(self._dataset)
    
    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        image = self._dataset[index]["image"]
        classes = self._dataset[index]["classes"] # Gold classes
        bboxes = self._dataset[index]["bboxes"]

        if self._augmentation_fn is not None:
            image = self._augmentation_fn(image)
        
        return (image, classes, bboxes)
    
class Decoder(torch.nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__()

        # COMMON LAYERS
        self.common = torch.nn.Sequential(
            # First shared layer
            torch.nn.Conv2d(1280, 512, kernel_size=3, padding=1, bias=False),
            torch.nn.BatchNorm2d(512),
            torch.nn.ReLU(),
            # Second shared layer
            torch.nn.Conv2d(512, 256, kernel_size=3, padding=1, bias=False),
            torch.nn.BatchNorm2d(256),
            torch.nn.ReLU(),
        )
        
        # CLASSIFICATION
        # 256 -> 11
        self.classification_head = torch.nn.Sequential(
            torch.nn.Conv2d(256, 256, kernel_size=3, padding=1, bias=False),
            torch.nn.BatchNorm2d(256),
            torch.nn.ReLU(),
            torch.nn.Conv2d(256, 11, kernel_size=3, padding=1) # Final classification layer
        )

        # BOXES
        # 256 -> 4
        self.box_head = torch.nn.Sequential(
            torch.nn.Conv2d(256, 256, kernel_size=3, padding=1, bias=False),
            torch.nn.BatchNorm2d(256),
            torch.nn.ReLU(),
            torch.nn.Conv2d(256, 4, kernel_size=3, padding=1) # Final regression layer
        )

    def forward(self, x):

        x = self.common(x)

        digits = self.classification_head(x)
        boxes = self.box_head(x)

        return digits, boxes

    
class Model(npfl138.TrainableModule):
    def __init__(self, args: argparse.Namespace, pretrained_model, init_features, image_size=224) -> None:
        super().__init__()
        self.args = args
        self.image_size = image_size
        init_f_112, init_f_56, init_f_28, init_f_14, init_f_7 = init_features
        self.feature_extractor = pretrained_model

        for param in self.feature_extractor.parameters():
                param.requires_grad = False

        self.decoder = Decoder()

        self.feature_map_size = 7  
        stride = self.image_size // self.feature_map_size  # 224//7 = 32

        all_anchors = []
        for i in range(self.feature_map_size):
            for j in range(self.feature_map_size):
                top = i * stride
                left = j * stride
                bottom = top + stride
                right = left + stride
                all_anchors.append([top, left, bottom, right])
        self.register_buffer("anchors", torch.tensor(all_anchors, dtype=torch.float32))
        #self.anchors = torch.tensor(all_anchors, dtype=torch.float32) # shape [49,4], v pixelech.
								   

        # -----------------------------------------------------
        # 2) Definice "head" (hlavy). 
        #    - Potřebujeme predikovat pro každou pozici 7x7:
        #      (a) klasifikační logity pro 11 tříd (10 číslic + background)
        #      (b) regresi (4 parametry) bounding boxu
        #    - Dohromady 15 kanálů, ale typicky se to oddělí do dvou větví.
        # -----------------------------------------------------
        # Vrstva zmenší 1280 -> např. 256 a z 256 -> (11+4).

    def forward(self, x):
        """
        Vstup: batch obrázků tvaru [B,3,224,224]
        Výstup: 
          - cls_logits: [B, 49, 11] klasifikační logity pro 49 anchorů (každý 11 tříd)
          - box_preds:  [B, 49, 4]  bounding box offsety (RCNN parametrizace) pro 49 anchorů
        """
        self.eval()
        with torch.no_grad():
								
            x, features = self.feature_extractor.forward_intermediates(x)  # timm: out tvar [B,1280,7,7]

        self.train()

        class_out, box_out = self.decoder(x)  # [B,256,7,7]

        # Převedeme [B,11,7,7] -> [B,49,11]
        B = class_out.shape[0]
        class_out = class_out.flatten(start_dim=2)  # [B,11,49]
        class_out = class_out.permute(0,2,1)        # [B,49,11]

        # Převedeme [B,4,7,7]  -> [B,49,4]
        box_out = box_out.flatten(start_dim=2)  # [B,4,49]
        box_out = box_out.permute(0,2,1)        # [B,49,4]

        return class_out, box_out
    
    def compute_loss(self, y_pred, y, *xs):
        clasification_out, box_out = y_pred
        gold_classes, gold_bboxes, _ = y

        batch_size = clasification_out.shape[0]
        total_clasification_loss = 0
        total_regression_loss = 0

        device = clasification_out.device
        for i in range(batch_size):
            anchor_classes, anchor_bboxes = bboxes_utils.bboxes_training(
                self.anchors,
                gold_classes[i],
                gold_bboxes[i],
                iou_threshold=0.5)
            # anchor_classes shape [49], background=0 a (1+digit)
            # anchor_bboxes shape [49, 4]
            
            anchor_classes = anchor_classes.to(device)
            anchor_bboxes = anchor_bboxes.to(device)

            # CrossEntropy Loss.
            cross_loss = torch.nn.functional.cross_entropy(clasification_out[i], anchor_classes)

            # SmoothL1 -> only if class != 0 (anchor is not background)
            fg_mask = (anchor_classes != 0)
            if fg_mask.any():
                reg_loss = torch.nn.functional.smooth_l1_loss(box_out[i][fg_mask], anchor_bboxes[fg_mask])
            else:
                reg_loss = torch.tensor(0.0, device=device)

            total_clasification_loss += cross_loss 
            total_regression_loss += reg_loss

        
        # normalization over batch
        total_clasification_loss /= batch_size
        total_regression_loss /= batch_size

        return total_regression_loss + total_clasification_loss
    
    def predict(self, dataloader, data_with_labels=False) -> list[tuple[list[int], list[list[float]]]]:
        """
        Predicts the digits and their bounding boxes on the test set.

        @params dataloader: DataLoader for the test set.
        @params data_with_labels: If True, the dataloader returns labels and bboxes.
        @returns list[tuple[list[int], list[list[float]]]]: A list of tuples, where each tuple contains:
            - A list of predicted classes (digits).
            - A list of predicted bounding boxes, where each box is represented as a list of 4 floats [top, left, bottom, right].
        
        @note return type is needed because SVHN.evaluate() requires Sequence[tuple[list[int], list[BBox]]]
        """
        # predict how many digits? - predict bbox positions - also non fixed number of anchors 
        # non-maximum suppression after conversion to pixels from the raw predictions of the network
        # having rescaled to 224 224 now I need to rescale them back to original image size 
        
        results = []
        
        self.eval()
        device = next(self.parameters()).device
        
        with torch.no_grad():
            for batch in dataloader:

                images = batch[0]  
                original_sizes = batch[1][2] # Original image sizes

                images = images.to(device)
                cls_logits, box_deltas = self.forward(images)
                
                for i in range(len(images)):
                    # Get predictions for single image
                    img_cls_logits = cls_logits[i]  # Shape: [49, 11]
                    img_box_deltas = box_deltas[i]  # Shape: [49, 4]
                    
                    # Convert to probabilities and get predicted class
                    cls_probs = torch.softmax(img_cls_logits, dim=1)
                    max_probs, pred_classes = torch.max(cls_probs, dim=1)  # Shape: [49]
                    
                    # Filter out background predictions (class 0)
                    fg_mask = pred_classes > 0
                    
                    if not fg_mask.any():
                        results.append(([], []))
                        continue
                    
                    # Get foreground predictions
                    fg_classes = pred_classes[fg_mask] - 1  # Adjust class index (0-9)
                    fg_probs = max_probs[fg_mask]
                    fg_anchors = self.anchors[fg_mask]
                    fg_deltas = img_box_deltas[fg_mask]  # Use img_box_deltas, not box_deltas
                    
												  
                    pred_boxes = bboxes_utils.bboxes_from_rcnn(fg_anchors, fg_deltas)

                    # Convert boxes to xyxy format for NMS
                    boxes_xyxy = torch.stack([
                        pred_boxes[:, 1],  # left -> x1
                        pred_boxes[:, 0],  # top -> y1
                        pred_boxes[:, 3],  # right -> x2
                        pred_boxes[:, 2],  # bottom -> y2
                    ], dim=1)
                    
                    # Apply NMS
                    keep_indices = v2ops.nms(boxes_xyxy, fg_probs, iou_threshold=0.3)
                    
                    final_boxes = pred_boxes[keep_indices]
                    final_classes = fg_classes[keep_indices]
                    
                    # Scale boxes to original image size
                    if isinstance(original_sizes[i], tuple):
                        orig_h, orig_w = original_sizes[i]
                        scale_h, scale_w = orig_h / 224, orig_w / 224
                    else:
                        # Handle case where original_sizes might be a tensor
                        scale_h = original_sizes[i][0].item() / 224
                        scale_w = original_sizes[i][1].item() / 224
                    
                    # Apply scaling
                    final_boxes[:, 0] *= scale_h  # top
                    final_boxes[:, 1] *= scale_w  # left
                    final_boxes[:, 2] *= scale_h  # bottom
                    final_boxes[:, 3] *= scale_w  # right
                    
                    # Convert to Python types
                    results.append((
                        final_classes.cpu().tolist(),
                        final_boxes.cpu().tolist()
                    ))
        
        return results


    
 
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
    # - "image", a `[3, SIZE, SIZE]` tensor of `torch.uint8` values in [0-255] range,
    # - "classes", a `[num_digits]` PyTorch vector with classes of image digits,
    # - "bboxes", a `[num_digits, 4]` PyTorch vector with bounding boxes of image digits.
    # The `decode_on_demand` argument can be set to `True` to save memory and decode
    # each image only when accessed, but it will most likely slow down training.
    svhn = SVHN(decode_on_demand=False)

    # Load the EfficientNetV2-B0 model without the classification layer.
    # Apart from calling the model as in the classification task, you can call it using
    #   output, features = efficientnetv2_b0.forward_intermediates(batch_of_images)
    # obtaining (assuming the input images have 224x224 resolution):
    # - `output` is a `[N, 1280, 7, 7]` tensor with the final features before global average pooling,
    # - `features` is a list of intermediate features with resolution 112x112, 56x56, 28x28, 14x14, 7x7.
    efficientnetv2_b0 = timm.create_model("tf_efficientnetv2_b0.in1k", pretrained=True, num_classes=0)

    output, features = efficientnetv2_b0.forward_intermediates(torch.zeros(1, 3, 224, 224))

    # Create a simple preprocessing performing necessary normalization.
    preprocessing = v2.Compose([
        v2.Resize([224, 224]), #FIXME --> rescale the boxes too # or PAD... but it's not a too better idea

        v2.ToDtype(torch.float32, scale=True),  # The `scale=True` also rescales the image to [0, 1].
        v2.Normalize(mean=efficientnetv2_b0.pretrained_cfg["mean"], std=efficientnetv2_b0.pretrained_cfg["std"]),
    ])

    def custom_collate(batch):
        images = []
        classes = []
        bboxes = []
        original_sizes = []  # Collect original image dimensions

        max_len = max(len(example["classes"]) for example in batch)

        for example in batch:
            original_h, original_w = example["image"].shape[1:3]
            img = preprocessing(example["image"])
            cls = example["classes"]
            box = example["bboxes"].clone()
            
            scale_h, scale_w = 224 / original_h, 224 / original_w

            box = box.to(dtype=torch.float32)
            box[:, 0] *= scale_h # top
            box[:, 1] *= scale_w # left
            box[:, 2] *= scale_h # bottom
            box[:, 3] *= scale_w # right
            
            pad_cls = torch.cat([cls, torch.full((max_len - len(cls),), -1, dtype=cls.dtype)])
            pad_box = torch.cat([box, torch.zeros(max_len - len(box), 4, dtype=box.dtype)])
            
            images.append(img)
            classes.append(pad_cls)
            bboxes.append(pad_box)
            original_sizes.append((original_h, original_w))

        images = torch.stack(images).to(device)
        classes = torch.stack(classes).to(device)
        bboxes = torch.stack(bboxes).to(device)
        
        # Convert original_sizes to a tensor if needed by your predict method
        original_sizes_tensor = torch.tensor(original_sizes).to(device)

																					   
											 
														   
		
																	 
        return images, (classes, bboxes, original_sizes_tensor)

    train = torch.utils.data.DataLoader(svhn.train, batch_size=args.batch_size, collate_fn=custom_collate)
    dev = torch.utils.data.DataLoader(svhn.dev, batch_size=args.batch_size, collate_fn=custom_collate)
    test = torch.utils.data.DataLoader(svhn.test, batch_size=args.batch_size, collate_fn=custom_collate)

    # TODO: Create the model and train it.
    model = Model(args, efficientnetv2_b0, features)
    model.to(device)

    optimizer = torch.optim.Adam(model.parameters())
        
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, 
                                                        T_max = len(train)*args.epochs,
                                                        eta_min = 0)

    # TODO: Configure the model for training.
    model.configure(
        optimizer=optimizer,
        scheduler=scheduler,
        loss=model.compute_loss,
        metrics={}, #"accuracy": torchmetrics.Accuracy(task="multiclass", num_classes=11)
        logdir=args.logdir,
    )

    class SVHNEvaluation():
        def __init__(self, dataloader, svhn_dataset):
            self.dataloader = dataloader
            self.dataset = svhn_dataset

        def __call__(self, model, epoch, logs):
            preds = model.predict(self.dataloader)
            logs["accuracy"] = SVHN.evaluate(self.dataset, preds, iou_threshold=0.5)
                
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
        svhn_eval_cb = SVHNEvaluation(dev, svhn.dev)
        early_stop_cb = EarlyStopping("accuracy")
        model.fit(train, dev=dev, epochs=args.epochs, callbacks=[svhn_eval_cb, early_stop_cb])

        model.load_state_dict(torch.load(os.path.join(args.logdir, "model.pt"), map_location="cpu", weights_only=False))
        model.save_config(f"{args.model}.json", args=args)
        model.save_weights(args.model)

    # Generate test set annotations, but in `args.logdir` to allow parallel execution.
    with open(os.path.join(args.logdir, "svhn_competition.txt"), "w", encoding="utf-8") as predictions_file:
        # TODO: Predict the digits and their bounding boxes on the test set.
        # Assume that for a single test image we get
        # - `predicted_classes`: a 1D array with the predicted digits,
        # - `predicted_bboxes`: a [len(predicted_classes), 4] array with bboxes;
        for predicted_classes, predicted_bboxes in model.predict(test, data_with_labels=True):
            output = []
            for label, bbox in zip(predicted_classes, predicted_bboxes):
                output += [int(label)] + list(map(float, bbox))
            print(*output, file=predictions_file)


if __name__ == "__main__":
    main_args = parser.parse_args([] if "__file__" not in globals() else None)
    main(main_args)
