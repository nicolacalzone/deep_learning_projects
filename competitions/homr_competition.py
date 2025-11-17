#!/usr/bin/env python3

# 1ac5d633-f96f-42a3-846d-31bcb01d041f
# dcccc1fa-279b-4457-982e-6d6df14fee2f
# 20063eb1-5209-456f-85a3-34b6aa4ff9da

import argparse
import datetime
import os
import re

import torch
import torch.nn.functional as F

import npfl138
npfl138.require_version("2425.12")
from npfl138.datasets.homr_dataset import HOMRDataset

# TODO: Define reasonable defaults and optionally more parameters.
# Also, you can set the number of threads to 0 to use all your CPU cores.
parser = argparse.ArgumentParser()
parser.add_argument("--batch_size", default=64, type=int, help="Batch size.")
parser.add_argument("--epochs", default=30, type=int, help="Number of epochs.")
parser.add_argument("--seed", default=42, type=int, help="Random seed.")
parser.add_argument("--threads", default=1, type=int, help="Maximum number of threads to use.")
parser.add_argument("--dropout", default=0.3, type=float, help="Dropout rate for the model.")
parser.add_argument("--rnn_dim", default=256, type=int, help="RNN hidden size.")
parser.add_argument("--rnn_layers", default=3, type=int, help="Number of RNN layers.")
parser.add_argument("--tw", default=3, type=int, help="Temporal window size for the RNN.")
parser.add_argument("--cs", default=3, type=int, help="Convolutional kernel size.")
parser.add_argument("--lr", default=1e-3, type=float, help="Learning rate for the optimizer.")
parser.add_argument("--logdir", default="logs", type=str, help="Directory to save logs and predictions.")

args = parser.parse_args([] if "__file__" not in globals() else None)

class TrainableDataset(npfl138.TransformedDataset):
    def transform(self, sample) -> tuple[torch.Tensor, torch.Tensor]:
        image = sample['image']  
        
        # fix the height of the image to 128 pixels
        if image.shape[1] != 128:
            ## Resize the image to 128 pixels height while keeping the aspect ratio
            height, width = image.shape[1], image.shape[2]
            new_width = int(width * (128 / height))
            image = torch.nn.functional.interpolate(image.unsqueeze(0), size=(128, new_width), mode='bilinear', align_corners=False).squeeze(0)
        # Convert the image to grayscale if it has 3 channels
        if image.shape[0] == 3:
            image = image.mean(dim=0, keepdim=True)
        
        image = image.to(torch.float32) / 255
        marks = sample['marks']
        return image, marks

    def collate(self, batch):
        images, marks = zip(*batch)
        
        # For images: pad width dimension to make all images same size
        # Find max width in the batch
        max_width = max(img.shape[-1] for img in images)
        
        padded_images = []
        for img in images:
            # Pad width dimension to max_width
            pad_width = max_width - img.shape[-1]
            # Pad: (left, right, top, bottom) - we only pad right side
            padded_img = torch.nn.functional.pad(img, (0, pad_width, 0, 0), value=0)
            padded_images.append(padded_img)
        
        # Stack into batch tensor - this creates [batch_size, channels, height, width]
        padded_images = torch.stack(padded_images, dim=0)
        
        # For marks: use pad_sequence with padding_value=0 (which is different from blank)
        # The blank token index is len(MARK_NAMES) but padding should be 0
        padded_marks = torch.nn.utils.rnn.pad_sequence(marks, batch_first=True, padding_value=0)

        return padded_images, padded_marks

class Model(npfl138.TrainableModule):
    def __init__(self) -> None:
        super(Model, self).__init__()

        # CNN backbone similar to working homr_rocco.py model
        self.cnn = torch.nn.Sequential(
            # Conv Block 1
            torch.nn.Conv2d(1, 64, kernel_size=3, stride=1, padding=1),
            torch.nn.BatchNorm2d(64),
            torch.nn.ReLU(inplace=True),
            torch.nn.MaxPool2d(kernel_size=(2, 2)),  # H/2, W/2
            
            # Conv Block 2
            torch.nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            torch.nn.BatchNorm2d(128),
            torch.nn.ReLU(inplace=True),
            torch.nn.MaxPool2d(kernel_size=(2, 2)),  # H/4, W/4
            
            # Conv Block 3
            torch.nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1),
            torch.nn.BatchNorm2d(256),
            torch.nn.ReLU(inplace=True),
            torch.nn.MaxPool2d(kernel_size=(2, 1)),  # H/8, W/4
            
            # Conv Block 4
            torch.nn.Conv2d(256, 512, kernel_size=3, stride=1, padding=1),
            torch.nn.BatchNorm2d(512),
            torch.nn.ReLU(inplace=True),
            torch.nn.MaxPool2d(kernel_size=(2, 1)),  # H/16, W/4
        )
        
        # Multi-layer bidirectional RNN with residual connections
        self.input_projection = torch.nn.Linear(512, args.rnn_dim)
											
        
																				  
											

								   
													   
															   

																			 
																				   
																													
																						   
		
        # Create multiple RNN layers with residual connections
        self.rnn_layers = torch.nn.ModuleList()
        for i in range(args.rnn_layers):
            # First layer takes rnn_dim input, subsequent layers take rnn_dim*2 (bidirectional output)
            input_size = args.rnn_dim if i == 0 else args.rnn_dim * 2
            self.rnn_layers.append(
                torch.nn.LSTM(input_size, args.rnn_dim, num_layers=1, 
                             bidirectional=True, batch_first=True)
            )
        
        # Layer normalization for each RNN layer
        self.layer_norms = torch.nn.ModuleList()
        for i in range(args.rnn_layers):
            self.layer_norms.append(torch.nn.LayerNorm(args.rnn_dim * 2))
									 
						 
							 
															
		  
        
        # Dropout for regularization
        self.dropout = torch.nn.Dropout(args.dropout)
												 
										
										 
							 
								 
																
			  
        
        # Output projection (rnn_dim*2 from bidirectional)
        rnn_output_size = args.rnn_dim * 2  # Bidirectional doubles the output size
        
        # Vocabulary size includes blank token
        # Use homr.MARKS as blank index (last position)
        vocab_size_with_blank = len(HOMRDataset.MARK_NAMES) + 1
		  

											
        self.output = torch.nn.Linear(rnn_output_size, vocab_size_with_blank)
        
        # CTC Loss - use homr.MARKS as blank index (following homr_rocco.py)
        self.blank_idx = len(HOMRDataset.MARK_NAMES)
        self.ctc_loss = torch.nn.CTCLoss(blank=self.blank_idx, reduction='mean', zero_infinity=True)

    def forward(self, x):
        # x shape: [batch_size, channels, height, width]
        # CNN features extraction
        conv_features = self.cnn(x)  # [B, 512, H/16, W/4]
										   
											   

											  
										  
											   

											  
										  
											   
        
        # Collapse height dimension by max pooling (like in homr_rocco.py)
        b, c, h, w = conv_features.size()
        conv_features = torch.nn.functional.max_pool2d(conv_features, kernel_size=(h, 1))  # [B, 512, 1, W/4]
        conv_features = conv_features.squeeze(2)  # [B, 512, W/4]
        
															  
										 

        # Prepare for RNN: treat width as sequence
        conv_features = conv_features.permute(0, 2, 1)  # [B, W/4, 512]
        
        # Project to RNN dimension
        rnn_input = self.input_projection(conv_features)  # [B, W/4, rnn_dim]
        
        # Process through multiple RNN layers with residual connections
        x = rnn_input
        for i, (rnn_layer, layer_norm) in enumerate(zip(self.rnn_layers, self.layer_norms)):
            rnn_output, _ = rnn_layer(x)  # [B, W/4, rnn_dim*2] (bidirectional)
            rnn_output = layer_norm(rnn_output)
            rnn_output = self.dropout(rnn_output)
            
            # Residual connection: project to match dimensions if needed
            if i == 0:
                # First layer: need to project input to match bidirectional output
                x_projected = torch.cat([x, x], dim=-1)  # [B, W/4, rnn_dim*2]
                x = rnn_output + x_projected
            else:
                # Subsequent layers: direct residual connection (both are rnn_dim*2)
                x = rnn_output + x
        
        # Final output from RNN layers
        rnn_output = x
        
        # Output projection
        output = self.output(rnn_output)  # [B, W/4, vocab_size]
						   
									  
        
													  
							   
		
																		
												
														
																		   
							   
										  
			
									 
							

												
						   
													 

        return output
    
    def compute_loss(self, y_pred: torch.Tensor, y_true: torch.Tensor, *args) -> torch.Tensor:
        # y_pred shape: [batch_size, seq_len, vocab_size]
        # y_true shape: [batch_size, target_len]
        
        # Handle case where y_true is 1D (single sample)
        if y_true.dim() == 1:
            y_true = y_true.unsqueeze(0)
        
        # Get dimensions
        batch_size, max_time, vocab_size = y_pred.size()
        
        # Prepare for CTC loss
        log_probs = y_pred.log_softmax(2)  # [B, T, vocab_size]
        log_probs = log_probs.permute(1, 0, 2)  # [T, B, vocab_size] - CTC expects this format
        
        # All sequences have same length after padding
        input_lengths = torch.full((batch_size,), max_time, dtype=torch.long)
        
        # Target lengths (excluding padding - use blank_idx instead of 0)
        # Note: We need to filter out the blank tokens properly
        target_lengths = (y_true != 0).sum(dim=1)  # Count non-zero tokens
        
        # CTC loss expects targets as 1D tensor with concatenated sequences
        targets = y_true[y_true != 0]  # Remove padding (0 tokens)
        
																				
																				  

															  
																														
																								 

														 
					
									   
											  
														
																			   

        loss = self.ctc_loss(
            log_probs=log_probs,
            targets=targets,
            input_lengths=input_lengths.cpu(),
            target_lengths=target_lengths.cpu()
        )
        
        return loss
    
    def greedy_decode(self, output):
        """Greedy CTC decoding for a single sequence (from homr_rocco.py)"""
        _, predicted = output.max(1)
        
        # Remove blanks and merge repeated
        decoded = []
        previous = self.blank_idx
        for p in predicted:
            p = p.item()
            if p != self.blank_idx and p != previous:
                decoded.append(p)
            previous = p
        
        return decoded
    
    def validation_step(self, batch, batch_idx):
        """Custom validation step for better evaluation"""
        images, targets = batch
        outputs = self(images)
        
        # Compute validation loss
        loss = self.compute_loss(outputs, targets)
        
        return {"val_loss": loss}

class EarlyStopping:
    def __init__(self, metric, mode='min'):
        self.metric = metric
        self.mode = mode
        if mode == 'min':
            self.best = float("inf")
            self.is_better = lambda current, best: current < best
        else:
            self.best = float("-inf")
            self.is_better = lambda current, best: current > best
        self.state_dict = None
    
    def __call__(self, model, epoch, logs):
        current = logs[self.metric]
        if self.is_better(current, self.best):
            self.best = current
            torch.save(model.state_dict(), os.path.join(args.logdir, "model.pt"))
            print(f"Epoch {epoch}: New best {self.metric}: {current:.6f} - Model saved.")

def main() -> None:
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
    # - "image", a `[1, HEIGHT, WIDTH]` tensor of `torch.uint8` values in [0-255] range,
    # - "marks", a `[num_marks]` tensor with indices of marks on the image.
    # Using `decode_on_demand=True` loads just the raw dataset (~500MB of undecoded PNG images)
    # and then decodes them on every access. Using `decode_on_demand=False` decodes the images
    # during loading, resulting in much faster access, but requires ~5GB of memory.
    homr = HOMRDataset(decode_on_demand=True)

    train = TrainableDataset(homr.train)
    test = TrainableDataset(homr.test)
    dev = TrainableDataset(homr.dev)

    train_loader = train.dataloader(batch_size=args.batch_size, shuffle=True)

    train_len = len(train)
    train_loader_len = len(train_loader)
    print("Train set size:", train_len)
    print("Test set size:", len(test))
    print("Validation set size:", len(dev))

    # print('Original image shape:', sample['image'].shape) >> Original image shape: torch.Size([1, 84, 900])
    # print('Original marks shape:', sample['marks'].shape) >> Original marks shape: torch.Size([25])


    ## Visualize first 4 samples from the training set.
    # import matplotlib.pyplot as plt
    # plt.figure(figsize=(15, 3))
    # for i in range(4):
    #     image, marks = train[i]
    #     plt.subplot(1, 4, i + 1)
    #     plt.imshow(image.squeeze().numpy(), cmap='gray')
    #     plt.title("Marks: " + ", ".join(homr.MARK_NAMES[mark.item()] for mark in marks))
    #     plt.axis('off')
    # plt.tight_layout()
    # plt.show()
    
    # TODO: Create the model and train it
    model = Model()

    model = model.to(torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    # Use a scheduler that doesn't need metrics during step() calls
    #scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)
																   
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, 
                                                    T_max = train_loader_len * args.epochs,
                                                    eta_min = 0)
    print(f"Device: {model.device}")
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Vocabulary: {len(HOMRDataset.MARK_NAMES)} marks + 1 blank = {len(HOMRDataset.MARK_NAMES) + 1}")
    print(f"Blank index: {model.blank_idx}")

    model.configure(
        optimizer=optimizer,
        scheduler=scheduler,
        loss=model.compute_loss,
        metrics={},
        logdir=args.logdir,
    )

    # Initialize early stopping - minimize validation loss
    early_stopping = EarlyStopping(metric="val_loss", mode='min')

    # Create explicit DataLoaders with our custom collate function
    train_loader = torch.utils.data.DataLoader(
        train, 
        batch_size=args.batch_size, 
        shuffle=True, 
        collate_fn=train.collate
    )
    
    dev_loader = torch.utils.data.DataLoader(
        dev, 
        batch_size=args.batch_size, 
        shuffle=False, 
        collate_fn=dev.collate
    )

    # Custom training loop with early stopping
    model.train()
    best_val_loss = float('inf')
    
    for epoch in range(args.epochs):
        # Training phase
        epoch_train_loss = 0
        model.train()
        for batch_idx, (images, targets) in enumerate(train_loader):
            images = images.to(model.device)
            targets = targets.to(model.device)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = model.compute_loss(outputs, targets)
            loss.backward()
            optimizer.step()
            scheduler.step()
            
            epoch_train_loss += loss.item()
        
        avg_train_loss = epoch_train_loss / len(train_loader)
        
        # Validation phase
        model.eval()
        epoch_val_loss = 0
        with torch.no_grad():
            for images, targets in dev_loader:
                images = images.to(model.device)
                targets = targets.to(model.device)
                outputs = model(images)
                loss = model.compute_loss(outputs, targets)
                epoch_val_loss += loss.item()
        
        avg_val_loss = epoch_val_loss / len(dev_loader)
        
        print(f"Epoch {epoch+1}/{args.epochs}: Train Loss: {avg_train_loss:.6f}, Val Loss: {avg_val_loss:.6f}")
        
        # Early stopping check
        logs = {"val_loss": avg_val_loss}
        early_stopping(model, epoch+1, logs)
        
        # Update best validation loss
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss

    # Load the best model for inference
    best_model_path = os.path.join(args.logdir, "model.pt")
    if os.path.exists(best_model_path):
        model.load_state_dict(torch.load(best_model_path))
        print(f"Loaded best model with validation loss: {early_stopping.best:.6f}")

    # Generate test set annotations, but in `args.logdir` to allow parallel execution.
    os.makedirs(args.logdir, exist_ok=True)
    with open(os.path.join(args.logdir, "homr_competition.txt"), "w", encoding="utf-8") as predictions_file:
        # Predict the sequences of recognized marks using improved CTC decoding
        model.eval()
        predictions = []
        
        test_loader = torch.utils.data.DataLoader(test, batch_size=args.batch_size, 
                                                 collate_fn=test.collate, shuffle=False)
        
        with torch.no_grad():
            for images, _ in test_loader:
                images = images.to(model.device)
                
                # Get model predictions
                outputs = model(images)  # [batch_size, seq_len, vocab_size]
                
                # Use improved greedy decoding from homr_rocco.py
                for output in outputs:
                    decoded = model.greedy_decode(output)
                    # Filter to valid range (1 to MARKS-1) - exclude blank and padding
                    decoded = [d for d in decoded if 0 < d < len(HOMRDataset.MARK_NAMES)]
																  
																			   
					
																			  
								
									 
											   
											
																		  
															  
												 
										  
					
                    predictions.append(decoded)

        for sequence in predictions:
            print(" ".join(homr.MARK_NAMES[mark] for mark in sequence), file=predictions_file)


if __name__ == "__main__":
    #main_args = parser.parse_args([] if "__file__" not in globals() else None)
    #main(main_args)
    main()