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
import torchmetrics
import transformers

import npfl138
npfl138.require_version("2425.10")
from npfl138.datasets.reading_comprehension_dataset import ReadingComprehensionDataset

parser = argparse.ArgumentParser()
parser.add_argument("--batch_size", default=10, type=int, help="Batch size.")
parser.add_argument("--epochs", default=2, type=int, help="Number of epochs.")
parser.add_argument("--seed", default=42, type=int, help="Random seed.")
parser.add_argument("--threads", default=1, type=int, help="Maximum number of threads to use.")
parser.add_argument("--logdir", default="logs", type=str, help="Log directory.")

tokenizer = transformers.AutoTokenizer.from_pretrained("ufal/robeczech-base")
pad = tokenizer.pad_token_id

class TrainableDataset(npfl138.TransformedDataset):
    def __init__(self, dataset: list, is_test: bool = False) -> None:
        super().__init__(dataset)
        self.is_test = is_test

    def transform(self, example) -> dict:
        model_inputs = (
            example["input_ids"],
            example["attention_mask"]
        )

        if self.is_test:
            # For test data, we don't have start/end tokens
            targets = (None, None)
        else:
            # For training/dev data, we have start/end tokens
            targets = (example["start_token"], example["end_token"])

        return model_inputs, targets

    def collate(self, batch) -> tuple[tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]:
        model_inputs, targets = zip(*batch)
        input_ids, attention_masks = zip(*model_inputs)

        # Pad sequences
        padded_input_ids = torch.nn.utils.rnn.pad_sequence(
            input_ids, 
            batch_first=True, 
            padding_value=pad
        )

        padded_attention_masks = torch.nn.utils.rnn.pad_sequence(
            attention_masks, 
            batch_first=True, 
            padding_value=pad  # Use 0 for attention mask padding
        )

        if self.is_test:
            # For test data, return None for targets
            starts = None
            ends = None
        else:
            # For training/dev data, properly format the targets
            # Unzip the targets tuple into starts and ends lists
            starts_list = []
            ends_list = []
            for start, end in targets:
                starts_list.append(start)
                ends_list.append(end)
            starts = torch.tensor(starts_list, dtype=torch.long)
            ends = torch.tensor(ends_list, dtype=torch.long)

        return (padded_input_ids, padded_attention_masks), (starts, ends)


    
class Model(npfl138.TrainableModule):
    def __init__(self, robeczech: transformers.PreTrainedModel, dataset: ReadingComprehensionDataset.Dataset) -> None:
        super().__init__()
        
        ## vars
        self.robeczech = robeczech
        self.dataset = dataset
        
        ## layers
        self.start_classifier = torch.nn.Linear(robeczech.config.hidden_size, 1)  # Output single logit per token
        self.end_classifier = torch.nn.Linear(robeczech.config.hidden_size, 1)    # Output single logit per token
        
    def forward(self, input_ids, attention_mask) -> tuple[torch.Tensor, torch.Tensor]:
        # Move input tensors to the same device as the model
        input_ids = input_ids.to(self.robeczech.device)
        attention_mask = attention_mask.to(self.robeczech.device)

        attention_mask = (input_ids != pad).long()

        # self.eval()
        # with torch.no_grad():
        outputs = self.robeczech(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_dict=True,
        )
        hidden = outputs.last_hidden_state

        start_logits = self.start_classifier(hidden).squeeze(-1)  # (B, L)
        end_logits = self.end_classifier(hidden).squeeze(-1)      # (B, L)
        
        # Return both sets of logits
        return start_logits, end_logits
    
    # def compute_loss(self, y_pred, y, *xs) -> torch.Tensor:
    #     start_logits, end_logits = y_pred
    #     start_positions, end_positions = y

    #     start_loss = torch.nn.functional.cross_entropy(start_logits, start_positions)
    #     end_loss = torch.nn.functional.cross_entropy(end_logits, end_positions)

    #     total_loss = (start_loss + end_loss) / 2
        
    #     return total_loss

    def compute_loss(self, y_pred, y, *xs) -> torch.Tensor:
        start_logits, end_logits = y_pred
        start_positions, end_positions = y

        # Create a mask for valid predictions (where start <= end)
        batch_size = start_logits.size(0)
        sequence_length = start_logits.size(1)
        
        # Create indices matrices
        start_idx = torch.arange(sequence_length).unsqueeze(0).expand(batch_size, -1).to(start_logits.device)
        end_idx = torch.arange(sequence_length).unsqueeze(0).expand(batch_size, -1).to(end_logits.device)
        
        # Create validity mask where start <= end
        valid_mask = (start_idx.unsqueeze(-1) <= end_idx.unsqueeze(1))  # [batch_size, seq_len, seq_len]
        
        # Apply large negative value to invalid positions
        start_logits_modified = start_logits.clone()
        end_logits_modified = end_logits.clone()
        
        # For each example in batch, mask invalid end positions based on predicted start
        start_probs = torch.softmax(start_logits, dim=-1)
        most_likely_start = torch.argmax(start_probs, dim=-1)
        
        for i in range(batch_size):
            # Mask end logits where end < start
            invalid_ends = ~valid_mask[i, most_likely_start[i]]
            end_logits_modified[i, invalid_ends] = float('-inf')

        # Calculate losses with modified logits
        start_loss = torch.nn.functional.cross_entropy(start_logits_modified, start_positions)
        end_loss = torch.nn.functional.cross_entropy(end_logits_modified, end_positions)
        
        total_loss = (start_loss + end_loss) / 2
        
        return total_loss
    
    # def compute_metrics(self, y_pred, y, *xs) -> dict:
    #     start_logits, end_logits = y_pred
    #     start_positions, end_positions = y
        
    #     start_preds = torch.argmax(start_logits, dim=-1)
    #     end_preds = torch.argmax(end_logits, dim=-1)
        
    #     self.metrics["start"].update(start_preds == start_positions)
    #     self.metrics["end"].update(end_preds == end_positions)
        
    #     return {name: metric.compute() for name, metric in self.metrics.items()}
        
    def compute_metrics(self, y_pred, y, *xs) -> dict:
        start_logits, end_logits = y_pred
        start_positions, end_positions = y
        
        start_preds = torch.argmax(start_logits, dim=-1)
        end_preds = torch.argmax(end_logits, dim=-1)
        
        # Create validity mask where start <= end
        valid_spans = start_preds <= end_preds
        
        # Update metrics only for valid predictions
        start_correct = (start_preds == start_positions) & valid_spans
        end_correct = (end_preds == end_positions) & valid_spans
        
        self.metrics["start"].update(start_correct)
        self.metrics["end"].update(end_correct)

        accuracy = start_correct & end_correct
        self.metrics["accuracy"].update(accuracy)
        
        return {name: metric.compute() for name, metric in self.metrics.items()}
        

    def predict(self, dataloader) -> list[str]:
        self.eval()
        predictions = []
        
        with torch.no_grad():
            for batch_idx, (batch_inputs, _) in enumerate(dataloader):
                input_ids, attention_mask = batch_inputs
                print(f"Processing batch {batch_idx}, batch size: {len(input_ids)}")
                
                # Move input tensors to the same device as the model
                input_ids = input_ids.to(self.robeczech.device)
                attention_mask = attention_mask.to(self.robeczech.device)
                
                start_logits, end_logits = self(input_ids, attention_mask)
                
                start_preds = torch.argmax(start_logits, dim=-1)
                end_preds = torch.argmax(end_logits, dim=-1)
                
                print(f"Start predictions: {start_preds}")
                print(f"End predictions: {end_preds}")
                
                # Move tensors back to CPU for tokenizer operations
                input_ids = input_ids.cpu()
                start_preds = start_preds.cpu()
                end_preds = end_preds.cpu()
                
                # Convert token indices to text answers
                for i in range(len(input_ids)):
                    start_idx = start_preds[i].item()
                    end_idx = end_preds[i].item() + 1  # Add 1 to include the end token
                    
                    # Validate the span
                    if start_idx <= end_idx:
                        # Get the tokens for this prediction
                        answer_tokens = input_ids[i][start_idx:end_idx]
                        
                        # Convert tokens to text
                        answer_text = tokenizer.decode(answer_tokens, skip_special_tokens=True)
                        print(f"Sample {i} in batch {batch_idx}: {answer_text}")
                        predictions.append(answer_text.strip())
                    else:
                        print(f"Invalid span in batch {batch_idx}, sample {i}: start={start_idx} > end={end_idx}")
                        predictions.append("")  # Append empty string for invalid spans
        
        return predictions


def flatten_ds(tokenizer: transformers.PreTrainedTokenizer, 
               dataset: ReadingComprehensionDataset.Dataset,
               is_test: bool = False) -> list:

    flat_paragraphs = []

    for paragraph in dataset.paragraphs:
        context = paragraph['context']

        for qa in paragraph['qas']:
            question = qa['question']
            encoding = tokenizer(
                question,
                context,
                truncation="only_second",
                padding='longest',
                max_length=tokenizer.model_max_length,
                return_tensors='pt',
                return_offsets_mapping=True
            )
            input_ids = encoding["input_ids"].squeeze(0)
            attention_mask = encoding["attention_mask"].squeeze(0)
            offset_mapping = encoding["offset_mapping"].squeeze(0)

            if is_test:
                flat_paragraphs.append({
                    'input_ids': input_ids,
                    'attention_mask': attention_mask,
                })
            else:
                answer = qa['answers'][0]
                start = answer['start']
                end = start + len(answer['text'])

                start_token = encoding.char_to_token(0, start, sequence_index=1)
                end_token = encoding.char_to_token(0, end - 1, sequence_index=1)

                if start_token is not None and end_token is not None:
                    flat_paragraphs.append({
                        'input_ids': input_ids,
                        'attention_mask': attention_mask,
                        'start_token': start_token,
                        'end_token': end_token
                    })

            # print("Context:", context)
            # print("Question:", question)
            # print("Answer:", answers)
            # print("Start token:", start_token)
            # print("End token:", end_token)
            # print("Input IDs:", encoding["input_ids"].squeeze(0))
            # print("Attention mask:", encoding["attention_mask"].squeeze(0))
            # print("--------------------------------------------------")

    return flat_paragraphs


     



def main(args: argparse.Namespace) -> None:
    # Set the device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    robeczech = transformers.AutoModel.from_pretrained("ufal/robeczech-base")
    robeczech = robeczech.to(device)  # Move model to GPU if available

    train_ds = ReadingComprehensionDataset().train
    dev_ds = ReadingComprehensionDataset().dev
    test_ds = ReadingComprehensionDataset().test

    train_ds = flatten_ds(tokenizer, train_ds)
    dev_ds = flatten_ds(tokenizer, dev_ds)
    test_ds = flatten_ds(tokenizer, test_ds, is_test=True)
    
    print(f"Train dataset size: {len(train_ds)}")
    print(f"Dev dataset size: {len(dev_ds)}")
    print(f"Test dataset size: {len(test_ds)}")
    
    train = TrainableDataset(train_ds).dataloader(args.batch_size, shuffle=True)
    dev = TrainableDataset(dev_ds).dataloader(args.batch_size, shuffle=False)
    test = TrainableDataset(test_ds, is_test=True).dataloader(args.batch_size, shuffle=False)

    model = Model(robeczech, train)

    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, 
                                                            T_max = len(train),
                                                            eta_min = 0)
    model.configure(
        optimizer=optimizer,
        scheduler=scheduler,
        logdir=args.logdir,
        metrics={
            "start": torchmetrics.MeanMetric(),
            "end": torchmetrics.MeanMetric(),
            "accuracy": torchmetrics.MeanMetric(),  # Track the proportion of valid spans
        }
    )

    model.fit(train, dev=dev, epochs=args.epochs)

    os.makedirs(args.logdir, exist_ok=True)
    with open(os.path.join(args.logdir, "reading_comprehension.txt"), "w", encoding="utf-8") as predictions_file:
        # TODO: Predict the answers as strings, one per line.
        predictions = []

        predictions = model.predict(test)

        for answer in predictions:
            print(answer, file=predictions_file)


if __name__ == "__main__":
    main_args = parser.parse_args([] if "__file__" not in globals() else None)
    main(main_args)
