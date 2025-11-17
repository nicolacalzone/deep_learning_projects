#!/usr/bin/env python3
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
from npfl138.datasets.text_classification_dataset import TextClassificationDataset

# TODO: Define reasonable defaults and optionally more parameters.
# Also, you can set the number of threads to 0 to use all your CPU cores.
parser = argparse.ArgumentParser()
parser.add_argument("--batch_size", default=128, type=int, help="Batch size.")
parser.add_argument("--epochs", default=5, type=int, help="Number of epochs.")
parser.add_argument("--seed", default=42, type=int, help="Random seed.")
parser.add_argument("--threads", default=1, type=int, help="Maximum number of threads to use.")


class Model(npfl138.TrainableModule):
    def __init__(self, args: argparse.Namespace, eleczech: transformers.PreTrainedModel,
                 dataset: TextClassificationDataset.Dataset) -> None:
        super().__init__()

        # TODO: Define the model. Note that
        # - the dimension of the EleCzech output is `eleczech.config.hidden_size`;
        # - the size of the vocabulary of the output labels is `len(dataset.label_vocab)`.
        self.eleczech = eleczech
        eleczech_out_dim = eleczech.config.hidden_size
        self.out_linear = torch.nn.Linear(in_features=eleczech_out_dim, out_features=len(dataset.label_vocab))

    # TODO: Implement the model computation.
    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        pretrained_output = self.eleczech(input_ids, attention_mask=attention_mask)

        # Extract the hidden states for the first token ([CLS] - describes whole sentence)
        cls_hidden_state = pretrained_output.last_hidden_state[:, 0, :]

        # Pass it through the classifier to get class logits
        logits = self.out_linear(cls_hidden_state)

        return logits

class TrainableDataset(npfl138.TransformedDataset):
    def __init__(self, dataset: TextClassificationDataset.Dataset, 
                 tokenizer: transformers.PreTrainedTokenizer,
                 label_vocab: npfl138.Vocabulary) -> None:
        super().__init__(dataset)
        self.tokenizer = tokenizer
        self._label_vocab = label_vocab

    def transform(self, example):
        # TODO: Process single examples containing `example["document"]` and `example["label"]`.
        encoded = self.tokenizer(example["document"], padding=False)
        input_ids = torch.as_tensor(encoded.input_ids)
        attention_mask = torch.as_tensor(encoded.attention_mask)
        label_id = self._label_vocab.index(example["label"])
        return input_ids, attention_mask, label_id

    def collate(self, batch):
        # TODO: Construct a single batch using a list of examples from the `transform` function.
        input_ids, attention_masks, label_ids = zip(*batch)

        input_ids = torch.nn.utils.rnn.pad_sequence(
            input_ids, batch_first=True, padding_value=self.tokenizer.pad_token_id)

        attention_masks = torch.nn.utils.rnn.pad_sequence(
            attention_masks, batch_first=True, padding_value=0)

        label_ids = torch.tensor(label_ids)

        return (input_ids, attention_masks), label_ids

class TestDataset(npfl138.TransformedDataset):
    def __init__(self, dataset: TextClassificationDataset.Dataset,
                 tokenizer: transformers.PreTrainedTokenizer,
                 label_vocab: npfl138.Vocabulary) -> None:
        super().__init__(dataset)
        self.tokenizer = tokenizer

    def transform(self, example):
        encoded = self.tokenizer(example["document"], padding=False)
        input_ids = torch.as_tensor(encoded.input_ids)
        attention_mask = torch.as_tensor(encoded.attention_mask)
        return input_ids, attention_mask

    def collate(self, batch):
        # TODO: Construct a single batch using a list of examples from the `transform` function.
        input_ids, attention_masks = zip(*batch)

        input_ids = torch.nn.utils.rnn.pad_sequence(
            input_ids, batch_first=True, padding_value=self.tokenizer.pad_token_id)

        attention_masks = torch.nn.utils.rnn.pad_sequence(
            attention_masks, batch_first=True, padding_value=0)

        return input_ids, attention_masks

# def evaualte_dev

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

    # Load the Electra Czech small lowercased.
    tokenizer = transformers.AutoTokenizer.from_pretrained("ufal/eleczech-lc-small")
    eleczech = transformers.AutoModel.from_pretrained("ufal/eleczech-lc-small")

    # Load the data.
    facebook = TextClassificationDataset("czech_facebook")

    # TODO: Prepare the data for training.
    train = TrainableDataset(facebook.train, tokenizer, facebook.train.label_vocab).dataloader(batch_size=args.batch_size, shuffle=True)
    dev = TrainableDataset(facebook.dev, tokenizer, facebook.train.label_vocab).dataloader(batch_size=args.batch_size)
    test = TestDataset(facebook.test, tokenizer, facebook.train.label_vocab).dataloader(batch_size=args.batch_size)

    # Create the model.
    model = Model(args, eleczech, facebook.train)

    # TODO: Configure and train the model
    model.configure(
        optimizer=torch.optim.Adam(model.parameters(), lr=1e-4),
        loss=torch.nn.CrossEntropyLoss(),
        metrics={
            "accuracy": torchmetrics.Accuracy("multiclass", num_classes=len(facebook.train.label_vocab)),
            },
        logdir=args.logdir,
    )
    model.fit(train, dev=dev, epochs=args.epochs)

    # Generate test set annotations, but in `args.logdir` to allow parallel execution.
    os.makedirs(args.logdir, exist_ok=True)
    with open(os.path.join(args.logdir, "sentiment_analysis.txt"), "w", encoding="utf-8") as predictions_file:
        # TODO: Predict the tags on the test set.
        predictions = model.predict(test, data_with_labels=False)

        for document_logits in predictions:
            print(facebook.train.label_vocab.string(np.argmax(document_logits)), file=predictions_file)


if __name__ == "__main__":
    main_args = parser.parse_args([] if "__file__" not in globals() else None)
    main(main_args)
