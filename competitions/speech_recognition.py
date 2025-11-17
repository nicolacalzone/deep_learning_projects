#!/usr/bin/env python3

# 1ac5d633-f96f-42a3-846d-31bcb01d041f
# dcccc1fa-279b-4457-982e-6d6df14fee2f
# 20063eb1-5209-456f-85a3-34b6aa4ff9da

import argparse
import datetime
import os
import re

import torch
import torchaudio.models.decoder
import torchaudio.models.decoder._cuda_ctc_decoder

import npfl138
npfl138.require_version("2425.8")
from npfl138.datasets.common_voice_cs import CommonVoiceCs

# TODO: Define reasonable defaults and optionally more parameters.
# Also, you can set the number of threads to 0 to use all your CPU cores.
parser = argparse.ArgumentParser()
parser.add_argument("--batch_size", default=64, type=int, help="Batch size.")
parser.add_argument("--epochs", default=5, type=int, help="Number of epochs.")
parser.add_argument("--seed", default=42, type=int, help="Random seed.")
parser.add_argument("--threads", default=1, type=int, help="Maximum number of threads to use.")


class Model(npfl138.TrainableModule):
    def __init__(self, args: argparse.Namespace) -> None:
        super().__init__()
        # TODO: Define the model.
        self.hidden_dim = 256
        self.num_layers = 2
        self.blank_index = CommonVoiceCs.LETTER_NAMES.index("[PAD]")

        self.rnn = torch.nn.GRU(
            input_size=CommonVoiceCs.MFCC_DIM,
            hidden_size=self.hidden_dim,
            num_layers=self.num_layers,
            batch_first=True,
            bidirectional=True
        )

        self.output_layer = torch.nn.Linear(self.hidden_dim * 2, len(CommonVoiceCs.LETTER_NAMES))
        self.loss_fn = torch.nn.CTCLoss(blank=self.blank_index, zero_infinity=True)

        vocab = CommonVoiceCs.LETTER_NAMES
        self.decoder = torchaudio.models.decoder._cuda_ctc_decoder.cuda_ctc_decoder(CommonVoiceCs.LETTER_NAMES, beam_size=10)

    def forward(self, mfccs: torch.Tensor, mfcc_lens:torch.tensor) -> torch.Tensor:
        # TODO: Compute the output of the model.

        # Make sure mfccs and mfcc_lens are on the same device as the model
        device = next(self.parameters()).device
        mfccs = mfccs.to(device)
        mfcc_lens = mfcc_lens.to(device)

        # lengths = (mfccs != CommonVoiceCs.LETTER_NAMES.index("[PAD]")).sum(dim=1).cpu()
        packed = torch.nn.utils.rnn.pack_padded_sequence(mfccs, mfcc_lens.cpu(), batch_first=True, enforce_sorted=False)

        # TODO(tagger_we): Pass the `PackedSequence` through the RNN, choosing the appropriate output.
        packed, _ = self.rnn(packed)

        # TODO(tagger_we): Unpack the RNN output using the `torch.nn.utils.rnn.pad_packed_sequence` with
        # `batch_first=True` argument. Then sum the outputs of forward and backward directions.
        hidden = torch.nn.utils.rnn.pad_packed_sequence(packed, batch_first=True)[0]
        logits = self.output_layer(hidden)
        return logits

    def compute_loss(self, y_pred: torch.Tensor, y_true: torch.Tensor, mfccs: torch.Tensor, mfcc_lens: torch.Tensor) -> torch.Tensor:
        # TODO: Compute the loss, most likely using the `torch.nn.CTCLoss` class.
        # mfccs, mfcc_lens = input
        targets_ids, target_lens = y_true
        log_probs = torch.nn.functional.log_softmax(y_pred, dim=-1).transpose(0, 1)  # CTC expects (T, N, C)
        
        loss = self.loss_fn(log_probs, targets_ids, mfcc_lens, target_lens)
        return loss


    def ctc_decoding(self, y_pred: torch.Tensor, mfcc_lens: torch.Tensor) -> list[torch.Tensor]:
        log_probs = torch.nn.functional.log_softmax(y_pred, dim=-1)
        
        results = self.decoder(log_probs, mfcc_lens)

        decoded_batch = []
        for result in results:
            best = result[0]  # best hypothesis
            tokens = best.tokens
            decoded_batch.append(torch.tensor(tokens))
        return decoded_batch

    def compute_metrics(
        self, y_pred: torch.Tensor, y_true: torch.Tensor, mfccs: torch.Tensor, mfcc_lens: torch.Tensor
    ) -> dict[str, torch.Tensor]:      

        self.metrics["edit_distance"].reset()
  
        
        if self.epoch % 5 == 0 and self.training == False:
            # TODO: Compute predictions using the `ctc_decoding`. Consider computing it
            # only when `self.training==False` to speed up training.
            predictions = self.ctc_decoding(y_pred, mfcc_lens)
            targets_ids, target_lens = y_true
            self.metrics["edit_distance"].update(predictions, targets_ids)
            return {name: metric.compute() for name, metric in self.metrics.items()}

        return {}

    def predict_step(self, xs, as_numpy=True):
        with torch.no_grad():
            # Unpack inputs
            mfccs, mfcc_lens = xs
            
            # Ensure inputs are on the correct device
            device = next(self.parameters()).device
            mfccs = mfccs.to(device)
            mfcc_lens = mfcc_lens.to(device)
            
            # Forward pass
            logits = self.forward(mfccs, mfcc_lens)
            
            # Perform constrained decoding
            batch = self.ctc_decoding(logits, mfcc_lens)
            
            if as_numpy:
                batch = [example.cpu().numpy() for example in batch]
            return batch


class TrainableDataset(npfl138.TransformedDataset):
    def __init__(self, dataset):
        super().__init__(dataset)
        self.vocab = CommonVoiceCs().letters_vocab

    def transform(self, example):
        # TODO: Prepare a single example. The structure of the inputs then has to be reflected
        # in the `forward`, `compute_loss`, and `compute_metrics` methods; right now, there are
        # just `...` instead of the input arguments in the definition of the mentioned methods.
        #
        # Note that while the `CommonVoiceCs.LETTER_NAMES` do not explicitly contain a blank token,
        # the [PAD] token can be employed as a blank token.
        # print("tensform_start")
        
        mfcc = example["mfccs"]
        text = example["sentence"]
        chars = list(text)
        indices = self.vocab.indices(chars)
        target = torch.tensor(indices)
        # print("transform_end")
        return mfcc, target

    def collate(self, batch):
        # TODO: Construct a single batch from a list of individual examples.
        mfccs, targets_ids = zip(*batch)

        curr = datetime.datetime.now()
        # print("START_COLLATE")

        mfccs = [torch.as_tensor(mfcc) for mfcc in mfccs]
        mfcc_lens = torch.as_tensor([len(x) for x in mfccs], dtype=torch.int32)

        mfccs = torch.nn.utils.rnn.pad_sequence(mfccs, batch_first=True)
        # Process `targets` analogously to `mfccs`.
        targets_ids = [torch.as_tensor(ids) for ids in targets_ids]
        target_lens = torch.as_tensor([len(x) for x in targets_ids])
        targets_ids = torch.nn.utils.rnn.pad_sequence(targets_ids, batch_first=True)

        # print("COLLATE = ", datetime.datetime.now()-curr)
        return (mfccs, mfcc_lens), (targets_ids, target_lens)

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
    common_voice = CommonVoiceCs()

    train = TrainableDataset(common_voice.train).dataloader(args.batch_size, shuffle=True)
    dev = TrainableDataset(common_voice.dev).dataloader(args.batch_size)
    test = TrainableDataset(common_voice.test).dataloader(args.batch_size)

    # TODO: Create the model and train it
    model = Model(args)

    model.configure(
        # Create the Adam optimizer.
        optimizer=torch.optim.Adam(model.parameters()),
        # We compute the loss using `compute_loss` method, so no `loss` is passed here.
        metrics={
            "edit_distance": common_voice.EditDistanceMetric(ignore_index=CommonVoiceCs.PAD),
        },
        logdir=args.logdir,
    )
    # # print("Device = ", model.device)

    logs = model.fit(train, dev=dev, epochs=args.epochs)


    # Generate test set annotations, but in `args.logdir` to allow parallel execution.
    os.makedirs(args.logdir, exist_ok=True)
    with open(os.path.join(args.logdir, "speech_recognition.txt"), "w", encoding="utf-8") as predictions_file:
        # TODO: Predict the CommonVoice sentences.
        predictions = []
        for batch in test:
            (mfccs, mfcc_lens), _ = batch
            preds = model.predict_step((mfccs, mfcc_lens))
            predictions.extend(preds)

        for sentence in predictions:
            print("".join(CommonVoiceCs.LETTER_NAMES[char] for char in sentence), file=predictions_file)


if __name__ == "__main__":
    main_args = parser.parse_args([] if "__file__" not in globals() else None)
    main(main_args)
