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
npfl138.require_version("2425.7.2")
from npfl138.datasets.morpho_dataset import MorphoDataset
from npfl138.datasets.morpho_analyzer import MorphoAnalyzer

# TODO: Define reasonable defaults and optionally more parameters.
# Also, you can set the number of threads to 0 to use all your CPU cores.
parser = argparse.ArgumentParser()
parser.add_argument("--batch_size", default=48, type=int, help="Batch size.")
parser.add_argument("--epochs", default=10, type=int, help="Number of epochs.")
parser.add_argument("--seed", default=42, type=int, help="Random seed.")
parser.add_argument("--threads", default=1, type=int, help="Maximum number of threads to use.")
parser.add_argument("--logdir", default="logs", type=str, help="Log directory.")

parser.add_argument("--model", default="tagger_competition", type=str, help="Model name.")
parser.add_argument("--word_masking", default=0.15, type=float, help="Word masking probability.")

parser.add_argument("--cle_dim", default=128, type=int, help="CLE dimension.")
parser.add_argument("--embedding_dim", default=128, type=int, help="Embedding dimension.")
parser.add_argument("--rnn_dim", default=64, type=int, help="Hidden dimension.")
parser.add_argument("--tags_dim", default=20, type=int, help="Tags dimension.")

class PrepareDataset(npfl138.TransformedDataset):
    
    def transform(self, example):
        word_indices = self.dataset.words.string_vocab.indices(example["words"])
        tag_indices = self.dataset.tags.string_vocab.indices(example["tags"])
        
        return word_indices, example["words"], tag_indices
    
    def collate(self, batch):
        word_ids, words, tag_ids = zip(*batch)

        word_ids = [torch.tensor(ids) for ids in word_ids]
        word_ids = torch.nn.utils.rnn.pad_sequence(word_ids, batch_first=True)

        unique_words, words_indices = self.dataset.cle_batch(words)

        tag_ids = [torch.tensor(ids) for ids in tag_ids]
        tag_ids = torch.nn.utils.rnn.pad_sequence(tag_ids, batch_first=True)

        return (word_ids, unique_words, words_indices), tag_ids
        

class EmbeddingModel(npfl138.TrainableModule):

    class MaskElements(torch.nn.Module):
        """A layer randomly masking elements with a given value."""
        def __init__(self, mask_probability, mask_value):
            super().__init__()
            self._mask_probability = mask_probability
            self._mask_value = mask_value

        def forward(self, inputs: torch.Tensor) -> torch.Tensor:
            if self.training and self._mask_probability:
                inputs = inputs.clone()
                mask = (torch.rand_like(inputs, dtype=torch.float32) < self._mask_probability).float()
                inputs = torch.where(mask == 1, self._mask_value, inputs)

            return inputs
        

    def __init__(self, args, train: MorphoDataset):
        super().__init__()

        ## ARGS
        self.args = args

        ## ANALYSES
        num_words = len(train.words.string_vocab)
        num_tags = len(train.tags.string_vocab)
        num_cle = len(train.words.char_vocab)
        
        #################################
        #         WORD EMBEDDING        #
        #################################
        self._word_masking = self.MaskElements(mask_probability=args.word_masking,
                                               mask_value=MorphoDataset.UNK)

        self._char_embedding = torch.nn.Embedding(num_embeddings=num_cle, 
                                      embedding_dim=args.cle_dim)

        #################################
        #              RNN              #
        #################################
        self._char_rnn = torch.nn.GRU(input_size=args.cle_dim, # output of char embedding
                                     hidden_size=args.cle_dim, # output of GRU
                                     bidirectional=True,
                                     batch_first=True,
                                )
        
        self._word_embedding = torch.nn.Embedding(num_embeddings=num_words, 
                                     embedding_dim=args.embedding_dim)

        
        input_size = (args.embedding_dim) + (2 * args.cle_dim)
        self._word_rnn = torch.nn.LSTM(
                input_size=input_size,              # output of word embedding
                hidden_size=args.rnn_dim,           # output of LSTM
                bidirectional=True,
                batch_first=True,
            )
        
        #################################
        #             LINEAR            #
        #################################
        self._fc = torch.nn.Linear(in_features=args.rnn_dim,
                                   out_features=num_tags)


    def forward(self, word_ids: torch.Tensor, unique_words: torch.Tensor, words_indices: torch.Tensor) -> torch.Tensor:
        
        masked_words = self._word_masking(word_ids)
        hidden = self._word_embedding(masked_words)

        cle = self._char_embedding(unique_words)
        
        ## CHAR RNN
        lengths = torch.count_nonzero(unique_words, dim=1).cpu()
        packed = torch.nn.utils.rnn.pack_padded_sequence(cle, lengths, 
                                                         batch_first=True, enforce_sorted=False)
        
        _, packed_state = self._char_rnn(packed)
        packed_state = packed_state.permute(1, 0, 2).reshape(packed_state.size(1), -1)
        cle = torch.nn.functional.embedding(words_indices, packed_state)
        hidden = torch.cat([hidden, cle], dim=2)

        ## WORD RNN
        lengths = torch.count_nonzero(word_ids , dim=1).cpu()
        packed = torch.nn.utils.rnn.pack_padded_sequence(hidden, lengths,
                                                         batch_first=True, enforce_sorted=False)
        packed, _ = self._word_rnn(packed)
        hidden = torch.nn.utils.rnn.pad_packed_sequence(packed, batch_first=True)[0]
        
        forward = hidden[:, :, :self._word_rnn.hidden_size]
        backward = hidden[:, :, self._word_rnn.hidden_size:]
        #x = torch.cat([forward, backward], dim=-1) 
        
        hidden = forward + backward
        hidden = self._fc(hidden)

        return hidden.permute(0, 2, 1)   # [batch_size, num_tags, sequence_length]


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

    # Load the data. Using analyses is only optional.
    morpho = MorphoDataset("czech_pdt")
    analyses = MorphoAnalyzer("czech_pdt_analyses")

    train = PrepareDataset(morpho.train).dataloader(batch_size=args.batch_size, shuffle=True)
    dev = PrepareDataset(morpho.dev).dataloader(batch_size=args.batch_size, shuffle=False)
    test = PrepareDataset(morpho.test).dataloader(batch_size=args.batch_size, shuffle=False)
    
    # def get_unique_counts(analyses: MorphoAnalyzer) -> tuple[int, int]:
    #     """Returns a tuple containing the number of unique lemmas and the number of unique tags in the analyzer."""

    #     unique_lemmas = set()
    #     unique_tags = set()
        
    #     for analyses in analyses.analyses.values():
    #         for analysis in analyses:
    #             unique_lemmas.add(analysis.lemma)
    #             unique_tags.add(analysis.tag)
        
    #     return len(unique_lemmas), len(unique_tags)

    # TODO: Create the model and train it.
    model = EmbeddingModel(args, train=morpho.train)

    optimizer = torch.optim.Adam(model.parameters())
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, 
                                                        T_max = len(train)*args.epochs,
                                                        eta_min = 0)
    
    model.configure(
        optimizer=optimizer,
        scheduler=scheduler,
        loss= torch.nn.CrossEntropyLoss(ignore_index=MorphoDataset.PAD),
        metrics={"accuracy": torchmetrics.Accuracy("multiclass", num_classes=len(morpho.train.tags.string_vocab), ignore_index=morpho.PAD)},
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
        early_stop_cb = EarlyStopping("dev_accuracy")
        model.fit(train, dev=dev, epochs=args.epochs, callbacks=[early_stop_cb])

        model.load_state_dict(torch.load(os.path.join(args.logdir, "model.pt"), map_location="cpu", weights_only=False))
        model.save_config(f"{args.model}.json", args=args)
        model.save_weights(args.model)

    # Generate test set annotations, but in `args.logdir` to allow parallel execution.
    os.makedirs(args.logdir, exist_ok=True)
    with open(os.path.join(args.logdir, "tagger_competition.txt"), "w", encoding="utf-8") as predictions_file:
        # TODO: Predict the tags on the test set. The following code assumes you use the same
        # output structure as in `tagger_we`, i.e., that for each sentence, the predictions are
        # a Numpy vector of shape `[num_tags, sentence_len_or_more]`, where `sentence_len_or_more`
        # is the length of the corresponding batch. (FYI, if you instead used the `packed` variant,
        # the prediction for each sentence is a vector of shape `[exactly_sentence_len, num_tags]`.)
        predictions = model.predict(test, data_with_labels=True)

        for predicted_tags, words in zip(predictions, morpho.test.words.strings):
            for predicted_tag in predicted_tags[:, :len(words)].argmax(axis=0):
                print(morpho.train.tags.string_vocab.string(predicted_tag), file=predictions_file)
            print(file=predictions_file)


if __name__ == "__main__":
    main_args = parser.parse_args([] if "__file__" not in globals() else None)
    main(main_args)
