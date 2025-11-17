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
npfl138.require_version("2425.10")
from npfl138.datasets.morpho_dataset import MorphoDataset

parser = argparse.ArgumentParser()
# These arguments will be set appropriately by ReCodEx, even if you change them.
parser.add_argument("--batch_size", default=10, type=int, help="Batch size.")
parser.add_argument("--epochs", default=3, type=int, help="Number of epochs.")
parser.add_argument("--max_sentences", default=None, type=int, help="Maximum number of sentences to load.")
parser.add_argument("--recodex", default=False, action="store_true", help="Evaluation in ReCodEx.")
parser.add_argument("--transformer_dropout", default=0.1, type=float, help="Transformer dropout.")
parser.add_argument("--transformer_expansion", default=4, type=float, help="Transformer FFN expansion factor.")
parser.add_argument("--transformer_heads", default=4, type=int, help="Transformer heads.")
parser.add_argument("--transformer_layers", default=2, type=int, help="Transformer layers.")
parser.add_argument("--seed", default=46, type=int, help="Random seed.")
parser.add_argument("--threads", default=1, type=int, help="Maximum number of threads to use.")
parser.add_argument("--we_dim", default=64, type=int, help="Word embedding dimension.")
# If you add more arguments, ReCodEx will keep them with your default values.


class Model(npfl138.TrainableModule):
    class FFN(torch.nn.Module):
        def __init__(self, dim, expansion):
            super().__init__()
            # TODO: Create the required layers -- first a ReLU-activated dense
            # layer with `dim * expansion` units, followed by a dense layer
            # with `dim` units without an activation.
            
            self.project = torch.nn.Sequential(
                torch.nn.Linear(dim, dim * expansion),
                torch.nn.ReLU(),
                torch.nn.Linear(dim * expansion, dim)
            )

        def forward(self, inputs):
            # TODO: Execute the FFN Transformer layer.
            return self.project(inputs)

    class SelfAttention(torch.nn.Module):
        def __init__(self, dim, heads):
            super().__init__()
            self.dim, self.heads = dim, heads
            # TODO: Create weight matrices W_Q, W_K, W_V, and W_O; each a module parameter
            # `torch.nn.Parameter` of shape `[dim, dim]`. The weights should be initialized using
            # the `torch.nn.init.xavier_uniform_` in the same order the matrices are listed above.
            self.W_Q = torch.nn.Parameter(torch.empty(dim, dim))
            self.W_K = torch.nn.Parameter(torch.empty(dim, dim))
            self.W_V = torch.nn.Parameter(torch.empty(dim, dim))
            self.W_O = torch.nn.Parameter(torch.empty(dim, dim))
            torch.nn.init.xavier_uniform_(self.W_Q)
            torch.nn.init.xavier_uniform_(self.W_K)
            torch.nn.init.xavier_uniform_(self.W_V)
            torch.nn.init.xavier_uniform_(self.W_O)

        def forward(self, inputs, mask):
            # TODO: Execute the self-attention layer.
            #
            # Start by computing Q, K and V. In all cases:
            # - first multiply `inputs` by the corresponding weight matrix W_Q/W_K/W_V,
            # - reshape via `torch.reshape` to `[batch_size, max_sentence_len, heads, dim // heads]`,
            # - permute dimensions via `torch.permute` to `[batch_size, heads, max_sentence_len, dim // heads]`.

            batch_size, seq_len, _ = inputs.shape

            xq = inputs @ self.W_Q
            xk = inputs @ self.W_K
            xv = inputs @ self.W_V

            reshaped_q = torch.reshape(xq, (batch_size, seq_len, self.heads, self.dim // self.heads))
            reshaped_k = torch.reshape(xk, (batch_size, seq_len, self.heads, self.dim // self.heads))
            reshaped_v = torch.reshape(xv, (batch_size, seq_len, self.heads, self.dim // self.heads))

            Q = torch.permute(reshaped_q, (0, 2, 1, 3))
            K = torch.permute(reshaped_k, (0, 2, 1, 3))
            V = torch.permute(reshaped_v, (0, 2, 1, 3))

            # TODO: Continue by computing the self-attention weights as Q @ K^T,
            # normalizing by the square root of `dim // heads`.

            self_attn = Q @ K.transpose(-2, -1) 
            self_attn /= (self.dim // self.heads) ** 0.5

            # TODO: Apply the softmax, but including a suitable mask ignoring all padding words.
            # The original `mask` is a bool matrix of shape `[batch_size, max_sentence_len]`
            # indicating which words are valid (nonzero value) or padding (zero value).
            # To mask an input to softmax, replace it by -1e9 (theoretically we should use
            # minus infinity, but `torch.exp(-1e9)` is also zero because of limited precision).

            
            #mask = torch.where(mask.unsqueeze(1), softmax, torch.full_like(softmax, -1e9))
            mask = mask.unsqueeze(1).unsqueeze(2)  # shape: [batch_size, 1, 1, seq_len]

            self_attn = self_attn.masked_fill(~mask, -1e9) 
            softmax = torch.nn.functional.softmax(self_attn, dim=-1)

            # TODO: Finally,
            # - take a weighted combination of values V according to the computed attention
            #   (using a suitable matrix multiplication),
            # - permute the result to `[batch_size, max_sentence_len, heads, dim // heads]`,
            # - reshape to `[batch_size, max_sentence_len, dim]`,
            # - multiply the result by the W_O matrix.
            
            context = softmax @ V
            context = torch.permute(context, (0, 2, 1, 3))
            context = torch.reshape(context, (batch_size, seq_len, self.dim))
            context = context @ self.W_O
            return context

    class PositionalEmbedding(torch.nn.Module):

        def __init__(self, d_model: int, max_seq_length: int):
            super().__init__()

            pe = torch.zeros(max_seq_length, d_model)  # [max_seq_length, d_model]
            position = torch.arange(0, max_seq_length).unsqueeze(1).float()  # [max_seq_length, 1]

            dim_half = d_model // 2
            i = torch.arange(0, dim_half).float()  # [dim/2]
            div_term = 10000 ** (2 * i / d_model)  # [dim/2]

            pe[:, :dim_half] = torch.sin(position / div_term)      # sin(pos / 10000^(2i/d_model))
            pe[:, dim_half:] = torch.cos(position / div_term)      # cos(pos / 10000^(2i/d_model))

            self.register_buffer("pe", pe)  # Store as non-learnable buffer (moves with model)

        def forward(self, word_embeddings):
            # TODO: Compute the sinusoidal positional embeddings. Assuming the embeddings have
            # a shape `[max_sentence_len, dim]` with `dim` even, and for `0 <= i < dim/2`:
            # - the value on index `[pos, i]` should be
            #     `sin(pos / 10_000 ** (2 * i / dim))`
            # - the value on index `[pos, dim/2 + i]` should be
            #     `cos(pos / 10_000 ** (2 * i / dim))`
            # - the `0 <= pos < max_sentence_len` is the sentence index.
            # This order is the same as in the visualization on the slides, but
            # different from the original paper where `sin` and `cos` interleave.
            #return word_embeddings + self.pe[:word_embeddings.size(0), :]

            seq_len = word_embeddings.size(1)
            return self.pe[:seq_len, :].unsqueeze(0)


    class Transformer(torch.nn.Module):
        def __init__(self, layers, dim, expansion, heads, dropout, max_seq_length):
            super().__init__()

            

            # Positional embedding layer
            self.positional_embedding = Model.PositionalEmbedding(dim, max_seq_length)

            self.attn_norms = torch.nn.ModuleList([torch.nn.LayerNorm(dim) for _ in range(layers)])
            self.attn_layers = torch.nn.ModuleList([Model.SelfAttention(dim, heads) for _ in range(layers)])
            self.attn_dropouts = torch.nn.ModuleList([torch.nn.Dropout(dropout) for _ in range(layers)])

            self.ffn_norms = torch.nn.ModuleList([torch.nn.LayerNorm(dim) for _ in range(layers)])
            self.ffn_layers = torch.nn.ModuleList([Model.FFN(dim, expansion) for _ in range(layers)])
            self.ffn_dropouts = torch.nn.ModuleList([torch.nn.Dropout(dropout) for _ in range(layers)])

        def forward(self, inputs, mask):
            # TODO: First compute the positional embeddings.
            hidden = self.positional_embedding(inputs)

            # TODO: Add the positional embeddings to the `inputs` and then
            hidden = hidden + inputs

            # perform the given number of transformer layers, composed of
            # - a self-attention sub-layer, followed by
            # - a FFN sub-layer.

            for i in range(len(self.attn_layers)):
            
            # Self-attention block
                residual = hidden
                x = self.attn_norms[i](hidden)
                x = self.attn_layers[i](x, mask)
                x = self.attn_dropouts[i](x)

            # In each sub-layer, pass the input through LayerNorm, then compute
            # the corresponding operation, apply dropout, and finally add this result
            # to the original sub-layer input.
                hidden = residual + x

            # FFN block
                residual = hidden
                x = self.ffn_norms[i](hidden)
                x = self.ffn_layers[i](x)
                x = self.ffn_dropouts[i](x)

            # In each sub-layer, pass the input through LayerNorm, then compute
            # the corresponding operation, apply dropout, and finally add this result
            # to the original sub-layer input.
                hidden = residual + x

            return hidden



    def __init__(self, args: argparse.Namespace, train: MorphoDataset.Dataset) -> None:
        super().__init__()

        # Create all needed layers.
        # TODO(tagger_we): Create a `torch.nn.Embedding` layer, embedding the word ids
        # from `train.words.string_vocab` to dimensionality `args.we_dim`.
        self._word_embedding = torch.nn.Embedding(
            num_embeddings=len(train.words.string_vocab),
            embedding_dim=args.we_dim,
            padding_idx=MorphoDataset.PAD
        )

        max_seq_length = 0
        for sentence in train.words.strings:
            max_seq_length = max(max_seq_length, len(sentence))

        # TODO: Create a `Model.Transformer` layer, using suitable options from `args`
        #   (using `args.we_dim` for the `dim` argument),
        self._transformer = Model.Transformer(
            layers=args.transformer_layers,
            dim=args.we_dim,
            expansion=args.transformer_expansion,
            heads=args.transformer_heads,
            dropout=args.transformer_dropout,
            max_seq_length=max_seq_length
        )

        # TODO(tagger_we): Create an output linear layer (`torch.nn.Linear`) processing the RNN output,
        # producing logits for tag prediction; `train.tags.string_vocab` is the tag vocabulary.
        self._output_layer = torch.nn.Linear(
            in_features=args.we_dim,
            out_features=len(train.tags.string_vocab),
        )

    def forward(self, word_ids: torch.Tensor) -> torch.Tensor:
        # TODO(tagger_we): Start by embedding the `word_ids` using the word embedding layer.
        hidden = self._word_embedding(word_ids)

        # TODO: Process the embedded words through the transformer. As the second argument,
        # pass the attention mask `word_ids != MorphoDataset.PAD`.
        hidden = self._transformer(hidden, word_ids != MorphoDataset.PAD)

        # TODO(tagger_we): Pass `hidden` through the output layer. Such an output has a shape
        # `[batch_size, sequence_length, num_tags]`, but the loss and the metric expect
        # the `num_tags` dimension to be in front (`[batch_size, num_tags, sequence_length]`),
        # so you need to reorder the dimensions.
        hidden = self._output_layer(hidden)
        hidden = torch.permute(hidden, (0, 2, 1))   # [batch_size, num_tags, sequence_length]

        return hidden


class TrainableDataset(npfl138.TransformedDataset):
    def transform(self, example):
        # TODO(tagger_we): Construct a single example, each consisting of the following pair:
        # - a PyTorch tensor of integer ids of input words as input,
        # - a PyTorch tensor of integer tag ids as targets.
        # To create the ids, use `string_vocab` of `self.dataset.words` and `self.dataset.tags`.

        word_ids = self.dataset.words.string_vocab.indices(example["words"])
        tag_ids = self.dataset.tags.string_vocab.indices(example["tags"])


        return word_ids, tag_ids

    def collate(self, batch):
        # Construct a single batch, where `batch` is a list of examples
        # generated by `transform`.
        word_ids, tag_ids = zip(*batch)
        # TODO(tagger_we): Combine `word_ids` into a single tensor, padding shorter
        # sequences to length of the longest sequence in the batch with zeros
        # using `torch.nn.utils.rnn.pad_sequence` with `batch_first=True` argument.
        word_ids = [torch.tensor(ids) for ids in word_ids]
        word_ids = torch.nn.utils.rnn.pad_sequence(word_ids, batch_first=True)

        # TODO(tagger_we): Process `tag_ids` analogously to `word_ids`.
        tag_ids = [torch.tensor(ids) for ids in tag_ids]
        tag_ids = torch.nn.utils.rnn.pad_sequence(tag_ids, batch_first=True)

        return word_ids, tag_ids


def main(args: argparse.Namespace) -> dict[str, float]:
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
    morpho = MorphoDataset("czech_cac", max_sentences=args.max_sentences)

    # Prepare the data for training.
    train = TrainableDataset(morpho.train).dataloader(batch_size=args.batch_size, shuffle=True)
    dev = TrainableDataset(morpho.dev).dataloader(batch_size=args.batch_size)

    # Create the model and train.
    model = Model(args, train=morpho.train)

    model.configure(
        # TODO(tagger_we): Create the Adam optimizer.
        optimizer=torch.optim.Adam(model.parameters()),
        # TODO(tagger_we): Use the usual `torch.nn.CrossEntropyLoss` loss function. Additionally,
        # pass `ignore_index=morpho.PAD` to the constructor so that the padded
        # tags are ignored during the loss computation. Note that the loss
        # expects the input to be of shape `[batch_size, num_tags, sequence_length]`.
        loss=torch.nn.CrossEntropyLoss(
            ignore_index=morpho.PAD,
        ),
        # TODO(tagger_we): Create a `torchmetrics.Accuracy` metric, passing "multiclass" as
        # the first argument, `num_classes` set to the number of unique tags, and
        # again `ignore_index=morpho.PAD` to ignore the padded tags.
        metrics={"accuracy": torchmetrics.Accuracy("multiclass", num_classes=len(morpho.train.tags.string_vocab), ignore_index=morpho.PAD)},
        logdir=args.logdir,
    )

    logs = model.fit(train, dev=dev, epochs=args.epochs)

    # Return development and training losses for ReCodEx to validate.
    return {metric: value for metric, value in logs.items() if "loss" in metric}


if __name__ == "__main__":
    main_args = parser.parse_args([] if "__file__" not in globals() else None)
    main(main_args)
