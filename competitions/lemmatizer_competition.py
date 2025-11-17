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

import fasttext.util

import npfl138
npfl138.require_version("2425.9")
from npfl138.datasets.morpho_dataset import MorphoDataset
from npfl138.datasets.morpho_analyzer import MorphoAnalyzer

parser = argparse.ArgumentParser()
# These arguments will be set appropriately by ReCodEx, even if you change them.
parser.add_argument("--batch_size", default=512, type=int, help="Batch size.")
parser.add_argument("--cle_dim", default=256, type=int, help="CLE embedding dimension.")
parser.add_argument("--epochs", default=40, type=int, help="Number of epochs.")
parser.add_argument("--max_sentences", default=None, type=int, help="Maximum number of sentences to load.")
parser.add_argument("--recodex", default=False, action="store_true", help="Evaluation in ReCodEx.")
parser.add_argument("--rnn_dim", default=512, type=int, help="RNN layer dimension.")
parser.add_argument("--seed", default=41, type=int, help="Random seed.")
parser.add_argument("--show_results_every_batch", default=10, type=int, help="Show results every given batch.")
parser.add_argument("--tie_embeddings", default=False, action="store_true", help="Tie target embeddings.")
parser.add_argument("--threads", default=1, type=int, help="Maximum number of threads to use.")
parser.add_argument("--model", default="lemmaizer_0.pt", type=str, help="Output model path.")
# If you add more arguments, ReCodEx will keep them with your default values.


class ResBlock(npfl138.TrainableModule):
    def __init__(self, input_size, hidden_size, bidirectional):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.bidirectional = bidirectional

        self.dropout = torch.nn.Dropout(p=0.5)

        self._lstm1 = torch.nn.LSTM(
            input_size=self.input_size,
            hidden_size=self.hidden_size,
            bidirectional=True,
            batch_first=True,
            num_layers=1,
        )

        self._lstm2 = torch.nn.LSTM(
            input_size=self.hidden_size,
            hidden_size=self.hidden_size,
            bidirectional=True,
            batch_first=True,
            num_layers=1,
        )

        self._lstm3 = torch.nn.LSTM(
            input_size=self.hidden_size,
            hidden_size=self.hidden_size,
            bidirectional=True,
            batch_first=True,
            num_layers=1,
        )

        self._lstm4 = torch.nn.LSTM(
            input_size=self.hidden_size,
            hidden_size=self.hidden_size,
            bidirectional=True,
            batch_first=True,
            num_layers=1,
        )

        self.layer_norm = torch.nn.LayerNorm(self.hidden_size)
    
    def forward(self, embedding, mfcc_lens):

        lengths = mfcc_lens.cpu()

        # First layer
        packed = torch.nn.utils.rnn.pack_padded_sequence(embedding, lengths, batch_first=True, enforce_sorted=False)
        packed, _ = self._lstm1(packed)
        hidden1 = torch.nn.utils.rnn.pad_packed_sequence(packed, batch_first=True)[0]
        if self.bidirectional:
            forward = hidden1[..., :self._lstm1.hidden_size]
            backward = hidden1[..., self._lstm1.hidden_size:]
            hidden1 = forward + backward
        # Layer normalization
        hidden1 = self.layer_norm(hidden1)
        # Dropout
        hidden1 = self.dropout(hidden1)

        # Second layer
        packed = torch.nn.utils.rnn.pack_padded_sequence(hidden1, lengths, batch_first=True, enforce_sorted=False)
        packed, _ = self._lstm2(packed)
        hidden2 = torch.nn.utils.rnn.pad_packed_sequence(packed, batch_first=True)[0]
        if self.bidirectional:
            forward = hidden2[..., :self._lstm2.hidden_size]
            backward = hidden2[..., self._lstm2.hidden_size:]
            hidden2 = forward + backward
        # Layer normalization
        hidden2 = self.layer_norm(hidden2)
        # Dropout
        hidden2 = self.dropout(hidden2)

        hidden2 = hidden2 + hidden1 # residual connection

        # Third layer
        packed = torch.nn.utils.rnn.pack_padded_sequence(hidden2, lengths, batch_first=True, enforce_sorted=False)
        packed, _ = self._lstm3(packed)
        hidden3 = torch.nn.utils.rnn.pad_packed_sequence(packed, batch_first=True)[0]
        if self.bidirectional:
            forward = hidden3[..., :self._lstm2.hidden_size]
            backward = hidden3[..., self._lstm2.hidden_size:]
            hidden3 = forward + backward
        # Layer normalization
        hidden3 = self.layer_norm(hidden3)
        # Dropout
        hidden3 = self.dropout(hidden3)

        hidden3 = hidden3 + hidden2 # residual connection

        # Fourth layer
        packed = torch.nn.utils.rnn.pack_padded_sequence(hidden3, lengths, batch_first=True, enforce_sorted=False)
        packed, _ = self._lstm4(packed)
        hidden4 = torch.nn.utils.rnn.pad_packed_sequence(packed, batch_first=True)[0]
        if self.bidirectional:
            forward = hidden4[..., :self._lstm2.hidden_size]
            backward = hidden4[..., self._lstm2.hidden_size:]
            hidden4 = forward + backward
        # Layer normalization
        hidden4 = self.layer_norm(hidden4)
        # Dropout
        hidden4 = self.dropout(hidden4)

        hidden4 = hidden4 + hidden3 # residual connection

        return hidden4

class WithAttention(torch.nn.Module):
    """A class adding Bahdanau attention to a given RNN cell."""
    def __init__(self, cell, attention_dim):
        super().__init__()
        self._cell = cell

        # TODO: Define
        # - `self._project_encoder_layer` as a linear layer with `cell.hidden_size` inputs
        #   and `attention_dim` outputs.
        # - `self._project_decoder_layer` as a linear layer with `cell.hidden_size` inputs
        #   and `attention_dim` outputs
        # - `self._output_layer` as a linear layer with `attention_dim` inputs and 1 output
        self._project_encoder_layer = torch.nn.Linear(cell.hidden_size, attention_dim)
        self._project_decoder_layer = torch.nn.Linear(cell.hidden_size, attention_dim)
        self._output_layer = torch.nn.Linear(attention_dim, 1)

    def setup_memory(self, encoded):
        self._encoded = encoded
        # TODO: Pass the `encoded` through the `self._project_encoder_layer` and store
        # the result as `self._encoded_projected`.
        self._encoded_projected = self._project_encoder_layer(self._encoded)

    def forward(self, inputs, states):
        # TODO: Compute the attention.
        # - According to the definition, we need to project the encoder states, but we have
        #   already done that in `setup_memory`, so we just take `self._encoded_projected`.
        # - Compute projected decoder state by passing the given state through the `self._project_decoder_layer`.
        self._decoded_projected = self._project_decoder_layer(states)

        # - Sum the two projections. However, you have to deal with the fact that the first projection has
        #   shape `[batch_size, input_sequence_len, attention_dim]`, while the second projection has
        #   shape `[batch_size, attention_dim]`. The best solution is capable of creating the sum
        #   directly without creating any intermediate tensor.
        summation = self._encoded_projected + self._decoded_projected.unsqueeze(1)

        # - Pass the sum through the `torch.tanh` and then through the `self._output_layer`.
        e = self._output_layer(torch.tanh(summation))

        # - Then, run softmax activation, generating `weights`.
        weight = torch.nn.functional.softmax(e, dim=1)

        # - Multiply the original (non-projected) encoder states `self._encoded` with `weights` and sum
        #   the result in the axis corresponding to characters, generating `attention`. Therefore,
        #   `attention` is a fixed-size representation for every batch element, independently on
        #   how many characters the corresponding input word had.
        attention = (weight * self._encoded).sum(dim=1)

        # - Finally, concatenate `inputs` and `attention` (in this order), and call the `self._cell`
        #   on this concatenated input and the `states`, returning the result.
        return self._cell(torch.cat([inputs, attention], dim=1), states)


class Model(npfl138.TrainableModule):
    def __init__(self, args: argparse.Namespace, train: MorphoDataset.Dataset) -> None:
        super().__init__()
        self._source_vocab = train.words.char_vocab
        self._target_vocab = train.lemmas.char_vocab
        self.args =args

        dpe = 300

        # TODO(lemmatizer_noattn): Define
        # - `self._source_embedding` as an embedding layer of source characters into `args.cle_dim` dimensions
        # - `self._source_rnn` as a bidirectional GRU with `args.rnn_dim` units processing embedded source chars
        self._source_embedding = torch.nn.Embedding(num_embeddings=len(self._source_vocab), embedding_dim=args.cle_dim, padding_idx=MorphoDataset.PAD)
        self._source_rnn = torch.nn.GRU(input_size=args.cle_dim + args.cle_dim, hidden_size=args.rnn_dim, bidirectional=True, batch_first=True)

        pretrained_embeddings = load_pretrained_embeddings_from_vec(
            train.words.string_vocab,
            path="cc.cs.300.bin",
            dim=300  #300
        )

        # pretrained_embeddings = load_pretrained_embeddings_from_bert(
        #     train.words.string_vocab,
        #     model_name="ufal/robeczech-base"
        # )

        self._word_embedding = torch.nn.Embedding(
            num_embeddings=len(train.words.string_vocab),
            embedding_dim=dpe
        )

        self._word_embedding.weight.data.copy_(pretrained_embeddings)
        self._word_embedding.weight.requires_grad = False  # FIXME

        # Přidáme projekční vrstvu 300 ➔ args.cle_dim
        self._word_embedding_proj = torch.nn.Linear(dpe, args.cle_dim)

        # Word RNN residual block
        self.residual_rnn = ResBlock(input_size=args.cle_dim+args.cle_dim, hidden_size=args.rnn_dim, bidirectional=True)

        # TODO: Define
        # - `self._target_rnn_cell` as a `WithAttention` with `attention_dim=args.rnn_dim`, employing as the
        #   underlying cell the `torch.nn.GRUCell` with `args.rnn_dim`. The cell will process concatenated
        #   target character embeddings and the result of the attention mechanism.
        self._target_rnn_cell = WithAttention(torch.nn.GRUCell(args.rnn_dim+args.cle_dim, args.rnn_dim), attention_dim=args.rnn_dim)

        # TODO(lemmatizer_noattn): Then define
        # - `self._target_output_layer` as a linear layer into as many outputs as there are unique target chars
        self._target_output_layer = torch.nn.Linear(args.rnn_dim, len(self._target_vocab))

        if not args.tie_embeddings:
            # TODO(lemmatizer_noattn): Define the `self._target_embedding` as an embedding layer of the target
            # characters into `args.cle_dim` dimensions.
            self._target_embedding = torch.nn.Embedding(num_embeddings=len(self._target_vocab), embedding_dim=args.cle_dim, padding_idx=MorphoDataset.PAD)
        else:
            assert args.cle_dim == args.rnn_dim, "When tying embeddings, cle_dim and rnn_dim must match."
            # TODO(lemmatizer_noattn): Create a function `self._target_embedding` computing the embedding of given
            # target characters. When called, use `torch.nn.functional.embedding` to suitably
            # index the shared embedding matrix `self._target_output_layer.weight`
            # multiplied by the square root of `args.rnn_dim`.
            self._target_embedding = lambda x: torch.nn.functional.embedding(
                x, (self._target_output_layer.weight * (self.args.rnn_dim ** 0.5)).to(x.device)
            )

        self._show_results_every_batch = args.show_results_every_batch
        self._batches = 0

    def forward(self, words: torch.Tensor, targets: torch.Tensor | None = None) -> torch.Tensor:
        encoded = self.encoder(words)
        if targets is not None:
            return self.decoder_training(encoded, targets)
        else:
            return self.decoder_prediction(encoded, max_length=words.shape[1] + 10)

    def encoder(self, words: torch.Tensor) -> torch.Tensor:
        # TODO(lemmatizer_noattn): Embed the inputs using `self._source_embedding`.
        embedded = self._source_embedding(words)
        w_emb = self._word_embedding(words)
        w_emb = self._word_embedding_proj(w_emb)

        input_cat = torch.cat([embedded, w_emb], dim=-1)
        input = w_emb + embedded

        lengths = (words != MorphoDataset.PAD).sum(dim=1).cpu()

        residual = True

        if residual:
            # Bigger model
            output = self.residual_rnn(input_cat, lengths)
        
        else:
            # TODO: Run the `self._source_rnn` on the embedded sequences, correctly handling
            # padding. Newly, the result should be encoding of every sequence element,
            # summing results in the opposite directions.
            packed = torch.nn.utils.rnn.pack_padded_sequence(input_cat, lengths, batch_first=True, enforce_sorted=False)
            
            output, hidden = self._source_rnn(packed)

            output = torch.nn.utils.rnn.pad_packed_sequence(output, batch_first=True)[0]

            forward = output[:, :, :self.args.rnn_dim]
            backward = output[:, :, self.args.rnn_dim:]
            output = forward + backward

        return output

    def decoder_training(self, encoded: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # TODO(lemmatizer_noattn): Generate inputs for the decoder, which are obtained from `targets` by
        # - prepending `MorphoDataset.BOW` as the first element of every batch example,
        # - dropping the last element of `targets`.

        bow_column = torch.full_like(targets[:,:1], MorphoDataset.BOW)
        modified_targets = torch.cat([bow_column, targets[:, :-1]], dim=1)

        # TODO: Pre-compute the projected encoder states in the attention by calling
        # the `setup_memory` of the `self._target_rnn_cell` on the `encoded` input.
        self._target_rnn_cell.setup_memory(encoded)

        # TODO: Process the generated inputs by
        # - the `self._target_embedding` layer to obtain embeddings,
        embedded_inputs = self._target_embedding(modified_targets) 
        # print("embedded_inputs - ", embedded_inputs.shape) # [batch_size, seq_len, cle_dim]

        # - repeatedly call the `self._target_rnn_cell` on the sequence of embedded
        #   inputs and the previous states, starting with state `encoded[:, 0]`,
        #   obtaining outputs for all target hidden states,
        state = encoded[:, 0]
        outputs = []
        for t in range(embedded_inputs.shape[1]):
            current_input = embedded_inputs[:, t]  # [batch_size, cle_dim]
            state = self._target_rnn_cell(current_input, state)  # [batch_size, rnn_dim]
            outputs.append(state)
        output_sequence = torch.stack(outputs, dim=1)

        # - the `self._target_output_layer` to obtain logits,
        logits = self._target_output_layer(output_sequence) # [batch_size, seq_len, vocab_size]
        # print("logits - ", logits.shape) # = torch.Size([209, 14, 102])

        # - finally, permute dimensions so that the logits are in the dimension 1,
        # and return the result.
        return logits.permute(0, 2, 1)

    def decoder_prediction(self, encoded: torch.Tensor, max_length: int) -> torch.Tensor:
        batch_size = encoded.shape[0]

        # TODO(decoder_training): Pre-compute the projected encoder states in the attention by calling
        # the `setup_memory` of the `self._target_rnn_cell` on the `encoded` input.
        self._target_rnn_cell.setup_memory(encoded)

        # TODO: Define the following variables, that we will use in the cycle:
        # - `index`: the time index, initialized to 0;
        # - `inputs`: a tensor of shape `[batch_size]` containing the `MorphoDataset.BOW` symbols,
        # - `states`: initial RNN state from the encoder, i.e., `encoded[:, 0]`.
        # - `results`: an empty list, where generated outputs will be stored;
        # - `result_lengths`: a tensor of shape `[batch_size]` filled with `max_length`,
        index = 0
        inputs = torch.full((batch_size,), MorphoDataset.BOW, device=encoded.device)
        states = encoded[:, 0]
        results = []
        result_lengths = torch.full((batch_size,), max_length, device=encoded.device)

        while index < max_length and torch.any(result_lengths == max_length):
            # TODO(lemmatizer_noattn):
            # - First embed the `inputs` using the `self._target_embedding` layer.
            # - Then call `self._target_rnn_cell` using two arguments, the embedded `inputs`
            #   and the current `states`. The call returns a single tensor, which you should
            #   store as both a new `hidden` and a new `states`.
            # - Pass the outputs through the `self._target_output_layer`.
            # - Generate the most probable prediction for every batch example.
            # 1)
            embedded_inputs = self._target_embedding(inputs)
            # 2)
            states = self._target_rnn_cell(embedded_inputs, states)
            # 3)
            logits = self._target_output_layer(states) # shape: [batch_size, vocab_size]
            # 4)
            predictions = torch.argmax(logits, dim=1) # shape: [batch_size]

            # Store the predictions in the `results` and update the `result_lengths`
            # by setting it to current `index` if an EOW was generated for the first time.
            results.append(predictions)
            result_lengths[(predictions == MorphoDataset.EOW) & (result_lengths > index)] = index + 1

            # TODO(lemmatizer_noattn): Finally,
            # - set `inputs` to the `predictions`,
            # - increment the `index` by one.
            inputs = predictions
            index += 1

        results = torch.stack(results, dim=1)
        return results

    def compute_metrics(self, y_pred, y, *xs):
        if self.training:  # In training regime, convert logits to most likely predictions.
            y_pred = y_pred.argmax(dim=-2)
        # Compare the lemmas with the predictions using exact match accuracy.
        y_pred = y_pred[:, :y.shape[-1]]
        y_pred = torch.nn.functional.pad(y_pred, (0, y.shape[-1] - y_pred.shape[-1]), value=MorphoDataset.PAD)
        self.metrics["accuracy"].update(torch.all((y_pred == y) | (y == MorphoDataset.PAD), dim=-1))
        return {name: metric.compute() for name, metric in self.metrics.items()}  # Return all metrics.

    def train_step(self, xs, y):
        result = super().train_step(xs, y)

        self._batches += 1
        if self._batches % self._show_results_every_batch == 0:
            self.log_console("{}: {} -> {}".format(
                self._batches,
                "".join(self._source_vocab.strings(xs[0][0][xs[0][0] != MorphoDataset.PAD].numpy(force=True))),
                "".join(self._target_vocab.strings(self.predict_step((xs[0][:1],))[0]))))

        return result

    def test_step(self, xs, y):
        with torch.no_grad():
            y_pred = self.forward(*xs)
            return self.compute_metrics(y_pred, y, *xs)

    def predict_step(self, xs, as_numpy=True):
        with torch.no_grad():
            batch = self.forward(*xs)
            # Trim the predictions at the first EOW
            batch = [lemma[(lemma == MorphoDataset.EOW).cumsum(-1) == 0] for lemma in batch]
            return [lemma.numpy(force=True) for lemma in batch] if as_numpy else batch
        

def load_pretrained_embeddings_from_vec(vocabulary, path="cc.cs.300.vec", dim=300, limit=None):
    """Load pretrained embeddings from either a .vec text file or a .bin FastText binary file."""
    # Initialize the embedding matrix with random values
    embeddings = torch.empty(len(vocabulary), dim).uniform_(-0.1, 0.1)

    # Map each word in the vocabulary to its index
    vocabulary_map = {vocabulary.string(i): i for i in range(len(vocabulary))}

    found = 0

    if path.endswith(".vec"):
        # If the file is .vec format
        with open(path, "r", encoding="utf-8", newline='\n', errors='ignore') as file:
            header = file.readline()
            for i, line in enumerate(file):
                if limit and i >= limit:
                    break
                parts = line.rstrip().split(" ")
                word, vector = parts[0], parts[1:]
                if word in vocabulary_map:
                    embeddings[vocabulary_map[word]] = torch.tensor([float(x) for x in vector], dtype=torch.float32)
                    found += 1
    elif path.endswith(".bin"):
        # If the file is .bin format
        model = fasttext.load_model(path)
        for i in range(len(vocabulary)):
            word = vocabulary.string(i)
            try:
                vector = model.get_word_vector(word)
                embeddings[i] = torch.tensor(vector, dtype=torch.float32)
                found += 1
            except Exception as e:
                # If the word is somehow not found (shouldn't happen), skip
                pass
    else:
        raise ValueError("Unsupported file format. Only .vec and .bin are supported.")

    print(f"Loaded {found}/{len(vocabulary)} embeddings from FastText.")
    return embeddings


from transformers import AutoTokenizer, AutoModel

def load_pretrained_embeddings_from_bert(vocabulary, model_name="ufal/robeczech-base", 
                                         batch_size=128, device=None):
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(device)
    model.eval()

    vocab_size = len(vocabulary)
    hidden_size = model.config.hidden_size
    embeddings = torch.empty(vocab_size, hidden_size)

    # Převedeme slovník na seznam slov
    vocab_list = [vocabulary.string(i) for i in range(vocab_size)]

    for start_idx in range(0, vocab_size, batch_size):
        end_idx = min(start_idx + batch_size, vocab_size)
        words = vocab_list[start_idx:end_idx]

        # Tokenizace
        inputs = tokenizer(words, padding=True, truncation=True, return_tensors="pt").to(device)

        with torch.no_grad():
            outputs = model(**inputs)

        # outputs.last_hidden_state: [batch_size, seq_len, hidden_size]
        hidden_states = outputs.last_hidden_state

        # Mean pooling přes tokeny (kromě padding tokenů)
        attention_mask = inputs["attention_mask"].unsqueeze(-1)  # [batch_size, seq_len, 1]
        hidden_states = hidden_states * attention_mask  # Nulujeme padding tokeny
        summed = hidden_states.sum(dim=1)  # Sum přes sekvenci
        counts = attention_mask.sum(dim=1)  # Kolik tokenů bylo nenulových
        mean_pooled = summed / counts  # [batch_size, hidden_size]

        embeddings[start_idx:end_idx] = mean_pooled.cpu()

        print(f"Processed {end_idx}/{vocab_size} words", end="\r")

    return embeddings


class TrainableDataset(npfl138.TransformedDataset):
    def __init__(self, dataset: MorphoDataset.Dataset, training: bool) -> None:
        super().__init__(dataset)
        self._training = training

    def transform(self, example):
        # TODO: Return `example["words"]` as inputs and `example["lemmas"]` as targets.

        # example["words"] = ['Domovní', 'světlíky', 'musí', 'být', 'udržovány', 'v', 'čistotě', '.']
        # example["lemmas"] = ['domovní', 'světlík', 'muset', 'být', 'udržovaný', 'v', 'čistota', '.']
        return example["words"], example["lemmas"]

    def collate(self, batch):
        # Construct a single batch, where `batch` is a list of examples generated by `transform`.
        words, lemmas = zip(*batch)

        # TODO: The `words` are a list of list of strings. Flatten it into a single list of strings
        # and then map the characters to their indices using the `self.dataset.words.char_vocab` vocabulary.
        # Then create a tensor by padding the words to the length of the longest one in the batch.
        words_ids = []
        max_word_length = 0
        for sentence in words:
            for word in sentence:
                # Convert each character in the word to its index
                char_indices = []
                for char in list(word):
                    char_indices.append(self.dataset.words.char_vocab.indices(char)[0])
                
                # Add one word represented be characters indices
                words_ids.append(char_indices)

                # Update max length for padding
                max_word_length = max(max_word_length, len(char_indices))
        
        # Initialize the word tensor with PAD symbols
        word_tensor = torch.full((len(words_ids), max_word_length), MorphoDataset.PAD, dtype=torch.long)

        # Fill the tensor with actual character indices
        for i, word in enumerate(words_ids):
            word_tensor[i, :len(word)] = torch.tensor(word, dtype=torch.long)
        

        # TODO: Process `lemmas` analogously to `words`, but use `self.dataset.lemmas.char_vocab`,
        # and additionally, append `MorphoDataset.EOW` to the end of each lemma.
        lemmas_ids = []
        max_lemma_length = 0
        for sentence in lemmas:
            for lemma in sentence:
                # Convert each character in the lemma to its index
                char_indices = []
                for char in list(lemma):
                    char_indices.append(self.dataset.lemmas.char_vocab.indices(char)[0])
                # Append `MorphoDataset.EOW` to the end of each lemma
                char_indices.append(MorphoDataset.EOW)

                # Add one word represented be characters indices
                lemmas_ids.append(char_indices)

                # Update max length for padding
                max_lemma_length = max(max_lemma_length, len(char_indices))
        
        # Initialize the word tensor with PAD symbols
        lemma_tensor = torch.full((len(lemmas_ids), max_lemma_length), MorphoDataset.PAD, dtype=torch.long)

        # Fill the tensor with actual character indices
        for i, lemma in enumerate(lemmas_ids):
            lemma_tensor[i, :len(lemma)] = torch.tensor(lemma, dtype=torch.long)
        

        # TODO: Return a pair (inputs, targets), where
        # - the inputs are words during inference and (words, lemmas) pair during training;
        # - the targets are lemmas.
        if self._training:
            return (word_tensor, lemma_tensor), lemma_tensor
        else:
            return word_tensor, lemma_tensor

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


    fasttext.util.download_model('cs', if_exists='ignore')  # Czech
    ft = fasttext.load_model('cc.cs.300.bin')

    # Prepare the data for training.
    train = TrainableDataset(morpho.train, training=True).dataloader(batch_size=args.batch_size, shuffle=True)
    dev = TrainableDataset(morpho.dev, training=False).dataloader(batch_size=args.batch_size)
    test = TrainableDataset(morpho.test, training=False).dataloader(batch_size=args.batch_size)

    # Create the model and train.
    model = Model(args, morpho.train)

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-5)
    # optimizer  = torch.optim.Adam(model.parameters())
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, 
                                                        T_max = len(train)*args.epochs,
                                                        eta_min = 0)

    model.configure(
        # TODO: Create the Adam optimizer.
        optimizer=optimizer,
        scheduler=scheduler,
        # TODO: Use the usual `torch.nn.CrossEntropyLoss` loss function. Additionally,
        # pass `ignore_index=morpho.PAD` to the constructor so that the padded
        # tags are ignored during the loss computation.
        loss=torch.nn.CrossEntropyLoss(ignore_index=morpho.PAD), # label_smoothing=0.01
        # TODO: Create a `torchmetrics.MeanMetric()` metric, where we will manually
        # collect lemmatization accuracy.
        metrics={"accuracy": torchmetrics.MeanMetric()},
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
        logs = model.fit(train, dev=dev, epochs=args.epochs,callbacks=[early_stopping])
        model.load_state_dict(torch.load(os.path.join(args.logdir, "model.pt"), map_location="cpu"))
        model.save_config(f"{args.model}.json", args=args)
        model.save_weights(args.model)

    # Generate test set annotations, but in `args.logdir` to allow parallel execution.
    # os.makedirs(args.logdir, exist_ok=True)
    with open(os.path.join(args.logdir, "lemmatizer_competition.txt"), "w", encoding="utf-8") as predictions_file:
        # Predict the tags on the test set; update the following prediction
        # command if you use a different output structure than in lemmatizer_noattn.
        predictions = iter(model.predict(test, data_with_labels=True))

        for sentence in morpho.test.words.strings:
            for word in sentence:
                lemma = next(predictions)
                print("".join(morpho.test.lemmas.char_vocab.strings(lemma)), file=predictions_file)
            print(file=predictions_file)


if __name__ == "__main__":
    main_args = parser.parse_args([] if "__file__" not in globals() else None)
    main(main_args)
