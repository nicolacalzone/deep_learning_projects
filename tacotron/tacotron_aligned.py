#!/usr/bin/env python3
import argparse
import datetime
import os
import re

import torch

import npfl138
npfl138.require_version("2425.14.2")
from npfl138.datasets.tts_dataset import TTSDataset

parser = argparse.ArgumentParser()
# These arguments will be set appropriately by ReCodEx, even if you change them.
parser.add_argument("--attention_dim", default=128, type=int, help="Attention dimension.")
parser.add_argument("--attention_rnn_dim", default=1024, type=int, help="Attention RNN dimension.")
parser.add_argument("--batch_size", default=10, type=int, help="Batch size.")
parser.add_argument("--dataset", default="ljspeech_tiny", type=str, help="TTS dataset to use.")
parser.add_argument("--decoder_dim", default=1024, type=int, help="Decoder dimension.")
parser.add_argument("--dropout", default=0.0, type=float, help="Dropout rate.")
parser.add_argument("--epochs", default=100, type=int, help="Number of epochs.")
parser.add_argument("--encoder_layers", default=3, type=int, help="Encoder CNN layers.")
parser.add_argument("--encoder_dim", default=512, type=int, help="Dimension of the encoder.")
parser.add_argument("--locations_filters", default=32, type=int, help="Location sensitive attention filters.")
parser.add_argument("--locations_kernel", default=31, type=int, help="Location sensitive attention kernel.")
parser.add_argument("--hop_length", default=256, type=int, help="Hop length.")
parser.add_argument("--mels", default=80, type=int, help="Mel filterbanks.")
parser.add_argument("--postnet_dim", default=512, type=int, help="Post-net channels.")
parser.add_argument("--postnet_layers", default=5, type=int, help="Post-net CNN layers.")
parser.add_argument("--prenet_dim", default=200, type=int, help="Pre-net dimensions.")
parser.add_argument("--prenet_layers", default=2, type=int, help="Pre-net layers.")
parser.add_argument("--recodex", default=False, action="store_true", help="Evaluation in ReCodEx.")
parser.add_argument("--sample_rate", default=22050, type=int, help="Sample rate.")
parser.add_argument("--seed", default=42, type=int, help="Random seed.")
parser.add_argument("--threads", default=1, type=int, help="Maximum number of threads to use.")
parser.add_argument("--window_length", default=1024, type=int, help="Window length.")


class Encoder(torch.nn.Module):
    def __init__(self, args: argparse.Namespace, num_characters: int) -> None:
        super().__init__()
        # TODO: Create the required encoder layers. The architecture of the encoder is as follows:
        # - Convert the texts to embeddings using `torch.nn.Embedding(num_characters, args.encoder_dim)`.
        self.embedding = torch.nn.Embedding(num_characters, args.encoder_dim)

        # - Pass the result throught a `torch.nn.Dropout(args.dropout)` layer.
        self.dropout = torch.nn.Dropout(args.dropout)

        self.encoder_dim = args.encoder_dim

        # CNN layers
        # - After moving the channels to the front (i.e., dim=1), pass the result through
        #   `args.encoder_layers` number of layers, each consisting of
        #   - 1D convolution with `args.encoder_dim` channels, kernel size 5, padding 2, and no bias,
        #   - batch normalization,
        #   - ReLU activation.

        self.conv_layers = torch.nn.ModuleList()
        for _ in range(args.encoder_layers):
            self.conv_layers.append(torch.nn.Sequential(
                torch.nn.Conv1d(args.encoder_dim, args.encoder_dim, kernel_size=5, padding=2, bias=False),
                torch.nn.BatchNorm1d(args.encoder_dim),
                torch.nn.ReLU()
            ))

        # Bidirectional LSTM
        # - Then move the channels back to the last dimension.
        # - Perform a `torch.nn.Dropout(args.dropout)` layer.
        # - Apply a bidirectional LSTM layer with `args.encoder_dim` dimension. Correctly handle
        #   the variable-length texts that use `TTSDataset.PAD` padding value. The results from the
        #   forward and backward direction should be summed together.

        self.lstm = torch.nn.LSTM(args.encoder_dim, args.encoder_dim, batch_first=True, bidirectional=True)
        
        # Final Dropout
        # - Pass the result through another `torch.nn.Dropout(args.dropout)` layer and return it.
        # It does not matter if you use a shared single dropout layer or invididual independent dropout layers.

        self.final_dropout = torch.nn.Dropout(args.dropout)

    def forward(self, texts: torch.Tensor) -> torch.Tensor:
        # TODO: Implement the forward pass of the encoder.

        # texts shape: [batch_size, max_text_length]
        # Convert to embeddings
        result = self.embedding(texts)  # [batch_size, max_text_length, encoder_dim]
        
        # Initial dropout
        result = self.dropout(result)
        
        # Move channels to front for convolutions
        result = result.transpose(1, 2)  # [batch_size, encoder_dim, max_text_length]
        
        # Apply convolutional layers
        for conv_layer in self.conv_layers:
            result = conv_layer(result)
        
        # Move channels back to last dimension
        result = result.transpose(1, 2)  # [batch_size, max_text_length, encoder_dim]
        
        # Droput 
        result = self.dropout(result)

        # mask for padded sequences
        mask = (texts != TTSDataset.PAD).float()
        lengths = mask.sum(dim=1).long()
        
        # Pack sequence for LSTM
        packed = torch.nn.utils.rnn.pack_padded_sequence(
            result, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        
        # Apply bidirectional LSTM
        packed_output, _ = self.lstm(packed)
        
        # Unpack sequence
        result, _ = torch.nn.utils.rnn.pad_packed_sequence(
            packed_output, batch_first=True
        )

        # For bidirectional LSTM with hidden_size = encoder_dim,
        # the output size is 2 * encoder_dim
        # Split into forward and backward components and sum them
        forward_output = result[:, :, :self.encoder_dim]
        backward_output = result[:, :, self.encoder_dim:]
        result = forward_output + backward_output
        
        # Apply final dropout
        result = self.final_dropout(result)
        
        if npfl138.first_time("Encoder.forward"):
            print(f"The torch.std of the first batch returned by Encoder: {torch.std(result):.4f}")

        return result


class Attention(torch.nn.Module):
    def __init__(self, args: argparse.Namespace) -> None:
        super().__init__()
        # The architecture of the attention is recurrent, depending on its previous outputs.
        # The required layers are already prepared for you.
        self.attention_rnn = torch.nn.LSTMCell(args.prenet_dim + args.encoder_dim, args.attention_rnn_dim)
        self.location_sensitive_conv = torch.nn.Conv1d(
            2, args.locations_filters, args.locations_kernel, padding=args.locations_kernel // 2)
        self.location_sensitive_output = torch.nn.Linear(args.locations_filters, args.attention_dim)
        self.attention_query_layer = torch.nn.Linear(args.attention_rnn_dim, args.attention_dim)
        self.attention_memory_layer = torch.nn.Linear(args.encoder_dim, args.attention_dim)
        self.attention_output_layer = torch.nn.Linear(args.attention_dim, 1)

    def reset(self, text: torch.Tensor, encoded_text: torch.Tensor) -> None:
        # TODO: The `reset` method initializes the attention module for a new batch of texts.
        # - `texts` is a batch of input texts with shape `[batch_size, max_input_length]`;
        # - `encoded_text` is the output of the encoder for these texts with the shape
        #   of `[batch_size, max_input_length, encoder_dim]`.
        # You should:
        # - store the `encoded_text` in this attention module instance (i.e., in `self`),
        # - process the `encoded_text` using `self.attention_memory_layer` and store the result,
        # - store an attention mask that is `-1e9` for the `TTSDataset.PAD` values in the `text`
        #   and 0 otherwise (it will be used to mask the attention logits before applying softmax),
        # - you should zero-initialize the following `self` variables:
        #   - the state (`h`) and memory cell (`c`) of the `self.attention_rnn`,
        #   - the previously-computed attention weights,
        #   - the cummulative attention weights (the sum of all computed attention weights so far),
        #   - the previously-computed attention context vector (the previous attention output).
        
        batch_size = text.size(0)
        self.encoded_text = encoded_text    # [batch_size, max_input_length, encoder_dim]
        
        # encoded text through attn memory layer
        self.memory = self.attention_memory_layer(encoded_text)
        
        # attention mask (-1e9 for PAD positions, 0 otherwise)
        self.attention_mask = (text == TTSDataset.PAD).float() * -1e9
        
        # Initialize attention RNN state and memory cell
        self.h = torch.zeros(batch_size, self.attention_rnn.hidden_size, device=text.device)
        self.c = torch.zeros(batch_size, self.attention_rnn.hidden_size, device=text.device)
        
        # Initialize attention weights and context
        self.prev_attention_weights = torch.zeros(batch_size, encoded_text.size(1), device=text.device)
        self.cum_attention_weights = torch.zeros(batch_size, encoded_text.size(1), device=text.device)
        self.prev_context = torch.zeros(batch_size, encoded_text.size(2), device=text.device)
        
        # Initialize storage for attention logits for CTC loss
        self.attention_logits_list = []

    def forward(self, prenet: torch.Tensor) -> torch.Tensor:
        # TODO: Implement a single step of the attention mechanism, relying on the previously-computed
        # values stored in `self`.

        batch_size, max_input_length = self.encoded_text.size(0), self.encoded_text.size(1)

        # - First run the `self.attention_rnn` on the concatenation of the pre-net output and the previous
        #   context vector, using and updating the stored attention RNN state and memory cell values.
        #   The resulting RNN state (`h`) will be used as the query for the attention.

        # cat prenet output with prev context
        rnn_input = torch.cat([prenet, self.prev_context], dim=-1)
        self.h, self.c = self.attention_rnn(rnn_input, (self.h, self.c))

        # - Then perform the location-sensitive part of the attention, by:
        #   - concatenating the stored cummulative attention weights and previous attention weights,
        #   - passing them through the `self.location_sensitive_conv` layer,
        #   - moving the channels to the last dimension,
        #   - passing the result through the `self.location_sensitive_output` layer.

        location_input = torch.stack([self.cum_attention_weights, self.prev_attention_weights], dim=1)
        location_features = self.location_sensitive_conv(location_input)
        location_features = location_features.transpose(1, 2)  # [batch_size, max_input_length, locations_filters]
        location_features = self.location_sensitive_output(location_features)


        # - Now compute the attention logits for each position in the encoded text:
        #   - compute the query by passing the attention RNN state through `self.attention_query_layer`;

        query = self.attention_query_layer(self.h)  # [batch_size, attention_dim]

        #     this query is used for all positions in the encoded text,
        #   1) add the already pre-computed output of the `self.memory_layer` applied to the `encoded_text`,
        #   2) add the already computed output of the `self.location_sensitive_output` layer,
        #   3) apply the tanh activation and pass the result through the `self.attention_output_layer`,
        #   4) add the previously-computed attention mask to the attention logits to mask the padding positions.

        # 1 , 2
        query = query.unsqueeze(1)  # [batch_size, 1, attention_dim]
        attention_logits = query + self.memory + location_features#.unsqueeze(1)

        # 3
        attention_logits = torch.tanh(attention_logits) 

        # 4
        attention_logits = self.attention_output_layer(attention_logits).squeeze(-1)  # [batch_size, max_input_length]
        attention_logits = attention_logits + self.attention_mask
        
        # Save attention logits for CTC loss
        self.attention_logits_list.append(attention_logits)

        # - Now compute the attention weights (=probabilities) by applying softmax to the attention logits.
        attention_weights = torch.nn.functional.softmax(attention_logits, dim=-1)

        # - Finally compute the attention context vector as the weighted sum of the `encoded_text` and return it.
        # During the computation, you need to store the following values in the attention module instance:
        # - the updated attention RNN state and memory cell,
        # - the updated cummulative attention weights (the sum of all computed attention weights so far),
        # - the current attention weights, which become the previous attention weights in the next step,
        # - the current attention context vector, which becomes the previous context in the next step.
        # prenet: [batch_size, prenet_dim]
        
        attn_context = torch.bmm(attention_weights.unsqueeze(1), self.encoded_text).squeeze(1)
        self.prev_attention_weights = attention_weights
        self.cum_attention_weights = self.cum_attention_weights + attention_weights
        self.prev_context = attn_context

        if npfl138.first_time("Attention.forward"):
            print(f"The torch.std of the first batch returned by Attention: {torch.std(attn_context):.4f}")

        return attn_context


class Decoder(torch.nn.Module):
    def __init__(self, args: argparse.Namespace) -> None:
        super().__init__()
        # TODO: Create the layers of the decoder. Start by defining the pre-net module, which is
        # composed of `args.prenet_layers` layers, each consisting of:
        # - a linear layer with `args.prenet_dim` output dimension,
        # - ReLU activation,
        # - dropout with `args.dropout` rate.
        prenet_layers = []
        for i in range(args.prenet_layers):
            input_dim = args.mels if i == 0 else args.prenet_dim
            prenet_layers.extend([
                torch.nn.Linear(input_dim, args.prenet_dim),
                torch.nn.ReLU(),
                torch.nn.Dropout(args.dropout)
            ])
        self.prenet = torch.nn.Sequential(*prenet_layers)

        # The LSTM decoder cell is already prepared for you.
        self.decoder = torch.nn.LSTMCell(args.prenet_dim + args.encoder_dim, args.decoder_dim)

        # The `decoder_start` is a learnable parameter that is used as the initial input to the decoder.
        self.decoder_start = torch.nn.Parameter(torch.zeros(args.prenet_dim, dtype=torch.float32))

        # TODO: Create the output layer with no activation that maps decoder states
        # to mel spectrograms with `args.mels` output channels.
        self.output_layer = torch.nn.Linear(args.decoder_dim, args.mels)

        # TODO: Create the gate layer that maps the decoder states to a single value predicting
        # whether this step of the decoder should be the last one.
        self.gate_layer = torch.nn.Linear(args.decoder_dim, 1)

    def reset(self, texts: torch.Tensor) -> None:
        # TODO: Similarly to the `Attention.reset`, the `reset` method initializes the decoder
        # for a new batch of texts. You should

        # - store properly tiled (repeated) `self.decoder_start` as the next input to the decoder,
        batch_size = texts.size(0)
        self.next_input = self.decoder_start.unsqueeze(0).expand(batch_size, -1)
    
        # - zero-initialize the decoder state (`h`) and memory cell (`c`) of the `self.decoder`.
        self.h = torch.zeros(batch_size, self.decoder.hidden_size, device=texts.device)
        self.c = torch.zeros(batch_size, self.decoder.hidden_size, device=texts.device)

    def forward(self, context: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # TODO: Implement a single step of the decoder.
        #
        # - First run the `self.decoder` on the concatenation the stored next decoder input and
        #   the given context vector, using and updating the stored decoder RNN state and memory cell values.
        # - Then pass the computed decoder RNN state through the `self.output_layer` to obtain
        #   the predicted `mel_frame` for the current step.
        # - The `mel_frame` is passed through the `self.prenet` to obtain the next input to the decoder,
        #   which should be stored as an instance variable of `self`.
        # - Finally, pass the decoder RNN state through the `self.gate_layer` and a sigmoid activation
        #   to obtain the gate output indicating whether the decoder should stop or continue.
        # Return the output mel spectrogram frame and the gate output.

        decoder_input = torch.cat([self.next_input, context], dim=-1)
        
        self.h, self.c = self.decoder(decoder_input, (self.h, self.c))
        mel_frame = self.output_layer(self.h)
        self.next_input = self.prenet(mel_frame)
        gate = torch.sigmoid(self.gate_layer(self.h))
        
        if npfl138.first_time("Decoder.forward"):
            print(f"The torch.std of the first batch returned by Decoder: ({torch.std(mel_frame):.4f}, {torch.std(gate):.4f})")

        return mel_frame, gate


class Postnet(torch.nn.Module):
    def __init__(self, args: argparse.Namespace) -> None:
        super().__init__()
        # TODO: The post-net is composed of `args.postnet_layers` convolutional layers.
        # - The first `args.postnet_layers - 1` of them consist of
        #   - a 1D convolution with `args.postnet_dim` output channels, kernel size 5, padding 2, and no bias,
        #   - a batch normalization,
        #   - the tanh activation.
        # - The last layer consists of a 1D convolution with the same hyperparameters, but with `args.mels`
        #   output channels, followed by a batch normalization; no activation is applied.
        
        postnet_layers = []
        for i in range(args.postnet_layers):
            if i < args.postnet_layers - 1:
                # First args.postnet_layers - 1 layers: Conv1d -> BatchNorm -> Tanh
                postnet_layers.extend([
                    torch.nn.Conv1d(args.mels if i == 0 else args.postnet_dim, 
                                  args.postnet_dim, kernel_size=5, padding=2, bias=False),
                    torch.nn.BatchNorm1d(args.postnet_dim),
                    torch.nn.Tanh()
                ])
            else:
                # Last layer: Conv1d -> BatchNorm (no activation)
                # Input channels: args.mels if this is the only layer, otherwise args.postnet_dim
                input_channels = args.mels if i == 0 else args.postnet_dim
                postnet_layers.extend([
                    torch.nn.Conv1d(input_channels, args.mels, kernel_size=5, padding=2, bias=False),
                    torch.nn.BatchNorm1d(args.mels)
                ])
        self.postnet = torch.nn.Sequential(*postnet_layers)


    def forward(self, spectrograms: torch.Tensor) -> torch.Tensor:
        # TODO: Given a batch of mel spectrograms with shape `[batch_size, max_spectrogram_len, mels]`,
        # - move the channels to the front (i.e., dim=1),
        # - pass the spectrograms through the post-net,
        # - move the channels back to the last dimension.
        # Finally, return the sum of the original and processed spectrograms.

        result = spectrograms.transpose(1, 2)  # [batch_size, mels, max_spectrogram_len]
        result = self.postnet(result)
        result = result.transpose(1, 2)  # [batch_size, max_spectrogram_len, mels]
        result = result + spectrograms
        
        if npfl138.first_time("Postnet.forward"):
            print(f"The torch.std of the first batch returned by Postnet: {torch.std(result):.4f}")

        return result


class Tacotron(npfl138.TrainableModule):
    def __init__(self, args: argparse.Namespace, num_characters: int) -> None:
        super().__init__()
        # TODO: Create the Tacotron 2 model consisting of the encoder, attention, decoder, and post-net modules.
        self.encoder = Encoder(args, num_characters)
        self.attention = Attention(args)
        self.decoder = Decoder(args)
        self.postnet = Postnet(args)

    def forward(self, texts: torch.Tensor, spectrograms_len: torch.Tensor) -> torch.Tensor:
        # TODO: Start by encoding the texts using the encoder.
        encoded_texts = self.encoder(texts)  # [batch_size, max_input_length, encoder_dim]

        # TODO: Then, reset the attention and decoder modules using the `reset` method with
        # appropriate arguments.
        self.attention.reset(texts, encoded_texts)
        self.decoder.reset(texts)

        # Now, compute the sequence of mel spectrogram frames and the gate outputs.
        mel_frames, gates = [], []
        for _ in range(spectrograms_len):
            # TODO: Run the `self.attention` module on the current decoder input (which
            # is stored somewhere in the `self.decoder` instance) to obtain the context vector.
            context = self.attention(self.decoder.next_input)

            # TODO: Then run the `self.decoder` module on the obtained context vector.
            mel_frame, gate = self.decoder(context)

            # TODO: Append the obtained mel frame and gate output to the `mel_frames` and `gates` lists.
            mel_frames.append(mel_frame)
            gates.append(gate)

        # TODO: Stack the `mel_frames` and `gates` lists into tensors; the first two dimensions of
        # the resulting tensors should be `[batch_size, max_spectrogram_len]`.
        mel_frames = torch.stack(mel_frames, dim=1)  # [batch_size, max_spectrogram_len, mels]
        gates = torch.stack(gates, dim=1)  # [batch_size, max_spectrogram_len, 1]

        # TODO: Finally, pass the `mel_frames` through the post-net.
        mel_frames = self.postnet(mel_frames)
        
        # Store attention logits for CTC loss computation
        self.attention_logits = self.attention.attention_logits_list

        return mel_frames, gates

    def compute_loss(self, y_pred: tuple[torch.Tensor, torch.Tensor], y_true: tuple[torch.Tensor, torch.Tensor],
                     texts: torch.Tensor, spectograms_len: torch.Tensor) -> torch.Tensor:
        # Unpack the predicted and true values.
        mel_frames, gates = y_pred
        spectrograms, spectrogram_lens = y_true

        # TODO: We need to ignore padding values during loss computation; therefore, use
        # `torch.masked_select` to select only the non-padding values from predicted and true values.

        batch_size, max_len = mel_frames.shape[:2]
        mask = torch.arange(max_len, device=spectrograms.device)[None, :] < spectrogram_lens[:, None]
        mask = mask.unsqueeze(-1)  # [batch_size, max_spectrogram_len, 1]

        # TODO: The loss is a sum of the following two terms:
        # - the mean squared error between the predicted `mel_frames` and true `spectrograms`,
        # - the binary cross-entropy between the predicted `gates` and true values derived
        #   from `spectrogram_lens`. As an example, if a spectrogram has length 3, the gates should
        #   be 0 for the first frame and second frame, and 1 for the third frame.
        mel_frames_masked = torch.masked_select(mel_frames, mask)
        spectrograms_masked = torch.masked_select(spectrograms, mask)

        mse_loss = torch.nn.functional.mse_loss(mel_frames_masked, spectrograms_masked)

        target_gates = torch.zeros_like(gates)
        for i in range(batch_size):
            if spectrogram_lens[i] > 0:
                target_gates[i, spectrogram_lens[i] - 1] = 1.0

        # non-padding values for gates
        gates_masked = torch.masked_select(gates, mask)
        target_gates_masked = torch.masked_select(target_gates, mask)
        # BCE loss for gates
        bce_loss = torch.nn.functional.binary_cross_entropy(gates_masked, target_gates_masked)


        # TODO: Additionally, maximize the sum of probabilities of all monotonic alignments between
        # the mel spectrogram frames and the text characters. To this end:
        # - Obtain all attention logits computed in the `Attention.forward` method.
        #   You will need to save them in the `self.attention` instance during `Attention.forward`
        #   and collect all of them in `self.forward`. The resulting tensor should have shape
        #   `[max_spectrogram_length, batch_size, max_text_length]`.
        # - Then, you need to include the logit for the blank token required by the CTC loss:
        #   prepend a fixed logit of -1 as the first "row" of the attention logits, obtaining
        #   attention tensor with shape `[max_spectrogram_lengthm, batch_size, max_text_length + 1]`.
        # - Compute the log softmax of the attention logits along a suitable dimension.
        #   Together with `spectrogram_lens`, this will be the predicted input to the CTC loss.
        # - The CTC loss targets are sequences `[1, 2, ..., text_length]`, with the length
        #   being equal to the (non-padding) length of the input texts.
        # - Finally, compute the CTC loss using `torch.nn.functional.ctc_loss`, with the
        #   `zero_infinity=True` argument, and add it to the `loss`.
        
        # Stack attention logits from all decoding steps
        # self.attention_logits is a list of tensors [batch_size, max_text_length]
        attention_logits = torch.stack(self.attention_logits, dim=0)  # [max_spectrogram_length, batch_size, max_text_length]
        
        # Add blank token logit (-1) at the beginning (index 0)
        max_spectrogram_length, batch_size, max_text_length = attention_logits.shape
        blank_logits = torch.full((max_spectrogram_length, batch_size, 1), -1.0, 
                                 device=attention_logits.device, dtype=attention_logits.dtype)
        attention_logits_with_blank = torch.cat([blank_logits, attention_logits], dim=-1)  # [max_spectrogram_length, batch_size, max_text_length + 1]
        
        # Compute log softmax along the vocabulary dimension (last dimension)
        log_probs = torch.nn.functional.log_softmax(attention_logits_with_blank, dim=-1)
        
        # Create CTC targets: sequences [1, 2, ..., text_length] for each text
        text_lengths = (texts != TTSDataset.PAD).sum(dim=1)  # [batch_size]
        targets = []
        target_lengths = []
        for i in range(batch_size):
            text_len = text_lengths[i].item()
            target = torch.arange(1, text_len + 1, device=texts.device)  # [1, 2, ..., text_length]
            targets.append(target)
            target_lengths.append(text_len)
        
        # Concatenate all targets and convert lengths to tensor
        targets = torch.cat(targets)
        target_lengths = torch.tensor(target_lengths, device=texts.device)
        
        # Compute CTC loss
        ctc_loss = torch.nn.functional.ctc_loss(
            log_probs=log_probs,
            targets=targets,
            input_lengths=spectrogram_lens,
            target_lengths=target_lengths,
            blank=0,  # blank token is at index 0
            zero_infinity=True
        )

        if npfl138.first_time("Tacotron.compute_loss"):
            print(f"The first batch loss values: (mse={mse_loss:.4f}, bce={bce_loss:.4f}, ctc={ctc_loss:.4f})")

        return mse_loss + bce_loss + ctc_loss

class TrainableDataset(npfl138.TransformedDataset):
    def transform(self, example: TTSDataset.Element) -> tuple[torch.Tensor, torch.Tensor]:
        # The input `example` is a dictionary with keys "text" and "mel_spectrogram".

        # TODO: Prepare a single example for training, returning a pair consisting of:
        # - the text converted to a sequence of character indices according to `self.dataset.char_vocab`,
        # - the unmodified mel spectrogram.

        text_ids = torch.tensor(self.dataset.char_vocab.indices(list(example["text"])), dtype=torch.long)
        mel_spectrogram = example["mel_spectrogram"]

        return text_ids, mel_spectrogram
        

    def collate(self, batch: list) -> tuple[tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]:
        # TODO: Construct a single batch from a list of individual examples.
        # - The `text_ids` should be padded to the same length using `torch.nn.utils.rnn.pad_sequence`,
        #   using `TTSDataset.PAD` (which is guaranteed to be 0) as the padding value.
        # - The lengths of the unpadded spectrograms should be stored in a tensor `spectrogram_lens`.
        # - Finally, the `spectrograms` should also be padded to a common minimal length.
        text_ids, spectrograms = zip(*batch)
        
        # Pad text sequence
        padded_text_ids = torch.nn.utils.rnn.pad_sequence(
            text_ids, batch_first=True, padding_value=TTSDataset.PAD
        )
        
        # spectrogram lengths
        spectrogram_lens = torch.tensor([s.size(0) for s in spectrograms], dtype=torch.long)
        
        # Pad spectrogram
        padded_spectrograms = torch.nn.utils.rnn.pad_sequence(
            spectrograms, batch_first=True, padding_value=0
        )
        
        # As input, apart from text ids, we return the maximum spectrogram length to indicate
        # how many mel frames to produce during training. During inference, this value will be
        # set to -1 to indicate that the model should produce mel frames until it decides to stop.
        return (padded_text_ids, spectrogram_lens.max()), (padded_spectrograms, spectrogram_lens)


def main(args: argparse.Namespace) -> dict[str, float]:
    # Set the random seed, the number of threads, and optionally the ReCodEx mode.
    npfl138.startup(args.seed, args.threads, recodex=args.recodex)
    npfl138.global_keras_initializers()

    # Create logdir name.
    args.logdir = os.path.join("logs", "{}-{}-{}".format(
        os.path.basename(globals().get("__file__", "notebook")),
        datetime.datetime.now().strftime("%Y-%m-%d_%H%M%S"),
        ",".join(("{}={}".format(re.sub("(.)[^_]*_?", r"\1", k), v) for k, v in sorted(vars(args).items())))
    ))

    # Load the TTS data.
    tts_dataset = TTSDataset(args.dataset, args.sample_rate, args.window_length, args.hop_length, args.mels)
    train = TrainableDataset(tts_dataset.train).dataloader(args.batch_size, shuffle=True, seed=args.seed)

    # Create the model.
    tacotron = Tacotron(args, len(tts_dataset.train.char_vocab))

    # Train the model.
    tacotron.configure(
        optimizer=torch.optim.Adam(tacotron.parameters()),
        logdir=args.logdir,
    )
    logs = tacotron.fit(train, epochs=args.epochs)

    # Return the logs for ReCodEx to validate.
    return logs


if __name__ == "__main__":
    main_args = parser.parse_args([] if "__file__" not in globals() else None)
    main(main_args)
