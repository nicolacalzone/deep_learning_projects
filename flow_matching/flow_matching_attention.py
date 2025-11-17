#!/usr/bin/env python3
import argparse
import copy
import datetime
import os
import re

import torch

import npfl138
npfl138.require_version("2425.13")
from npfl138.datasets.image64_dataset import Image64Dataset

parser = argparse.ArgumentParser()
# These arguments will be set appropriately by ReCodEx, even if you change them.
parser.add_argument("--attention_heads", default=8, type=int, help="Self-attention heads.")
parser.add_argument("--attention_stages", default=2, type=int, help="Stages with self-attention.")
parser.add_argument("--batch_size", default=64, type=int, help="Batch size.")
parser.add_argument("--channels", default=32, type=int, help="CNN channels in the first stage.")
parser.add_argument("--dataset", default="oxford_flowers102", type=str, help="Image64 dataset to use.")
parser.add_argument("--ema", default=0.999, type=float, help="Exponential moving average momentum.")
parser.add_argument("--epoch_batches", default=1_000, type=int, help="Batches per epoch.")
parser.add_argument("--epochs", default=100, type=int, help="Number of epochs.")
parser.add_argument("--loss", default="L1Loss", type=str, help="The loss to use.")
parser.add_argument("--plot_each", default=None, type=int, help="Plot generated images every such epoch.")
parser.add_argument("--recodex", default=False, action="store_true", help="Evaluation in ReCodEx.")
parser.add_argument("--sampling_steps", default=50, type=int, help="Sampling steps.")
parser.add_argument("--seed", default=42, type=int, help="Random seed.")
parser.add_argument("--sigma_min", default=0.001, type=float, help="Sigma_min used in OT paths.")
parser.add_argument("--stage_blocks", default=2, type=int, help="ResNet blocks per stage.")
parser.add_argument("--stages", default=4, type=int, help="Stages to use.")
parser.add_argument("--threads", default=1, type=int, help="Maximum number of threads to use.")
# If you add more arguments, ReCodEx will keep them with your default values.


class Swish(torch.nn.Module):
    def forward(self, x):
        return x * torch.sigmoid(x)

class SinusoidalEmbedding(torch.nn.Module):
																	
    def __init__(self, dim: int) -> None:
        super().__init__()
        assert dim % 2 == 0
        self.dim = dim

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
									

        # TODO: Compute the sinusoidal embeddings of the inputs in `[0, 1]` range.
        # The `inputs` have shape `[..., 1]`, and the produced embeddings should have
        # shape `[..., self.dim]`, where for `0 <= i < self.dim/2`,
        # - the value on index `[..., i]` should be
        #     `sin(2 * pi * inputs / 20 ** (2 * i / self.dim))`
        # - the value on index `[..., self.dim/2 + i]` should be
        #     `cos(2 * pi * inputs / 20 ** (2 * i / self.dim))`
        assert inputs.shape[-1] == 1
        device = inputs.device
        
        half_dim = self.dim // 2
										  
        #exponents = torch.arange(half_dim, device=device) / half_dim
        freqs = torch.arange(half_dim, device=device)
        frequencies = 20 ** (2 * freqs / self.dim)
        omega = 2 * torch.pi * inputs / frequencies

        emb = torch.cat([torch.sin(omega), torch.cos(omega)], dim=-1)

        return emb



class ResidualBlock(torch.nn.Module):
																		  
    def __init__(self, width: int) -> None:
        super().__init__()
        # TODO: In the whole assignment, use _lazy_ convolutional and _lazy_
        # linear layers. Furthermore, create the layers in the exact same order
        # as mentioned in the comment.
        #
        # Create the layers of the residual block, which works as follows:
        # - The input images are passed through a 3x3 convolution with
        #   `width` channels and "same" padding.
        # - Then, the outputs are passed through a group normalization layer
        #   with `width` channels and `min(width // 4, 16)` groups.
        # - The result is passed through the swish activation function.
        # - Then, the time embeddings are passed through a linear layer with
        #   `width` outputs and swish activation, and then added to the
        #   convolutional features from the previous step.
        # - Finally, the result is passed through another 3x3 convolution
        #   with `width` channels and "same" padding, and a group normalization
        #   with the same number of channels and groups as before.
        # - The result of the block is then added to the input images and returned.
        #
        # During initialization, set the `weight` parameter of the last GroupNorm
        # layer to all zeros (so that the block produces initially only zeros).
        #
        # As mentioned earlier, every convolutional layer before a GroupNorm layer
        # must not have a bias (it is provided by the group normalization).
		
		
        self.conv1 = torch.nn.LazyConv2d(width, kernel_size=3, padding="same", bias=False)
        self.norm1 = torch.nn.GroupNorm(min(width // 4, 16), width)
        self.swish = Swish()
		
        self.time_linear = torch.nn.LazyLinear(width) # here bias False???
        self.conv2 = torch.nn.LazyConv2d(width, kernel_size=3, padding="same", bias=False)
        self.norm2 = torch.nn.GroupNorm(min(width // 4, 16), width)
		
													   
        torch.nn.init.zeros_(self.norm2.weight)

    def forward(self, images: torch.Tensor, times: torch.Tensor) -> torch.Tensor:														   							 
        residual = images
        x = self.conv1(images)
        x = self.norm1(x)
        x = self.swish(x)
        t = self.swish(self.time_linear(times)).unsqueeze(-1).unsqueeze(-1)															
        x = x + t				  
        x = self.conv2(x)
        x = self.norm2(x)			 
        return x + residual



class SelfAttentionBlock(torch.nn.Module):
    def __init__(self, channels: int, heads: int) -> None:
        super().__init__()
        # TODO: Implement a self-attention block, which works as follows:
        # - It starts by passing the input through a group normalization layer
        #   with `channels` channels and `min(channels // 4, 16)` groups.
        # - Then, the result is interpreted as a sequence of feature vectors
        #   (by moving the channel dimension to the end and reshaping to
        #   `[batch_size, height * width, channels]`).
        # - The result is processed by a multi-head attention layer
        #   `torch.nn.MultiheadAttention(channels, heads, batch_first=True)`.
        # - The result is reshaped back to the original shape (by moving
        #   the channel dimension back to the front and reshaping suitably).
        # - Finally, the sum of the original input and the result of the
        #   reshaped attention is returned.
        self.norm = torch.nn.GroupNorm(min(channels // 4, 16), channels)
        self.attention = torch.nn.MultiheadAttention(channels, heads, batch_first=True)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        # TODO: Implement the forward pass of the self-attention block.
        batch_size, channels, height, width = inputs.shape
        
        # Pass through group normalization
        x = self.norm(inputs)
        
        # Reshape for attention: move channel dimension to the end and flatten spatial dimensions
        x = x.permute(0, 2, 3, 1)  # [batch_size, height, width, channels]
        x = x.reshape(batch_size, height * width, channels)  # [batch_size, height * width, channels]
        
        # Apply multi-head attention (self-attention)
        x, _ = self.attention(x, x, x)
        
        # Reshape back to original shape: move channel dimension back to front
        x = x.reshape(batch_size, height, width, channels)  # [batch_size, height, width, channels]
        x = x.permute(0, 3, 1, 2)  # [batch_size, channels, height, width]
        
        # Return sum of original input and attention result (residual connection)
        return inputs + x


class DownscalingBlock(torch.nn.Module):
    """Downscaling block returning both the features of original and downscaled size."""
    def __init__(self, residual_blocks: int, width: int, attention_heads: int | None = None) -> None:
        super().__init__()
        # TODO(flow_matching): The downscaling block starts with `residual_blocks` number of `ResidualBlock`s.
        self.residual_blocks = torch.nn.ModuleList([ResidualBlock(width) for _ in range(residual_blocks)])
        
        # TODO: Then, if `attention_heads` is not None, a SelfAttentionBlock with the
        # `width` channels and `attention_heads` heads is called.
        self.attention = SelfAttentionBlock(width, attention_heads) if attention_heads is not None else None
        
        # TODO(flow_matching): Finally, the result is passed through a 3x3 convolution with
        # `width << 1` channels, stride 2, and padding 1.
        self.downsample = torch.nn.LazyConv2d(width << 1, kernel_size=3, stride=2, padding=1, bias=True)

    def forward(self, images: torch.Tensor, times: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # TODO: Implement the forward pass of the downscaling block, returning a pair with
        # first the downscaled features followed by the output of the self-attention block (or
        # the last residual block if no self-attention is used).
        
        # Apply residual blocks
        for block in self.residual_blocks:
            images = block(images, times)
        
        # Store features before attention (this will be the second return value if no attention)
        features = images
        
        # Apply self-attention if present
        if self.attention is not None:
            features = self.attention(images)
        
        # Apply downsampling convolution
        downscaled = self.downsample(features)
        
        return downscaled, features


class UpscalingBlock(torch.nn.Module):
    """Upscaling block using a skip connection from the corresponding downscaling block."""
    def __init__(self, residual_blocks: int, width: int, attention_heads: int | None = None) -> None:
        super().__init__()
        # TODO(flow_matching): The upscaling block starts with a transposed convolution with kernel size 4,
        # stride 2, and padding 1, which processes the input images. Then, the skip connection
        # from the downscaling block is passed through a 3x3 convolution with `width` channels
        # and the "same" padding. Finally, both results are added together and passed through
        # `residual_blocks` number of `ResidualBlock`s.
        self.upconv = torch.nn.LazyConvTranspose2d(width, kernel_size=4, stride=2, padding=1, bias=True)
        self.skip_conv = torch.nn.LazyConv2d(width, kernel_size=3, padding="same", bias=True)
        self.residual_blocks = torch.nn.ModuleList([ResidualBlock(width) for _ in range(residual_blocks)])
        
        # TODO: Lastly, if `attention_heads` is not None, a SelfAttentionBlock with the
        # `width` channels and `attention_heads` heads is called.
        self.attention = SelfAttentionBlock(width, attention_heads) if attention_heads is not None else None

    def forward(self, images: torch.Tensor, skip_connections: torch.Tensor, times: torch.Tensor) -> torch.Tensor:
        # TODO: Implement the forward pass of the upscaling block.
        # Apply transposed convolution for upsampling
        x = self.upconv(images)
        
        # Process skip connections
        skip = self.skip_conv(skip_connections)
        
        # Add upsampled features and skip connections
        x = x + skip
        
        # Apply residual blocks
        for block in self.residual_blocks:
            x = block(x, times)
        
        # Apply self-attention if present
        if self.attention is not None:
            x = self.attention(x)
        
        return x


class UNet(torch.nn.Module):
    """The U-Net architecture used in the flow matching model."""
    def __init__(self, channels: int, stage_blocks: int, stages: int, attention_stages: int, attention_heads: int):
        super().__init__()
        # TODO(flow_matching): When processing the input images and the input times, start by
        # passing the times through the `SinusoidalEmbedding` layer; the result
        # is then passed to all later layers that require the time embedding.
        #
        # The U-Net architecture consists of the following layers:
        # - the initial 3x3 convolution with `channels` channels, the "same"
        #   padding, and no activation;
        # - then `stages` number of `DownscalingBlock`s, each having `stage_blocks`
        #   residual blocks. The first residual block has `channels` channels, and
        #   every next block has twice as many channels;
        # - then a middle block composed of `stage_blocks` number of `ResidualBlock`s
        #   with `channels << stages` channels;
        # - then `stages` number of `UpscalingBlock`s, each having `stage_blocks` of
        #   `ResidualBlock`s. The first upscaling block has the same number of channels
        #   as the last downscaling block, and every following upscaling block has half
        #   the channels as the previous one, and processes also the skip connection
        #   from the corresponding downscaling block;
        # - finally, the result is passed through an output 3x3 convolution with
        #   `C` channels and the "same" padding.
        #
        # TODO: In addition to the above, a number of self-attention blocks should be
        # used in this assignment. Notably:
        # - the last `attention_stages` number of the downscaling blocks should employ
        #   a self-attention block;
        # - a `SelfAttentionBlock` with `channels << stages` channels and `attention_heads`
        #   heads should be used (and created) right after the middle block;
        # - the first `attention_stages` number of the upscaling blocks should employ
        #   a self-attention block.
        
        self.channels = channels
        self.attention_stages = attention_stages
        self.attention_heads = attention_heads
        
        # Time embedding layer
        self.time_embedding = SinusoidalEmbedding(channels)
        
        # Initial convolution
        self.initial_conv = torch.nn.LazyConv2d(channels, kernel_size=3, padding="same", bias=True)
        
        # Downscaling blocks
        self.down_blocks = torch.nn.ModuleList()
        for stage in range(stages):
            width = channels << stage
            # Attention for the last attention_stages number of downscaling blocks
            attention_heads_for_stage = attention_heads if stage >= (stages - attention_stages) else None
            self.down_blocks.append(DownscalingBlock(stage_blocks, width, attention_heads_for_stage))
        
        # Middle blocks
        self.middle_blocks = torch.nn.ModuleList()
        middle_width = channels << stages
        for _ in range(stage_blocks):
            self.middle_blocks.append(ResidualBlock(middle_width))
        
        # Self-attention block after middle blocks
        self.middle_attention = SelfAttentionBlock(middle_width, attention_heads)
        
        # Upscaling blocks
        self.up_blocks = torch.nn.ModuleList()
        for stage in range(stages):
            width = channels << (stages - stage - 1)
            # Attention for the first attention_stages number of upscaling blocks
            attention_heads_for_stage = attention_heads if stage < attention_stages else None
            self.up_blocks.append(UpscalingBlock(stage_blocks, width, attention_heads_for_stage))
        
        # Output convolution
        self.output_conv = torch.nn.LazyConv2d(3, kernel_size=3, padding="same", bias=True)  # 3 channels for RGB

    def forward(self, images: torch.Tensor, times: torch.Tensor) -> torch.Tensor:
        # TODO: Implement the forward pass of the U-Net.
        
        # Pass times through sinusoidal embedding
        times = self.time_embedding(times)
        
        # Initial convolution
        x = self.initial_conv(images)
        
        # Store skip connections
        skip_connections = []
        
        # Downscaling blocks
        for down_block in self.down_blocks:
            x, skip = down_block(x, times)
            skip_connections.append(skip)
        
        # Middle blocks
        for middle_block in self.middle_blocks:
            x = middle_block(x, times)
        
        # Middle attention block
        x = self.middle_attention(x)
        
        # Upscaling blocks (reverse order for skip connections)
        for i, up_block in enumerate(self.up_blocks):
            skip = skip_connections[-(i + 1)]  # Get skip connection in reverse order
            x = up_block(x, skip, times)
        
        # Output convolution
        x = self.output_conv(x)
        
        return x

class FlowMatching(npfl138.TrainableModule):
    """The model used for flow matching, capable of generating images."""
    def __init__(self, args: argparse.Namespace) -> None:
        super().__init__()
        # TODO: Create the U-Net model with the required arguments.
        self._model = UNet(args.channels, args.stage_blocks, args.stages, args.attention_stages, args.attention_heads)

        self._ema_model = None  # We initialize the `self._ema_model` during the first update.
        self._ema_momentum = args.ema
        self._sigma_min = args.sigma_min
        self.register_buffer("imagenet_mean", torch.tensor([0.485, 0.456, 0.406]))
        self.register_buffer("imagenet_std", torch.tensor([0.229, 0.224, 0.225]))

    def normalize_image(self, image: torch.Tensor) -> torch.Tensor:
        """Method to normalize the input image to have a standard distribution."""
        image = (image - self.imagenet_mean[None, :, None, None]) / self.imagenet_std[None, :, None, None]
        return image

    def denormalize_image(self, image: torch.Tensor) -> torch.Tensor:
        """The inverse of the `normalize_image` method."""
        image = image * self.imagenet_std[None, :, None, None] + self.imagenet_mean[None, :, None, None]
        return image

    def train_step(self, xs: tuple[torch.Tensor], y: torch.Tensor) -> dict[str, torch.Tensor]:
        """Perform a single training update."""
        # Unpack the input batch.
        images = xs[0]

        # Generate random noise and random time steps.
        noises = torch.randn_like(images)
        times = torch.rand(images.shape[0], 1, device=images.device)

        # TODO(flow_matching): Perform a training step.
        # - Start by normalizing the input images using the `normalize_image` method.
        # - Then compute the noisy images used as the model input, using the normalized
        #   images, `noises`, and `times`.
        # - Follow by running the model to get the predicted vector field.
        # - Finally, compute the loss using the conditional flow matching objective,
        #   utilizing the given PyTorch loss stored in `self.loss`.
        # Once the forward pass is completed, compute the gradient of the loss.
        
        # Normalize the input images
        norm_images = self.normalize_image(images)
        
        # Compute noisy images for flow matching
        # Using optimal transport flow matching: x_t = (1 - (1 - sigma_min) * t) * noise + t * x_1
        noisy_images = (1 - (1 - self._sigma_min) * times[:, :, None, None]) * noises + times[:, :, None, None] * norm_images
        
        # Get predicted vector field from the model
        predicted = self._model(noisy_images, times)
        
        # Compute target vector field: x_1 - (1 - sigma_min) * noise
        target_field = norm_images - (1 - self._sigma_min) * noises
        
        # Compute loss and backpropagate
        loss = self.loss(predicted, target_field)
        loss.backward()

        with torch.no_grad():
            self.optimizer.step()
            self.optimizer.zero_grad()

            # TODO(flow_matching): If the EMA model is not initialized, create it as a copy of the current model
            # using `copy.deepcopy`. Also call `requires_grad_(False)` on the newly created model.
            if self._ema_model is None:
                self._ema_model = copy.deepcopy(self._model)
                self._ema_model.requires_grad_(False)
            for ema_variable, variable in zip(self._ema_model.parameters(), self._model.parameters()):
                # TODO(flow_matching): Perform the exponential moving average, modifying the `ema_variable` in place
                # by multiplying it by `self._ema_momentum` and adding the `variable` multiplied by
                # `(1 - self._ema_momentum)`.
                ema_variable.data.mul_(self._ema_momentum).add_(variable.data, alpha=1 - self._ema_momentum)
            return {"loss": self.loss_tracker(loss)}

    @torch.no_grad()
    def generate(self, initial_noise: torch.Tensor, steps: int) -> torch.Tensor:
        images = initial_noise.to(self.device)
        trajectory = []

        # TODO(flow_matching): Perform the sampling process using the `self._ema_model` and the
        # Euler method (the one described on the slides) and `steps` number of steps.
        # You should compute:
        # - `images`, which are the final generated images, and
        # - `trajectory`, which is a list of the intermediate images x_0, x_{1/T}, ...,
        #   i.e., all the inputs you passed to the model during this method.
        
        # Initialize trajectory with starting noise
        trajectory.append(images.clone())
        
        # Ensure we have at least 1 step to avoid division by zero
        steps = max(1, steps)
        
        # Perform Euler method sampling
        for step in range(steps):
            # Current time t = step / steps
            time = torch.full((images.shape[0], 1), step / steps, device=images.device)
            
            # Get vector field prediction from EMA model
            v = self._ema_model(images, time)
            
            # Euler step: x_{t+dt} = x_t + dt * v_t
            images = images + (1 / steps) * v
            
            # Store intermediate result
            trajectory.append(images.clone())

        # Apply the denormalization to the generated images and the trajectory.
        return self.denormalize_image(images), list(map(self.denormalize_image, trajectory))



class TrainableDataset(npfl138.TransformedDataset):
    def transform(self, example):
        image = example["image"]  # a torch.Tensor with torch.uint8 values in [0, 255] range
        image = image.to(torch.float32) / 255  # image converted to float32 and rescaled to [0, 1]
        return image, image  # return the image both as the input and the target


class FixedNumberOfSamples(torch.utils.data.Sampler):
    def __init__(self, size: int, samples: int, seed: int) -> None:
        self._size, self._samples, self._permutation = size, samples, []
        self._generator = torch.Generator().manual_seed(seed)

    def __len__(self):
        return self._samples

    def __iter__(self):
        for _ in range(self._samples):
            self._permutation = self._permutation or torch.randperm(self._size, generator=self._generator).tolist()
            yield self._permutation[0]
            self._permutation = self._permutation[1:]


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

    # Load the image data.
    images64 = Image64Dataset(args.dataset)
    train = TrainableDataset(images64.train).dataloader(args.batch_size, sampler=FixedNumberOfSamples(
        len(images64.train), args.batch_size * args.epoch_batches, args.seed))

    # Create the model.
    flow_matching = FlowMatching(args)

    # Class for sampling images and storing them in TensorBoard.
    class TBSampler:
        def __init__(self, columns: int, rows: int, seed: int) -> None:
            self._columns = columns
            self._rows = rows
            self._noise = torch.randn(
                rows, columns, Image64Dataset.C, Image64Dataset.H, Image64Dataset.W,
                generator=torch.Generator().manual_seed(seed)
            )

        @torch.no_grad()
        def __call__(self, model, epoch, logs) -> None:
            # After the last epoch and every `args.plot_each` epoch, generate a sample to TensorBoard logs.
            if epoch == args.epochs or epoch % (args.plot_each or args.epochs) == 0:
                # Generate a grid of `self._columns *  self._rows` independent samples.
                rows = [model.generate(noise, args.sampling_steps)[0] for noise in list(self._noise)]
                images = torch.cat([torch.cat(list(row), dim=-1) for row in rows], dim=-2)
                model.get_tb_writer("train").add_image("images", images, epoch)
                # Generate gradual denoising process for `rows` samples, showing `self._columns` steps.
                steps = max(1, args.sampling_steps // (self._columns - 1))
                samples, process = model.generate(self._noise[:, 0], steps * (self._columns - 1))
                process = torch.cat([torch.cat(list(col), dim=-2) for col in process[::steps] + [samples]], dim=-1)
                model.get_tb_writer("train").add_image("process", process, epoch)
            # After the last epoch, store statistics of the generated sample for ReCodEx to evaluate.
            if epoch == args.epochs:
                images = images.numpy(force=True)
                logs["sample_mean"], logs["sample_std"] = images.mean(), images.std()

    # Train the model.
    flow_matching.configure(
        optimizer=torch.optim.AdamW(flow_matching.parameters()),
        loss=getattr(torch.nn, args.loss)(),
        logdir=args.logdir,
    )
    logs = flow_matching.fit(train, epochs=args.epochs, callbacks=[TBSampler(16, 10, args.seed)])

    # Return the loss and sample statistics for ReCodEx to validate.
    return logs


if __name__ == "__main__":
    main_args = parser.parse_args([] if "__file__" not in globals() else None)
    main(main_args)