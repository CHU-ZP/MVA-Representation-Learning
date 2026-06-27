"""Masked autoencoder and ViT classifier components."""

import numpy as np
import torch
import torch.nn.functional as F
from einops import rearrange, repeat
from einops.layers.torch import Rearrange
from timm.layers import trunc_normal_
from timm.models.vision_transformer import Block

def random_indices(size : int):
    '''
    Returns two outputs:
    forward_indices: np.array (size,) An array of indices between 0 and size-1 in random order
    backward_indices: np.array (size,) The array of indices that reorders forward_indices back to an ordered, increasing list of numbers
      i.e. data[forward_indices][backward_indices] == data
    '''

    forward_indices = np.arange(size)
    np.random.shuffle(forward_indices)
    backward_indices = np.argsort(forward_indices)

    return forward_indices, backward_indices

def take_indices(tokens, indices):
    '''
    tokens: (N, B, C) tensor, tokens[n, b, c] is the c-th entry of the n-th token in the b-th token sequence in the minibatch
    indices: (N', B) tensor, giving the indices of the N' tokens to retrieve from the token sequence, for all token sequences in the minibatch

    output: (N', B, C) tensor, corresponding to the N' tokens corresponding to the desired indices
    '''

    # Hint: use repeat (from einops) to expand indices to an (N', B, C) tensor
    # then torch.gather to retrieve correct tokens
    N_prime, B = indices.shape
    C = tokens.shape[2]

    # Expand indices to (N', B, C)
    indices_expanded = repeat(indices, 'n b -> n b c', c=C)

    # Use gather to retrieve tokens along the first dimension (N)
    return torch.gather(tokens, 0, indices_expanded)

class PatchShuffle(torch.nn.Module):
    '''
    Shuffles the token embeddings for a minibatch (different reordering for different minibatch samples),
    then discards some of them.

    Attributes:
      ratio: Scalar in (0,1): the fraction of discarded patches
    '''
    def __init__(self, ratio) -> None:
        super().__init__()
        self.ratio = ratio

    def forward(self, patches : torch.Tensor):
        '''
        Takes the token embeddings (patches) as input.
        Generates a random reordering (forward_indices) and the mapping back to the original order (backward_indices)
        and shuffles token embeddings accordingly. Then, discards a number of patches.
        '''

        N, B, C = patches.shape
        N_kept = int(N * (1 - self.ratio))

        # The random forward and backward indices for reordering each token sequence in the minibatch:
        # (format: list of (forward_indices,backward_indices) tuples)
        indices_list = [random_indices(N) for _ in range(B)]

        # Cast them to torch tensors:
        forward_indices_np = np.stack([idx[0] for idx in indices_list], axis=1)
        backward_indices_np = np.stack([idx[1] for idx in indices_list], axis=1)

        forward_indices = torch.as_tensor(forward_indices_np, dtype=torch.long).to(patches.device)
        backward_indices = torch.as_tensor(backward_indices_np, dtype=torch.long).to(patches.device)

        # Retrieve (in 'patches') the token embeddings corresponding to the N_kept first indices in forward_indices
        kept_indices = forward_indices[:N_kept, :]
        patches = take_indices(patches, kept_indices)

        # Return
        return patches, forward_indices, backward_indices

class MAE_Encoder(torch.nn.Module):
    def __init__(self,
                 image_size=32,
                 patch_size=2,
                 emb_dim=192,
                 mlp_ratio=4,
                 num_layer=12,
                 num_head=3,
                 mask_ratio=0.75,
                 ) -> None:
        super().__init__()

        self.cls_token = torch.nn.Parameter(torch.zeros(1, 1, emb_dim))
        self.pos_embedding = torch.nn.Parameter(torch.zeros((image_size // patch_size) ** 2, 1, emb_dim))

        # Tokenization / patch embedding layer
        # Use conv2d to implement efficient patchify and linear projection
        self.patchify = torch.nn.Conv2d(3, emb_dim, patch_size, patch_size)

        # Token shuffling layer
        self.shuffle = PatchShuffle(mask_ratio)

        # Transformer layers
        self.transformer = torch.nn.Sequential(*[Block(emb_dim, num_head, mlp_ratio=mlp_ratio) for _ in range(num_layer)])
        self.layer_norm = torch.nn.LayerNorm(emb_dim)

        self.init_weight()

    def init_weight(self):
        trunc_normal_(self.cls_token, std=.02)
        trunc_normal_(self.pos_embedding, std=.02)

    def forward(self, img):
        '''
        Takes as input images in (B, C, H, W) format.
        Returns the token embeddings (including the cls token) after shuffling
        and discarding some tokens. Also returns the backward indices that allow us
        to "unshuffle" tokens to their original location in the sequence
        '''

        B = img.shape[0]

        # Create token embeddings from images, token embeddings should end up in (N, B, C) format
        # so do not forget to rearrange!
        patches = self.patchify(img)
        patches = rearrange(patches, 'b c h w -> (h w) b c')

        # Add positional embeddings
        patches = patches + self.pos_embedding

        # Add cls token
        patches = patches + self.pos_embedding

        # Shuffle tokens and keep only a subset
        patches, forward_indices, backward_indices = self.shuffle(patches)

        # Add class token
        patches = torch.cat([self.cls_token.expand(-1, B, -1), patches], dim=0)

        # Process through the transformer encoder
        # (be careful, the encoder expects patches in (B, N, C) format as input!)
        patches = rearrange(patches, 'n b c -> b n c')
        features = self.layer_norm(self.transformer(patches))

        # Reshape tokens from (B, N, C) to (N, B, C) before returning
        features = rearrange(features, 'b n c -> n b c')
        return features, backward_indices

class MAE_Decoder(torch.nn.Module):
    def __init__(self,
                 image_size=32,
                 patch_size=2,
                 emb_dim=192,
                 mlp_ratio=4,
                 num_layer=4,
                 num_head=3,
                 ) -> None:
        super().__init__()

        self.mask_token = torch.nn.Parameter(torch.zeros(1, 1, emb_dim))
        self.pos_embedding = torch.nn.Parameter(torch.zeros((image_size // patch_size) ** 2 + 1, 1, emb_dim))

        # Transformer layers
        self.transformer = torch.nn.Sequential(*[Block(emb_dim, num_head, mlp_ratio=mlp_ratio) for _ in range(num_layer)])

        # Regression head to predict pixel values
        self.head = torch.nn.Linear(emb_dim, 3 * patch_size ** 2)
        self.patch2img = Rearrange('(h w) b (c p1 p2) -> b c (h p1) (w p2)', p1=patch_size, p2=patch_size, h=image_size//patch_size)

        self.init_weight()

    def init_weight(self):
        trunc_normal_(self.mask_token, std=.02)
        trunc_normal_(self.pos_embedding, std=.02)

    def forward(self, features, backward_indices):
        N_, B, C = features.shape
        N = backward_indices.shape[0]

        # Adding the class token index (0) to the indices because the cls token is part of features
        backward_indices_augmented = torch.cat([torch.zeros(1, B).to(backward_indices), backward_indices + 1], dim=0)

        # Adding the mask tokens to the encoded features, then shuffling tokens
        # back to their correct (original) positions in the token sequence
        features = torch.cat([features, self.mask_token.expand(N + 1 - N_, B, -1)], dim=0)
        features = take_indices(features, backward_indices_augmented)

        # Adding positional embeddings
        features = features + self.pos_embedding

        # Run the tokens through the transformer decoder layers
        features = rearrange(features, 'n b c -> b n c')
        features = self.transformer(features)
        features = rearrange(features, 'b n c -> n b c')

        # Remove cls token from features
        features = features[1:]

        # Regression head: predict pixel values for each patch
        patches = self.head(features)

        # Create a mask of the same size as patches, filled with 0's in the tokens
        # that we ran through the encoder and 1's in the tokens that were masked
        mask = torch.zeros_like(patches)
        mask[N_-1:] = 1
        mask = take_indices(mask, backward_indices)

        # Reshape the patches and mask to images ((B, C, H, W) tensors)
        img = self.patch2img(patches)
        mask = self.patch2img(mask)

        return img, mask

class MAE_ViT(torch.nn.Module):
    def __init__(self,
                 image_size=32,
                 patch_size=2,
                 emb_dim=192,
                 mlp_ratio=4,
                 encoder_layer=12,
                 encoder_head=3,
                 decoder_layer=4,
                 decoder_head=3,
                 mask_ratio=0.75,
                 ) -> None:
        super().__init__()

        self.encoder = MAE_Encoder(image_size, patch_size, emb_dim, mlp_ratio, encoder_layer, encoder_head, mask_ratio)
        self.decoder = MAE_Decoder(image_size, patch_size, emb_dim, mlp_ratio, decoder_layer, decoder_head)

    def forward(self, img):
        features, backward_indices = self.encoder(img)
        predicted_img, mask = self.decoder(features, backward_indices)
        return predicted_img, mask

class ViT_Classifier(torch.nn.Module):
    '''
    This is a ViT model similar to the one in the previous lab, except that for
    instantiation it takes as argument an MAE encoder and copies the relevant layers.
    '''

    def __init__(self, encoder : MAE_Encoder, num_classes=10, pool='cls') -> None:
        super().__init__()

        assert pool in {'cls', 'mean'}, 'pool type must be either cls (cls token) or mean (mean pooling)'
        self.pool = pool

        # Deep copy of the encoder that was passed as argument,
        # so that we don't modify it if we fine-tune
        encoder = copy.deepcopy(encoder)

        # Retrieve from the encoder the relevant pre-trained layers
        self.cls_token = encoder.cls_token
        self.pos_embedding = encoder.pos_embedding
        self.patchify = encoder.patchify
        self.transformer = encoder.transformer
        self.layer_norm = encoder.layer_norm

        # Add a classification head
        D = self.pos_embedding.shape[-1]
        self.head = torch.nn.Linear(D, num_classes)

    def forward(self, img, detach=False):
        B = img.shape[0]

        patches = self.patchify(img)
        patches = rearrange(patches, 'b c h w -> (h w) b c')

        patches = patches + self.pos_embedding
        patches = torch.cat([self.cls_token.expand(-1, B, -1), patches], dim=0)
        patches = rearrange(patches, 'n b c -> b n c')

        features = self.layer_norm(self.transformer(patches))
        features = rearrange(features, 'b n c -> n b c')
        features = features.mean(dim = 0) if self.pool == 'mean' else features[0]

        if detach:
          features = features.detach()

        logits = self.head(features)
        return logits

def vector_to_class(x):
  y = torch.argmax(F.softmax(x,dim=1),axis=1)
  return y

def prediction_accuracy(predict,labels):
  accuracy = (predict == labels).sum()/(labels.shape[0])
  return accuracy
