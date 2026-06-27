"""Vision Transformer components used by the notebook."""

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat
from einops.layers.torch import Rearrange

def pair(t):
    return t if isinstance(t, tuple) else (t, t)

class PatchEmbedding(nn.Module):
    def __init__(self, image_size, patch_size, dim, channels):
        '''
        dim: Number of dimensions of patch embeddings (D in the slides)
        channels: number of channels in the input images (3 for RGB images)
        '''
        super().__init__()
        image_height, image_width = pair(image_size)
        patch_height, patch_width = pair(patch_size)

        assert image_height % patch_height == 0 and image_width % patch_width == 0, 'Image dimensions must be divisible by the patch size.'

        patch_dim = channels * patch_height * patch_width # the total number of entries in a patch

        self.num_patches = (image_height * image_width) // (patch_height * patch_width) # the number of patches in which an image is divided

        # self.net contains the sequence of layers necessary to transform a batch of images into a batch of patch embedding sequences
        self.net = nn.Sequential(
            Rearrange('b c (h p1) (w p2) -> b (h w) (p1 p2 c)',
                  p1=patch_height,
                  p2=patch_width),
            # from the -1 dim to 0, try to match patch_dim
            nn.LayerNorm(patch_dim),
            nn.Linear(patch_dim, dim),
            nn.LayerNorm(dim)

        )

    def forward(self, img):
            return self.net(img)

class FeedForward(nn.Module):
    def __init__(self, dim, hidden_dim, dropout = 0.):
        '''
        dim: The embedding dimension (standard dimension along the NN flow)
        hidden_dim: D_mlp in the slides: MLP Expansion Dimension, normally 4*dim. Inverted Botteneck
        '''
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        return self.net(x)

class Attention(nn.Module):
    def __init__(self, dim, heads = 8, dim_head = 64, dropout = 0.):
        '''
        dim: D in the slides
        heads: number of attention heads in MHSA
        dim_head: D_h in the slides
        '''
        super().__init__()
        inner_dim = dim_head *  heads
        project_out = not (heads == 1 and dim_head == dim)

        self.heads = heads
        self.scale = dim_head ** -0.5 # the multiplier that we apply to QK^T before taking the softmax

        self.norm = nn.LayerNorm(dim)

        self.attend = nn.Softmax(dim = -1)
        self.dropout = nn.Dropout(dropout)

        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias = False)

        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, dim),
            nn.Dropout(dropout)
        ) if project_out else nn.Identity()

    def forward(self, x):
        # First apply the LayerNorm to the input:
        x = self.norm(x)

        # Compute the queries, keys, values from the input, note that here we copute a huge matrix then chunk and disribute
        qkv = self.to_qkv(x).chunk(3, dim = -1)
        q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h = self.heads), qkv)

        # Compute the similarities between queries and keys i.e., all the q_i^T k_j / sqrt(D_h)
        dots = torch.matmul(q, k.transpose(-1, -2)) * self.scale

        # Compute the attention maps
        attn = self.attend(dots)

        # Apply dropout
        attn = self.dropout(attn)

        # Multiply the attention maps A with the values V
        out = torch.matmul(attn, v)

        # Reshape (in the slides, this corresponds to concatenating the output of each head) and project to the embedding dimension D
        out = rearrange(out, 'b h n d -> b n (h d)')
        return self.to_out(out)

class Transformer(nn.Module):
    def __init__(self, dim, depth, heads, dim_head, mlp_dim, mlp_dropout = 0., att_dropout = 0.):
        '''
        dim: D in the slides, Slides: Input vectors: X (Shape: 𝑁×𝐷)
        depth: number of encoder layers/blocks
        heads: number of attention heads for the MHSA
        dim_head: D_h in the slides
        mlp_dim: D_mlp in the slides
        mlp_dropout: dropout probability for the MLP
        att_dropout: dropout probability for the MHSA
        '''
        # Normally  dim_head = dim/heads, but not necessary

        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.layers = nn.ModuleList([])
        for _ in range(depth):
            # Each layer contains first an Attention module, then a FeedForward module:
            self.layers.append(nn.ModuleList([
                Attention(dim, heads = heads, dim_head = dim_head, dropout = att_dropout),
                FeedForward(dim, mlp_dim, dropout = mlp_dropout)
            ]))

    def forward(self, x):
        # We go through each layer, and sequentially modify the input.
        # Remember that encoder blocks use residual connections around the MHSA and MLP layers:
        for attn, ff in self.layers:
            x = attn(x) + x
            x = ff(x) + x

        return self.norm(x)

class ViT(nn.Module):
    def __init__(self, *, image_size, patch_size, num_classes, dim, depth, heads, mlp_dim, pool = 'cls', channels = 3, dim_head = 64, mlp_dropout = 0., att_dropout = 0., emb_dropout = 0.):
        super().__init__()

        # Patch embedding section
        self.to_patch_embedding = PatchEmbedding(image_size, patch_size, dim, channels)

        assert pool in {'cls', 'mean'}, 'pool type must be either cls (cls token) or mean (mean pooling)'

        # Learnable positional embeddings and cls token
        self.pos_embedding = nn.Parameter(torch.randn(1, self.to_patch_embedding.num_patches + 1, dim))
        self.cls_token = nn.Parameter(torch.randn(1, 1, dim))
        self.dropout = nn.Dropout(emb_dropout)

        # Main body of the transformer (all encoder blocks)
        self.transformer = Transformer(dim, depth, heads, dim_head, mlp_dim, mlp_dropout, att_dropout)

        # cls token or global average pooling
        self.pool = pool

        # classification head
        # self.mlp_head = nn.Linear(dim, num_classes)
        self.mlp_head = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, num_classes)
        )

    def forward(self, img):
        # Transform images into sequences of patches
        x = self.to_patch_embedding(img)

        # Retrieve dimensions
        b, n, _ = x.shape

        # Append the class token before the spatial tokens
        cls_tokens = repeat(self.cls_token, '1 1 d -> b 1 d', b = b)
        x = torch.cat((cls_tokens, x), dim=1)

        # Add the positional embeddings
        x += self.pos_embedding[:, :(n + 1)]

        # Apply dropout
        x = self.dropout(x)

        # Forward the embeddings through the transformer blocks
        x = self.transformer(x)

        # Retrieve the relevant output, either the cls token embedding, or the average pooling of all tokens (including the class token)
        # Hint: at this stage, the embeddings x are a (B, N+1, D) tensor with the class token in front of the N spatial tokens
        x =  x[:, 0] if self.pool == 'cls' else x.mean(dim = 1)

        # Apply the classification head to map to a vector of unnormalized probabilities
        return self.mlp_head(x)

def vector_to_class(x):
  y = torch.argmax(x, dim=1)
  return y

def prediction_accuracy(predict,labels):
  accuracy = (predict == labels).float().mean()
  return accuracy

def visualize_attention(model, dataset, device, num_images=3):
    model.eval()

    indices = np.random.choice(len(dataset), num_images, replace=False)

    attention_maps = []
    def hook_fn(module, input, output):
        attention_maps.append(output.detach().cpu())

    hook = model.transformer.layers[-1][0].attend.register_forward_hook(hook_fn)

    images = []
    labels = []
    for idx in indices:
        img, label = dataset[idx]
        images.append(img)
        labels.append(label)

    batch_imgs = torch.stack(images).to(device)

    with torch.no_grad():
        model(batch_imgs)

    hook.remove()

    atts = attention_maps[0]
    cls_att = atts[:, :, 0, 1:]

    grid_size = 32 // 4
    att_maps = rearrange(cls_att, 'b h (x y) -> b h x y', x=grid_size, y=grid_size)

    n_heads = att_maps.shape[1]
    fig, axes = plt.subplots(num_images, n_heads + 1, figsize=(15, 6))

    for i in range(num_images):
        img_np = images[i].permute(1, 2, 0).numpy()
        img_np = (img_np - img_np.min()) / (img_np.max() - img_np.min())

        axes[i, 0].imshow(img_np)
        axes[i, 0].set_title(cifar_10_list[labels[i]])
        axes[i, 0].axis('off')

        for h in range(n_heads):
            att = att_maps[i, h].unsqueeze(0).unsqueeze(0)
            att = F.interpolate(att, size=(32, 32), mode='bicubic', align_corners=False)
            att = att.squeeze().numpy()

            axes[i, h+1].imshow(img_np)
            axes[i, h+1].imshow(att, cmap='jet', alpha=0.5)
            axes[i, h+1].axis('off')
            if i == 0:
                axes[i, h+1].set_title(f"Head {h+1}")

    plt.tight_layout()
    plt.show()
