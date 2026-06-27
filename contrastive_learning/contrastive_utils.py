"""Utilities for contrastive self-supervised learning."""

import logging
from copy import deepcopy

import albumentations as A
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.data as data
from torchvision import transforms
from albumentations.pytorch.transforms import ToTensorV2
from torch.cuda.amp import GradScaler, autocast
from tqdm import tqdm

class ContrastiveTransformations:
    def __init__(self, img_size, s=1):
      # transformations applied in SimCLR article
      self.data_transform = A.Compose([
          A.RandomResizedCrop(size=(img_size, img_size), scale=(0.08, 1.0)),
          A.HorizontalFlip(p=0.5),
          A.ColorJitter(brightness=0.8*s, contrast=0.8*s, saturation=0.8*s, hue=0.2*s, p=0.8),
          A.ToGray(p=0.2),
          A.GaussianBlur(blur_limit=(3, 7), sigma_limit=[0.1, 2.0], p=0.5),
          A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
          ToTensorV2(),
        ])


    def __call__(self, x):
      # it outputs a tuple, namely 2 views (augmentations) fo the same image
      if not isinstance(x, np.ndarray):
        x = np.array(x)

      view1 = self.data_transform(image=x)["image"]
      view2 = self.data_transform(image=x)["image"]

      return  view1, view2

def imshowSTL102views(datasetOrig,datasetTransform,rows=5,figsize=(8, 15)):
    fig = plt.figure(figsize=figsize)
    for i in range(1, 3*(rows-1)+2,3):
      imgOrig = datasetOrig[i][0]
      img1=datasetTransform[i][0][0]
      img2=datasetTransform[i][0][1]

      #REMOVE NORMALIZATION
      mean = torch.tensor([0.485, 0.456, 0.406])
      std = torch.tensor([0.229, 0.224, 0.225])
      unnormalize = transforms.Normalize((-mean / std).tolist(), (1.0 / std).tolist())
      # Clip values to range [0,1] -> possible rounding errors during normalization
      imgOrig = np.clip(unnormalize(imgOrig).numpy(),0,1)
      img1 = np.clip(unnormalize(img1).numpy(),0,1)
      img2 = np.clip(unnormalize(img2).numpy(),0,1)

      label = datasetOrig[i][1]
      fig.add_subplot(rows, 3, i)
      plt.title(datasetOrig.classes[label]+ ' , original')
      plt.imshow(np.transpose(imgOrig, (1, 2, 0)))
      plt.axis("off")
      fig.add_subplot(rows, 3, i+1)
      plt.title(datasetOrig.classes[label] + ' , 1st view')
      plt.imshow(np.transpose(img1, (1, 2, 0)))
      plt.axis("off")
      fig.add_subplot(rows, 3, i+2)
      plt.title(datasetOrig.classes[label] + ' , 2nd view')
      plt.imshow(np.transpose(img2, (1, 2, 0)))
      plt.axis("off")
    plt.show()

class SimCLR():

    def __init__(self, model, optimizer, scheduler, device, batch_size, temperature, epochs):
        self.device=device
        self.model = model.to(self.device)
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.criterion = torch.nn.CrossEntropyLoss().to(self.device)
        self.temperature=temperature
        self.batch_size=batch_size
        self.epochs=epochs

    def info_nce_loss(self, features):
        '''
        The input is the output of the projection head:
        (2 * Batch_Size, Embedding_Dim)
        Let's say Batch_Size == N
        The first N rows are View 1, and the next N rows are View 2.

        The output are the logits and targets for CrossEntropyLoss.
        '''

        # Generate the label vector.
        # Example (batch_size=2): labels -> [0, 1, 0, 1].
        # Shape: (2 * batch_size) -> (4)
        # Create the mask matrix using broadcasting.
        # labels.unsqueeze(0): Shape (1, 4) -> Row vector
        # labels.unsqueeze(1): Shape (4, 1) -> Column vector
        # Broadcasting (1, 4) == (4, 1) generates a matrix.
        # Final Shape: (4, 4) -> (2 * batch_size, 2 * batch_size)
        # The resulting matrix M[i,j] is 1 if sample i and j are views of the same image, else 0.
        labels = torch.cat([torch.arange(self.batch_size) for i in range(2)], dim=0)
        labels = (labels.unsqueeze(0) == labels.unsqueeze(1)).float()
        labels = labels.to(self.device)

        # L2 Normalization, for computing the Cosine Similarity later
        # (2*barch_size, feature_dim)
        features = F.normalize(features, dim=1)

        # All vs All: compute the dot product for every feature pair
        # (2*barch_size, feature_dim) (feature_dim, 2*barch_size) -> (2*barch_size, 2*barch_size)
        similarity_matrix = torch.matmul(features, features.T)

        # Create mask: (2 * batch_size, 2 * batch_size) identity matrix, 1 is True, 0 is False
        # Labels: discard the diagonal elements, notice that boolean index will flatten the matrix
        # Then reform it to (2 * batch_size, 2 * batch_size-1)
        # Then reform the similarity_matrix: same as before
        mask = torch.eye(labels.shape[0], dtype=torch.bool).to(self.device)
        labels = labels[~mask].view(labels.shape[0], -1)
        similarity_matrix = similarity_matrix[~mask].view(similarity_matrix.shape[0], -1)

        # Select the similarity scores of positive pairs (Shape: 2*batch_size , 1)
        positives = similarity_matrix[labels.bool()].view(labels.shape[0], -1)

        # Select the similarity scores of negative pairs (Shape: 2*batch_size , 2*batch_size-2)
        negatives = similarity_matrix[~labels.bool()].view(labels.shape[0], -1)

        # Concatenate the logits: Shape (2*batch_size, 2*batch_size - 1)
        # The first column contains positive scores (target), others are negative scores.
        logits = torch.cat([positives, negatives], dim=1)

        # Create labels: The correct class is always index 0.
        labels = torch.zeros(logits.shape[0], dtype=torch.long).to(self.device)

        # Devide the temperature
        logits = logits / self.temperature
        return logits, labels

    def train(self, train_loader, use_amp = False):

        # Initialize the GradScaler if using mixed-precision training
        scaler = GradScaler(enabled=use_amp) if torch.cuda.is_available() else None

        n_iter = 0
        print("Start SimCLR training for {} epochs.".format(self.epochs))

        for epoch_counter in range(self.epochs):
            for images, _ in tqdm(train_loader):
                # concatenate the images to get: [View1_Batch, View2_Batch]
                images = torch.cat(images, dim=0)
                images = images.to(self.device)

                if torch.cuda.is_available() and use_amp:
                  with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=use_amp): # to improve performance while maintaining accuracy.
                    features = self.model(images)
                    logits, labels = self.info_nce_loss(features)
                    loss = self.criterion(logits, labels)
                else:   #autocast and mixed-precision training with FP16 is not suited for CPU
                  features = self.model(images)
                  logits, labels = self.info_nce_loss(features)
                  # calculate the CrossEntrophy loss
                  loss = self.criterion(logits, labels)

                self.optimizer.zero_grad()

                if scaler is not None:
                  scaler.scale(loss).backward()
                  scaler.step(self.optimizer)
                  scaler.update()
                else:
                  loss.backward()
                  self.optimizer.step()

                n_iter += 1

            # warmup for the first 10 epochs
            if epoch_counter >= 5:
                self.scheduler.step()

            print('Epoch: {}, Average loss: {:.4f}, lr: {:.4f}'.format(epoch_counter, loss / len(train_loader.dataset), self.scheduler.get_last_lr()[0] ))

        print("Training has finished.")

@torch.no_grad()
def prepare_data_features(model, dataset, batchsize, device, num_workers=0):
    # Prepare model
    network = deepcopy(model)

    # you need to modify network here
    network.fc = nn.Identity()

    network.eval()
    network.to(device)

    # Encode all images
    data_loader = data.DataLoader(dataset, batch_size=batchsize, num_workers=num_workers, shuffle=False, drop_last=False)

    feats, labels = [], []
    for batch_imgs, batch_labels in tqdm(data_loader):
        batch_imgs = batch_imgs.to(device)
        batch_feats = network(batch_imgs)
        feats.append(batch_feats.detach().cpu())
        labels.append(batch_labels)

    feats = torch.cat(feats, dim=0)
    labels = torch.cat(labels, dim=0)

    # Sort images by labels
    labels, idxs = labels.sort()
    feats = feats[idxs]

    return data.TensorDataset(feats, labels), [feats.numpy() , labels.numpy()]
