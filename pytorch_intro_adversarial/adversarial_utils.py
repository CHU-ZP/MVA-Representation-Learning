"""Utilities for the adversarial examples notebook."""

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim


device = torch.device("cpu")
loss_model = None


def set_context(device_value=None, loss_model_value=None):
    """Share notebook runtime objects with helper functions that need them."""
    global device, loss_model
    if device_value is not None:
        device = device_value
    if loss_model_value is not None:
        loss_model = loss_model_value

class FullyConnectedNet(nn.Module):
    def __init__(self, input_size, hidden_sizes, output_size):
        super(FullyConnectedNet, self).__init__()
        layers = []
        layers.append(nn.Flatten())

        prev_dim = input_size
        for h_dim in hidden_sizes:
            layers.append(nn.Linear(prev_dim, h_dim))
            layers.append(nn.BatchNorm1d(h_dim))
            layers.append(nn.ReLU())
            prev_dim = h_dim

        layers.append(nn.Linear(prev_dim, output_size))

        self.model = nn.Sequential(*layers)

    def forward(self, x):
        return self.model(x)

def training(model, train_loader, optimizer, num_epochs, loss_model):
  for epoch in range(num_epochs):
    model.train()
    for i, (images, labels) in enumerate(train_loader):

        # Put images to GPU
        X = images.to(device)
        Y = labels.to(device)

        # Forward pass
        outputs = model(X)
        loss = loss_model(outputs, Y)

        # Backward and optimize
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if (i + 1) % 100 == 0:
            print(f'Epoch [{epoch+1}/{num_epochs}], Step [{i+1}/{len(train_loader)}], Loss: {loss.item():.4f}')

def evaluation(model, test_loader):
  model.eval()

  correct = 0
  total = 0

  for images, labels in test_loader:

      X  = images.to(device)
      Y  = labels.to(device)

      outputs = model(X) # array of size [num test images, num classes]

      predicted_class = torch.argmax(outputs.data, dim=1) # faster

      total += len(Y)
      correct += (predicted_class == Y).sum()

  print('Accuracy of test images: %f %%' % (100 * float(correct) / total))
  return 100 * float(correct) / total

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def plot_results(X, r, Xr, Y, l, fail=True):


    fig, axes = plt.subplots(nrows=1, ncols=3, figsize=(25, 7))
    im1 = axes[0].imshow(X.squeeze().cpu().detach().numpy(), interpolation='nearest', cmap=plt.cm.gray)
    axes[0].set_title(f"Original Image. Correct class is {Y}",fontsize=22)

    im3=axes[2].imshow(r.squeeze().cpu().detach().numpy(), interpolation='nearest', cmap=plt.cm.gray)
    axes[2].set_title(f"Residual added",fontsize=22)

    if fail:
        im2=axes[1].imshow(Xr.squeeze().cpu().detach().numpy(), interpolation='nearest', cmap=plt.cm.gray)
        axes[1].set_title(f"Modified Image, FAILED to predict class {l.item()}",fontsize=22)
    else:
        im2=axes[1].imshow(Xr.squeeze().cpu().detach().numpy(), interpolation='nearest', cmap=plt.cm.gray)
        axes[1].set_title(f"Modified Image, PREDICTED class {l.item()}",fontsize=22)

    # Add a single colorbar for all subplots
    cbar = fig.colorbar(im3, ax=axes, orientation='vertical', fraction=0.02, pad=0.04)
    cbar.set_label('Intensity (0 to 1)')

    # Show the plots
    plt.show()

def targeted_l_bfgs_attack(
    model,
    image,
    target_label,
    loss_model,
    initial_c,
    max_c,
    max_iter_search,
    mult_c,
    lr_LBFGS,
    max_iter_LBFGS,
    epsilon_LBFGS,
):
    image = image.to(device)
    target_label = target_label.to(device).view(1)
    r = torch.zeros_like(image, requires_grad=True, device=device)
    x_r = torch.clamp(image + r, 0, 1)

    def objective(c_value):
        adv_image = torch.clamp(image + r, 0, 1)
        pred = model(adv_image)
        return c_value * torch.norm(r, p=1) + loss_model(pred, target_label)

    c = initial_c
    iteration = 0
    succeeded = False

    while (c <= max_c) and (iteration <= max_iter_search):
        optimizer_lbfgs = optim.LBFGS(
            [r],
            lr=lr_LBFGS,
            max_iter=max_iter_LBFGS,
            tolerance_grad=epsilon_LBFGS,
            tolerance_change=epsilon_LBFGS,
        )

        def closure():
            optimizer_lbfgs.zero_grad()
            loss = objective(c)
            loss.backward()
            return loss

        optimizer_lbfgs.step(closure)

        with torch.no_grad():
            x_r = torch.clamp(image + r, 0, 1)
            predicted_label = torch.argmax(model(x_r), dim=1)

        iteration += 1
        if predicted_label == target_label:
            print(f"Found c = {c:.6f} satisfying f(x + r) = l")
            succeeded = True
            break

        c *= mult_c
        if iteration % 20 == 0:
            print(f"Iter {iteration}/{max_iter_search}, Value of c: {c:.6f}")

    return r, x_r, target_label, c, iteration, succeeded

def check_cross_network_performance(model_source, model_target, image, perturbation, true_label):
    model_source.eval()
    model_target.eval()

    adv_image = torch.clamp(image + perturbation, 0, 1)

    pred_source = model_source(adv_image).argmax(dim=1)

    pred_target = model_target(adv_image).argmax(dim=1)

    label_val = true_label.item() if isinstance(true_label, torch.Tensor) else true_label

    print("=== Cross-Network Transferability Test ===")
    print(f"True Label: {label_val}")
    print(f"Model 1 Prediction (Source): {pred_source.item()} (Wrong)")
    print(f"Model 2 Prediction (Target): {pred_target.item()} (Is it also wrong?)")

    if pred_source.item() != label_val and pred_target.item() != label_val:
        print("\n[Conclusion] The adversarial example TRANSFERED successfully!")
        print("Model 2 was also fooled, even though it has a different architecture.")
    elif pred_target.item() == label_val:
        print("\n[Conclusion] The adversarial example did NOT transfer.")
        print("Model 2 correctly classified the image.")
    else:
        print("\n[Conclusion] Mixed results.")

def adam_attack(model, image, target_label, c=0.1, max_iter=500, learning_rate=0.01):
    image = image.to(device)
    target_label = target_label.to(device)

    model.eval()

    r = torch.zeros_like(image, requires_grad=True, device=device)

    optimizer = optim.Adam([r], lr=learning_rate)

    successful_r = None

    for i in range(max_iter):
        optimizer.zero_grad()

        adv_image = torch.clamp(image + r, 0, 1)

        output = model(adv_image)

        loss_ce = loss_model(output, target_label)
        loss_reg = torch.norm(r, p=1)

        total_loss = c * loss_reg + loss_ce

        total_loss.backward()
        optimizer.step()

        pred_label = torch.argmax(output, dim=1)
        if pred_label == target_label:
            successful_r = r.detach().clone()

        if (i+1) % 100 == 0:
            print(f"Iter {i+1}/{max_iter}, Loss: {total_loss.item():.4f}, Pred: {pred_label.item()}")

    return successful_r

def fgsm_attack(X, Y, model, loss_model, eps):
    '''
    Function for attecking
    '''

    X = X.clone().detach().to(device)
    Y = Y.to(device)

    X.requires_grad = True

    output = model(X)
    loss = loss_model(output, Y)

    model.zero_grad()
    loss.backward()

    data_grad = X.grad.data

    r = eps * data_grad.sign()
    Xr = X + r

    Xr = torch.clamp(Xr, 0, 1)

    with torch.no_grad():
        output_adv = model(Xr)
        perturbed_pred = output_adv.argmax(dim=1)

    return Xr, r, perturbed_pred
