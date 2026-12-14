# Last-layer finetuning of a pretrained model on a new dataset.

import os
import sys
import argparse
from pathlib import Path

import torch
import torch.nn as nn
from torch.optim.lr_scheduler import LambdaLR

from torchvision.models import resnet50

from utils.transform import transform_without_augmentation
from utils.data import get_train_dataloader, get_test_dataloader, get_val_dataloader
from utils.training import evaluation

from math import inf

MODEL_PATH = Path(__file__).parent.parent / "models"


def parse_args():
    args = argparse.ArgumentParser(
        description="Last-layer finetuning of a pretrained model on a new dataset."
    )
    args.add_argument(
        "--epochs", type=int, default=10, help="Number of epochs for finetuning."
    )
    args.add_argument(
        "--lr", type=float, default=0.001, help="Learning rate for the optimizer."
    )
    args.add_argument(
        "--num_workers", type=int, default=4, help="Number of workers for data loading."
    )
    args.add_argument(
        "--l2_reg", type=float, default=1e-4, help="L2 regularization strength."
    )
    args.add_argument(
        "--l1_reg", type=float, default=0.0, help="L1 regularization strength."
    )
    args.add_argument(
        "--batch_size", type=int, default=32, help="Batch size for training."
    )
    args.add_argument(
        "--max_samples", type=int, default=None, help="Max amount of samples"
    )
    return args.parse_args()


def learning_rate_schedule(lr_decay_factor):
    def lr_lambda(epoch):
        return lr_decay_factor**epoch

    return lr_lambda


def train_model(
    model,
    train_loader,
    val_loader,
    loss_function,
    optimizer,
    device,
    epochs,
    lr_scheduler,
):
    model.to(device)
    best_loss = inf
    for epoch in range(epochs):
        average_loss = 0
        os.makedirs(MODEL_PATH, exist_ok=True)

        model.eval()
        model.fc.train()
        print(f"Epoch {epoch + 1}")
        print(f"Learning Rate: {optimizer.param_groups[0]['lr']:.6f}")
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = loss_function(outputs, labels)
            average_loss += loss.item()
            loss.backward()
            optimizer.step()
        lr_scheduler.step()
        average_loss /= len(train_loader)
        print(f"Training Loss: {average_loss:.4f}")
        val_loss, val_accuracy = evaluation(model, val_loader, loss_function, device)
        print(
            f"Validation Loss: {val_loss:.4f}, Validation Accuracy: {val_accuracy:.3f}"
        )
        if best_loss > val_loss:
            best_loss = val_loss
            print("saving model")
            torch.save(
                model.state_dict(), MODEL_PATH / "resnet50_last_layer_finetuned.pth"
            )


if __name__ == "__main__":
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on device {device}")

    model = resnet50(pretrained=False)
    model.load_state_dict(
        torch.load(MODEL_PATH / "resnet50_imagenet.pth", map_location=device)
    )
    model.requires_grad_(False)  # Freeze all layers
    model.fc = nn.Linear(
        model.fc.in_features, 2
    )  # Replace the last layer for binary classification
    model.fc.requires_grad_(True)  # Unfreeze the last layer (fully connected layer)

    # Define loss function and optimizer
    loss_function = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.fc.parameters(), lr=args.lr, weight_decay=args.l2_reg
    )
    lr_scheduler = LambdaLR(optimizer, lr_lambda=learning_rate_schedule(0.99))

    # Load your dataset and create DataLoader instances for training and validation
    train_loader = get_train_dataloader(
        transform=transform_without_augmentation(),
        batch_size=args.batch_size,
        shuffle=True,
        max_samples=args.max_samples,
    )

    val_loader = get_val_dataloader(
        transform=transform_without_augmentation(),
        batch_size=args.batch_size,
        shuffle=False,
        max_samples=None,
    )

    test_loader = get_test_dataloader(
        transform=transform_without_augmentation(),
        batch_size=args.batch_size,
        shuffle=False,
        max_samples=None,
    )

    # Train the model
    train_model(
        model,
        train_loader,
        val_loader,
        loss_function,
        optimizer,
        device,
        args.epochs,
        lr_scheduler,
    )
    print("Evaluating on test set...")
    model.load_state_dict(
        torch.load(
            MODEL_PATH / "resnet50_last_layer_finetuned.pth",
            map_location=device,
            weights_only=True,
        )
    )
    test_loss, test_accuracy = evaluation(model, test_loader, loss_function, device)
    print(f"Test loss: {test_loss}, Test accuracy{test_accuracy}")
