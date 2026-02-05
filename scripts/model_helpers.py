import torch
import numpy as np
from sklearn.metrics import accuracy_score


def train_epoch(model, loss_function, optimizer, train_loader, device):
    model = model.to(device)
    model.train()

    epoch_loss = 0.0

    running_loss = 0.0
    num_correct_prediction = 0
    total_prediction = 0
    total_batches = len(train_loader)

    for batch_idx, (inputs, targets) in enumerate(train_loader):
        inputs, targets = inputs.to(device), targets.to(device)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = loss_function(outputs, targets)
        loss.backward()
        optimizer.step()
        loss_value = loss.item()
        epoch_loss += loss_value
        running_loss += loss_value

        _, predicted_indices = outputs.max(1)
        batch_size = targets.size(0)
        total_prediction += batch_size
        num_correct_in_batch = predicted_indices.eq(targets).sum().item()
        num_correct_prediction += num_correct_in_batch

        if (batch_idx + 1) % 134 == 0 or (batch_idx + 1) == total_batches:
            avg_running_loss = running_loss / 134
            accuracy = 100. * num_correct_prediction / total_prediction

            print(f'\tStep {batch_idx + 1}/{total_batches} - Loss: {avg_running_loss:.3f} | Acc: {accuracy:.2f}%')

            running_loss = 0.0
            num_correct_prediction = 0
            total_prediction = 0
    
    avg_epoch_loss = epoch_loss / total_batches
    return model, avg_epoch_loss

def evaluate(model, test_loader, device):
    model.eval()
    num_correct_predictions = 0
    total_predictions = 0

    with torch.no_grad():
        for inputs, targets in test_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            _, predicted_indices = outputs.max(1)

            batch_size = targets.size(0)
            total_predictions = total_predictions + batch_size
            correct_predictions = predicted_indices.eq(targets)
            num_correct_in_batch = correct_predictions.sum().item()
            num_correct_predictions += num_correct_in_batch

    accuracy_percentage = (num_correct_predictions / total_predictions) * 100
    print((f'\tAccuracy - {accuracy_percentage:.2f}%'))
    return accuracy_percentage

def evaluate_per_class_MNIST(model, test_loader, device):
    model.eval()
    all_targets = []
    all_predictions = []

    with torch.no_grad():
        for inputs, targets in test_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            _, predicted = outputs.max(1)

            all_targets.extend(targets.cpu().numpy())
            all_predictions.extend(predicted.cpu().numpy())

    class_accuracies = {}

    for class_idx in range(10):
        class_targets = [
            t for t, p in zip(all_targets, all_predictions) if t == class_idx
        ]
        class_predictions = [
            p for t, p in zip(all_targets, all_predictions) if t == class_idx
        ]

        if len(class_targets) > 0:
            class_accuracies[class_idx] = accuracy_score(class_targets, class_predictions)
        else:
            class_accuracies[class_idx] = 0.0
    
    return class_accuracies
