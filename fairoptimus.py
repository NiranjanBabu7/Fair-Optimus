import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

# ----- Synthetic dataset with sensitive attribute -----
def generate_dataset(n_samples=1000):
    X, y = make_classification(n_samples=n_samples, n_features=10, n_informative=5,
                               n_redundant=0, n_classes=2, random_state=42)
    sensitive = np.random.binomial(1, 0.5, size=n_samples)
    flip_idx = (sensitive == 1) & (np.random.rand(n_samples) < 0.2)
    y[flip_idx] = 1 - y[flip_idx]
    return X, y, sensitive

# ----- Fairness metrics -----
def demographic_parity_difference(y_pred, sensitive):
    group0 = (sensitive == 0)
    group1 = (sensitive == 1)
    p0 = y_pred[group0].mean() if group0.sum() > 0 else 0
    p1 = y_pred[group1].mean() if group1.sum() > 0 else 0
    return abs(p0 - p1)

def equal_opportunity_difference(y_pred, y_true, sensitive):
    group0 = (sensitive == 0) & (y_true == 1)
    group1 = (sensitive == 1) & (y_true == 1)
    tpr0 = y_pred[group0].mean() if group0.sum() > 0 else 0
    tpr1 = y_pred[group1].mean() if group1.sum() > 0 else 0
    return abs(tpr0 - tpr1)

# ----- Simple feedforward network -----
class SimpleNN(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )
    def forward(self, x):
        return self.net(x)

# ----- Training -----
def train(model, optimizer, criterion, X, y, sensitive, weights):
    model.train()
    optimizer.zero_grad()

    outputs = model(X).squeeze()
    preds = (outputs > 0.5).float()

    # Accuracy
    accuracy = (preds == y).float().mean()

    # Fairness metrics (computed as floats)
    dp_diff = demographic_parity_difference(preds.detach().cpu().numpy(), sensitive.cpu().numpy())
    eo_diff = equal_opportunity_difference(preds.detach().cpu().numpy(), y.cpu().numpy(), sensitive.cpu().numpy())
    fairness_val = (dp_diff + eo_diff) / 2

    # Convert fairness to tensor so it can be part of the loss
    fairness_term = torch.tensor(fairness_val, dtype=torch.float32)

    # Efficiency (constant placeholder)
    efficiency_val = 1.0
    efficiency_term = torch.tensor(efficiency_val, dtype=torch.float32)

    # Classification loss (gradient flows through this)
    bce_loss = criterion(outputs, y)

    # Combine into weighted loss
    total_loss = (weights['fairness'] * fairness_term +
                  weights['accuracy'] * bce_loss +
                  weights['efficiency'] * efficiency_term)

    total_loss.backward()
    optimizer.step()

    return accuracy.item(), fairness_val, efficiency_val, total_loss.item()

# ----- Evaluation -----
def evaluate(model, X, y):
    model.eval()
    with torch.no_grad():
        outputs = model(X).squeeze()
        preds = (outputs > 0.5).float()
        accuracy = (preds == y).float().mean().item()
    return accuracy

# ----- Adaptive weight update -----
def update_weights(weights, fairness, accuracy, target_fairness=0.1, target_accuracy=0.8, lr=0.1):
    if fairness > target_fairness:
        weights['fairness'] = min(weights['fairness'] + lr, 1.0)
        weights['accuracy'] = max(weights['accuracy'] - lr, 0.0)
    elif accuracy < target_accuracy:
        weights['accuracy'] = min(weights['accuracy'] + lr, 1.0)
        weights['fairness'] = max(weights['fairness'] - lr, 0.0)

    total = weights['fairness'] + weights['accuracy'] + weights['efficiency']
    for k in weights:
        weights[k] /= total
    return weights

# ----- Main -----
def main():
    X_np, y_np, sensitive_np = generate_dataset()
    scaler = StandardScaler()
    X_np = scaler.fit_transform(X_np)

    X_train, X_test, y_train, y_test, s_train, s_test = train_test_split(
        X_np, y_np, sensitive_np, test_size=0.2, random_state=42
    )

    X_train_t = torch.tensor(X_train, dtype=torch.float32)
    y_train_t = torch.tensor(y_train, dtype=torch.float32)
    s_train_t = torch.tensor(s_train, dtype=torch.int32)

    X_test_t = torch.tensor(X_test, dtype=torch.float32)
    y_test_t = torch.tensor(y_test, dtype=torch.float32)
    s_test_t = torch.tensor(s_test, dtype=torch.int32)

    model = SimpleNN(X_train.shape[1])
    optimizer = optim.Adam(model.parameters(), lr=0.01)
    criterion = nn.BCELoss()

    weights = {'fairness': 0.33, 'accuracy': 0.33, 'efficiency': 0.34}

    epochs = 100
    history = {'accuracy': [], 'fairness': [], 'weights_fairness': [], 'weights_accuracy': []}

    for epoch in range(epochs):
        acc, fair, eff, loss = train(model, optimizer, criterion, X_train_t, y_train_t, s_train_t, weights)
        weights = update_weights(weights, fair, acc)

        history['accuracy'].append(acc)
        history['fairness'].append(fair)
        history['weights_fairness'].append(weights['fairness'])
        history['weights_accuracy'].append(weights['accuracy'])

        if epoch % 10 == 0 or epoch == epochs - 1:
            print(f"Epoch {epoch}: Accuracy={acc:.3f}, Fairness={fair:.3f}, "
                  f"Weights - Fairness: {weights['fairness']:.2f}, Accuracy: {weights['accuracy']:.2f}")

    test_acc = evaluate(model, X_test_t, y_test_t)
    print(f"\nTest Accuracy: {test_acc:.3f}")

    # Plot results
    plt.figure(figsize=(12,5))
    plt.subplot(1,2,1)
    plt.plot(history['accuracy'], label='Train Accuracy')
    plt.plot(history['fairness'], label='Fairness Metric (lower is better)')
    plt.xlabel('Epoch')
    plt.legend()
    plt.title('Training Metrics Over Epochs')

    plt.subplot(1,2,2)
    plt.plot(history['weights_fairness'], label='Fairness Weight')
    plt.plot(history['weights_accuracy'], label='Accuracy Weight')
    plt.xlabel('Epoch')
    plt.legend()
    plt.title('Adaptive Weights Over Epochs')

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()
