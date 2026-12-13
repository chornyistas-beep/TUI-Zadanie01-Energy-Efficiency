import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Fixujeme náhodný seed pre reprodukovateľnosť výsledkov
torch.manual_seed(42)
np.random.seed(42)

# 1. Načítanie a úprava dát
df = pd.read_excel("ENB2012_data.xlsx")
df.columns = [
    "Relative_Compactness",      # X1
    "Surface_Area",              # X2
    "Wall_Area",                 # X3
    "Roof_Area",                 # X4
    "Overall_Height",            # X5
    "Orientation",               # X6
    "Glazing_Area",              # X7
    "Glazing_Area_Distribution", # X8
    "Heating_Load",              # Y1 (Cieľ / Target)
    "Cooling_Load"               # Y2 (Odstránime)
]
df = df.drop(columns=["Cooling_Load"])

feature_names = [col for col in df.columns if col != "Heating_Load"]
X = df[feature_names].values.astype(np.float32)
y = df["Heating_Load"].values.astype(np.float32).reshape(-1, 1)

# 2. Rozdelenie dát v pomere 70 : 15 : 15 (Train : Val : Test)
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.30, random_state=42)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.50, random_state=42)

# Škálovanie vstupov (fit iba na trénovacích dátach!)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)
X_test_scaled = scaler.transform(X_test)

# 3. PyTorch Dataset a DataLoader
class EnergyDataset(Dataset):
    def __init__(self, features, targets):
        self.X = torch.tensor(features, dtype=torch.float32)
        self.y = torch.tensor(targets, dtype=torch.float32)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

train_loader = DataLoader(EnergyDataset(X_train_scaled, y_train), batch_size=32, shuffle=True)

X_train_t = torch.tensor(X_train_scaled, dtype=torch.float32)
X_val_t = torch.tensor(X_val_scaled, dtype=torch.float32)
y_val_t = torch.tensor(y_val, dtype=torch.float32)
X_test_t = torch.tensor(X_test_scaled, dtype=torch.float32)

# 4. Definícia modelov v PyTorch (nn.Module)
class LinearBaseline(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.linear = nn.Linear(input_dim, 1)

    def forward(self, x):
        return self.linear(x)

class MLP1Hidden(nn.Module):
    def __init__(self, input_dim, hidden_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, x):
        return self.net(x)

class MLP2Hidden(nn.Module):
    def __init__(self, input_dim, h1, h2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, h1),
            nn.ReLU(),
            nn.Linear(h1, h2),
            nn.ReLU(),
            nn.Linear(h2, 1)
        )

    def forward(self, x):
        return self.net(x)

# 5. Vlastná trénovacia a validačná slučka
def train_and_validate(model, train_loader, X_val_t, y_val_t, epochs=400, lr=0.01):
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    train_losses, val_losses = [], []

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        for batch_X, batch_y in train_loader:
            optimizer.zero_grad()
            preds = model(batch_X)
            loss = criterion(preds, batch_y)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * len(batch_X)

        train_losses.append(running_loss / len(train_loader.dataset))

        model.eval()
        with torch.no_grad():
            val_preds = model(X_val_t)
            val_loss = criterion(val_preds, y_val_t).item()
            val_losses.append(val_loss)

    return train_losses, val_losses

# 6. Výber veľkosti vrstiev podľa validačnej chyby (bez použitia testovacej množiny)
print("--- Výber hyperparametrov na validačnej množine (Val MSE) ---")
best_h1, best_val1 = None, float("inf")
for h in [16, 32, 64]:
    torch.manual_seed(42)
    temp_model = MLP1Hidden(8, h)
    _, val_hist = train_and_validate(temp_model, train_loader, X_val_t, y_val_t, epochs=300, lr=0.01)
    print(f"MLP (1 skrytá vrstva, h={h}): Val MSE = {val_hist[-1]:.4f}")
    if val_hist[-1] < best_val1:
        best_val1, best_h1 = val_hist[-1], h

best_h2, best_val2 = None, float("inf")
for h1, h2 in [(32, 16), (64, 32)]:
    torch.manual_seed(42)
    temp_model = MLP2Hidden(8, h1, h2)
    _, val_hist = train_and_validate(temp_model, train_loader, X_val_t, y_val_t, epochs=300, lr=0.01)
    print(f"MLP (2 skryté vrstvy, h={h1},{h2}): Val MSE = {val_hist[-1]:.4f}")
    if val_hist[-1] < best_val2:
        best_val2, best_h2 = val_hist[-1], (h1, h2)

# 7. Finálne trénovanie všetkých 3 modelov
torch.manual_seed(42)
model_lin = LinearBaseline(8)
lin_tr_loss, lin_val_loss = train_and_validate(model_lin, train_loader, X_val_t, y_val_t, epochs=400, lr=0.05)

torch.manual_seed(42)
model_mlp1 = MLP1Hidden(8, best_h1)
mlp1_tr_loss, mlp1_val_loss = train_and_validate(model_mlp1, train_loader, X_val_t, y_val_t, epochs=400, lr=0.01)

torch.manual_seed(42)
model_mlp2 = MLP2Hidden(8, best_h2[0], best_h2[1])
mlp2_tr_loss, mlp2_val_loss = train_and_validate(model_mlp2, train_loader, X_val_t, y_val_t, epochs=400, lr=0.01)

# 8. Vyhodnotenie metrík (MAE, RMSE, R2) na trénovacej a testovacej množine
models = {
    "Linear Regression (Baseline)": model_lin,
    f"MLP 1-layer (8->{best_h1}->1)": model_mlp1,
    f"MLP 2-layers (8->{best_h2[0]}->{best_h2[1]}->1)": model_mlp2
}

results = []
predictions_test = {}

for name, model in models.items():
    model.eval()
    with torch.no_grad():
        pred_tr = model(X_train_t).numpy()
        pred_te = model(X_test_t).numpy()
    predictions_test[name] = pred_te

    num_params = sum(p.numel() for p in model.parameters())
    results.append({
        "Model": name,
        "Params": num_params,
        "Train_MAE": mean_absolute_error(y_train, pred_tr),
        "Train_RMSE": np.sqrt(mean_squared_error(y_train, pred_tr)),
        "Train_R2": r2_score(y_train, pred_tr),
        "Test_MAE": mean_absolute_error(y_test, pred_te),
        "Test_RMSE": np.sqrt(mean_squared_error(y_test, pred_te)),
        "Test_R2": r2_score(y_test, pred_te),
    })

results_df = pd.DataFrame(results)
print("\n--- Porovnávacia tabuľka modelov ---")
print(results_df.round(4).to_string(index=False))

# 9. Analýza najväčších chýb najlepšieho modelu (MLP 2-layers) na testovacích dátach
best_name = list(models.keys())[-1]
best_preds = predictions_test[best_name].flatten()
error_df = pd.DataFrame(X_test, columns=feature_names)
error_df["Actual_Heating_Load"] = y_test.flatten()
error_df["Predicted_Heating_Load"] = best_preds
error_df["Absolute_Error"] = np.abs(error_df["Actual_Heating_Load"] - error_df["Predicted_Heating_Load"])

print("\n--- Top 5 budov s najväčšou absolútnou chybou (Test set) ---")
print(error_df.sort_values(by="Absolute_Error", ascending=False).head(5).round(2).to_string(index=False))

# 10. Vizualizácia 1: Krivky učenia (Learning Curves)
fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
histories = [
    ("Linear Regression", lin_tr_loss, lin_val_loss),
    (f"MLP 1-layer ({best_h1})", mlp1_tr_loss, mlp1_val_loss),
    (f"MLP 2-layers {best_h2}", mlp2_tr_loss, mlp2_val_loss)
]

for ax, (title, tr_l, val_l) in zip(axes, histories):
    ax.plot(tr_l, label="Train MSE")
    ax.plot(val_l, label="Validation MSE", linestyle="--")
    ax.set_title(f"Krivka učenia: {title}")
    ax.set_xlabel("Epocha (Epoch)")
    ax.set_ylabel("MSE Loss")
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.5)

plt.tight_layout()
plt.savefig("learning_curves.png", dpi=150)
plt.close()

# 11. Vizualizácia 2: Skutočné vs. Predikované hodnoty s ideálnou diagonálou
fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
for ax, (name, pred_te) in zip(axes, predictions_test.items()):
    ax.scatter(y_test, pred_te, alpha=0.6, color="teal")
    min_val = min(y_test.min(), pred_te.min())
    max_val = max(y_test.max(), pred_te.max())
    ax.plot([min_val, max_val], [min_val, max_val], "r--", linewidth=2, label="Ideálna diagonála")
    ax.set_title(name)
    ax.set_xlabel("Skutočná záťaž (Actual)")
    ax.set_ylabel("Predikovaná záťaž (Predicted)")
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.5)

plt.tight_layout()
plt.savefig("actual_vs_predicted.png", dpi=150)
plt.close()
print("\nHotovo! Grafy learning_curves.png a actual_vs_predicted.png boli uložené.")