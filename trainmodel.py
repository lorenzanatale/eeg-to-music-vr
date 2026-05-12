import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix

# --- 1. PREPARAZIONE DATI ---
X = np.load('X_dreamer.npy')
Y = np.load('Y_valenza.npy')
Y_bin = np.where(Y > 3, 1, 0)

sc = StandardScaler()
X_scaled = sc.fit_transform(X.reshape(-1, 14)).reshape(X.shape)

# Stratify=Y_bin assicura che Train e Test abbiano le stesse percentuali di classi
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, Y_bin, test_size=0.2, random_state=42, stratify=Y_bin
)

X_train = torch.tensor(X_train).float().transpose(1, 2)
X_test = torch.tensor(X_test).float().transpose(1, 2)
y_train = torch.tensor(y_train).long()
y_test = torch.tensor(y_test).long()

train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=64, shuffle=True)
test_loader = DataLoader(TensorDataset(X_test, y_test), batch_size=64)


# --- 2. ARCHITETTURA AVANZATA (RESEARCH GRADE) ---
class CNNTesiPro(nn.Module):
    def __init__(self):
        super(CNNTesiPro, self).__init__()

        # Primo blocco: 64 filtri per catturare più dettagli
        self.conv1 = nn.Conv1d(14, 64, kernel_size=5, padding=2)
        self.bn1 = nn.BatchNorm1d(64)

        # Secondo blocco: approfondisce l'analisi
        self.conv2 = nn.Conv1d(64, 128, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm1d(128)

        self.pool = nn.MaxPool1d(2)
        self.dropout = nn.Dropout(0.5)  # Aumentato per ridurre l'overfitting

        # Terzo blocco: estrae pattern globali
        self.conv3 = nn.Conv1d(128, 256, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm1d(256)

        # Calcolo neuroni: 128 (tempo) / 2 / 2 = 32. 256 canali * 32 = 8192
        self.fc1 = nn.Linear(256 * 32, 256)
        self.fc2 = nn.Linear(256, 2)

    def forward(self, x):
        x = self.pool(F.relu(self.bn1(self.conv1(x))))
        x = self.pool(F.relu(self.bn2(self.conv2(x))))
        x = F.relu(self.bn3(self.conv3(x)))  # Senza pool per non perdere troppi dati

        x = x.view(x.size(0), -1)
        x = self.dropout(F.relu(self.fc1(x)))
        x = self.fc2(x)
        return x


# --- 3. TRAINING CON SCHEDULER ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = CNNTesiPro().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# Questo "rallenta" l'apprendimento se la precisione non migliora
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=3, factor=0.5)

print(f"Inizio training avanzato su {device}...")
epochs = 40

for epoch in range(epochs):
    model.train()
    total_loss = 0
    for data, target in train_loader:
        data, target = data.to(device), target.to(device)
        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    avg_loss = total_loss / len(train_loader)
    scheduler.step(avg_loss)  # Aggiorna la velocità di apprendimento

    if (epoch + 1) % 5 == 0:
        print(f"Epoca {epoch + 1}/{epochs} | Loss: {avg_loss:.4f}")

# --- 4. VALUTAZIONE FINALE ---
model.eval()
y_pred = []
with torch.no_grad():
    for data, target in test_loader:
        data, target = data.to(device), target.to(device)
        output = model(data).argmax(dim=1)
        y_pred.extend(output.cpu().numpy())

print("\n--- PERFORMANCE DA PUBBLICAZIONE ---")
print(classification_report(y_test, y_pred, target_names=['Negativo/Neutro', 'Positivo']))