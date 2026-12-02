# ============================================================
# RICONOSCIMENTO AUTOMATICO DELLE EMOZIONI ATTRAVERSO EEG
# ============================================================
# Due classificatori CNN-LSTM addestrati sul dataset DREAMER.
# Riferimenti: Russell (1980); Katsigiannis e Ramzan (2018).
# Le predizioni di valenza e arousal vengono combinate
# per individuare una delle quattro categorie emotive.

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

CARTELLA = Path(__file__).resolve().parent
CARTELLA_MODELLI = CARTELLA / "modelli_eeg"

EMOZIONI = {
    (1, 1): "Felice",
    (1, 0): "Rilassato",
    (0, 1): "Stressato",
    (0, 0): "Triste"
}


# ============================================================
# ARCHITETTURA CNN-LSTM
# ============================================================

class CNNLSTMEmozioni(nn.Module):

    def __init__(self, n_classi=2):
        super().__init__()

        # Estrazione delle caratteristiche EEG
        self.conv1 = nn.Conv1d(14, 64, kernel_size=5, padding=2)
        self.bn1 = nn.BatchNorm1d(64)
        self.conv2 = nn.Conv1d(64, 128, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm1d(128)
        self.pool = nn.MaxPool1d(2)

        # Analisi delle dipendenze temporali
        self.lstm = nn.LSTM(
            input_size=128,
            hidden_size=128,
            num_layers=2,
            batch_first=True,
            dropout=0.3
        )
        self.dropout = nn.Dropout(0.5)
        self.fc1 = nn.Linear(128, 64)
        self.fc2 = nn.Linear(64, n_classi)

    def forward(self, x):
        x = self.pool(F.relu(self.bn1(self.conv1(x))))
        x = F.relu(self.bn2(self.conv2(x)))
        x = x.transpose(1, 2)
        lstm_out, _ = self.lstm(x)
        x = lstm_out[:, -1, :]
        x = self.dropout(F.relu(self.fc1(x)))
        return self.fc2(x)


# ============================================================
# MODULO DI RICONOSCIMENTO EMOTIVO
# ============================================================

class RiconoscitoreEmotivo:

    def __init__(self):
        # Inferenza sulla CPU
        self.device = torch.device("cpu")
        self.modello_valenza = self.carica_modello("modello_valenza.pth")
        self.modello_arousal = self.carica_modello("modello_arousal.pth")

        # Recupero dei parametri RobustScaler
        with np.load(CARTELLA_MODELLI / "normalizzazione.npz") as normalizzazione:
            self.center = normalizzazione["center"].astype(np.float32)
            self.scale = normalizzazione["scale"].astype(np.float32)

        assert self.center.shape == (14,)
        assert self.scale.shape == (14,)
        assert np.isfinite(self.center).all()
        assert np.isfinite(self.scale).all()
        assert np.all(self.scale > 0)
        print("Modelli caricati correttamente.")

    def carica_modello(self, nome_file):
        modello = CNNLSTMEmozioni(n_classi=2).to(self.device)
        pesi = torch.load(
            CARTELLA_MODELLI / nome_file,
            map_location=self.device,
            weights_only=True
        )
        modello.load_state_dict(pesi)
        modello.eval()
        return modello

    def prepara_finestra(self, finestra):
        finestra = np.asarray(finestra, dtype=np.float32)
        if finestra.shape != (512, 14):
            raise ValueError("La finestra deve avere dimensione (512, 14)")
        if not np.isfinite(finestra).all():
            raise ValueError("La finestra contiene valori non validi")

        # Normalizzazione identica all'addestramento
        finestra = (finestra - self.center) / self.scale
        tensore = torch.from_numpy(finestra.T.copy()).float()
        return tensore.unsqueeze(0).to(self.device)

    def riconosci(self, finestra):
        x = self.prepara_finestra(finestra)
        with torch.no_grad():
            output_v = self.modello_valenza(x)
            output_a = self.modello_arousal(x)
            prob_v = torch.softmax(output_v, dim=1)
            prob_a = torch.softmax(output_a, dim=1)

        valenza = int(prob_v.argmax(dim=1).item())
        arousal = int(prob_a.argmax(dim=1).item())
        emozione = EMOZIONI[(valenza, arousal)]

        return {
            "emozione": emozione,
            "valenza": valenza,
            "arousal": arousal,
            "prob_valenza_alta": float(prob_v[0, 1].item()),
            "prob_arousal_alto": float(prob_a[0, 1].item())
        }


# ============================================================
# TEST CON REGISTRAZIONI EEG REALI DI DREAMER
# ============================================================

if __name__ == "__main__":
    riconoscitore = RiconoscitoreEmotivo()
    with np.load(CARTELLA_MODELLI / "eeg_demo.npz") as dati:
        X = dati["X"]
        tempi = dati["tempi"]

    print("Dimensioni EEG:", X.shape)
    print("\nRISULTATI DEL RICONOSCIMENTO EMOTIVO")
    print("=" * 60)

    for finestra, tempo in zip(X, tempi):
        risultato = riconoscitore.riconosci(finestra)
        print(
            f"Tempo: {tempo:6.1f} s | "
            f"{risultato['emozione']:10s} | "
            f"V: {risultato['prob_valenza_alta']:.3f} | "
            f"A: {risultato['prob_arousal_alto']:.3f}"
        )
