"""
trainmodel.py — Riconoscimento emozioni da EEG con CNN+LSTM
============================================================
Corregge tutti i problemi della versione precedente:

  PROBLEMA 1 → Data leakage
    Prima : train_test_split sui segmenti mescolava finestre dello
            stesso soggetto in train e test.
    Ora   : LOSO (Leave-One-Subject-Out) — ogni fold usa un soggetto
            intero come test, gli altri 22 come train.

  PROBLEMA 2 → Normalizzazione globale
    Prima : StandardScaler su tutto il dataset, incluso il test.
    Ora   : lo scaler viene fittato SOLO sui dati di training di ogni
            fold, poi applicato al test senza contaminazione.

  PROBLEMA 3 → Sbilanciamento classi ignorato
    Prima : CrossEntropyLoss senza pesi → il modello tendeva verso
            la classe maggioritaria.
    Ora   : compute_class_weight calcola pesi inversamente proporzionali
            alla frequenza di ogni classe.

  PROBLEMA 4 → CNN pura, nessuna dipendenza temporale
    Prima : tre layer Conv1d + FC — cattura pattern locali ma perde
            la struttura sequenziale del segnale EEG.
    Ora   : CNN (feature spaziali) + LSTM (dipendenze temporali).

  PROBLEMA 5 → Solo valenza, solo 2 classi
    Prima : un unico classificatore binario sulla valenza.
    Ora   : tre task — valenza binaria, arousal binario, e le 4 classi
            emotive del modello di Russell (valenza x arousal).

  BUG TECNICO → compute_class_weight
    Prima : classes=[0,1] lista Python → errore sklearn.
    Ora   : classes=np.arange(n_classi) array NumPy.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, f1_score,
                             classification_report, confusion_matrix)
from sklearn.utils.class_weight import compute_class_weight
import pandas as pd
import json
import warnings
warnings.filterwarnings('ignore')


# ===========================================================================
# 1. CARICAMENTO DATI
# ===========================================================================
print("Caricamento dati...")
X     = np.load('X_dreamer.npy')   # (N, 128, 14)  — segmenti EEG
Y_val = np.load('Y_valenza.npy')   # (N,)           — label 1-5
Y_aro = np.load('Y_arousal.npy')   # (N,)           — label 1-5
S_ids = np.load('S_ids.npy')       # (N,)           — soggetto 0..22

print(f"  Segmenti totali : {len(X):,}")
print(f"  Soggetti        : {len(np.unique(S_ids))}")

# --- Binarizzazione ---
# Soglia 3 sulla scala 1-5: <=3 → 0 (negativo/basso), >3 → 1 (positivo/alto).
# E' la binarizzazione standard usata in tutti i paper su DREAMER.
Y_val_bin = np.where(Y_val > 3, 1, 0).astype(np.int64)
Y_aro_bin = np.where(Y_aro > 3, 1, 0).astype(np.int64)

# --- 4 classi emotive (modello di Russell valenza x arousal) ---
# Combiniamo i due assi in un quadrante emotivo:
#   0 = Felice/Eccitato   (val alta,  aro alto)
#   1 = Rilassato/Calmo   (val alta,  aro basso)
#   2 = Stressato/Teso    (val bassa, aro alto)
#   3 = Triste/Depresso   (val bassa, aro basso)
# Questa e' la codifica che userai per guidare MusicGen e TouchDesigner.
def crea_label_4classi(v_bin, a_bin):
    labels = np.zeros(len(v_bin), dtype=np.int64)
    labels[(v_bin == 1) & (a_bin == 1)] = 0  # Felice
    labels[(v_bin == 1) & (a_bin == 0)] = 1  # Rilassato
    labels[(v_bin == 0) & (a_bin == 1)] = 2  # Stressato
    labels[(v_bin == 0) & (a_bin == 0)] = 3  # Triste
    return labels

Y_4cls     = crea_label_4classi(Y_val_bin, Y_aro_bin)
nomi_4cls  = ['Felice', 'Rilassato', 'Stressato', 'Triste']

print(f"\n  Distribuzione 4 classi:")
for i, nome in enumerate(nomi_4cls):
    n = (Y_4cls == i).sum()
    print(f"    {i} {nome:<12}: {n:,} ({n/len(Y_4cls)*100:.1f}%)")


# ===========================================================================
# 2. ARCHITETTURA CNN + LSTM
# ===========================================================================
class CNNLSTMEmozioni(nn.Module):
    """
    Classificatore ibrido per segnali EEG.

    Input  : (batch, 14, 128)  — 14 canali EEG, 128 campioni (1 secondo)
    Output : (batch, n_classi) — logit per 2 o 4 classi

    Flusso:
        Conv1d  -> estrae pattern spaziali tra i 14 elettrodi
        MaxPool -> dimezza la sequenza temporale (128 -> 64)
        Conv1d  -> raffina le feature estratte
        LSTM    -> modella le dipendenze temporali lungo i 64 step
        FC      -> classifica dall'ultimo stato nascosto LSTM
    """

    def __init__(self, n_classi=2):
        super().__init__()

        # Blocco CNN
        # Conv1d(in_channels, out_channels, kernel_size, padding)
        # padding = kernel_size//2 -> mantiene la lunghezza temporale invariata
        self.conv1 = nn.Conv1d(14,  64, kernel_size=5, padding=2)
        self.bn1   = nn.BatchNorm1d(64)
        # BatchNorm: normalizza ogni feature map -> addestramento piu' stabile,
        # permette learning rate piu' alto senza divergenza

        self.conv2 = nn.Conv1d(64, 128, kernel_size=3, padding=1)
        self.bn2   = nn.BatchNorm1d(128)

        self.pool  = nn.MaxPool1d(kernel_size=2)
        # MaxPool(2): 128 campioni -> 64 step — invarianza a piccoli shift temporali

        # Blocco LSTM
        # input_size=128: ogni step e' un vettore di 128 feature (dall'ultimo Conv)
        # hidden_size=128: dimensione dello stato nascosto
        # num_layers=2: due LSTM impilate -> cattura dipendenze a scala diversa
        # dropout=0.3: regolarizzazione tra i layer LSTM (solo se num_layers > 1)
        self.lstm  = nn.LSTM(input_size=128, hidden_size=128,
                             num_layers=2, batch_first=True, dropout=0.3)

        # Classificatore finale
        self.dropout = nn.Dropout(0.5)
        self.fc1     = nn.Linear(128, 64)
        self.fc2     = nn.Linear(64, n_classi)

    def forward(self, x):
        # x: (batch, 14, 128)

        x = self.pool(F.relu(self.bn1(self.conv1(x))))
        # -> (batch, 64, 64)   dopo conv1 + relu + pool

        x = F.relu(self.bn2(self.conv2(x)))
        # -> (batch, 128, 64)  dopo conv2 + relu (no pool: manteniamo 64 step)

        x = x.transpose(1, 2)
        # -> (batch, 64, 128)  LSTM vuole (batch, seq_len, features)

        lstm_out, _ = self.lstm(x)
        # lstm_out: (batch, 64, 128)
        # Prendiamo solo l'ultimo step: ha "visto" l'intera sequenza
        x = lstm_out[:, -1, :]
        # -> (batch, 128)

        x = self.dropout(F.relu(self.fc1(x)))
        return self.fc2(x)
        # -> (batch, n_classi)


# ===========================================================================
# 3. FUNZIONE DI TRAINING — UN FOLD
# ===========================================================================
def train_fold(X_tr, y_tr, X_te, y_te, n_classi, device, epochs=30):
    """
    Allena e valuta il modello su un singolo fold LOSO.

    Parametri
    ----------
    X_tr, y_tr  : training (22 soggetti normalizzati)
    X_te, y_te  : test (1 soggetto normalizzato con il suo scaler)
    n_classi    : 2 per binario, 4 per quadrante emotivo
    device      : torch.device
    epochs      : epoche di training

    Ritorna
    -------
    dict con accuracy, f1_macro, report, confusion_matrix
    """

    # Conversione in tensori
    # transpose(1,2): (N, 128, 14) -> (N, 14, 128) — formato Conv1d
    Xtr = torch.tensor(X_tr, dtype=torch.float32).transpose(1, 2)
    Xte = torch.tensor(X_te, dtype=torch.float32).transpose(1, 2)
    ytr = torch.tensor(y_tr, dtype=torch.long)

    loader = DataLoader(TensorDataset(Xtr, ytr),
                        batch_size=64, shuffle=True,
                        pin_memory=(device.type == 'cuda'))

    # Pesi di classe: compensano lo sbilanciamento tra classi.
    # Se la classe 0 ha il doppio dei campioni della classe 1,
    # ogni errore sulla classe 1 pesera' il doppio nel gradiente.
    # NOTA: classes deve essere np.ndarray, non lista Python (bug fix).
    classi = np.arange(n_classi)
    pesi   = compute_class_weight('balanced', classes=classi, y=y_tr)
    pesi_t = torch.tensor(pesi, dtype=torch.float32).to(device)

    model     = CNNLSTMEmozioni(n_classi=n_classi).to(device)
    criterion = nn.CrossEntropyLoss(weight=pesi_t)
    optimizer = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    # weight_decay = L2 regularization: penalizza pesi grandi -> meno overfitting

    # CosineAnnealingLR: il learning rate segue una curva coseno.
    # Inizia alto (esplora lo spazio dei pesi) e scende gradualmente
    # (converge con passi fini). Piu' efficace di ReduceLROnPlateau
    # per training brevi come i fold LOSO.
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    # Loop di training
    model.train()
    for epoch in range(epochs):
        for Xb, yb in loader:
            Xb, yb = Xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(Xb), yb)
            loss.backward()
            # Gradient clipping: limita la norma del gradiente a 1.0.
            # Previene il "gradient explosion" tipico delle LSTM su
            # sequenze con gradienti che si moltiplicano layer per layer.
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
        scheduler.step()

        if (epoch + 1) % 10 == 0:
            print(f"      epoca {epoch+1}/{epochs}", end='\r')

    # Valutazione
    model.eval()
    with torch.no_grad():
        y_pred = model(Xte.to(device)).argmax(dim=1).cpu().numpy()

    target_names = (['Neg', 'Pos'] if n_classi == 2 else nomi_4cls)

    return {
        'accuracy' : accuracy_score(y_te, y_pred),
        'f1_macro' : f1_score(y_te, y_pred, average='macro', zero_division=0),
        'report'   : classification_report(y_te, y_pred,
                                           target_names=target_names,
                                           zero_division=0),
        'cm'       : confusion_matrix(y_te, y_pred),
    }


# ===========================================================================
# 4. LOSO CROSS-VALIDATION
# ===========================================================================
def loso(X, Y, S_ids, n_classi, device, nome_task, epochs=30):
    """
    Leave-One-Subject-Out cross-validation.

    Per ogni soggetto s (0..22):
      - Test  : tutti i segmenti del soggetto s
      - Train : tutti i segmenti degli altri 22 soggetti

    La normalizzazione avviene DOPO la suddivisione train/test:
      sc.fit(X_train) -> sc.transform(X_train) e sc.transform(X_test)
    Cosi' la media/std del test non influenza mai la normalizzazione.

    Al termine: media +/- std di accuracy e F1 tra i 23 soggetti.
    """
    n_soggetti = len(np.unique(S_ids))
    accs, f1s  = [], []
    cms        = []

    print(f"\n{'='*58}")
    print(f"  LOSO — {nome_task}")
    print(f"  {n_classi} classi | {epochs} epoche/fold | 23 soggetti")
    print(f"{'='*58}")
    print(f"  {'Fold':<6} {'Acc':>7} {'F1':>7} {'n test':>8}")
    print(f"  {'-'*32}")

    for s in range(n_soggetti):

        # Suddivisione per soggetto
        mask_te  = (S_ids == s)
        mask_tr  = ~mask_te
        X_tr_raw = X[mask_tr]
        X_te_raw = X[mask_te]
        y_tr     = Y[mask_tr]
        y_te     = Y[mask_te]

        # Normalizzazione senza data leakage:
        # reshape(-1, 14): appiattisce (n_seg, 128, 14) -> (n_seg*128, 14)
        # cosi' lo scaler calcola media/std su tutti i campioni temporali
        sc   = StandardScaler()
        X_tr = sc.fit_transform(X_tr_raw.reshape(-1, 14)).reshape(X_tr_raw.shape)
        X_te = sc.transform(X_te_raw.reshape(-1, 14)).reshape(X_te_raw.shape)
        # sc.transform usa i parametri calcolati sul training -> nessuna
        # informazione del test entra nella normalizzazione

        ris = train_fold(X_tr, y_tr, X_te, y_te, n_classi, device, epochs)

        accs.append(ris['accuracy'])
        f1s.append(ris['f1_macro'])
        cms.append(ris['cm'])

        print(f"  Fold {s+1:2d}/23  "
              f"{ris['accuracy']*100:6.1f}%  "
              f"{ris['f1_macro']*100:6.1f}%  "
              f"{len(y_te):>6,}")

    cm_totale = np.sum(cms, axis=0)
    acc_m = np.mean(accs) * 100
    acc_s = np.std(accs)  * 100
    f1_m  = np.mean(f1s)  * 100
    f1_s  = np.std(f1s)   * 100

    print(f"  {'-'*32}")
    print(f"  Accuracy : {acc_m:.2f}% +/- {acc_s:.2f}%")
    print(f"  Macro F1 : {f1_m:.2f}% +/- {f1_s:.2f}%")

    return {
        'nome'       : nome_task,
        'n_classi'   : n_classi,
        'accuracies' : accs,
        'f1_scores'  : f1s,
        'acc_mean'   : acc_m,
        'acc_std'    : acc_s,
        'f1_mean'    : f1_m,
        'f1_std'     : f1_s,
        'cm_totale'  : cm_totale,
    }


# ===========================================================================
# 5. MAIN
# ===========================================================================
if __name__ == '__main__':

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nDevice: {device}")
    if device.type == 'cuda':
        print(f"GPU   : {torch.cuda.get_device_name(0)}")

    # Con GPU puoi alzare a 50 epoche per +1-2% di accuracy.
    EPOCHS = 30

    # Task 1 — Valenza binaria
    ris_val = loso(X, Y_val_bin, S_ids,
                   n_classi=2, device=device,
                   nome_task='Valenza (pos/neg)', epochs=EPOCHS)

    # Task 2 — Arousal binario
    ris_aro = loso(X, Y_aro_bin, S_ids,
                   n_classi=2, device=device,
                   nome_task='Arousal (alto/basso)', epochs=EPOCHS)

    # Task 3 — 4 classi emotive (Russell)
    ris_4cl = loso(X, Y_4cls, S_ids,
                   n_classi=4, device=device,
                   nome_task='4 classi emotive (Russell)', epochs=EPOCHS)

    # ===========================================================================
    # 6. RIEPILOGO DA TESI
    # ===========================================================================
    print(f"\n{'='*58}")
    print("  RIEPILOGO — da inserire nella tesi")
    print(f"{'='*58}")
    print(f"  Modello  : CNN (2x Conv1d) + LSTM (2 layer)")
    print(f"  Dataset  : DREAMER — 23 sogg., 14 canali, 18 video")
    print(f"  Eval.    : LOSO, 23 fold")
    print(f"  Finestra : 1s / 128 Hz / no overlap")
    print(f"\n  {'Task':<34} {'Accuracy':>14} {'Macro F1':>14}")
    print(f"  {'-'*62}")
    for r in [ris_val, ris_aro, ris_4cl]:
        print(f"  {r['nome']:<34} "
              f"{r['acc_mean']:5.2f}+/-{r['acc_std']:.2f}%  "
              f"{r['f1_mean']:5.2f}+/-{r['f1_std']:.2f}%")

    # Matrice di confusione 4 classi
    print(f"\n  Confusion matrix — 4 classi (tutti i 23 fold):")
    header = f"  {'':12}" + "".join(f"  {n:>10}" for n in nomi_4cls)
    print(header)
    for i, nome_r in enumerate(nomi_4cls):
        riga = f"  {nome_r:<12}" + "".join(
            f"  {ris_4cl['cm_totale'][i,j]:>10}" for j in range(4))
        print(riga)

    # ===========================================================================
    # 7. SALVATAGGIO
    # ===========================================================================
    df = pd.DataFrame({
        'fold'        : list(range(1, 24)),
        'acc_valenza' : [a*100 for a in ris_val['accuracies']],
        'f1_valenza'  : [f*100 for f in ris_val['f1_scores']],
        'acc_arousal' : [a*100 for a in ris_aro['accuracies']],
        'f1_arousal'  : [f*100 for f in ris_aro['f1_scores']],
        'acc_4classi' : [a*100 for a in ris_4cl['accuracies']],
        'f1_4classi'  : [f*100 for f in ris_4cl['f1_scores']],
    })
    df.to_csv('risultati_LOSO.csv', index=False)

    summary = {}
    for r in [ris_val, ris_aro, ris_4cl]:
        chiave = r['nome'].split()[0].lower()
        summary[chiave] = {
            'accuracy_mean' : round(r['acc_mean'], 2),
            'accuracy_std'  : round(r['acc_std'],  2),
            'f1_macro_mean' : round(r['f1_mean'],  2),
            'f1_macro_std'  : round(r['f1_std'],   2),
            'n_classi'      : r['n_classi'],
        }
    with open('risultati_summary.json', 'w') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    pd.DataFrame(
        ris_4cl['cm_totale'],
        index=nomi_4cls, columns=nomi_4cls
    ).to_csv('confusion_matrix_4classi.csv')

    print("\n[OK] risultati_LOSO.csv")
    print("[OK] risultati_summary.json")
    print("[OK] confusion_matrix_4classi.csv")
    print("\nProssimo passo: python musica.py")
