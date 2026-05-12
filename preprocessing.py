import scipy.io as sio
import numpy as np
from scipy import signal
import os

# --- 1. CONFIGURAZIONE PERCORSI ---
# Usiamo la barra dritta per evitare problemi di permessi su Windows
nome_file = 'DREAMER.mat/DREAMER.mat'

if not os.path.exists(nome_file):
    print(f"ERRORE: Non trovo il file in {nome_file}. Verifica il percorso!")
    exit()

print("Caricamento del dataset DREAMER in corso (potrebbe volerci un minuto)...")
mat_contents = sio.loadmat(nome_file)
dreamer = mat_contents['DREAMER'][0, 0]
all_data = dreamer['Data']


# --- 2. FUNZIONE DI FILTRAGGIO (PULIZIA) ---
def filtra_eeg(segnale, fs=128):
    """Applica un filtro passa-banda 0.5-45Hz per pulire il segnale EEG."""
    if segnale is None or len(segnale) < 30:
        return None

    lowcut, highcut = 0.5, 45.0
    nyq = 0.5 * fs
    low, high = lowcut / nyq, highcut / nyq

    # Filtro Butterworth di ordine 4
    b, a = signal.butter(4, [low, high], btype='band')
    return signal.filtfilt(b, a, segnale, axis=0)


# --- 3. ESTRAZIONE E FILTRAGGIO ---
tutti_i_segnali = []
tutte_le_valenze = []
tutti_gli_arousal = []

print("Inizio estrazione e filtraggio per 23 soggetti...")

for s in range(23):
    soggetto = all_data[0, s]
    v_voti = soggetto['ScoreValence'][0, 0].flatten()
    a_voti = soggetto['ScoreArousal'][0, 0].flatten()

    print(f"Elaborazione Soggetto {s + 1}/23...")

    # Accesso alla struttura degli stimoli (i 18 video)
    eeg_struttura = soggetto['EEG'][0, 0]
    stimuli = eeg_struttura['stimuli'][0, 0]

    for v in range(18):
        try:
            # Estrazione segnale grezzo (riga v, colonna 0)
            segnale_grezzo = stimuli[v, 0]

            # Applicazione filtro
            segnale_pulito = filtra_eeg(segnale_grezzo)

            if segnale_pulito is not None:
                tutti_i_segnali.append(segnale_pulito)
                tutte_le_valenze.append(v_voti[v])
                tutti_gli_arousal.append(a_voti[v])
        except Exception as e:
            continue

print(f"\nEstrazione completata. Video validi: {len(tutti_i_segnali)}")

# --- 4. SLIDING WINDOW (CREAZIONE DEI SEGMENTI PER L'AI) ---
segmenti_finali = []
labels_valenza = []
labels_arousal = []

window_size = 128  # 1 secondo di dati (128Hz)
print("Creazione dei segmenti da 1 secondo...")

for i in range(len(tutti_i_segnali)):
    segnale = tutti_i_segnali[i]
    v_label = tutte_le_valenze[i]
    a_label = tutti_gli_arousal[i]

    # Calcoliamo quanti secondi interi ci sono nel video
    n_finestre = len(segnale) // window_size

    for f in range(n_finestre):
        start = f * window_size
        end = start + window_size

        # Estraiamo il pezzetto (128, 14)
        finestra = segnale[start:end, :]

        segmenti_finali.append(finestra)
        labels_valenza.append(v_label)
        labels_arousal.append(a_label)

# Conversione in array NumPy per PyTorch
X = np.array(segmenti_finali)
Y_val = np.array(labels_valenza)
Y_aro = np.array(labels_arousal)

print("\n--- RISULTATO FINALE ---")
print(f"Forma di X (Input): {X.shape} -> (Segmenti, Tempo, Canali)")
print(f"Forma di Y (Labels): {Y_val.shape}")

# --- 5. SALVATAGGIO DATI ---
print("\nSalvataggio file .npy in corso...")
np.save('X_dreamer.npy', X)
np.save('Y_valenza.npy', Y_val)
np.save('Y_arousal.npy', Y_aro)

print("OPERAZIONE COMPLETATA CON SUCCESSO!")
print("Ora puoi chiudere questo file e iniziare a creare la Rete Neurale.")