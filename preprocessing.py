"""
preprocessing.py  —  Preparazione dati DREAMER per classificazione EEG delle emozioni
=======================================================================================
Obiettivo: caricare il dataset DREAMER, pulire i segnali EEG con un filtro passa-banda,
segmentarli in finestre da 1 secondo e salvare i dati MANTENENDO l'informazione
sul soggetto di appartenenza. Questo è fondamentale per la LOSO cross-validation.

Dataset DREAMER:
  - 23 soggetti
  - 14 canali EEG (dispositivo Emotiv EPOC, fs=128 Hz)
  - 18 video stimolo per soggetto
  - Label di valenza e arousal da 1 a 5 per ogni video
"""

import scipy.io as sio
import numpy as np
from scipy import signal
import os

# ===========================================================================
# 1. CARICAMENTO DEL FILE .MAT
# ===========================================================================
# Il dataset DREAMER è distribuito come file MATLAB (.mat).
# scipy.io.loadmat() lo converte in un dizionario Python dove ogni chiave
# corrisponde a una variabile MATLAB.
# La struttura interna è un array numpy di oggetti (dtype=object),
# tipico dei "struct" di MATLAB quando caricati in Python.

nome_file = 'DREAMER.mat'

if not os.path.exists(nome_file):
    print(f"ERRORE: File '{nome_file}' non trovato nella directory corrente.")
    print(f"Directory corrente: {os.getcwd()}")
    exit()

print("Caricamento dataset DREAMER (potrebbe richiedere qualche secondo)...")
mat_contents = sio.loadmat(nome_file)

# mat_contents['DREAMER'] è un array 1x1 → prendiamo [0,0] per accedere alla struct
dreamer = mat_contents['DREAMER'][0, 0]

# 'Data' contiene i dati di tutti i 23 soggetti come array di struct MATLAB
all_data = dreamer['Data']

print("Dataset caricato con successo.")


# ===========================================================================
# 2. FUNZIONE DI FILTRAGGIO PASSA-BANDA
# ===========================================================================
def filtra_eeg(segnale, fs=128):
    """
    Applica un filtro Butterworth passa-banda al segnale EEG grezzo.

    Perché filtrare?
    I segnali EEG contengono rumore a bassa frequenza (movimenti del corpo,
    deriva dell'elettrodo) e ad alta frequenza (rumore elettrico, artefatti
    muscolari). Le bande di interesse emotivo dell'EEG (delta, theta, alpha,
    beta, gamma bassa) stanno tutte tra 0.5 Hz e 45 Hz.

    Parametri
    ----------
    segnale : np.ndarray di forma (T, 14)
        Segnale EEG grezzo, T campioni × 14 canali.
    fs : int
        Frequenza di campionamento in Hz (128 per DREAMER).

    Ritorna
    -------
    np.ndarray della stessa forma del segnale in ingresso, filtrato.
    None se il segnale è troppo corto per filtrare.

    Note tecniche
    -------------
    - Butterworth ordine 4: risposta in frequenza piatta nella banda passante,
      nessun ripple. Ordine 4 è il compromesso ottimale tra selettività e
      stabilità numerica per segnali EEG.
    - filtfilt (zero-phase): applica il filtro avanti e poi indietro, così
      il ritardo di fase è zero. Essenziale perché il ritardo di fase
      altererebbe le relazioni temporali tra i canali.
    - axis=0: filtra lungo l'asse del tempo, canale per canale.
    """
    # Controllo di sicurezza: filtfilt richiede almeno padlen*3 campioni
    if segnale is None or len(segnale) < 30:
        return None

    lowcut  = 0.5   # Hz — rimuove la deriva DC e i movimenti lenti
    highcut = 45.0  # Hz — elimina il rumore elettrico (rete a 50Hz) e gli artefatti

    # Frequenza di Nyquist: massima frequenza rappresentabile = fs/2
    # Dobbiamo normalizzare le frequenze di taglio rispetto a Nyquist
    nyq  = 0.5 * fs
    low  = lowcut  / nyq   # = 0.5/64 ≈ 0.0078 (normalizzato)
    high = highcut / nyq   # = 45/64  ≈ 0.703  (normalizzato)

    # Calcolo dei coefficienti del filtro Butterworth
    # b = coefficienti numeratore,  a = coefficienti denominatore
    b, a = signal.butter(4, [low, high], btype='band')

    # Applicazione zero-phase (avanti + indietro)
    return signal.filtfilt(b, a, segnale, axis=0)


# ===========================================================================
# 3. ESTRAZIONE SEGNALI, LABEL E ID SOGGETTO
# ===========================================================================
# NOVITÀ RISPETTO ALLA VERSIONE PRECEDENTE:
# Salviamo anche l'indice del soggetto (0..22) per ogni segmento.
# Questo ci permette di fare LOSO: in fase di training isoliamo tutti
# i segmenti del soggetto N come test, gli altri come train.

tutti_i_segnali  = []   # lista di array (T, 14)
tutte_le_valenze = []   # lista di float
tutti_gli_arousal = []  # lista di float
tutti_i_soggetti = []   # lista di int (0..22) ← NUOVO

print("\nInizio estrazione e filtraggio per 23 soggetti...")

for s in range(23):
    soggetto = all_data[0, s]

    # Le label sono vettori di 18 valori (uno per video), scala 1-5
    # flatten() converte da matrice colonna (18,1) a vettore (18,)
    v_voti = soggetto['ScoreValence'][0, 0].flatten()
    a_voti = soggetto['ScoreArousal'][0, 0].flatten()

    print(f"  Soggetto {s + 1:2d}/23 — video: ", end='', flush=True)

    # Navighiamo nella struttura MATLAB annidata:
    # soggetto['EEG'][0,0] → campo 'stimuli'[0,0] → array (18,1) di segnali
    eeg_struttura = soggetto['EEG'][0, 0]
    stimuli       = eeg_struttura['stimuli'][0, 0]

    validi = 0
    for v in range(18):
        try:
            segnale_grezzo = stimuli[v, 0]          # array (T, 14)
            segnale_pulito = filtra_eeg(segnale_grezzo)

            if segnale_pulito is not None:
                tutti_i_segnali.append(segnale_pulito)
                tutte_le_valenze.append(v_voti[v])
                tutti_gli_arousal.append(a_voti[v])
                tutti_i_soggetti.append(s)           # ← salviamo l'ID soggetto
                validi += 1
        except Exception:
            continue

    print(f"{validi}/18 validi")

print(f"\nTotale video validi: {len(tutti_i_segnali)}")


# ===========================================================================
# 4. SLIDING WINDOW — SEGMENTAZIONE IN FINESTRE DA 1 SECONDO
# ===========================================================================
# Un secondo a 128 Hz = 128 campioni.
# Ogni video dura ~60 secondi → ~60 segmenti per video.
# Questo espande il dataset da ~400 video a ~24.000 segmenti.
#
# Perché finestre non sovrapposte?
# Con finestre sovrapposte (overlap) si ottengono più segmenti ma quasi
# identici tra loro → rischio di data leakage ancora maggiore.
# Per la LOSO questo non è un problema critico, ma per chiarezza
# metodologica usiamo finestre adiacenti (stride = window_size).

segmenti_finali  = []
labels_valenza   = []
labels_arousal   = []
soggetti_finali  = []   # ← tiene traccia del soggetto per ogni segmento

WINDOW_SIZE = 128   # campioni = 1 secondo

print("\nCreazione segmenti da 1 secondo (stride = 1s, no overlap)...")

for i in range(len(tutti_i_segnali)):
    segnale  = tutti_i_segnali[i]    # (T, 14)
    v_label  = tutte_le_valenze[i]
    a_label  = tutti_gli_arousal[i]
    soggetto = tutti_i_soggetti[i]

    n_finestre = len(segnale) // WINDOW_SIZE   # quanti secondi interi nel video

    for f in range(n_finestre):
        start   = f * WINDOW_SIZE
        end     = start + WINDOW_SIZE
        finestra = segnale[start:end, :]       # (128, 14)

        segmenti_finali.append(finestra)
        labels_valenza.append(v_label)
        labels_arousal.append(a_label)
        soggetti_finali.append(soggetto)


# ===========================================================================
# 5. CONVERSIONE IN ARRAY NUMPY E SALVATAGGIO
# ===========================================================================
X          = np.array(segmenti_finali,  dtype=np.float32)  # (N, 128, 14)
Y_val      = np.array(labels_valenza,   dtype=np.float32)  # (N,)
Y_aro      = np.array(labels_arousal,   dtype=np.float32)  # (N,)
S_ids      = np.array(soggetti_finali,  dtype=np.int32)    # (N,) ← NUOVO

print("\n--- RIEPILOGO DATI ---")
print(f"X shape      : {X.shape}   → (segmenti, campioni_tempo, canali)")
print(f"Y_valenza    : {Y_val.shape}  → label 1–5 per ogni segmento")
print(f"Y_arousal    : {Y_aro.shape}  → label 1–5 per ogni segmento")
print(f"Subject IDs  : {S_ids.shape}  → indice soggetto 0..22 per ogni segmento")
print(f"Soggetti unici: {np.unique(S_ids)}")

# Distribuzione dei segmenti per soggetto (utile per verificare bilanciamento)
for sid in range(23):
    n = np.sum(S_ids == sid)
    print(f"  Soggetto {sid+1:2d}: {n} segmenti")

print("\nSalvataggio file .npy...")
np.save('X_dreamer.npy',  X)
np.save('Y_valenza.npy',  Y_val)
np.save('Y_arousal.npy',  Y_aro)
np.save('S_ids.npy',      S_ids)   # ← file aggiunto

print("\nPREPROCESSING COMPLETATO.")
print("File salvati: X_dreamer.npy, Y_valenza.npy, Y_arousal.npy, S_ids.npy")
print("Ora esegui trainmodel.py")
