# ============================================================
# GENERAZIONE MUSICALE ADATTIVA GUIDATA DAGLI EEG
# ============================================================
#
# Estensione del generatore originale Music.py.
#
# Riferimenti teorici:
# - Russell (1980): valenza e arousal
# - Eerola et al. (2013): espressione emotiva musicale
# - Ehrlich et al. (2019): generazione musicale adattiva
# - Principio ISO: modulazione emotiva graduale
# ============================================================

from pathlib import Path

import numpy as np
import pandas as pd

import Music

from Personalizzazione import PersonalizzazioneMusicale


CARTELLA = Path(__file__).resolve().parent

FS = Music.FREQ_CAMPIONAMENTO

PARAMETRI = [
    "bpm",
    "centro",
    "densita",
    "luminosita"
]

TONICHE = [
    Music.DO,
    Music.SOL,
    Music.RE,
    Music.LA
]


# ============================================================
# CONVERSIONE DEL PROFILO IN PARAMETRI NUMERICI
# ============================================================

def vettore_profilo(emozione):

    profilo = Music.PROFILI[emozione]

    valori = [
        profilo[p] for p in PARAMETRI
    ]

    # Pesi delle quattro possibili toniche
    # per consentire transizioni armoniche graduali
    pesi = [
        float(profilo["tonica"] == t)
        for t in TONICHE
    ]

    return np.array(valori + pesi, dtype=float)


# ============================================================
# COSTRUZIONE DELLE TRANSIZIONI MUSICALI
# ============================================================

def costruisci_percorso(eventi, durata_transizione=90):

    if not eventi:
        raise ValueError("Nessuna emozione confermata")

    tempo_iniziale = eventi[0][0]

    partenza = vettore_profilo(eventi[0][1])

    arrivo = vettore_profilo(
        Music.PERCORSI[eventi[0][1]]
    )

    inizio = 0.0

    punti = [(0.0, partenza.copy())]

    for tempo, emozione in eventi[1:]:

        t = tempo - tempo_iniziale

        fine = inizio + durata_transizione

        # Calcolo del profilo musicale corrente
        avanzamento = np.clip(
            (t - inizio) / durata_transizione,
            0, 1
        )

        corrente = (
            partenza +
            (arrivo - partenza) * avanzamento
        )

        if t > fine:
            punti.append((fine, arrivo.copy()))

        punti.append((t, corrente.copy()))

        # La nuova transizione parte dalla musica
        # effettivamente in esecuzione
        partenza = corrente

        arrivo = vettore_profilo(
            Music.PERCORSI[emozione]
        )

        inizio = t

    punti.append((
        inizio + durata_transizione,
        arrivo.copy()
    ))

    tempi = np.array([p[0] for p in punti])

    valori = np.array([p[1] for p in punti])

    return tempi, valori


# ============================================================
# GENERAZIONE DELLA COMPOSIZIONE
# ============================================================

def genera_musica_adattiva(
        eventi,
        durata_secondi=120,
        durata_transizione=90,
        seme=42
):

    rng = np.random.default_rng(seme)

    tempi, valori = costruisci_percorso(
        eventi,
        durata_transizione
    )

    def parametri_al_tempo(t):

        return np.array([
            np.interp(t, tempi, valori[:, j])
            for j in range(valori.shape[1])
        ])

    totale = int(durata_secondi * FS)

    audio = np.zeros(totale, dtype=np.float32)

    tempo_audio = np.arange(
        totale, dtype=np.float32
    ) / FS

    # --------------------------------------------------------
    # 1. ACCOMPAGNAMENTO ARMONICO ADATTIVO
    # --------------------------------------------------------

    for j, tonica in enumerate(TONICHE):

        guadagno = np.interp(
            tempo_audio,
            tempi,
            valori[:, 4 + j]
        )

        if np.max(guadagno) > 0:

            Music.aggiungi_fondo(
                audio,
                tonica,
                durata_secondi,
                guadagno
            )

    # --------------------------------------------------------
    # 2. GENERAZIONE DELLA MELODIA PENTATONICA
    # --------------------------------------------------------

    note = []

    istante = 0.0

    indice = int(round(valori[0, 1]))

    while istante < durata_secondi:

        profilo = parametri_al_tempo(istante)

        bpm, centro, densita, luminosita = profilo[:4]

        tonica = TONICHE[
            np.argmax(profilo[4:])
        ]

        durata_battito = 60.0 / bpm

        if not note or rng.random() < densita:

            # Ritorno probabilistico alla tonica
            if rng.random() < 0.25:

                vicine = [
                    i for i in range(
                        indice - 4,
                        indice + 5
                    )
                    if Music.semitoni_nota(i) % 12 == tonica
                ]

                indice = min(
                    vicine,
                    key=lambda i: abs(i - indice)
                )

            else:

                # Movimento melodico verso il registro
                # previsto dal profilo musicale corrente
                spinta = (
                    1 if centro > indice + 1
                    else -1 if centro < indice - 1
                    else 0
                )

                passo = rng.choice(
                    [-1, 0, 0, 1]
                ) + spinta

                indice += int(
                    np.clip(passo, -1, 1)
                )

            note.append((
                istante,
                indice,
                luminosita
            ))

        istante += durata_battito

    # --------------------------------------------------------
    # 3. SINTESI DELLE NOTE
    # --------------------------------------------------------

    sovrapposizione = 1.2

    for i, (inizio, indice, luminosita) in enumerate(note):

        if i + 1 < len(note):
            fine = note[i + 1][0]
        else:
            fine = durata_secondi

        durata = fine - inizio + sovrapposizione

        frequenza_nota = Music.frequenza(
            Music.semitoni_nota(indice)
        )

        suono = Music.crea_nota(
            frequenza_nota,
            durata,
            attacco=sovrapposizione,
            rilascio=sovrapposizione,
            brillantezza=luminosita
        )

        campione_inizio = int(inizio * FS)

        n = min(
            len(suono),
            totale - campione_inizio
        )

        audio[
            campione_inizio:campione_inizio + n
        ] += suono[:n]

    # --------------------------------------------------------
    # 4. RIVERBERO E DISSOLVENZE
    # --------------------------------------------------------

    audio = Music.aggiungi_eco_morbida(audio)

    n_in = min(2 * FS, len(audio))
    n_out = min(3 * FS, len(audio))

    audio[:n_in] *= np.linspace(0, 1, n_in)
    audio[-n_out:] *= np.linspace(1, 0, n_out)

    picco = np.max(np.abs(audio))

    if picco > 0:
        audio *= 0.8 / picco

    # Salvataggio dell'evoluzione dei parametri
    storico = []

    for t in range(int(durata_secondi) + 1):

        p = parametri_al_tempo(t)

        storico.append({
            "Tempo": t,
            "BPM": p[0],
            "Registro": p[1],
            "Densita": p[2],
            "Luminosita": p[3]
        })

    print("Note generate:", len(note))

    return audio, pd.DataFrame(storico)


# ============================================================
# TEST CON LE PREDIZIONI EEG DELLO STIMOLO 14
# ============================================================

if __name__ == "__main__":

    df = pd.read_csv(
        CARTELLA / "risultati_test_emozioni.csv"
    )

    df = df[
        (df["Soggetto"] == 0) &
        (df["Stimolo"] == 14)
    ].sort_values("Tempo")

    personalizzazione = PersonalizzazioneMusicale()

    eventi = []

    precedente = None

    for _, riga in df.iterrows():

        risultato = personalizzazione.aggiorna(
            riga["Emozione_predetta"]
        )

        if risultato is None:
            continue

        emozione = risultato["emozione_iniziale"]

        if emozione != precedente:

            tempo = float(riga["Tempo"]) + 4

            eventi.append((tempo, emozione))

            print(
                f"EEG: {tempo:.0f} s | "
                f"{emozione} -> "
                f"{Music.PERCORSI[emozione]}"
            )

            precedente = emozione

    print("\nGenerazione musicale adattiva...")

    audio, storico = genera_musica_adattiva(eventi)

    cartella_audio = CARTELLA / "audio_generato"

    cartella_audio.mkdir(exist_ok=True)

    Music.salva_wav(
        audio,
        str(cartella_audio / "musica_adattiva.wav")
    )

    storico.to_csv(
        cartella_audio / "parametri_musicali.csv",
        index=False
    )

    print("\nComposizione adattiva completata.")
    print("Durata audio:", len(audio) / FS, "secondi")
    print("File salvati in:", cartella_audio)