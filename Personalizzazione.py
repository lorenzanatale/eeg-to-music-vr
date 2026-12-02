# ============================================================
# PERSONALIZZAZIONE MUSICALE E REGOLAZIONE EMOTIVA
# ============================================================
#
# Riferimenti scientifici:
# Ehrlich et al. (2019)
# DOI: 10.1371/journal.pone.0213516
#
# Starcke et al. (2021) - Principio ISO
# DOI: 10.3390/ijerph182312486
# ============================================================

from pathlib import Path
import pandas as pd

from Music import genera_musica, salva_wav, PERCORSI

CARTELLA = Path(__file__).resolve().parent


class PersonalizzazioneMusicale:

    def __init__(self, finestre_consecutive=3):

        self.finestre_consecutive = finestre_consecutive

        self.emozione_stabile = None
        self.candidata = None
        self.conteggio = 0

    def aggiorna(self, emozione_predetta):

        if emozione_predetta not in PERCORSI:
            raise ValueError("Emozione non valida")

        # Verifica della continuità delle predizioni
        if emozione_predetta == self.candidata:

            self.conteggio += 1

        else:

            self.candidata = emozione_predetta
            self.conteggio = 1

        # Conferma dello stato emotivo
        if self.conteggio >= self.finestre_consecutive:

            self.emozione_stabile = self.candidata

        # Attendiamo una predizione sufficientemente stabile
        if self.emozione_stabile is None:

            return None

        # Definizione dello stato obiettivo
        obiettivo = PERCORSI[self.emozione_stabile]

        return {
            "emozione_iniziale": self.emozione_stabile,
            "emozione_obiettivo": obiettivo
        }


# ============================================================
# TEST CON LE PREDIZIONI EEG REALI
# ============================================================

if __name__ == "__main__":

    df = pd.read_csv(
        CARTELLA / "risultati_test_emozioni.csv"
    )

    cartella_audio = CARTELLA / "audio_generato"
    cartella_audio.mkdir(exist_ok=True)

    for (soggetto, stimolo), gruppo in df.groupby(
        ["Soggetto", "Stimolo"]
    ):

        gruppo = gruppo.sort_values("Tempo")

        personalizzazione = PersonalizzazioneMusicale()

        precedente = None
        primo_stato = None

        print("\n" + "=" * 50)
        print(f"Soggetto: {soggetto} | Stimolo: {stimolo}")
        print("=" * 50)

        for _, riga in gruppo.iterrows():

            risultato = personalizzazione.aggiorna(
                riga["Emozione_predetta"]
            )

            if risultato is None:
                continue

            iniziale = risultato["emozione_iniziale"]
            obiettivo = risultato["emozione_obiettivo"]

            # Visualizziamo soltanto i cambiamenti confermati
            if iniziale != precedente:

                tempo = riga["Tempo"] + 4

                print(
                    f"Tempo: {tempo:.0f} s | "
                    f"{iniziale} -> {obiettivo}"
                )

                precedente = iniziale

                if primo_stato is None:
                    primo_stato = iniziale

        # Prima prova di composizione musicale:
        # utilizziamo la registrazione dello stimolo 14
        # e il primo stato effettivamente confermato.
        if soggetto == 0 and stimolo == 14:

            if primo_stato is not None:

                audio, lista_bpm = genera_musica(
                    primo_stato
                )

                percorso = (
                    cartella_audio / "prima_composizione.wav"
                )

                salva_wav(audio, str(percorso))

                print("\nComposizione generata:")
                print(primo_stato, "->", PERCORSI[primo_stato])
                print(percorso)

            else:

                print("Nessuno stato emotivo confermato.")