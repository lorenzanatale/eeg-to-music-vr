
# ============================================================
# PERSONALIZZAZIONE EMOTIVA
# ============================================================
# Conferma dello stato emotivo attraverso predizioni consecutive
# e individuazione dello stato obiettivo.
#
# La generazione musicale viene gestita da Musica_adattiva.py.
# ============================================================

from Music import PERCORSI


class PersonalizzazioneMusicale:

    def __init__(self, finestre_consecutive=3):

        self.finestre_consecutive = finestre_consecutive

        self.emozione_stabile = None
        self.candidata = None
        self.conteggio = 0

    def aggiorna(self, emozione_predetta):

        if emozione_predetta not in PERCORSI:
            raise ValueError("Emozione non valida")

        # Verifica delle predizioni consecutive
        if emozione_predetta == self.candidata:
            self.conteggio += 1
        else:
            self.candidata = emozione_predetta
            self.conteggio = 1

        # Conferma dello stato emotivo
        if self.conteggio >= self.finestre_consecutive:
            self.emozione_stabile = self.candidata

        # Nessuna emozione ancora confermata
        if self.emozione_stabile is None:
            return None

        # Individuazione dello stato obiettivo
        obiettivo = PERCORSI[self.emozione_stabile]

        return {
            "emozione_iniziale": self.emozione_stabile,
            "emozione_obiettivo": obiettivo
        }
