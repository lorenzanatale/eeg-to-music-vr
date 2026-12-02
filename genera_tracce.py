# ============================================================
# GENERAZIONE DELLE QUATTRO COMPOSIZIONI MUSICALI
# ============================================================
#
# Obiettivo:
# verificare separatamente le strategie di regolazione
# emotiva del generatore musicale.
#
# Riferimenti teorici:
# - Russell (1980): valenza e arousal
# - Eerola et al. (2013): espressione emotiva musicale
# - Ehrlich et al. (2019): generazione musicale adattiva
# - Principio ISO: modulazione emotiva graduale
#
# Le emozioni iniziali sono impostate manualmente
# esclusivamente per testare il generatore musicale.
# ============================================================

from pathlib import Path

import Music

from Musica_adattiva import genera_musica_adattiva


CARTELLA = Path(__file__).resolve().parent

# Cartella dedicata alle quattro composizioni
CARTELLA_AUDIO = (
    CARTELLA / "audio_generato" / "quattro_emozioni"
)

CARTELLA_AUDIO.mkdir(
    parents=True,
    exist_ok=True
)

EMOZIONI = [
    "Felice",
    "Rilassato",
    "Stressato",
    "Triste"
]

DURATA_BRANO = 120
DURATA_TRANSIZIONE = 90

for emozione in EMOZIONI:

    obiettivo = Music.PERCORSI[emozione]

    print("\n" + "=" * 50)

    print("Emozione iniziale:", emozione)
    print("Emozione obiettivo:", obiettivo)

    # Evento emotivo iniziale per il test
    eventi = [(0.0, emozione)]

    # Generazione originale della composizione
    audio, storico = genera_musica_adattiva(
        eventi=eventi,
        durata_secondi=DURATA_BRANO,
        durata_transizione=DURATA_TRANSIZIONE,
        seme=Music.SEMI[emozione]
    )

    # Esportazione della traccia WAV
    percorso_audio = (
        CARTELLA_AUDIO /
        f"musica_{emozione.lower()}.wav"
    )

    Music.salva_wav(
        audio,
        str(percorso_audio)
    )

    # Salvataggio dei parametri musicali
    percorso_csv = (
        CARTELLA_AUDIO /
        f"parametri_{emozione.lower()}.csv"
    )

    storico.to_csv(
        percorso_csv,
        index=False
    )

    print("Traccia generata:", percorso_audio.name)

    print(
        "Durata:",
        len(audio) / Music.FREQ_CAMPIONAMENTO,
        "secondi"
    )

print("\nTUTTE LE COMPOSIZIONI SONO STATE GENERATE.")
print("Cartella:", CARTELLA_AUDIO)