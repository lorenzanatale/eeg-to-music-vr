# ============================================================
# TEST DEL RICONOSCIMENTO EMOTIVO SU QUATTRO REGISTRAZIONI EEG
# ============================================================

from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from riconoscimento_emozioni import RiconoscitoreEmotivo

CARTELLA = Path(__file__).resolve().parent
CARTELLA_DEMO = CARTELLA / "demo_emozioni"

EMOZIONI = [
    "Felice",
    "Rilassato",
    "Stressato",
    "Triste"
]

# Caricamento dei classificatori già addestrati
riconoscitore = RiconoscitoreEmotivo()

risultati = []

# Analisi delle quattro registrazioni
for emozione in EMOZIONI:

    percorso = (
        CARTELLA_DEMO /
        f"demo_{emozione.lower()}.npz"
    )

    with np.load(percorso) as dati:

        X = dati["X"]
        tempi = dati["tempi"]

        soggetto = int(dati["soggetto"].item())
        stimolo = int(dati["stimolo"].item())

    predizioni = []

    for finestra, tempo in zip(X, tempi):

        # L'emozione viene predetta esclusivamente dagli EEG
        risultato = riconoscitore.riconosci(finestra)

        predizione = risultato["emozione"]

        predizioni.append(predizione)

        risultati.append({
            "Soggetto": soggetto,
            "Stimolo": stimolo,
            "Tempo": tempo,
            "Emozione_reale": emozione,
            "Emozione_predetta": predizione,
            "Prob_valenza_alta":
                risultato["prob_valenza_alta"],
            "Prob_arousal_alto":
                risultato["prob_arousal_alto"]
        })

    # Distribuzione delle emozioni riconosciute
    conteggi = Counter(predizioni)

    dominante = conteggi.most_common(1)[0][0]

    corrette = conteggi[emozione]

    accuracy = corrette / len(X)

    print("\n" + "=" * 50)
    print("EMOZIONE REALE:", emozione)
    print("Soggetto:", soggetto)
    print("Stimolo:", stimolo)
    print("Finestre EEG:", len(X))
    print("=" * 50)

    for classe in EMOZIONI:

        numero = conteggi[classe]
        percentuale = numero / len(X) * 100

        print(
            f"{classe:12s}: "
            f"{numero:3d} ({percentuale:.2f}%)"
        )

    print("\nEmozione dominante:", dominante)
    print(f"Accuracy registrazione: {accuracy:.2%}")

# Salvataggio delle predizioni
df = pd.DataFrame(risultati)

df.to_csv(
    CARTELLA / "risultati_test_emozioni.csv",
    index=False
)

# Tabella riassuntiva
tabella = pd.crosstab(
    df["Emozione_reale"],
    df["Emozione_predetta"],
    normalize="index"
)

tabella = tabella.reindex(
    index=EMOZIONI,
    columns=EMOZIONI,
    fill_value=0
) * 100

print("\nRIEPILOGO PERCENTUALE")
print(tabella.round(2))

# Rappresentazione grafica delle predizioni
tabella.plot(
    kind="bar",
    figsize=(10, 6),
    color=[
        "#E5B94C",
        "#65B891",
        "#D96C6C",
        "#6495C4"
    ]
)

plt.title("Riconoscimento emotivo su quattro registrazioni EEG")
plt.xlabel("Emozione reale")
plt.ylabel("Percentuale delle predizioni (%)")
plt.xticks(rotation=0)
plt.legend(title="Emozione predetta")
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(
    CARTELLA / "test_quattro_emozioni.png",
    dpi=300
)

plt.show()