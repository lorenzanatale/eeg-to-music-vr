import numpy as np
from scipy.io import wavfile
from scipy.signal import fftconvolve, butter, lfilter

FREQ_CAMPIONAMENTO = 44100

# tutte le note della musica vengono da queste 5 note (pentatonica): do re mi sol la
# suonano bene insieme in qualsiasi combinazione, quindi non ci sono note stonate
# partendo da note diverse si ottengono "colori" diversi:
#   la = triste, do = felice, re = sospeso, sol = aperto e tranquillo
NOTE_BASE = [0, 2, 4, 7, 9]           # semitoni sopra il do
DO_CENTRALE = 261.63                  # frequenza del do centrale in hz
LA, DO, RE, SOL = 9, 0, 2, 7

# durate in secondi: la musica dura DURATA_BRANO e nei primi DURATA_TRANSIZIONE secondi
# cambia dallo stato di partenza a quello di arrivo, poi resta li' fino alla fine
DURATA_BRANO = 120
DURATA_TRANSIZIONE = 90

# come suona ogni stato
# tonica: la nota "di casa" (cambia il colore della musica)
# bpm: ritmo
# centro: altezza media delle note (indice sulla scala delle 5 note: 0 = do centrale, 5 = do piu' alto)
# densita: quante note nuove partono (1 = una a ogni battito)
# luminosita: quanto il suono e' chiaro e brillante
PROFILI = {
    'Triste':    {'tonica': LA,  'bpm': 56, 'centro': -3, 'densita': 0.30, 'luminosita': 0.04},
    'Felice':    {'tonica': DO,  'bpm': 88, 'centro': 5,  'densita': 0.70, 'luminosita': 0.40},
    'Stressato': {'tonica': RE,  'bpm': 78, 'centro': 4,  'densita': 0.55, 'luminosita': 0.25},
    'Rilassato': {'tonica': SOL, 'bpm': 58, 'centro': -1, 'densita': 0.25, 'luminosita': 0.06},
}

# verso quale stato porta la musica (lo stesso percorso che fara' l'ambiente in unity)
PERCORSI = {
    'Triste': 'Felice',
    'Stressato': 'Rilassato',
    'Felice': 'Felice',
    'Rilassato': 'Rilassato',
}

# ogni emozione ha un seme diverso: cosi' le melodie non sono mai uguali tra loro
SEMI = {'Triste': 11, 'Stressato': 22, 'Felice': 33, 'Rilassato': 44}


def valore_a(partenza, arrivo, avanzamento):
    return partenza + (arrivo - partenza) * avanzamento


def semitoni_nota(indice):
    # trasforma la posizione sulla scala nei semitoni: 0 = do, 1 = re, 2 = mi, 3 = sol, 4 = la, 5 = do piu' alto
    ottava, posizione = divmod(indice, len(NOTE_BASE))
    return NOTE_BASE[posizione] + 12 * ottava


def frequenza(semitoni):
    return DO_CENTRALE * 2 ** (semitoni / 12)


def crea_nota(freq, durata, volume=0.25, attacco=1.2, rilascio=1.2, brillantezza=0.15):
    # nota morbida: due onde quasi uguali (ondeggiano molto piano) e un po' di armoniche
    # le armoniche rendono il suono piu' chiaro e luminoso
    t = np.arange(int(durata * FREQ_CAMPIONAMENTO)) / FREQ_CAMPIONAMENTO
    onda = (np.sin(2 * np.pi * freq * 0.9995 * t)
            + np.sin(2 * np.pi * freq * 1.0005 * t)
            + brillantezza * np.sin(2 * np.pi * 2 * freq * t)
            + 0.5 * brillantezza * np.sin(2 * np.pi * 3 * freq * t))
    # inizio e fine dolci: quando una nota finisce e l'altra inizia il volume resta costante
    n_att = min(int(attacco * FREQ_CAMPIONAMENTO), len(t) // 2)
    n_ril = min(int(rilascio * FREQ_CAMPIONAMENTO), len(t) // 2)
    inviluppo = np.ones(len(t))
    inviluppo[:n_att] = np.sin(np.linspace(0, np.pi / 2, n_att))
    inviluppo[len(t) - n_ril:] = np.cos(np.linspace(0, np.pi / 2, n_ril))
    return volume * onda * inviluppo / 2


def aggiungi_eco_morbida(audio, quantita=0.3):
    # un po' di riverbero: unisce le note come in una stanza ampia
    rng = np.random.default_rng(0)
    lunghezza = int(1.5 * FREQ_CAMPIONAMENTO)
    risposta = rng.normal(size=lunghezza) * np.exp(-np.arange(lunghezza) / (0.35 * FREQ_CAMPIONAMENTO))
    # tolgo i suoni acuti dall'eco, cosi' e' morbido e non fa "fruscio"
    b, a = butter(2, 1500 / (FREQ_CAMPIONAMENTO / 2))
    risposta = lfilter(b, a, risposta)
    risposta = risposta / np.sqrt(np.sum(risposta ** 2))
    con_eco = fftconvolve(audio, risposta)[:len(audio)]
    return (1 - quantita) * audio + quantita * con_eco


def aggiungi_fondo(audio, tonica, durata_secondi, guadagno):
    # suono di fondo lungo (nota di casa e quinta) con volume che segue la curva "guadagno"
    for intervallo in (0, 7):
        freq = frequenza(tonica + intervallo - 12)
        fondo = crea_nota(freq, durata_secondi, volume=0.10, attacco=3, rilascio=3)
        n = min(len(fondo), len(guadagno), len(audio))
        audio[:n] += fondo[:n] * guadagno[:n]


def genera_musica(emozione, durata_secondi=DURATA_BRANO, durata_transizione=DURATA_TRANSIZIONE, seme=None):
    # crea la musica che parte dallo stato 'emozione' e va verso il suo stato di arrivo
    # restituisce (audio, lista dei bpm usati)
    if seme is None:
        seme = SEMI[emozione]
    rng = np.random.default_rng(seme)
    da = PROFILI[emozione]
    a = PROFILI[PERCORSI[emozione]]

    totale = int(durata_secondi * FREQ_CAMPIONAMENTO)
    audio = np.zeros(totale + 6 * FREQ_CAMPIONAMENTO)

    # il fondo cambia colore: la nota di casa di partenza sfuma in quella di arrivo
    t = np.arange(totale) / FREQ_CAMPIONAMENTO
    passaggio = np.clip(t / durata_transizione, 0, 1)
    if da['tonica'] == a['tonica']:
        aggiungi_fondo(audio, da['tonica'], durata_secondi + 4, np.ones(totale))
    else:
        aggiungi_fondo(audio, da['tonica'], durata_secondi + 4, 1 - passaggio)
        aggiungi_fondo(audio, a['tonica'], durata_secondi + 4, passaggio)

    # primo passo: decido quando parte ogni nota e quale nota e'
    lista_bpm = []
    note = []                      # ogni nota: (istante di inizio, indice sulla scala, luminosita)
    indice = int(round(da['centro']))
    istante = 0.0
    primo_battito = True

    while istante < durata_secondi:
        avanzamento = min(1.0, istante / durata_transizione)
        bpm = valore_a(da['bpm'], a['bpm'], avanzamento)
        lista_bpm.append(bpm)
        durata_battito = 60.0 / bpm
        tonica = da['tonica'] if avanzamento < 0.5 else a['tonica']
        densita = valore_a(da['densita'], a['densita'], avanzamento)
        centro = valore_a(da['centro'], a['centro'], avanzamento)
        luminosita = valore_a(da['luminosita'], a['luminosita'], avanzamento)

        for _ in range(4):                       # una battuta ha 4 battiti
            if istante >= durata_secondi:
                break
            if primo_battito or rng.random() < densita:
                if rng.random() < 0.25:
                    # ogni tanto la melodia torna alla nota di casa: da' il colore alla musica
                    vicine = [i for i in range(indice - 4, indice + 5) if semitoni_nota(i) % 12 == tonica]
                    indice = min(vicine, key=lambda i: abs(i - indice))
                else:
                    # altrimenti si muove a piccoli passi, richiamata verso il centro
                    spinta = 1 if centro > indice + 1 else (-1 if centro < indice - 1 else 0)
                    passo = rng.choice([-1, 0, 0, 1]) + spinta
                    indice = int(indice + np.clip(passo, -1, 1))
                note.append((istante, indice, luminosita))
                primo_battito = False
            istante += durata_battito

    # secondo passo: ogni nota dura fino alla successiva e si sovrappone un po',
    # cosi' c'e' sempre un suono acceso e la musica scorre senza pause
    SOVRAPPOSIZIONE = 1.2
    for i, (inizio_nota, indice_nota, luminosita_nota) in enumerate(note):
        if i + 1 < len(note):
            fine_nota = note[i + 1][0]
        else:
            fine_nota = durata_secondi
        durata_nota = (fine_nota - inizio_nota) + SOVRAPPOSIZIONE
        suono = crea_nota(frequenza(semitoni_nota(indice_nota)), durata_nota,
                          attacco=SOVRAPPOSIZIONE, rilascio=SOVRAPPOSIZIONE,
                          brillantezza=luminosita_nota)
        inizio = int(inizio_nota * FREQ_CAMPIONAMENTO)
        audio[inizio:inizio + len(suono)] += suono

    audio = audio[:totale]
    audio = aggiungi_eco_morbida(audio)

    # inizio e fine dell'intero brano in dissolvenza
    n_in = 2 * FREQ_CAMPIONAMENTO
    n_out = 3 * FREQ_CAMPIONAMENTO
    audio[:n_in] *= np.linspace(0, 1, n_in)
    audio[-n_out:] *= np.linspace(1, 0, n_out)

    picco = np.max(np.abs(audio))
    if picco > 0:
        audio = audio * (0.8 / picco)
    return audio, lista_bpm


def salva_wav(audio, nome_file):
    wavfile.write(nome_file, FREQ_CAMPIONAMENTO, (audio * 32767).astype(np.int16))


if __name__ == '__main__':
    for emozione in PROFILI:
        audio, lista_bpm = genera_musica(emozione)
        nome_file = 'musica_' + emozione.lower() + '.wav'
        salva_wav(audio, nome_file)
        print(nome_file, '|', emozione, '->', PERCORSI[emozione], '| bpm da', round(lista_bpm[0]), 'a', round(lista_bpm[-1]))