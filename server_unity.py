import asyncio
import json
import websockets
from websockets.asyncio.server import serve, broadcast

# indirizzo su cui unity si collega: "localhost" = lo stesso computer
INDIRIZZO = 'localhost'
PORTA = 8765

# numero da scrivere nella console -> stato emotivo da mandare a unity
STATI = {'1': 'Triste', '2': 'Stressato', '3': 'Felice', '4': 'Rilassato'}

stato_corrente = 'Triste'
clienti = set()          # i programmi collegati (unity)


def crea_messaggio(stato):
    # il messaggio e' un piccolo testo in formato json, per esempio {"stato": "Triste"}
    return json.dumps({'stato': stato})


async def gestisci_cliente(websocket):
    # viene chiamata quando unity si collega
    clienti.add(websocket)
    print('unity collegato')
    # appena si collega, gli dico in che stato siamo
    await websocket.send(crea_messaggio(stato_corrente))
    try:
        await websocket.wait_closed()
    finally:
        clienti.discard(websocket)
        print('unity scollegato')


async def leggi_tastiera():
    # aspetta che scrivi 1, 2, 3 o 4 e manda lo stato a unity
    global stato_corrente
    print('scrivi 1 = Triste, 2 = Stressato, 3 = Felice, 4 = Rilassato (q per uscire)')
    while True:
        scelta = (await asyncio.to_thread(input, '> ')).strip().lower()
        if scelta == 'q':
            return
        if scelta in STATI:
            stato_corrente = STATI[scelta]
            broadcast(clienti, crea_messaggio(stato_corrente))
            print('inviato:', stato_corrente)
        else:
            print('scrivi un numero da 1 a 4')


async def main():
    async with serve(gestisci_cliente, INDIRIZZO, PORTA):
        print(f'server pronto su ws://{INDIRIZZO}:{PORTA}')
        await leggi_tastiera()


if __name__ == '__main__':
    asyncio.run(main())