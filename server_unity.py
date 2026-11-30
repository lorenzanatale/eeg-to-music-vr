import argparse
import asyncio
import json
import socket
from websockets.asyncio.server import serve, broadcast

# numero da scrivere nella console -> stato emotivo da mandare a unity
STATI = {'1': 'Triste', '2': 'Stressato', '3': 'Felice', '4': 'Rilassato'}

stato_corrente = 'Triste'
clienti = set()          # i programmi collegati (unity)


def leggi_argomenti():
    # indirizzo e porta si possono cambiare senza toccare il codice
    # esempio: python server_unity.py --host 127.0.0.1 --porta 9000
    parser = argparse.ArgumentParser(description='Server che manda lo stato emotivo a Unity')
    parser.add_argument('--host', default='0.0.0.0',
                        help='0.0.0.0 = accetta anche altri dispositivi della rete, 127.0.0.1 = solo questo computer')
    parser.add_argument('--porta', type=int, default=8765)
    return parser.parse_args()


def indirizzi_locali():
    # indirizzi di questo computer nella rete: servono per collegarsi da un altro dispositivo
    try:
        elenco = socket.gethostbyname_ex(socket.gethostname())[2]
    except OSError:
        elenco = []
    return [ip for ip in elenco if not ip.startswith('127.')]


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


async def main(host, porta):
    async with serve(gestisci_cliente, host, porta):
        print(f'server pronto: ascolta su {host}, porta {porta}')
        if host == '0.0.0.0':
            print('da questo computer usa:  ws://127.0.0.1:' + str(porta))
            for ip in indirizzi_locali():
                print('da un altro dispositivo: ws://' + ip + ':' + str(porta))
        await leggi_tastiera()


if __name__ == '__main__':
    argomenti = leggi_argomenti()
    asyncio.run(main(argomenti.host, argomenti.porta))