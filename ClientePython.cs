using System;
using System.Collections.Concurrent;
using System.IO;
using System.Net.WebSockets;
using System.Text;
using System.Threading;
using System.Threading.Tasks;
using UnityEngine;

public class ClientePython : MonoBehaviour
{
    // indirizzo del server python
    public string indirizzo = "ws://127.0.0.1:8765";

    // se e' spento, l'app funziona da sola senza il server python
    public bool collegaAlServer = true;

    // ultimo stato ricevuto: lo leggeranno gli altri script
    public string statoCorrente = "";

    // i messaggi arrivano su un altro "filo": li metto in una coda e li leggo in Update
    private ConcurrentQueue<string> messaggi = new ConcurrentQueue<string>();
    private ClientWebSocket socket;
    private CancellationTokenSource annulla;

    [Serializable]
    private class Messaggio
    {
        public string stato;
    }

    void Start()
    {
        if (!collegaAlServer)
        {
            return;
        }
        LeggiIndirizzoDaFile();
        annulla = new CancellationTokenSource();
        _ = CicloConnessione(annulla.Token);
    }

    private void LeggiIndirizzoDaFile()
    {
        // se accanto all'app c'e' un file "server.txt", uso l'indirizzo scritto dentro
        // esempio di contenuto: ws://192.168.1.20:8765
        string percorso = Path.Combine(Application.dataPath, "..", "server.txt");
        try
        {
            if (File.Exists(percorso))
            {
                string riga = File.ReadAllText(percorso).Trim();
                if (!string.IsNullOrEmpty(riga))
                {
                    indirizzo = riga;
                    Debug.Log("Indirizzo letto da server.txt: " + indirizzo);
                }
            }
        }
        catch (Exception e)
        {
            Debug.LogWarning("Non riesco a leggere server.txt: " + e.Message);
        }
    }

    private async Task CicloConnessione(CancellationToken token)
    {
        while (!token.IsCancellationRequested)
        {
            try
            {
                socket = new ClientWebSocket();
                await socket.ConnectAsync(new Uri(indirizzo), token);
                Debug.Log("Collegato al server Python: " + indirizzo);

                var buffer = new byte[4096];
                while (socket.State == WebSocketState.Open && !token.IsCancellationRequested)
                {
                    var risultato = await socket.ReceiveAsync(new ArraySegment<byte>(buffer), token);
                    if (risultato.MessageType == WebSocketMessageType.Close)
                    {
                        break;
                    }
                    messaggi.Enqueue(Encoding.UTF8.GetString(buffer, 0, risultato.Count));
                }
            }
            catch (Exception e)
            {
                if (token.IsCancellationRequested)
                {
                    break;
                }
                Debug.LogWarning("Server Python non raggiungibile, riprovo tra 2 secondi: " + e.Message);
            }

            try
            {
                await Task.Delay(2000, token);
            }
            catch (OperationCanceledException)
            {
                break;
            }
        }
    }

    void Update()
    {
        // leggo i messaggi arrivati e aggiorno lo stato
        while (messaggi.TryDequeue(out string testo))
        {
            try
            {
                Messaggio messaggio = JsonUtility.FromJson<Messaggio>(testo);
                statoCorrente = messaggio.stato;
                Debug.Log("Stato ricevuto: " + statoCorrente);
            }
            catch (Exception)
            {
                Debug.LogWarning("Messaggio non valido: " + testo);
            }
        }
    }

    void OnDestroy()
    {
        annulla?.Cancel();
        socket?.Dispose();
    }
}