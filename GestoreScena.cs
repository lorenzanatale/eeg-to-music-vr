using System.Collections;
using System.Collections.Generic;
using UnityEngine;
using UnityEngine.Rendering;

public class GestoreScena : MonoBehaviour
{
    [Header("Collegamenti (si trascinano nell'Inspector)")]
    public ClientePython cliente;
    public AudioSource audioMusica;
    public Light luceSole;

    [Header("Un brano per ogni stato")]
    public AudioClip clipTriste;
    public AudioClip clipStressato;
    public AudioClip clipFelice;
    public AudioClip clipRilassato;

    [Header("Tempi in secondi")]
    public float durataTransizione = 90f;
    public float durataDissolvenza = 1.5f;

    // come appare la scena in un certo stato
    private class Aspetto
    {
        public Color luce;
        public float intensita;
        public Color nebbia;
        public float densitaNebbia;
        public Color ambiente;
        public Color cielo;

        public Aspetto(Color luce, float intensita, Color nebbia, float densitaNebbia, Color ambiente, Color cielo)
        {
            this.luce = luce;
            this.intensita = intensita;
            this.nebbia = nebbia;
            this.densitaNebbia = densitaNebbia;
            this.ambiente = ambiente;
            this.cielo = cielo;
        }

        // restituisce un aspetto a meta' strada tra a e b (t va da 0 a 1)
        public static Aspetto Mescola(Aspetto a, Aspetto b, float t)
        {
            return new Aspetto(
                Color.Lerp(a.luce, b.luce, t),
                Mathf.Lerp(a.intensita, b.intensita, t),
                Color.Lerp(a.nebbia, b.nebbia, t),
                Mathf.Lerp(a.densitaNebbia, b.densitaNebbia, t),
                Color.Lerp(a.ambiente, b.ambiente, t),
                Color.Lerp(a.cielo, b.cielo, t));
        }
    }

    private Dictionary<string, Aspetto> aspetti;
    private Dictionary<string, string> destinazione;
    private Dictionary<string, AudioClip> brani;

    private string ultimoStatoLetto = "";
    private string statoAttuale = "";
    private float tempoInizio;
    private Aspetto corrente;
    private Material cieloIstanza;

    void Start()
    {
        aspetti = new Dictionary<string, Aspetto>
        {
            // tristezza: sera grigio-blu, spenta e nebbiosa
            { "Triste", new Aspetto(new Color(0.45f, 0.55f, 0.70f), 0.5f,
                                    new Color(0.25f, 0.30f, 0.38f), 0.035f,
                                    new Color(0.18f, 0.22f, 0.30f), new Color(0.35f, 0.42f, 0.52f)) },
            // felice: luce dorata, calda e chiara
            { "Felice", new Aspetto(new Color(1.00f, 0.88f, 0.62f), 1.3f,
                                    new Color(0.95f, 0.85f, 0.65f), 0.008f,
                                    new Color(0.75f, 0.70f, 0.60f), new Color(0.55f, 0.75f, 1.00f)) },
            // stress: cielo arancione, rosso scuro e agitato
            { "Stressato", new Aspetto(new Color(1.00f, 0.55f, 0.30f), 1.1f,
                                       new Color(0.55f, 0.30f, 0.20f), 0.030f,
                                       new Color(0.40f, 0.25f, 0.20f), new Color(0.75f, 0.40f, 0.25f)) },
            // rilassato: toni azzurro-verdi tenui
            { "Rilassato", new Aspetto(new Color(0.70f, 0.85f, 0.90f), 0.7f,
                                       new Color(0.55f, 0.75f, 0.80f), 0.012f,
                                       new Color(0.45f, 0.60f, 0.62f), new Color(0.40f, 0.65f, 0.80f)) }
        };

        // verso quale stato porta ogni percorso (come nel generatore di musica)
        destinazione = new Dictionary<string, string>
        {
            { "Triste", "Felice" },
            { "Stressato", "Rilassato" },
            { "Felice", "Felice" },
            { "Rilassato", "Rilassato" }
        };

        brani = new Dictionary<string, AudioClip>
        {
            { "Triste", clipTriste },
            { "Stressato", clipStressato },
            { "Felice", clipFelice },
            { "Rilassato", clipRilassato }
        };

        RenderSettings.fog = true;
        RenderSettings.fogMode = FogMode.ExponentialSquared;
        RenderSettings.ambientMode = AmbientMode.Flat;

        // faccio una copia del cielo, cosi' non modifico il file originale
        if (RenderSettings.skybox != null)
        {
            cieloIstanza = new Material(RenderSettings.skybox);
            RenderSettings.skybox = cieloIstanza;
        }

        audioMusica.playOnAwake = false;
        audioMusica.loop = false;
        corrente = aspetti["Triste"];
    }

    void Update()
    {
        // se e' arrivato un nuovo stato da Python, cambio brano
        if (cliente != null && !string.IsNullOrEmpty(cliente.statoCorrente)
            && cliente.statoCorrente != ultimoStatoLetto)
        {
            ultimoStatoLetto = cliente.statoCorrente;
            CambiaStato(ultimoStatoLetto);
        }

        if (string.IsNullOrEmpty(statoAttuale))
        {
            return;
        }

        // avanzamento del percorso: 0 = inizio, 1 = arrivo
        float avanzamento = Mathf.Clamp01((Time.time - tempoInizio) / durataTransizione);
        avanzamento = Mathf.SmoothStep(0f, 1f, avanzamento);

        Aspetto partenza = aspetti[statoAttuale];
        Aspetto arrivo = aspetti[destinazione[statoAttuale]];
        Aspetto obiettivo = Aspetto.Mescola(partenza, arrivo, avanzamento);

        // mi avvicino piano piano all'obiettivo, cosi' anche i cambi di stato sono morbidi
        float passo = 1f - Mathf.Exp(-2f * Time.deltaTime);
        corrente = Aspetto.Mescola(corrente, obiettivo, passo);
        Applica(corrente);
    }

    private void CambiaStato(string nuovoStato)
    {
        if (!aspetti.ContainsKey(nuovoStato))
        {
            Debug.LogWarning("Stato sconosciuto: " + nuovoStato);
            return;
        }
        Debug.Log("Cambio stato: " + nuovoStato);
        statoAttuale = nuovoStato;
        // il percorso parte quando il nuovo brano inizia a suonare
        tempoInizio = Time.time + durataDissolvenza;
        StopAllCoroutines();
        StartCoroutine(CambiaBrano(brani[nuovoStato]));
    }

    private IEnumerator CambiaBrano(AudioClip nuovoBrano)
    {
        if (nuovoBrano == null)
        {
            Debug.LogWarning("Manca il brano per questo stato: trascinalo nell'Inspector");
            yield break;
        }

        // il brano che suona si abbassa piano piano
        float volumePartenza = audioMusica.isPlaying ? audioMusica.volume : 0f;
        for (float t = 0f; t < durataDissolvenza; t += Time.deltaTime)
        {
            audioMusica.volume = Mathf.Lerp(volumePartenza, 0f, t / durataDissolvenza);
            yield return null;
        }

        audioMusica.Stop();
        audioMusica.clip = nuovoBrano;
        audioMusica.volume = 0f;
        audioMusica.Play();

        // il nuovo brano sale piano piano
        for (float t = 0f; t < durataDissolvenza; t += Time.deltaTime)
        {
            audioMusica.volume = Mathf.Lerp(0f, 1f, t / durataDissolvenza);
            yield return null;
        }
        audioMusica.volume = 1f;
    }

    private void Applica(Aspetto a)
    {
        if (luceSole != null)
        {
            luceSole.color = a.luce;
            luceSole.intensity = a.intensita;
        }
        RenderSettings.fogColor = a.nebbia;
        RenderSettings.fogDensity = a.densitaNebbia;
        RenderSettings.ambientLight = a.ambiente;
        if (cieloIstanza != null && cieloIstanza.HasProperty("_SkyTint"))
        {
            cieloIstanza.SetColor("_SkyTint", a.cielo);
        }
    }
}

