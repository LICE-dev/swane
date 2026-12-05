# Installare SWANe su Windows tramite WSL con l'installer

Su Windows 10 (build 19041 o successiva) e Windows 11 puoi installare ed eseguire SWANe tramite **WSL (Windows Subsystem for Linux)** usando un ambiente **Ubuntu**.
Una volta installato e aggiornato WSL e creato l'ambiente Ubuntu, l'installer di SWANe funziona esattamente come su Linux con un solo comando e non richiede di avere già Python installato.

## 1. Installare e aggiornare WSL

Apri **PowerShell** (o il **Terminale Windows**) **come Amministratore** (clic destro sull'icona → *Esegui come amministratore*).

1. Se WSL non è ancora presente sul PC, installalo con:

```powershell
wsl --install --no-distribution
```

> Se è la prima volta che abiliti WSL, al termine **riavvia il computer** prima di continuare.
> Se preferisci, `wsl --install` (senza `--no-distribution`) installa subito anche la distribuzione Ubuntu predefinita.

2. Aggiorna WSL all'ultima versione (necessario anche per il supporto alle finestre grafiche tramite WSLg):

```powershell
wsl --update
```

3. Imposta WSL 2 come versione predefinita (consigliato per prestazioni e compatibilità):

```powershell
wsl --set-default-version 2
```

## 2. Creare e avviare l'ambiente Ubuntu

Sempre da PowerShell (non servono privilegi di amministratore):

1. Installa Ubuntu (consigliata **Ubuntu 26.04 LTS**):

```powershell
wsl --install -d Ubuntu-26.04
```

> Puoi vedere tutte le distribuzioni disponibili con `wsl --list --online`.
> Se al passo precedente avevi già eseguito `wsl --install` senza `--no-distribution`, Ubuntu è già installato: avvialo dal menu Start di Windows oppure eseguendo `wsl`.

2. Al primo avvio si apre il terminale di Ubuntu e ti verrà chiesto di scegliere un **nome utente** e una **password** Linux (ti serviranno più avanti per i comandi `sudo`).
3. Nel terminale Ubuntu appena avviato, aggiorna l'elenco dei pacchetti e assicurati che `curl` sia presente:

```bash
sudo apt update && sudo apt install -y curl
```

> **Facoltativo — RAM disponibile per WSL2**: per impostazione predefinita WSL2 può utilizzare al massimo metà della RAM del PC. Per analisi più pesanti puoi aumentare il limite creando su Windows il file `%USERPROFILE%\.wslconfig` con un contenuto simile a questo (adattando il valore alla RAM del tuo PC):
> ```ini
> [wsl2]
> memory=12GB
> ```
> Dopo aver salvato il file, riavvia WSL da PowerShell con `wsl --shutdown` e riapri Ubuntu.

## 3. Lancio dell'installer

Dal terminale **Ubuntu** (non da PowerShell):

```bash
curl -fsSL https://raw.githubusercontent.com/LICE-dev/swane/main/installer/install_swane.sh | bash
```

> Lancialo da un terminale in cui **non** è attivo un ambiente conda il cui nome inizia con `swane` (es. `swane-env`):
> in caso contrario l'installer si ferma prima di cambiare qualsiasi cosa e chiede di eseguire `conda deactivate`.

## 4. Cosa chiede

Prima di modificare qualsiasi cosa l'installer pone due domande:

1. **Quale conda usare**: elenca i conda trovati (escluso quello di FSL) più *Download and install a new Miniforge*.
   Rispondi `yes` per il primo oppure il numero di un altro; per un nuovo Miniforge chiede dove installarlo.
2. **Dove mettere gli ambienti di SWANe**: propone la cartella degli ambienti del conda scelto; rispondi `yes` o indica un'altra cartella.

Poi:

- **FSL (facoltativo)**: l'installer mostra il link alla licenza di FSL (gratuito solo per uso non commerciale) e lo installa solo se scrivi `yes`.
- **Pacchetti di sistema Ubuntu**: chiede una sola volta `sudo` (inserisci la password Linux scelta al passo 2) per installare i pacchetti necessari a 3D Slicer (inclusi OpenGL/X11), `dc`, `bc`, `tcsh`, `unzip` e il locale `en_US.UTF-8`, spesso mancanti nelle immagini Ubuntu di WSL.
  Se rispondi no, non viene eseguito nulla con `sudo` e il riepilogo finale elenca i comandi da lanciare a mano.

## 5. Cosa installa

- **`swane-env`**: ambiente conda con Python 3.12, SWANe e tutte le sue dipendenze Python (dcm2niix incluso) e Graphviz se non già presente.
- **`swane-fsl`** (facoltativo): una FSL minimale, nel suo ambiente conda, attiva solo mentre `swane-env` è attivo.
- **Launcher `swane`** in `~/.local/bin` (la cartella viene aggiunta al `PATH` in `~/.bashrc`, se manca, e imposta automaticamente la piattaforma grafica corretta per WSL).

## 6. Opzioni

Le opzioni si passano dopo `bash -s --`, per esempio:

```bash
curl -fsSL https://raw.githubusercontent.com/LICE-dev/swane/main/installer/install_swane.sh | bash -s -- --yes --no-fsl
```

| Opzione | Effetto |
| --- | --- |
| `--yes` | Risponde sì a tutto tranne che alla licenza FSL (usa il conda e la cartella proposti). |
| `--conda-root DIR` | Usa il conda installato in `DIR`, senza chiedere. |
| `--accept-fsl-license` | Accetta la licenza FSL senza chiedere. |
| `--no-fsl` | Non installa né configura FSL. |
| `--miniforge-prefix DIR` | Installa Miniforge in `DIR` e lo usa, senza chiedere. |
| `--install-dir DIR` | Cartella degli ambienti `swane-env` e `swane-fsl`, senza chiedere. |
| `-h`, `--help` | Mostra l'aiuto ed esce. |

## 7. Avvio

A fine installazione **chiudi e riapri il terminale Ubuntu** (oppure aprine uno nuovo dal menu Start o con `wsl -d Ubuntu-26.04`) e lancia:

```bash
swane
```

Non serve attivare `swane-env`: il launcher lo fa da solo e, grazie a WSLg, l'interfaccia grafica di SWANe si aprirà direttamente su Windows.

> **Accesso ai file**: da Ubuntu i dischi di Windows sono visibili sotto `/mnt/c/`, `/mnt/d/`, ecc., mentre da Esplora file di Windows puoi accedere ai file di Ubuntu nella sezione **Linux**. Per prestazioni migliori durante le elaborazioni conviene mantenere le cartelle di lavoro e dei soggetti nel filesystem di Ubuntu (es. nella propria cartella home) anziché su `/mnt/c/`.

## 8. Cosa resta da installare a mano

L'installer **non** installa i programmi seguenti. Vanno scaricati e installati **nella versione Linux, dentro l'ambiente Ubuntu di WSL** (non come programmi Windows), prima o dopo SWANe, seguendo le [Dependencies Guides](https://github.com/LICE-dev/swane/wiki/04-Dependencies-Guides):

| Software | Versione consigliata | A cosa serve |
| --- | --- | --- |
| [FreeSurfer](https://surfer.nmr.mgh.harvard.edu/fswiki/rel7downloads#A8.2.0_release/) | 8.2.0 | Analisi di superficie e segmentazioni |
| MATLAB Runtime per FreeSurfer (gratuito) | quella richiesta da FreeSurfer (lancia `./checkMCR.sh` in `freesurfer/bin`) | Moduli di segmentazione di ippocampo/amigdala |
| [3D Slicer](https://download.slicer.org/) | 5.12.4 | Visualizzazione dei risultati |

Il tab Home di SWANe mostra quali dipendenze sono state rilevate.
