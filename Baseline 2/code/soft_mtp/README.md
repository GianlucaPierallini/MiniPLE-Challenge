# A6 — Soft-MTP: laboratorio di correttezza, fase 1

Non è un launcher di training. Non modifica A5-D3, train.py, model.py o i checkpoint.
Il prototipo `SoftMiniPLE` eredita il modello esistente, non aggiunge parametri e
abilita solo la loss Soft-MTP full-vocabulary. Il trainer non è ancora integrato.

## Sorgenti richiesti (A5-D3 congelato)

- model.py SHA256 `0b3798553dde69f4c01d96ce711e3bb6908445eeddde6c2ef0e3998d01f7771b`
- attention_sinks.py SHA256 `53fbc80c7a58d4a5777211abd736ed64be8ab0826abe17e93db44fa440c9d95d`

Il modello è quello estratto da TrackA_A5D_Integration.zip; attention_sinks.py da
TrackA_A5_Sources.zip. Verificare che coincidano con il worktree locale.

## Esecuzione locale (WSL)

Estrarre questo archivio in una directory separata dal worktree, poi:

```bash
cd ~/Projects/miniple-softmtp-lab
REPO="$HOME/Projects/miniple-track-a"
sha256sum "$REPO/model.py" "$REPO/attention_sinks.py"
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONPATH="$REPO:$PWD" "$REPO/.venv/bin/python" test_soft_mtp.py 2>&1 | tee test_soft_mtp.log
```

Non serve la GPU. I test usano un modello minuscolo e tensori sintetici.
Il prototipo assume target validi non mascherati, come nel corpus packed corrente;
rigetta esplicitamente le maschere. Non usarlo per training su corpus mascherati.

## Matematica

Con B sequenze di T posizioni, il teacher NTP h[:,1:] e lo student
u=mtp_proj(h[:,:-1]) predicono gli stessi target y[:,1:]. Per la loss NTP media
su B*T e la loss MTP media su B*(T-1), il routing sottrae allo student il
gradiente NTP allineato, moltiplicato per lambda*T/(T-1). La CE in forward
è invariata. Il gradiente student è lambda*W^T(p-q)/(B*(T-1)); il gradiente
NTP ordinario e il contributo diretto CE a W restano invariati. Il peso W è
legato all'embedding input: il gradiente totale su quel parametro può cambiare
attraverso il trunk e non è identico a hard MTP.

A5-D3 usa NTP sampled PR360 e MTP full. Applicare direttamente il routing
full-softmax al caso mixed NON recupera il KL full. `mixed_dense_proof` è una
prova CPU FP64, non integrata: usa una terza CE full allineata con teacher e W
detached, e ne azzera il valore forward sottraendo la versione detached.
In questo modo preserva sampled NTP + full MTP e recupera il KL full
sullo student. Il costo aggiuntivo, la compatibilità Liger/BF16 e la VRAM
sono da misurare. Una variante con supporto candidato comune è una
approssimazione diversa, da confrontare con hard MTP sullo stesso supporto.

## Evidenza locale

Test eseguiti nel sandbox CPU PyTorch 2.10.0+cpu, non sulla RTX 3090 né
nell'ambiente PyTorch 2.8 del progetto. Il file test_result.txt registra il run.
Non sono stati consumati token di training del corpus né creati checkpoint.
Prima di un pilot: test in ambiente progetto, integrazione flag/objective e
checkpoint, verifica CUDA Liger BF16, gradienti e accounting, controllo matched
full-softmax, eventuale mixed path, confronto su uguale budget e seed.

Fonti: READING.md del professore, sezione 3; Multi-Token Prediction Done Right
(arXiv:2610.38331v1), implementazione https://github.com/JaydenTeoh/Soft-MTP.
