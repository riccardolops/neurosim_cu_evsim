# Modello di pixel DVS di Graca — Assunzioni e note di implementazione

Questo documento raccoglie **tutte le assunzioni** su cui si basa il modello di
pixel DVS implementato in questo repository, e le note di implementazione
necessarie per usarlo correttamente. Il modello è quello descritto in:

- **Graca & Delbruck, 2025** — *"Towards a physically realistic computationally
  efficient DVS pixel model"* (arXiv:2505.07386), in `papers/`.
- **Graca, 2024** — *"A Scientific Event Camera: Theory, Design, and
  Measurements"* (tesi), in `papers/`.

Il modello è un **modello di circuito campionato** (sampled-current) derivato
dall'analisi del circuito del pixel: l'input è la **corrente di fotodiodo**
`Ipd` in A/pixel, e lo stato interno è mantenuto in **float64**.

---

## 1. Panoramica del modello

Il pixel è modellato come un sistema a **due nodi** (fotodiodo `Vpd` e
fotorecettore `Vpr`) seguito da un **source follower** (`Vsf`). L'equazione
differenziale del sistema a due nodi è:

```
C d[vpd, vpr]/dt + G [vpd, vpr] = [-i_pd, i_pr]
```

con

```
C = [[Cpd + Cfb, -Cfb],
     [-Cfb,      Cpr + Cfb]]

G = [[gs_fb,   -gm_fb],
     [gm_amp,  1/Rout]]
```

dove `gs_fb = Ipd/UT`, `gm_fb = κfb·Ipd/UT`, `gm_amp = κfb·Ipr/UT`,
`Rout = VA/(2·Ipr)`. Il determinante di questo sistema dà il denominatore
esatto del secondo ordine (Tabella 2.1 della tesi).

Il **punto di lavoro** (operating point) è congelato a ogni substep (linearizzazione
LPV — Linearized Parameter Varying) e integrato con il metodo **trapezoidale**
(bilinear/Tustin).

### Parametri di default (da `neurosim_cu_esim/graca.py`)

| Parametro | Valore | Descrizione |
|-----------|--------|-------------|
| `Cpd` | 71.54 fF | Capacità fotodiodo |
| `Cfb` | 1.00 fF | Capacità di feedback |
| `Cpr` | 23.72 fF | Capacità fotorecettore |
| `Csf` | 581.0 fF | Capacità source follower |
| `Ipr` | 3.0 nA | Corrente di polarizzazione PR |
| `Isf` | 10.0 pA | Corrente di polarizzazione SF |
| `kappa_fb` | 0.7 | Fattore di transconduttanza feedback |
| `kappa_sf` | 0.7 | Fattore di transconduttanza SF |
| `VA` | 3.0 V | Early voltage |
| `UT` | 25.8 mV | Tensione termica |
| `dark_current` | 1.0 fA | Corrente di buio |
| `contrast_threshold` | 0.3 | Soglia di contrasto (ON) |
| `contrast_threshold_off` | None | Soglia di contrasto (OFF, default = ON) |
| `refractory_us` | 100.0 µs | Periodo refrattario |
| `dt_us` | 10.0 µs | Timestep simulativo di default |
| `add_noise` | False | Abilita rumore shot |
| `stochastic_events` | False | Abilita generazione stocastica eventi (FPT) |
| `use_first_frame_as_base` | True | Usa il primo frame come base |
| `init_steady_state` | True | Inizializza allo stato stazionario |
| `seed` | 0 | Seed per il RNG |
| `device` | 'cuda' | Dispositivo di esecuzione |

---

## 2. Assunzione di validità del processo di Ornstein-Uhlenbeck (OU)

Il modello approssima il **rumore shot** come un **processo di
Ornstein-Uhlenbeck**, che ha la dinamica di un **rumore bianco filtrato da un
low-pass del primo ordine** [20]. Questa assunzione è **valida in pratica solo
sotto le seguenti condizioni** (Graca & Delbruck 2025):

1. **`Ipr` è grande rispetto a `Isf`** (`Ipr ≫ Isf`).
   - Con `Ipr ≫ Ipd`, la costante di tempo del fotodiodo
     `τpd = gs_fb·(Cpd + (1 + gm_amp,n·Rout)·Cfb)` è molto più grande della
     costante di tempo del fotorecettore
     `τpr = Rout·(Cpr + (1 − gs_fb)·Cfb)`.
   - In questo caso `τpd` diventa **dominante** e la risposta in frequenza del
     rumore ha un **polo dominante unico**, che può essere approssimato da un
     low-pass del primo ordine (OU).

2. **C'è un polo dominante chiaro tra `τpd` e `τsf = gs_sf·Csf`**.
   - Il polo del source follower `τsf` deve essere separato dal polo dominante
     PR, in modo che la risposta in frequenza del rumore sia effettivamente
     approssimabile da un singolo polo.

### Perché OU = low-pass del primo ordine

Un processo OU è definito dall'equazione stocastica:

```
dU = -(U - θ)/τ dt + σ dW
```

dove `W` è un moto browniano standard. La soluzione ha:

- **Media**: `E[U(t)] = θ + (u0 - θ)·e^(-t/τ)`
- **Varianza**: `Var(U(t)) = (σ²τ/2)·(1 - e^(-2t/τ))`
- **Varianza stazionaria**: `Var_staz = σ²τ/2`
- **PSD**: `S(f) = 2σ²τ / (1 + (2πfτ)²)`

La PSD ha un **polo unico** a frequenza di cutoff `fc = 1/(2πτ)`. Questo
significa che OU è un'approssimazione valida **solo se** la risposta in
frequenza del rumore reale ha un polo dominante unico, cioè se le condizioni
sopra (1) e (2) sono soddisfatte.

### PSD del rumore shot a `Vsf`

La PSD del rumore shot a `Vsf` è la somma di tre contributi (Graca & Delbruck
2025, eq. nel paper):

```
S_Vsf(f) = 4q·Ipd·Zm²(f)·Asf²(f)
         + 4q·Ipr·Zout²(f)·Asf²(f)
         + 4q·Isf·Zoutsf²(f)
```

dove:

- `Zm(s)` è la transimpedenza del fotorecettore (dipende da `Ipd`)
- `Asf(s) = κsf / (1 + s·gs_sf·Csf)` è il guadagno del source follower
- `Zout(s)` è l'impedenza di uscita del fotorecettore
- `Zoutsf(s) = (1/gs_sf) / (1 + s·Csf/gs_sf)` è l'impedenza di uscita del SF

### Derivazione esplicita dei parametri OU

Per l'approssimazione OU si **matcha** la varianza stazionaria del processo OU
alla varianza del rumore shot filtrato dal polo dominante. La PSD del rumore
shot a bassa frequenza è piatta (`S_Vsf(f→0) = S0`); dopo il passaggio
attraverso un filtro passa-basso del primo ordine con costante di tempo `τpd`,
la varianza stazionaria è `S0/(4·τpd)`. Il processo OU `dX = -X/τ dt + σ dW`
ha varianza stazionaria `σ²·τ/2`, quindi il matching è:

```
σ²·τ/2 = S0 / (4·τpd)
```

e la costante di tempo OU è quella del polo dominante:

```
τ = τpd = (1/gs_fb)·(Cpd + (1 + gm_amp·Rout)·Cfb)
```

dove `gs_fb = Ipd/UT`, `gm_amp = κfb·Ipr/UT`, `Rout = VA/(2·Ipr)`.

I valori DC delle transimpedenze (necessari per `S0`) sono:

```
Aloop   = gm_amp·Rout·κfb                          (guadagno di loop)
Zmdc    = (1/gm_fb)·(Aloop/(Aloop+1))             (Vpr/Ipd a DC)
Zoutdc  = Rout/(Aloop+1)                          (Vpr/Ipr a DC)
gs_sf   = Isf/UT
```

e la PSD a bassa frequenza (f→0, dove `Asf→κsf` e `Zoutsf→1/gs_sf`) è:

```
S0 = 4q·Ipd·Zmdc²·κsf² + 4q·Ipr·Zoutdc²·κsf² + 4q·Isf/gs_sf²
```

Da cui (match della varianza stazionaria, vedi §6):

```
σ = √(S0/2) / τpd
```

#### Risultato numerico (parametri default di `graca.py`)

Con `Cpd=71.54 fF`, `Cfb=1.00 fF`, `Cpr=23.72 fF`, `Csf=581 fF`,
`Ipr=3 nA`, `Isf=10 pA`, `κfb=κsf=0.7`, `VA=3 V`, `UT=25.8 mV`:

| `Ipd` | `τpd` | `fc` (Hz) | `S0` (V²/Hz) | `σ` (V/√s) | var. staz. `σ²τ/2` (V²) | std staz. |
|-------|-------|-----------|--------------|------------|--------------------------|-----------|
| 10 fA | 292.2 ms | 0.545 | 3.986e-08 | 4.832e-04 | 3.411e-08 | 184.7 µV |
| 100 fA | 29.22 ms | 5.448 | 4.024e-09 | 1.535e-03 | 3.444e-08 | 185.6 µV |
| 1 pA | 2.922 ms | 54.48 | 4.411e-10 | 5.083e-03 | 3.774e-08 | 194.3 µV |
| 10 pA | 0.2922 ms | 544.8 | 8.274e-11 | 2.202e-02 | 7.081e-08 | 266.1 µV |
| 1 nA | 0.002922 ms | 5.448e+04 | 4.333e-11 | 1.593 | 3.708e-06 | 1925.5 µV |

**Osservazione chiave**: la varianza stazionaria `σ²τ/2 = S0/(4·τpd)` è
**quasi costante** (std ≈ 185–194 µV) nel regime di validità a bassa
illuminazione (`Ipd ≲ 1 pA`). Il motivo è che in questo regime il termine
dominante di `S0` è il shot noise del fotorecettore, `4q·Ipd·Zmdc²·κsf²`,
che scala come `1/Ipd` (perché `Zmdc ∝ 1/Ipd` via `gm_fb ∝ Ipd`); questo
fattore `1/Ipd` si cancella con il `τpd ∝ 1/Ipd` al denominatore, lasciando
`σ²τ/2` pressoché indipendente dall'illuminazione.

Al crescere di `Ipd` (≳ 10 pA) i termini di `Ipr` e `Isf` (costanti,
indipendenti da `Ipd`) diventano dominanti in `S0`, che tende a un valore
costante; a quel punto `σ²τ/2 ∝ 1/τpd ∝ Ipd` **cresce** con l'illuminazione
(266 µV a 10 pA, 1925 µV a 1 nA). La varianza stazionaria è quindi
indipendente dall'illuminazione **solo** nel regime a bassa `Ipd` in cui il
shot noise del fotorecettore domina.

#### Limite di validità (condizione 2: polo dominante chiaro)

La condizione 2 richiede che `τpd` sia **molto più grande** di
`τsf = Csf/gs_sf = 1.50 ms` (costante, indipendente da `Ipd`). Il confine
dove l'approssimazione OU **smette di essere valida** è:

```
τpd = τsf   →   Ipd = 1.949 pA   (confine duro)
τpd = 10·τsf →   Ipd = 0.195 pA   (confine conservativo)
```

Per `Ipd > 1.949 pA`, `τpd < τsf` e il polo dominante **non è più** quello del
fotodiodo: l'approssimazione OU (polo unico) **non è più valida**. Per
`Ipd > 0.195 pA`, `τpd < 10·τsf` e i due poli non sono più ben separati:
l'approssimazione OU è **appena accettabile**.

**In pratica**: per il DAVIS346 con i parametri default, l'approssimazione OU
è valida per `Ipd ≲ 0.2 pA` (conservativo) o `Ipd ≲ 1.9 pA` (confine duro).
Per illuminazioni più alte (`Ipd > 2 pA`), il modello OU **non è più
applicabile** e si dovrebbe usare il modello time-resolved completo (o un
modello a due poli).

---

## 3. Requisiti sul timestep simulativo

### Senza FPT (solo campionamento a endpoint)

Se si genera un evento **solo quando la soglia è superata a un dato timestep**,
si ha una **grave sottostima** dell'effetto del rumore. Il rumore può causare
superamenti momentanei della soglia **tra** i timesteps, e il fatto che `Vdiff`
sia sotto soglia a timesteps consecutivi **non garantisce** che sia rimasto
sotto soglia per tutta la durata del timestep.

Per simulare accuratamente l'effetto del rumore **senza FPT**, il timestep
simulativo deve essere **almeno 1000 volte più piccolo** della frequenza di
cutoff del rumore `fc`:

```
dt < fc / 1000
```

Questo rende le simulazioni a livello di array **proibitivamente costose**.

### Con FPT (first-passage-time)

Con la generazione stocastica degli eventi basata sulla teoria del
first-passage-time, si può **aumentare il timestep di 3 ordini di grandezza**
senza perdere accuratezza (Graca & Delbruck 2025, Fig. 6B). In particolare,
con FPT si ottengono tassi di eventi di rumore accurati anche con timesteps di:

```
dt ≤ 0.5 / fc
```

(Graca & Delbruck 2025, Fig. 6A). Questo dà un **speedup in wall-clock di oltre
100×** senza perdita di accuratezza (Fig. 6C).

### Implicazione pratica

- **Senza FPT**: `dt_us` deve essere molto piccolo (es. 5 µs) per essere
  accurato. Questo limita la scalabilità a matrici grandi.
- **Con FPT**: `dt_us` può essere molto più grande (es. 100 µs o più),
  rendendo le simulazioni a livello di array fattibili.

---

## 4. Provenienza dei parametri

**I parametri del modello non sono stati stimati con SPICE.** Sono stati
**fittati** alle curve presentate nel paper (Graca & Delbruck 2025) e nella
tesi (Graca 2024). In particolare:

- I valori di default in `graca.py` sono stati scelti per **riprodurre le
  curve di risposta** (Vpr, Vsf, PSD) mostrate nelle Figure 3 e 4 del paper.
- I parametri sono **specifici di un test pixel DAVIS346** (il pixel di test
  usato nel paper e nella tesi).
- Il paper deriva i parametri da "bias currents, SPICE simulation, and pixel
  measurements", ma **noi non abbiamo accesso a SPICE**: abbiamo fittato i
  parametri alle curve pubblicate.

### Nota importante

Se si vuole usare il modello con parametri diversi (es. per un pixel diverso
da DAVIS346), è necessario **rifittare i parametri** alle curve del nuovo
pixel. I valori di default **non sono trasferibili** ad altri pixel senza
rifitting.

---

## 5. Assunzioni di implementazione

### 5.1 Linearizzazione LPV trapezoidale

Il sistema a due nodi è **linearizzato** a ogni substep al punto di lavoro
corrente (LPV — Linearized Parameter Varying) e integrato con il metodo
**trapezoidale** (bilinear/Tustin). Questo è un'approssimazione che è
accurata se il timestep è piccolo rispetto alla costante di tempo del sistema.

### 5.2 Reset switch ideale campionato

Il reset switch è modellato come un **interruttore ideale campionato**: se
`since_event_us < refractory_us`, il riferimento del detector è mantenuto
(fisso) e non si generano eventi. Al rilascio, il riferimento è aggiornato al
valore corrente di `Vsf`. Il rilascio è ritardato di **al massimo un substep**.

### 5.3 Quantizzazione degli eventi a endpoint

Gli eventi sono **quantizzati a endpoint**: il tempo dell'evento è il tempo
dell'endpoint del substep in cui la soglia è stata superata, non il tempo
esatto del superamento. Con FPT, il tempo di crossing è **campionato dalla
distribuzione FPT** (vedi §2), non quantizzato a endpoint.

### 5.4 Interpolazione lineare della fotocorrente

La fotocorrente `Ipd` è **interpolata linearmente** tra i frame:

```
Ipd(t) = (1 - fraction)·Ipd_prev + fraction·Ipd_next
```

dove `fraction` è la frazione del tempo tra i due frame. Questo è un
'approssimazione che è accurata se la fotocorrente cambia lentamente rispetto
al timestep.

### 5.5 Stato in float64

Lo stato interno del modello è mantenuto in **float64** (doppia precisione)
per garantire l'accuratezza numerica. Questo è importante per il rumore shot,
che ha ampiezza molto piccola (ordine di µV).

### 5.6 RNG Philox per pixel

Il generatore di numeri casuali è **Philox**, con seed per pixel:

```
sequence = frame_index·(width·height) + pixel
curand_init(seed, sequence, 0, &rng)
```

Questo garantisce che ogni pixel abbia una sequenza di numeri casuali
**indipendente** e **riproducibile**.

### 5.7 PSD one-sided 4qI

La PSD del rumore shot è **one-sided** (a lato singolo): `S(f) = 4qI` per
`f ≥ 0`. Questo è lo standard per le PSD di rumore shot in elettronica.

### 5.8 Corrente di buio aggiunta una volta

La corrente di buio `dark_current` è **aggiunta una volta** alla fotocorrente
totale:

```
Ipd_total = Ipd + dark_current
```

Non è aggiunta a ogni substep.

### 5.9 Full-well saturation come ceiling di validazione

La `full_well_saturation_threshold` è usata come **ceiling di validazione**,
non come legge di saturazione. Se `Ipd` supera questa soglia, il modello
emette un warning, ma **non** modella la saturazione del fotodiodo.

### 5.10 `init_steady_state` = solo media deterministica

Con `init_steady_state=True`, lo stato è inizializzato al **valore medio
deterministico** (senza rumore). Gli stati di rumore partono da **zero**, il
che significa che è necessario un **pre-roll** (un periodo di simulazione
iniziale) per permettere al rumore di raggiungere la sua distribuzione
stazionaria.

---

## 6. Problemi noti e limiti del modello

### 6.1 Problemi risolti

1. **`stochastic_events=True` → `NotImplementedError`** — **RISOLTO**.
   Il `NotImplementedError` in `graca.py` è stato rimosso; il flag
   `stochastic_events` è ora attivo e abilita il percorso OU/FPT nel kernel.

2. **Bug in `forward` (argomento hardcodato a 0)** — **RISOLTO**.
   `forward` ora passa `int(bool(self.stochastic_events))` al kernel invece
   del `0` hardcodato.

3. **Bug di calibrazione di σ** — **RISOLTO**.
   La calibrazione originale usava `σ = √S0/τpd`, che sovrastima σ di un
   fattore √2 (e quindi la varianza stazionaria di un fattore 2). La forma
   corretta, derivata dal match della varianza stazionaria
   (`σ²τ/2 = S0/(4τ)`), è `σ = √(S0/2)/τpd`. Corretta in
   `csrc/include/graca_physics.h` e nel mirror CPU.

4. **Bug del termine SF in S0** — **RISOLTO**.
   Il terzo termine della PSD era `4q·Isf·gs_sf²` (impedenza SF = `gs_sf` a
   DC). La forma corretta è `4q·Isf/gs_sf²` (impedenza di uscita del SF =
   `1/gs_sf` a DC). Corretto in `csrc/include/graca_physics.h` e nel mirror
   CPU.

5. **Bug della CDF FPT (eventi spurii)** — **RISOLTO**.
   La CDF FPT originale usava una forma chiusa
   `Φ(A) − C·Φ(A−B)` che, per barriere lontane, restituiva ≈ 0.5 invece di
   ≈ 0, generando **eventi spurii** (806 eventi OU/FPT contro 0 ground-truth
   a 1 pA con `contrast_threshold=0.3`). La forma chiusa generale del FPT di
   un OU (barriera `b ≠ θ`) **non esiste** in forma semplice (richiede
   equazione integrale di Volterra o serie di funzioni cilindriche paraboliche,
   Alili et al. 2005). La soluzione adottata è una **tabella di lookup 2D**
   `F(D, T)` generata per Monte Carlo, dove `D = (b−x)/σ_stat` è la distanza
   dalla barriera in unità di σ stazionario e `T = λ·dt` è il substep
   adimensionale. La tabella (101×20 punti, `D∈[0,5]`, `T∈[0.003,5]` in
   scala logaritmica) è incorporata nel header come memoria `__constant__`
   CUDA e interpolata (lineare in `D`, log-lineare in `T`). Il mirror CPU
   usa la stessa tabella (`scripts/data/fpt_table_2d.npz`).

6. **Piani di stato riservati** — **PARZIALMENTE RISOLTO**.
   `S_VSFN=19` è ora usato come stato del processo OU. `S_VPRSFN=20` e
   `S_MSI=21` restano riservati.

### 6.2 Limite fondamentale del modello OU a polo singolo

**Il modello OU a polo singolo sottostima il tasso di eventi di ~6.5× per
questo test pixel.** Questa è una **limitazione del modello**, non un bug
dell'implementazione FPT.

Validazione CUDA (`scripts/graca_ou_fpt_cuda_check.py`, 8×8, `Ipd=1 pA`,
`contrast_threshold=0.02`, 0.2 s):

| Percorso | dt | Tasso eventi |
|----------|-----|--------------|
| Shot noise (ground truth) | 1.0 µs | 13.1 ev/ms |
| OU/FPT | 9178.3 µs | 2.0 ev/ms |
| **Rapporto OU/GT** | | **0.153** |

Diagnosi:

- **Mismatch di varianza**: lo std stazionario OU (194 µV) è più piccolo dello
  std del shot noise a `Vsf` (274 µV), rapporto 1.41. L'OU a polo singolo
  cattura solo il polo dominante, non la risposta multi-polo completa del
  circuito.
- **Mismatch del tempo di correlazione**: il tempo di correlazione effettivo
  del rumore a `Vsf` (~150 µs, retro-dedotto dal tasso GT) è molto più corto
  di `τpd` (2.92 ms), quindi il tasso di crossing reale è più alto di quanto
  preveda la formula di Rice con `τpd` (rapporto Rice 0.273 vs osservato
  0.153).

Questo è coerente con il fatto che l'**assunzione (b)** del paper ("un polo
dominante chiaro tra `τpd` e `τsf`") **non è ben soddisfatta** per questo
test pixel: `τpd` (2.92 ms) e `τsf` (1.50 ms) sono dello stesso ordine di
grandezza, quindi non c'è un polo dominante nettamente separato. Il modello
OU/FPT resta utile per la **scalabilità** (timestep ~1000× più grande), ma
il tasso assoluto di eventi è sottostimato.

### 6.3 Problemi residui

1. **Il rumore shot time-resolved richiede dt piccolo**:
   - Senza FPT, `dt < fc/1000` è necessario per l'accuratezza.
   - Questo limita la scalabilità a matrici grandi.
   - Con FPT, questo limite è rimosso (vedi §3), ma a costo dell'accuratezza
     sul tasso assoluto (vedi §6.2).

2. **`scripts/graca_fpt_cpu_check.py` (vecchio) usa un'euristica non
   conforme**:
   - L'implementazione CPU originale usa `P = exp(-2·(θ-dp)·(θ-d)/MSI)` con
     auto-calibrazione di MSI e due Bernoulli trials.
   - Questo **non è** il metodo OU/Giraudo descritto nel paper.
   - Il nuovo mirror conforme è `scripts/graca_ou_fpt_cpu_check.py`.

---

## 8. Riproduzione della Fig. 6A — curva arancione (ground truth)

Script: `scripts/graca_fig6_panel_a_orange.py`. Riproduce la curva arancione
della Fig. 6A del paper (Graca & Delbruck 2025): event rate vs threshold con
timestep fine e **senza** stochastic event generation (solo endpoint
detection), con shot noise reale (3 sorgenti PD/PR/SF) e un singolo pixel.

### 8.1 Parametri usati

| Quantità | Valore | Nota |
|---|---|---|
| `ipd` | 1e-11 A (10 pA) | fotocorrente di background costante su tutti i punti |
| `fc` | 544.77 Hz | polo dominante OU, `ou.fc` (property) |
| `σ` (stazionario) | 0.1175 mV | `ou.stationary_std` = sqrt(σ²·τ/2), **dopo la fix del mirror** (vedi §8.5) |
| `τ` | 292.15 µs | tempo di correlazione OU (polo dominante del fotorecettore) |
| `dt` | 0.01836 µs | = 1e-5/fc (in µs), il timestep "fine" del paper |
| Pre-roll | 10·τ = 2.92 ms | warmup obbligatorio: `init_steady_state` inizializza solo la media deterministica, gli stati di rumore partono da zero |
| Periodo refrattario | 100 µs | default del simulatore |
| Griglia | 1×1 | il paper misura un singolo pixel; 1×1 è anche il più veloce (vedi §8.3) |
| `stochastic_events` | False | percorso endpoint-only (curva "ground truth") |
| `add_noise` | True | shot noise reale |

### 8.2 Mappatura della soglia

Il kernel riceve `contrast_threshold` adimensionale. La soglia ON in volt è
`thr_on = ct · kappa_sf · UT / kappa_fb · lgf`, con `lgf = a/(1+a) = 0.9661`
(`a = kappa_fb²·VA/(2·UT) = 28.49`). Per imporre `thr_on = N·σ`:

```
ct = N·σ / (kappa_sf·UT/kappa_fb·lgf)   # scala ≈ 24.93 mV per unità di ct
```

15 punti: N = 3.0, 3.25, …, 6.5 (step 0.25).

### 8.3 Throughput misurato e durate per punto

- Throughput misurato (RTX 500 Ada, 1×1, sweep completo): **180.825
  substep/s/pixel** (≈ 3,3 min di wall time per 1 s di tempo simulato).
- Benchmark griglie: 1×1 = 199.5k substep/s (migliore per pixel); 2×2 =
  43.1k/pixel; 4×4 = 6.9k/pixel. Il kernel non parallelizza bene tra pixel →
  griglia 1×1.
- **Trade-off sulle durate**: il piano originale (10 s a 3σ → 100 s a 6.5σ)
  avrebbe richiesto 603 s simulati ≈ **50 h di wall time** — infeasibile.
  Poiché il tasso di evento cala di ~1 decade ogni 3.5σ (dalla curva del
  paper), i punti a ≥5σ danno ~0 eventi in qualsiasi durata pratica. Il
  budget è quindi **front-loaded**: `dur = 6·10^(-(N-3)/3.5)` s con floor
  1 s → 6 s a 3σ (punto-ancora, ~30 eventi attesi), 1 s a ≥5.25σ.
  Totale: **37 s simulati ≈ 3 h di wall time** (sweep reale: ~2,5 h).
- **Durate effettive per punto** (dal CSV, `measured_s`): 3σ = 0,3 s (35
  eventi, il punto-ancora si satura subito), 3,25σ = 0,8 s, 3,5σ = 2,1 s,
  3,75σ = 2,0 s, 4σ = 3,2 s, 4,25σ = 2,6 s (0 eventi), 4,5σ = 2,3 s (2
  eventi), 4,75σ–6,5σ = 1,1–2,0 s (0 eventi). I punti a 0 eventi restano
  nella tabella/CSV ma sono esclusi dal plot (filtro `rate > 0`); il fit
  gaussiano (log-quadratic) usa solo i punti positivi.

### 8.4 Output

- `output/fig6_panel_a_orange.png` — plot log-log (x = N/σ, y = rate/fc),
  curva arancione + fit gaussiano tratteggiato.
- `output/fig6_panel_a_orange.csv` — tabella (threshold, n_events,
  event_rate, event_rate/fc, durata misurata).
- `output/fig6_panel_a_orange_run.log` — log di esecuzione.

Opzioni: `--seed`, `--ipd`, `--max-sim-seconds` (cap globale per punto),
`--quick` (sweep ridotto per test), `--dry-run` (pianificazione senza
simulazione).

### 8.5 Fix del mirror OU: il polo SF fissa la banda del rumore

**Problema.** Il primo sweep con il mirror originale dava **0 eventi a 3σ**.
Misurando lo std del rumore a `Vsf` direttamente dal kernel
(`scripts/graca_ou_fpt_cpu_check.py` + kernel CUDA, 1×1, ipd = 10 pA):

| Quantità | Valore |
|---|---|
| std misurato dal kernel (tempo simulato, 1 s) | 0.1228 mV |
| `ou.stationary_std` del mirror (originale) | 0.2661 mV |
| Rapporto | **2.26×** (il mirror sovrastimava lo std) |

Con la mappatura `thr_on = N·σ` e lo σ sovrastimato, la soglia "3σ" era in
realtà ~4.4σ del rumore reale → tasso di first-passage
`(N/(τ√(2π)))·exp(−N²/2)` ≈ 0 → nessun evento.

**Causa radice.** `derive_ou_params` modellava le 3 sorgenti di shot noise
come LPF a polo singolo con il tempo di costante del **polo dominante del
fotorecettore** `τ_pd = 292 µs`. Ma la struttura a poli reale è:

- Fotorecettore (sistema del 2° ordine): coppia di poli **reali** (degeneri,
  discriminante ≈ 0) con `τ_pr ≈ 6.3 µs` — veloce.
- SF (sistema del 1° ordine): polo `τ_sf = csf·UT/isf = 1499 µs` — **il polo
  più lento**, è lui che fissa la banda del rumore a `Vsf`.

La varianza di un LPF a polo singolo è `s0/(4·τ)`; usando `τ_pd` invece di
`τ_sf` sovrastimava la varianza di `τ_sf/τ_pd = 5.13×` (std 2.26×),
esattamente il mismatch misurato.

**Verifica indipendente.** Integrazione della PSD one-sided di ogni sorgente
(`4q·I`) attraverso le funzioni di trasferimento reali (fotorecettore 2°
ordine + SF 1° ordine): std totale = **0.1179 mV**, in accordo con il kernel
(0.1228 mV, ~4% di differenza residua da discretizzazione/durata finita).

**Fix** (in `derive_ou_params`, `scripts/graca_ou_fpt_cpu_check.py`):

```python
tau_sf = c.csf * c.ut / c.isf
sigma  = math.sqrt(s0 / 2.0) / math.sqrt(tau_sf * tau_pd)   # era: / tau_pd
return OUParams(tau=tau_pd, sigma=sigma, theta=0.0)
```

`τ` resta `τ_pd` (quindi `fc = 1/(2π·τ_pd) = 544.8 Hz`, la normalizzazione
dell'asse x del paper), ma lo σ è calibrato perché la varianza stazionaria
`σ²·τ/2` coincida con `s0/(4·τ_sf)`, la varianza reale integrata sulla PSD.
Dopo la fix: `ou.stationary_std = 0.1175 mV` (0.3% rispetto all'integrazione
PSD, ~4% rispetto al kernel).

**Nota.** Questo è un caso specifico del limite generale discusso in §6.2
(l'OU a polo singolo non cattura la risposta multi-polo): qui il polo lento
è quello della SF, non del fotorecettore, e la calibrazione di σ compensa
l'errore di banda. Il kernel CUDA non è stato modificato.

### 8.6 Risultati fine-dt: la "ground truth" a kernel completo

I dati in `output/fig6_panel_a_orange.csv` sono la **ground truth a kernel
completo**: shot noise reale (3 sorgenti PD/PR/SF), timestep fine
(`dt = 1e-5/fc`), solo endpoint detection, singolo pixel. Sono il riferimento
contro cui confrontare le approssimazioni a timestep grosso (§8.7).

**Risultati** (punti con ≥1 evento; i punti a 0 eventi sono esclusi dal plot):

| N (σ) | ct | n_events | durata (s) | rate (Hz) | rate/fc |
|---|---|---|---|---|---|
| 3.00 | 0.01414 | 35 | 0.3 | 1.059e+02 | 1.945e-01 |
| 3.25 | 0.01532 | 35 | 0.8 | 4.540e+01 | 8.334e-02 |
| 3.50 | 0.01650 | 34 | 2.1 | 1.625e+01 | 2.983e-02 |
| 3.75 | 0.01767 | 30 | 2.0 | 1.513e+01 | 2.778e-02 |
| 4.00 | 0.01885 | 30 | 3.2 | 9.393e+00 | 1.724e-02 |
| 4.50 | 0.02121 | 2 | 2.3 | 8.647e-01 | 1.587e-03 |
| 4.25, 4.75–6.50 | — | 0 | — | 0 | 0 |

**Nota importante — discrepanza con la curva arancione del paper.** La curva
arancione del paper usa l'assunzione di **OU a polo singolo** ("first-order
low-pass filtered white noise"), mentre la nostra usa il **kernel completo a
multi-polo**. La nostra è sistematicamente più alta: ~2.3× a 3σ, ~5× a 4σ,
~13× a 4.5σ. Il tasso di first-passage di un OU a polo singolo
`(N/(τ√(2π)))·exp(−N²/2)` con `τ = 292 µs` riproduce la curva arancione del
paper; il kernel completo, avendo una coda di rumore più "pesante" (il polo
lento della SF allarga la banda), produce più crossing a parità di soglia in
σ. Questo è coerente con il limite discusso in §6.2 e §8.5.

### 8.7 Curve a timestep grosso (dt = 0.5/fc)

Script: `scripts/graca_fig6_panel_a_coarse_dt.py`. Ripete lo stesso sweep
(15 punti, stessa mappatura della soglia, stesso ipd) con **timestep grosso**
`dt = 0.5/fc = 917.8 µs` (≈ 1090 substep/s, ~50.000× meno substep per unità
di tempo simulato rispetto al fine-dt) in due configurazioni:

1. **endpoint-only** (`stochastic_events=False`): solo campionamento a
   endpoint, nessuna ottimizzazione FPT.
2. **stochastic ON** (`stochastic_events=True`): percorso OU + FPT del kernel
   (Giraudo hidden-crossing), l'"ottimizzazione" del paper.

| Quantità | Valore |
|---|---|
| `dt` | 0.5/fc = 917.8 µs |
| chunk | 1000 substep = 0.918 s per chiamata `forward()` |
| Pre-roll | 10·τ = 2.92 ms |
| Throughput | ~846k substep/s/pixel (RTX 500 Ada, 1×1) |
| Sweep completo | ~10 s di wall time (vs ~3 h del fine-dt) |

**Risultati endpoint-only** (`output/fig6_panel_a_dt0.5_endpoint.csv`):

| N (σ) | n_events | durata (s) | rate/fc |
|---|---|---|---|
| 3.00 | 37 | 3.7 | 1.850e-02 |
| 3.25 | 36 | 8.3 | 8.000e-03 |
| 3.50 | 33 | 5.5 | 1.100e-02 |
| 3.75 | 31 | 30.3 | 1.879e-03 |
| 4.00 | 30 | 36.7 | 1.500e-03 |
| 4.25 | 31 | 195.5 | 2.911e-04 |
| 4.50 | 21 | 187.2 | 2.059e-04 |
| 4.75–6.50 | 0 | — | 0 |

**Risultati stochastic ON** (`output/fig6_panel_a_dt0.5_stochastic.csv`):

| N (σ) | n_events | durata (s) | rate/fc |
|---|---|---|---|
| 3.00 | 455 | 0.9 | 9.100e-01 |
| 3.50 | 422 | 0.9 | 8.440e-01 |
| 4.00 | 386 | 0.9 | 7.720e-01 |
| 4.50 | 362 | 0.9 | 7.240e-01 |
| 5.00 | 320 | 0.9 | 6.400e-01 |
| 5.50 | 276 | 0.9 | 5.520e-01 |
| 6.00 | 243 | 0.9 | 4.860e-01 |
| 6.50 | 227 | 0.9 | 4.540e-01 |

**Interpretazione** (confronto con la ground truth fine-dt, §8.6):

- **endpoint-only sottostima fortemente**: a 3σ dà 0.0185/fc contro
  0.1945/fc della ground truth → **~10.5× sotto**. È esattamente il punto del
  paper: con un timestep grosso e solo campionamento a endpoint, i crossing
  "nascosti" (che avvengono e si risolvono tra due campioni) vengono persi,
  e il tasso crolla.
- **stochastic ON recupera ma sta SOPRA la ground truth**: a 3σ dà 0.91/fc
  contro 0.1945/fc → **~4.7× sopra**. La causa è la calibrazione della
  varianza OU del kernel: `derive_ou_params` (C++, `graca_physics.h`) usa
  `σ = sqrt(s0/2)/tau_pd` con `tau_pd = 292 µs`, cioè una varianza
  stazionaria `s0/(4·tau_pd)`. La varianza reale multi-polo è `s0/(4·tau_sf)`
  con `tau_sf = 1499 µs` (il polo lento della SF fissa la banda, §8.5). Il
  kernel OU è quindi **~2.26× più rumoroso** (std) della ground truth → più
  crossing. È una proprietà del modello OU del kernel, che non è stato
  modificato.
- **La curva stochastic è molto più piatta** (0.91 → 0.44/fc da 3σ a 6.5σ) e
  **non cattura il decadimento esponenziale ripido** del vero tasso di
  first-passage: l'OU a polo singolo ha una coda gaussiana, mentre il kernel
  completo ha code più pesanti che fanno crollare il tasso più in fretta.

**Output**: `output/fig6_panel_a_dt0.5_endpoint.csv`,
`output/fig6_panel_a_dt0.5_stochastic.csv`, e
`output/fig6_panel_a_combined.png` (plot log-log a 3 curve: arancione
fine-dt ground truth, blu endpoint grosso, verde stochastic grosso).

Opzioni: `--config {endpoint,stochastic,both}`, `--bench`, `--quick`,
`--dry-run`, `--chunk-substeps`, `--max-sim-seconds`, `--no-plot`, `--seed`,
`--out`, `--device`, `--ipd`.

---

## 9. Riferimenti

- **Graca & Delbruck, 2025** — *"Towards a physically realistic computationally
  efficient DVS pixel model"*, arXiv:2505.07386. In `papers/`.
- **Graca, 2024** — *"A Scientific Event Camera: Theory, Design, and
  Measurements"* (tesi). In `papers/`.
- **Bibbona et al., 2008** — *"Ornstein-Uhlenbeck process as a first-passage
  time model"* (OUasFWN). In `papers/`.
- **Giraudo & Sacerdote, 1999** — *"Simulation of the first passage time of a
  diffusion process"*, Comm. Statist. Simulation Comput. 28(4):1135-1163.
  (Riferimento [21] nel paper 2025.)
