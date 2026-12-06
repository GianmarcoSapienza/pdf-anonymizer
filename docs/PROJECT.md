Prendi in considerazione questo piano di lavoro

**Problem Formulation: Privacy-Preserving Document De-identification on CPU**
L'adozione di Large Language Models (LLM) tramite API di terze parti in ambito aziendale è spesso ostacolata dai vincoli del GDPR (Regolamento UE 2016/679), che limita il trasferimento di *Personally Identifiable Information* (PII) verso infrastrutture esterne. Questo esperimento valuta una pipeline locale di **text de-identification** applicata a documenti PDF non strutturati, progettata per funzionare interamente su CPU senza condivisione di dati con servizi terzi.
Seguendo la tassonomia standard della letteratura sulla *text anonymization*, il sistema distingue tra **direct identifiers** (entità che identificano univocamente un individuo, come nomi completi, IBAN, codici fiscali/BSN, indirizzi email, numeri di telefono) e **quasi-identifiers** (attributi come date di nascita, indirizzi generici o organizzazioni che, combinati, aumentano il rischio di re-identificazione).   
**Ipotesi sperimentale:** Un'architettura ibrida che combina regole deterministiche con validazione algoritmica (espressioni regolari e checksum, es. algoritmo Modulo 97 per IBAN) e un modello neurale zero-shot leggero basato su encoder bidirezionale (GLiNER) raggiunge un compromesso superiore tra *Recall* e latenza su CPU rispetto a una baseline puramente basata su NER tradizionale (spaCy).   
**Metriche di valutazione:** In ambito compliance, un falso negativo (PII non oscurata) rappresenta un potenziale *data breach*, mentre un falso positivo comporta solo una lieve perdita di utilità semantica del testo. Pertanto, la valutazione privilegia la **Entity-Level Recall** e l'**F2-score** (che pesa la Recall il doppio rispetto alla Precision), affiancate dalla latenza media per pagina (secondi/pagina su CPU):

$$
F_2 = \frac{5 \cdot \text{Precision} \cdot \text{Recall}}{4 \cdot \text{Precision} + \text{Recall}}
$$

## 2. Architettura e componenti per il prototipo

Per un prototipo minimale ma credibile (MVP) bastano quattro componenti open-source. Tutti girano in locale su CPU.

| **Componente** | **Libreria consigliata** | **Ruolo nella pipeline** |
| --- | --- | --- |
| **Parsing PDF** | **PyMuPDF** (`pymupdf` / `fitz`) | Libreria Python scritta in C, estremamente veloce. Estrae il testo grezzo e le coordinate spaziali (`bounding boxes`) dei caratteri nei PDF nativi digitali. Permette anche la *redaction* reale (cancella i byte del testo sottostante nel PDF, non mette solo un rettangolo nero sopra). |
| **OCR (Fallback)** | **RapidOCR** (`rapidocr-onnxruntime`) o **Tesseract** | Entra in azione solo quando PyMuPDF rileva una pagina senza strato testuale (scansioni o foto). RapidOCR usa ONNX ed è più leggero e veloce da installare su CPU rispetto a EasyOCR o Tesseract. |
| **Orchestratore PII** | **Microsoft Presidio** (`presidio-analyzer`, `presidio-anonymizer`) | Gestisce il registro dei riconoscitori (regex + validatori checksum per IBAN, carte di credito, email, telefoni), unisce gli span sovrapposti, gestisce le soglie di confidenza e applica il mascheramento (`<PERSON>`, `<IBAN_CODE>`). |
| **Modello NER locale** | **GLiNER** (`urchade/gliner_multi_pii-v1`) | Modello Transformer leggero pensato per NER zero-shot, già fine-tuned su PII multilingua (licenza Apache 2.0). Presidio supporta GLiNER nativamente tramite `GLiNERRecognizer` e accetta anche runtime ONNX per velocità extra su CPU. |

## 3. Dataset per test e benchmark

I dataset NLP accademici sono in formato testuale (JSON/Parquet), non in PDF. Per un esperimento completo conviene combinare un benchmark testuale pubblico (per misurare le performance del modello) con un mini-set sintetico di PDF (per testare l'estrazione e l'OCR).

| **Dataset** | **Lingue** | **Contenuto e vantaggio** | **Uso consigliato** |
| --- | --- | --- | --- |
| **ai4privacy (`pii-masking-300k`)** | Inglese, Italiano, Olandese, Francese, Tedesco, Spagnolo | Centinaia di migliaia di testi sintetici (email, ticket, documenti finanziari/legali) con annotazioni puntuali di IBAN, indirizzi, telefoni, nomi e codici fiscali. Disponibile su Hugging Face. | **Benchmark principale:** inizia filtrando 500-1000 campioni in inglese (`en`), poi riusa lo stesso codice di valutazione su italiano (`it`) e olandese (`nl`). |
| **TAB (Text Anonymization Benchmark)** | Inglese | 1.268 sentenze reali della Corte Europea dei Diritti dell'Uomo (Pilán et al., 2022). Annota esplicitamente direct identifiers vs quasi-identifiers. | **Credibilità accademica:** ottimo per testare testi reali, lunghi e complessi (non sintetici) e citarlo nel portfolio. |
| **Synthetic PDF Set (Faker + ReportLab)** | Qualsiasi | 20-30 fatture e contratti PDF generati da te in Python usando `faker` (che genera nomi, IBAN, indirizzi e telefoni verosimili per locale `en_US`, `it_IT`, `nl_NL`). | **Test end-to-end:** serve a verificare che PyMuPDF + OCR non spezzino gli IBAN su due righe o non perdano entità dentro le tabelle. |

## 4. L'esperimento da zero: workflow e codice prototipo

### Fase 1: Setup dell'ambiente

Crea un ambiente virtuale Python (3.11 o 3.12) e installa i pacchetti minimi per il prototipo in inglese:

Bash

```
python -m venv venv
source venv/bin/activate

pip install pymupdf presidio-anonymizer "presidio-analyzer[gliner]" spacy
python -m spacy download en_core_web_sm
```

### Fase 2: Prototipo minimale (PDF -> Testo -> Anonimizzazione Ibrida)

Questo script estrae il testo da un PDF usando PyMuPDF, combina i validatori deterministici di Presidio (IBAN, email, numeri di telefono) con GLiNER per le entità contestuali (nomi, indirizzi, organizzazioni), e restituisce il testo anonimizzato.


### Fase 3: Protocollo sperimentale (come un task universitario)

1. **Definisci una Baseline:** Esegui Presidio *solo* con `SpacyRecognizer` (`en_core_web_sm` o `en_core_web_lg`) su 500 esempi inglesi di `ai4privacy/pii-masking-300k`. Registra Precision, Recall, $F_1$, $F_2$ e tempo medio per documento.
2. **Testa il modello ibrido:** Sostituisci spaCy con `GLiNERRecognizer` mantenendo le regex di Presidio. Confronta i numeri sullo stesso split.
3. **Analisi degli errori (Error Analysis):** Guarda i falsi negativi. Scoprirai subito due cose pratiche:
    - **Chunking:** GLiNER ha un limite di token per finestra (~384-512 token). Su PDF lunghi, il testo va diviso in blocchi con sovrapposizione (`chunk_overlap`), altrimenti le entità a fine pagina vengono tagliate.
    - **Formati locali:** I codici nazionali (es. BSN olandese a 9 cifre con test *11-proef*, Codice Fiscale italiano a 16 caratteri alfanumerici) sono molto più affidabili se aggiunti come `PatternRecognizer` personalizzati con validazione matematica, invece di affidarsi solo al NER.
    
Just for you: Le fasi spiegate semplici

Fase 2: il prototipo. Si costruisce la "macchina": un PDF entra e ne esce il testo con i dati personali nascosti. Dentro ci sono quattro pezzi in fila, che sono la tabella dell'architettura:

PyMuPDF legge il testo dal PDF.
RapidOCR interviene solo se la pagina è una foto o una scansione, cioè se non c'è testo da leggere.
Le regole di Presidio trovano i dati con un formato fisso (IBAN, email, telefoni) e ne verificano la correttezza matematica. Per esempio controllano che l'IBAN superi il checksum Modulo 97.
GLiNER trova quello che non ha un formato fisso (nomi, indirizzi, aziende), capendolo dal contesto.

Alla fine Presidio mette insieme i risultati e sostituisce i dati trovati con <PERSON>, <IBAN_CODE> e così via.

Perché ibrido: le regole sono infallibili sui formati ma non capiscono "Mario Rossi"; GLiNER capisce i nomi ma può sbagliare un IBAN. Insieme si coprono a vicenda.

Fase 3: l'esperimento. Qui dimostri che il sistema ibrido funziona meglio dell'alternativa classica.

Baseline: fai girare Presidio con spaCy, il NER tradizionale, su 500 testi inglesi di ai4privacy. Misuri Recall, Precision, F1, F2 e i secondi per documento.
Sistema ibrido: stessi 500 testi, ma con GLiNER al posto di spaCy. Confronti i numeri.
Analisi degli errori: guardi cosa è sfuggito (i falsi negativi). Già sai cosa troverai:
Chunking: GLiNER legge al massimo circa 400–500 token alla volta, cioè grosso modo una pagina. Un testo lungo va tagliato in pezzi che si sovrappongono un po', altrimenti un nome a cavallo tra due pezzi si perde.
Codici nazionali: BSN olandese e Codice Fiscale hanno regole matematiche precise, quindi conviene trovarli con regole dedicate invece di sperare che il modello li riconosca.

Perché: senza un confronto misurato hai solo "un programma che funziona". Con il confronto hai un risultato dimostrato, che è ciò che rende il progetto credibile.

4. **Espansione multilingua:** Una volta stabilizzata la pipeline inglese, attiva `urchade/gliner_multi_pii-v1` su italiano e inglese aggiungendo i `PatternRecognizer` nazionali specifici (BSN, Codice Fiscale, Partita IVA, numeri di telefono locali).

## 5. Il mondo reale: B2B, GDPR, API e business model ==> da spiegare, molto di questo ancora non so bene cosa sia. Ma a tempo debito. Questa era una idea di business model, ma sarà open source, e l'API si potrà usare in modo gratuito (tanto per progetti cosi piccoli non mi aspetto troppo traffico)

Capire come ragionano le PMI europee fa la differenza tra un esercizio accademico e un servizio vendibile.

**Il vero problema delle aziende oggi**

Le aziende piccole e medie (studi legali, commercialisti, agenzie HR, consulenti) usano già ChatGPT, Claude o Copilot, ma si trovano bloccate su due fronti:

- **Shadow AI:** i dipendenti incollano contratti o CV con dati sensibili nei chatbot violando il GDPR.
- **Automazione bloccata:** vogliono usare le API di OpenAI o Microsoft Azure per estrarre dati da fatture, contratti o email, ma il loro consulente privacy (DPO) blocca il progetto perché i PDF contengono PII.

**Perché l'idea dell'API (e del container) è giusta**

Hai colto un punto cruciale: **un'azienda attenta al GDPR non carica volentieri un PDF riservato su un sito web sconosciuto.** Dal punto di vista legale, nel momento in cui i dati passano sul tuo server, tu diventi un *Responsabile del Trattamento* (*Data Processor*) e l'azienda deve firmare con te un *Data Processing Agreement* (DPA). Per superare questo blocco di fiducia nel B2B esistono due strade complementari:

1. **API Stateless in Europa (Zero Data Retention):** Esporre una REST API con FastAPI ospitata su server europei (es. Hetzner in Germania/Finlandia o provider olandesi), elaborare il PDF esclusivamente in memoria RAM, restituire il risultato e non salvare mai file né log contenenti testo.
2. **Self-Hosted Docker Container (On-Premise):** Impacchettare la tua API in un'immagine Docker che il cliente installa sul proprio server o cloud privato. I dati non escono mai dall'azienda. Questo trasforma la tua scelta di usare modelli leggeri su CPU (GLiNER + Presidio) in un enorme vantaggio commerciale, perché il cliente non deve pagare GPU costose. ==> Interessante ma cosa significa?

**La feature singola che le aziende pagano davvero: Pseudonimizzazione Reversibile**

Un'anonimizzazione distruttiva (`"John Miller"` -> `"<PERSON>"`) va bene per statistiche, ma spesso rompe i flussi con gli LLM. Se un'azienda passa un contratto con 4 persone diverse e tutte diventano `<PERSON>`, l'LLM non capisce più chi deve pagare chi.

La soluzione B2B standard è la **pseudonimizzazione coerente con mappa locale**:

- Input: `"John Miller pays Anna De Vries"`
- Inviato all'LLM: `"[PERSON_1] pays [PERSON_2]"`
- Mappa mantenuta solo dal cliente: `{"[PERSON_1]": "John Miller", "[PERSON_2]": "Anna De Vries"}`
- Output dell'LLM ricostruito in locale con i nomi originali.

**Pricing: Pay-as-you-go vs Abbonamento**

Il **pay-as-you-go** (es. tariffazione a pagina processata, tipicamente tra 0,01 e 0,05 EUR/pagina per API di document processing, o pacchetti di crediti prepagati senza scadenza) è ideale all'inizio perché elimina la barriera d'ingresso: un'azienda o uno sviluppatore può testare 100 pagine con pochi euro senza vincoli. In una seconda fase, per le PMI che hanno bisogno di prevedibilità a bilancio, conviene affiancare un abbonamento mensile fisso per il container Docker self-hosted.