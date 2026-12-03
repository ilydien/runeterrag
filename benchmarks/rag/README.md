# Generasi jawaban (B1/B2/B3)

Tahap ini memisahkan **retrieval** dari **generasi**. Retrieval tetap di mesin
ini (Neo4j + Qdrant). Generasi bisa dijalankan di endpoint OpenAI-compatible
mana pun, termasuk Ollama, llama.cpp, vLLM, atau API hosted.

Alasannya metodologis: jawaban menjadi artefak yang dibekukan dan bisa
diperiksa ulang, bukan kotak hitam yang berubah setiap kali dijalankan.

```text
benchmarks/rag/
├─ export_requests.py   # hasil retrieval -> requests.jsonl
├─ generate.py          # requests.jsonl -> answers.jsonl
├─ evaluate.py          # answers.jsonl -> metrik + uji berpasangan
└─ requests_v0.2.jsonl
```

## Alur

```bash
make rag-export                       # 94 request, termasuk 10 out-of-scope
make rag-generate LLM_BASE_URL=http://localhost:11434/v1 LLM_MODEL=qwen2.5:3b-instruct
make rag-evaluate
```

Atau langsung:

```bash
python -m benchmarks.rag.export_requests \
  --results benchmarks/baselines/v0.2/results_extended.json \
  --queries benchmarks/queries_v0.2.jsonl \
  --mode intent_aware \
  --output benchmarks/rag/requests_v0.2.jsonl
```

## Menjalankan model lokal

Ollama di host, container API menjangkau lewat `host.docker.internal`:

```bash
OLLAMA_MODELS=~/opt/ollama-models ~/opt/ollama/bin/ollama serve
```

```bash
~/opt/ollama/bin/ollama pull qwen2.5:3b-instruct
```

Cek endpoint:

```bash
curl -s http://localhost:11434/v1/models
```

Hasil B2 (base model, tanpa fine-tuning):

```bash
python -m benchmarks.rag.generate \
  --requests benchmarks/rag/requests_v0.2.jsonl \
  --base-url http://localhost:11434/v1 \
  --model qwen2.5:3b-instruct \
  --temperature 0.0 \
  --output benchmarks/rag/answers_b2.jsonl
```

## Kontrak kondisi generation

Empat kondisi memakai daftar `context_codes` yang sama:

| Kondisi | Konteks | Adapter |
|---|---|---|
| G1 | polos | tidak |
| G2 | polos | ya |
| G3 | berpenanda | tidak |
| G4 | berpenanda | ya |

Request per kondisi dibangun oleh:

```bash
python -m benchmarks.rag.conditions --build --run-dir benchmarks/rag/runs/gen-2x2-v1
python -m benchmarks.rag.conditions --dry-run --run-dir benchmarks/rag/runs/gen-2x2-v1
python -m benchmarks.rag.conditions --finalize --run-dir benchmarks/rag/runs/gen-2x2-v1
```

`--finalize` mendaftarkan empat file jawaban ke manifest run dan menandai
status `complete`. Jangan menandai selesai bila salah satu kondisi belum
mencapai 94 jawaban.

Jalur `generate_peft.py` menerima `--condition`, `--run-id`, dan
`--request-manifest`. Jangan memakai `requests_v0.3.jsonl` untuk semua kondisi:
berkas itu sudah berisi penanda dan hanya cocok untuk G3/G4.

## Format

`requests.jsonl`:

```json
{"request_id":"Q031","query":"level 2 dari Garen","category":"associated_relation",
 "split":"development","answerable":true,"required_evidence":[{"card_code":"01DE012","role":"seed"}],
 "context_codes":["01DE012T1","01DE012"],"cards":[{...}]}
```

`answers.jsonl`:

```json
{"query_id":"Q031","answer":"...","context_codes":["01DE012T1"],
 "model":"qwen2.5:3b-instruct","temperature":0.0,"max_tokens":512,
 "prompt_version":"v2","latency_ms":812.0,"usage":{...}}
```

Metadata itu yang membuat perbandingan B2 vs B3 bisa dipertanggungjawabkan:
model, kuantisasi, prompt, dan decoding ikut tercatat.

Prompt punya versi (`src/generation/prompt.py`). v1 tidak menjelaskan bahwa
konteks adalah hasil retrieval, dan model 3B menolak hampir semua pertanyaan
dengan "Bukti tidak cukup". v2 menyatakan konteks sebagai hasil retrieval dan
meminta daftar kartu secara eksplisit. Jangan ganti prompt di tengah
perbandingan B2/B3.

## Yang diukur

| Metrik | Arti |
|---|---|
| `grounded_rate` | proporsi sitasi yang memang ada di konteks |
| `hallucinated_answers` | jumlah jawaban yang menyitir kartu di luar konteks |
| `invalid_citations` | sitasi ke cardCode yang tidak ada di korpus |
| `evidence_cited_recall` | proporsi bukti wajib yang benar-benar dikutip |
| `refusal_rate` / `refusal_accuracy` | perilaku menolak, diuji pada 10 query out-of-scope |
| `label_precision` | proporsi kartu yang disitir yang benar-benar jawaban menurut label silver; jawaban tanpa sitasi dihitung nol |
| `label_recall` | proporsi label silver yang disitir |
| `variant_grounded_rate` | dari sitasi yang menyebut kartu, berapa yang varian tepatnya ada di konteks |
| `variant_mismatch` | menyitir varian yang tidak ada di konteks (mis. level 2 padahal konteks hanya versi dasar) |
| `unknown_entity` | menyitir nama yang sama sekali tidak ada di konteks |
| `latency_p50_ms` | waktu generasi per jawaban |

Tiga lapis grounding, sesuai audit:

| Lapis | Pertanyaan | Metrik |
|---|---|---|
| Entity grounding | apakah entitasnya disebut di konteks? | `entity_grounded_rate` |
| Variant grounding | apakah varian tepatnya didukung konteks? | `variant_grounded_rate`, `variant_mismatch` |
| Claim grounding | apakah isi klaimnya didukung evidence? | belum ada, butuh LLM judge |

`grounded_rate` adalah **proxy grounding kode**, bukan faithfulness penuh dan
bukan claim support. Klaim seperti "kartu ini memberi Barrier" tetap bisa
salah walau sitasinya valid. Untuk itu perlu RAGAS atau penilaian manusia.
Jangan menyebut `grounded_macro` sebagai prevalensi sitasi yang salah; angka
itu turun karena refusal tanpa sitasi, termasuk refusal yang benar.

## Membandingkan B2 dan B3

```bash
python -m benchmarks.rag.evaluate \
  --answers benchmarks/rag/answers_b3.jsonl \
  --compare benchmarks/rag/answers_b2.jsonl \
  --output benchmarks/rag/eval_b3_vs_b2.json
```

Yang keluar: selisih rata-rata, bootstrap CI 95% (10.000 resample), jumlah
menang/kalah/seri per query, dan sign test. Tidak memakai scipy.

Aturan main:

- Base model, kuantisasi, prompt, dan decoding identik antara B2 dan B3.
- Satu-satunya variabel adalah ada tidaknya adapter.
- Konfigurasi dibekukan di `development`, dievaluasi sekali di `evaluation`.
- Laporkan CI dan effect size, bukan hanya nilai p.

## Hasil B2 (Qwen2.5-3B-Instruct, tanpa fine-tuning)

94 query, prompt v2, temperature 0, max 512 token, GPU RTX 4050 6 GB.

| Metrik | Nilai |
|---|---:|
| error | 0 |
| `grounded_rate` (kode saja) | 0.668 |
| `entity_grounded_rate` (kode + nama) | 0.813 |
| `evidence_cited_recall` | 0.388 |
| jawaban tanpa sitasi | 31 |
| jawaban dengan entitas di luar konteks | 3 |
| refusal accuracy | 0.936 |
| latency p50 | 378 ms |

Per kategori (`entity_grounded` / `evCited` / `refusal_acc`):

```text
structured_filter    0.976 / 0.422 / 1.000
keyword              1.000 / 0.261 / 1.000
mixed                0.973 / 0.281 / 1.000
semantic_effect      0.975 / 0.073 / 1.000
cross_lingual        1.000 / 0.150 / 1.000
references           0.925 / 0.502 / 0.938
associated_relation  0.786 / 0.607 / 0.821
out_of_scope         0.000 / 0.000 / 1.000
```

Yang terlihat dari jawaban:

- **Format sitasi lemah.** 31 jawaban menjawab benar tetapi tanpa cardCode,
  jadi `grounded_rate` berbasis kode menghukumnya. `entity_grounded_rate`
  yang juga mencocokkan nama kartu lebih adil untuk model kecil.
- **Over-refusal pada level-up.** 6 query `level 2 dari X` dijawab
  "Bukti tidak cukup" padahal kartu ada di konteks. Konteks yang hanya berisi
  satu kartu tampaknya membuat model ragu.
- **Pengetahuan domain 3B lemah.** Tanpa konteks, model mengira LoR adalah
  MOBA. Dengan konteks hasil retrieval, jawaban menjadi terikat data.
- **Refusal out-of-scope bagus.** 10 dari 10 query meta ditolak.
- `evidence_cited_recall` rendah pada kategori berlabel banyak karena satu
  jawaban tidak mungkin menyitir 40 kartu sekaligus. Ini batas struktural,
  sama seperti `Recall@10`.

Angka ini adalah baseline B2, bukan hasil akhir. Perbandingan dengan B3
memakai prompt, model, dan decoding yang sama.

## Hasil B3 (QLoRA) dan perbandingan

94 query yang sama, prompt v2, temperature 0.

| Metrik | B2 (Ollama Q4_K_M) | B2c (NF4 base) | B3 (NF4 + LoRA) |
|---|---:|---:|---:|
| `grounded_rate` | 0.668 | 0.530 | **0.883** |
| `entity_grounded_rate` | 0.813 | 0.542 | **0.873** |
| `evidence_cited_recall` | 0.388 | 0.261 | **0.536** |
| `label_precision` | 0.530 | 0.433 | **0.753** |
| `refusal_accuracy` | 0.936 | 0.649 | **0.989** |
| jawaban tanpa sitasi | 31 | 44 | **11** |
| `variant_mismatch` | 1 | 0 | 0 |
| latency p50 | 378 ms | 410 ms | 3821 ms |

Uji berpasangan B3 vs B2c (94 query):

```text
grounded_rate         +0.353  CI95 [+0.255,+0.457]  W/L/T 35/1/58   p<0.0001
entity_grounded_rate  +0.332  CI95 [+0.233,+0.432]  W/L/T 34/9/51   p=0.0002
evidence_cited_recall +0.275  CI95 [+0.188,+0.366]  W/L/T 49/23/22  p=0.0029
label_precision       +0.320  CI95 [+0.228,+0.414]  n=84  W/L/T 35/4/45  p<0.0001
refusal_correct       +0.340  CI95 [+0.245,+0.436]  W/L/T 33/1/60   p<0.0001
```

`label_precision` per kategori:

| Kategori | B2 | B2c | B3 |
|---|---:|---:|---:|
| structured_filter | 0.929 | 0.774 | **1.000** |
| keyword | 0.333 | 0.833 | **1.000** |
| references | 0.625 | 0.724 | **0.969** |
| cross_lingual | 0.533 | 0.350 | **0.700** |
| associated_relation | 0.357 | 0.214 | **0.607** |
| semantic_effect | 0.533 | 0.193 | 0.567 |
| mixed | 0.416 | 0.025 | 0.440 |

### Yang benar-benar berubah, dan yang tidak

Fine-tuning memperbaiki dua hal dengan jelas: kesediaan menyitir cardCode dan
pemilihan kartu yang benar dari konteks. `label_precision` naik +0.320 dengan
CI yang tidak menyentuh nol.

Yang **tidak** berubah: `semantic_effect` dan `mixed` hampir datar dibanding B2
(0.533 -> 0.567 dan 0.416 -> 0.440). Masuk akal, karena relevansi semantik
ditentukan retriever, bukan generator. Klaim "fine-tuning membuat sistem lebih
paham makna" tidak didukung data ini.

### Empat catatan yang harus ikut dilaporkan

1. **Kuantisasi bukan variabel netral.** B2c (NF4) jauh lebih buruk daripada B2
   (Ollama Q4_K_M): `label_precision` 0.433 vs 0.530, refusal accuracy 0.649 vs
   0.936. Jadi klaim efek fine-tuning harus memakai B2c sebagai pembanding.
   Perbandingan B3 vs B2 hanya boleh disebut sebagai observasi lintas stack.

2. **Varian kartu masih tertukar.** Pada 20 query relasional yang punya target
   eksplisit, B3 menyitir kartu target yang tepat 13 kali, B2c 4 kali, B2 9 kali.
   Enam sisanya menyitir kartu dasar padahal jawabannya versi level 2 atau spell
   champion. Tidak ada metrik otomatis yang menangkap ini ketika kedua varian
   ada di konteks; hanya `label_precision` dan audit manual.

3. **Loss training 0.029 menandakan hafalan template.** Gaya jawaban B3 sangat
   dekat dengan template dataset. Kenaikan metrik sebagian berasal dari
   peniruan pola, bukan pemahaman baru. Itu sebabnya `label_precision` dan audit
   per kategori harus dibaca bersama `grounded_rate`, bukan menggantikannya.

4. **Latency tidak sebanding.** B3 3821 ms vs B2c 410 ms karena B2c sering
   menolak (jawaban pendek). Bandingkan latency hanya pada jawaban dengan
   panjang setara.

## B4: prompt v3 dengan penanda varian dari graph

Diagnostik lebih dulu, pada 10 query `level 2 dari X`, model B3:

| Kondisi | Target tepat |
|---|---:|
| baseline (konteks asli, target di depan) | 2/10 |
| konteks hanya kartu target | 6/10 |
| urutan konteks dibalik | 7/10 |
| penanda dari graph, urutan asli | 7/10 |
| penanda dari graph, urutan dibalik | 8/10 |
| penanda dari label gold, urutan asli (batas atas) | 9/10 |
| pertanyaan diminta jawab kode | 2/10 |

Bentuk 2x2 untuk memisahkan efek posisi dan efek penanda:

|  | urutan asli | urutan dibalik |
|---|---:|---:|
| tanpa penanda | 2/10 | 7/10 |
| penanda graph | 7/10 | 8/10 |

Yang bisa disimpulkan: kegagalannya bukan kapasitas model dan bukan rumusan
pertanyaan, tetapi **representasi konteks**. Kartu dasar dan level 2 sama-sama
bernama `Garen`, dan model cenderung memilih kemunculan terakhir.

Yang **tidak** bisa disimpulkan: bahwa penanda graph adalah penyebab tunggal.
Pada urutan terbalik, penanda hanya menambah satu kasus (7 -> 8). Artinya
sebagian besar perbaikan berasal dari posisi, dan penanda menutup sisa kecil.
Dengan n=10, ini bukti diagnostik, bukan bukti kausal.

Penanda diturunkan dari graph, bukan dari label: edge `LEVELS_INTO` dan
`CHAMPION_SPELL` yang kedua ujungnya ada di konteks. Sistem nyata bisa
menghasilkannya tanpa tahu jawaban.

### Desain faktorial

|  | prompt v2 | prompt v3 |
|---|---|---|
| base NF4 | B2c | **B4a** |
| NF4 + LoRA | B3 | **B4b** |

Label precision, dihitung pada 84 query berlabel (10 query out-of-scope
dilewati):

|  | v2 | v3 | selisih |
|---|---:|---:|---:|
| base | 0.433 | **0.681** | +0.248 (p<0.0001) |
| adapter | 0.753 | **0.858** | +0.105 (p=0.0215) |

Uji berpasangan (hanya query dengan nilai valid di kedua sisi):

```text
B3  vs B2c (efek adapter pada v2)      labelP +0.320  CI [+0.228,+0.414]  n=84  W/L/T 35/4/45
B4a vs B2c (efek prompt pada base)     labelP +0.248  CI [+0.158,+0.340]  n=84  W/L/T 22/0/62
B4b vs B3  (efek prompt pada adapter)  labelP +0.105  CI [+0.046,+0.177]  n=84  W/L/T 9/1/74
B4b vs B4a (efek adapter pada v3)      labelP +0.177  CI [+0.097,+0.261]  n=84  W/L/T 24/5/55
```

Selisih rata-rata dan selisih berpasangan harus sama. Kalau berbeda, berarti
ada query yang dipasangkan tanpa nilai valid; itu bug yang pernah terjadi dan
sudah diperbaiki di `_metric_vectors`.

Prompt dan adapter sebagian saling menggantikan: base mendapat +0.248 dari
prompt, adapter hanya +0.105. Keduanya memperbaiki kegagalan yang tumpang
tindih, jadi efeknya tidak aditif.

### Ketepatan target relasional

| Model | level-up | champion spell |
|---|---:|---:|
| B2 Ollama v2 | 9/14 | 3/14 |
| B2c NF4 v2 | 1/14 | 5/14 |
| B3 NF4+LoRA v2 | 3/14 | 14/14 |
| B4a NF4 v3 | **12/14** | **14/14** |
| B4b NF4+LoRA v3 | **12/14** | **14/14** |

Perbaikan representasi konteks mengangkat level-up dari 3/14 ke 12/14, jauh
lebih besar daripada efek fine-tuning pada prompt yang sama. Dua sisa
kegagalan B4b adalah satu penolakan dan satu kasus Anivia yang konteksnya
memuat tiga kartu bernama mirip.

Narasi yang aman: informasi struktural dari graph dapat dipakai untuk
memperkaya konteks generasi, dan pada pertanyaan level-up pendekatan ini
meningkatkan ketepatan target. Bukan klaim bahwa graph marker adalah
penyebab tunggal.

## Audit manual claim grounding

Sampel 25 jawaban B4b (3 per kategori + 2 kegagalan relasional yang diketahui),
dilabeli manual dengan lima kategori dan alasan per keputusan.

| Label | Jumlah | Porsi |
|---|---:|---:|
| supported | 17 | 68% |
| partially_supported | 5 | 20% |
| unsupported | 1 | 4% |
| contradicted | 2 | 8% |
| unverifiable | 0 | 0% |

Temuan utama: kegagalannya **bukan halusinasi entitas**, tetapi juga bukan
jawaban yang benar. Semua kartu yang disitir ada di konteks, namun sebagian
tidak memenuhi batasan pertanyaan. Sebut saja ini *context-supported entity
selection error*: entitasnya didukung konteks, pemilihannya salah.

Jadi ada tiga lapisan yang harus dibedakan:

1. **Retrieval precision**: apakah kandidat yang diambil relevan?
2. **Context precision**: apakah hanya evidence relevan yang diteruskan ke
   generator?
3. **Generation faithfulness dan constraint adherence**: apakah generator
   memakai evidence dengan benar dan menjaga batasan pertanyaan?

Audit ini menunjukkan interaksi ketiganya, bukan kegagalan salah satu saja.

Contoh paling jelas, `spell Bilgewater yang menarik 2 kartu`: model menyitir
enam kartu, hanya dua yang benar-benar menarik kartu. Empat sisanya memanggil
unit atau memberi damage. Model tidak mengarang kartu; ia terlalu percaya pada
konteks retrieval.

Dua kasus `contradicted` adalah relasional: `level 2 dari Anivia` dijawab
kartu dasar, dan `level 2 dari Braum` ditolak padahal buktinya ada.

Konsekuensi untuk arsitektur: kualitas jawaban dibatasi presisi retrieval.
Selama konteks memuat kandidat yang tidak lolos batasan, model akan
menyebutkannya. Ini argumen tambahan bahwa perbaikan harus menyentuh retrieval
atau penyaringan konteks, bukan hanya generator.

Batasan audit ini: 25 sampel, satu penilai, dan penilaian memakai teks kartu
serta edge graph, bukan uji buta antar-anotator. RAGAS tetap diperlukan untuk
cakupan yang lebih luas, tetapi setelah ada baseline grounding ini.

Berkas: `benchmarks/rag/claim_audit_b4b.jsonl`.
Alat: `python -m benchmarks.rag.claim_audit --report <berkas>`.

## Catatan Docker

Ollama di atas bind ke `127.0.0.1`, cukup untuk benchmark yang jalan di host.
Container API tidak bisa menjangkau loopback host. Kalau ingin `/query`
memakai LLM lokal, jalankan Ollama di alamat bridge:

```bash
OLLAMA_ADDR=0.0.0.0:11434 ./scripts/ollama-local.sh start
```

Lalu isi `.env` dengan `LLM_BASE_URL=http://host.docker.internal:11434/v1`.
Membuka ke `0.0.0.0` berarti model bisa diakses dari jaringan lokal, jadi
pastikan firewall menutup port 11434.

## B3: QLoRA

Prompt dibekukan di v2. B2 dan B3 memakai request, prompt, dan decoding yang
sama; satu-satunya perbedaan adalah adapter.

### Dataset

```bash
python -m benchmarks.rag.build_training_data --output benchmarks/rag/train.jsonl
```

Aturan anti-kebocoran yang diterapkan generator:

- query benchmark tidak dipakai ulang (dicek saat membangun),
- cardCode yang menjadi bukti pada split `evaluation` tidak muncul sebagai
  target maupun konteks (474 kartu dikecualikan),
- semua jawaban berasal dari field kartu atau edge graph, bukan dari output
  model lain.

Komposisi per family (4448 contoh):

```text
attribute        1200
effect           1200
keyword           800
filter_list       396
references        319
refusal           200
refusal_missing   191
level_up           73
champion_spell     69
```

Family relasional kecil karena entitas evaluation dikecualikan. Itu batasan
yang harus disebut: B3 hanya punya 142 contoh level-up dan champion spell.

### Training

Butuh venv terpisah karena torch tidak dipakai aplikasi:

```bash
uv venv .venv-train --python 3.11
uv pip install --python .venv-train/bin/python torch transformers peft accelerate bitsandbytes datasets
```

Uji cepat:

```bash
.venv-train/bin/python -m benchmarks.rag.train_qlora --smoke 20
```

Training penuh:

```bash
.venv-train/bin/python -m benchmarks.rag.train_qlora \
  --train benchmarks/rag/train.jsonl \
  --output-dir benchmarks/rag/adapter \
  --epochs 2
```

Konfigurasi default: 4-bit NF4, LoRA r=16 alpha=32, micro-batch 1,
gradient accumulation 8, gradient checkpointing, paged AdamW 8-bit, bf16,
seq 1536. `train_summary.json` menyimpan peak VRAM dan durasi.

### Serving yang sebanding

B2 ulang dan B3 dijalankan lewat stack yang sama (transformers 4-bit), supaya
kuantisasi tidak menjadi variabel pengganggu:

```bash
.venv-train/bin/python -m benchmarks.rag.generate_peft \
  --output benchmarks/rag/answers_b2c.jsonl

.venv-train/bin/python -m benchmarks.rag.generate_peft \
  --adapter benchmarks/rag/adapter \
  --output benchmarks/rag/answers_b3.jsonl
```

Bandingkan:

```bash
python -m benchmarks.rag.evaluate \
  --answers benchmarks/rag/answers_b3.jsonl \
  --compare benchmarks/rag/answers_b2c.jsonl \
  --output benchmarks/rag/eval_b3_vs_b2c.json
```

Jangan membandingkan B3 (NF4) dengan B2 Ollama (Q4_K_M) sebagai efek
fine-tuning. Itu dua variabel sekaligus.

## Rencana eksperimen generation

| Eksperimen | Model | Prompt | Tujuan |
|---|---|---|---|
| B1 | jawaban deterministik tanpa LLM | - | pembanding awal |
| B2 | Qwen2.5-3B-Instruct (Ollama Q4_K_M) | v2 | prompt engineering |
| B2c | Qwen2.5-3B-Instruct (transformers NF4) | v2 | kontrol sebanding untuk B3 |
| B3 | B2c + adapter QLoRA | v2 | kontribusi fine-tuning |
| B4 | Qwen2.5-3B-Instruct | v3 | perbaikan prompt, terpisah |

B2 dibekukan di `benchmarks/baselines/generation/b2/` beserta hash system prompt.
B3 hanya boleh dibandingkan dengan B2c, bukan dengan B2 Ollama, karena
kuantisasinya berbeda.

## Pengukuran training

Uji cepat 16 contoh, seq 1024: peak VRAM 4.88 GB, 1.5 detik per contoh pada
RTX 4050 6 GB. Dataset 4448 contoh dengan panjang rata-rata 613 token dan
maksimum 832 token. Satu epoch diperkirakan 1.5 sampai 2 jam.

Kalau VRAM mepet, turunkan `--max-seq-len` atau `--lora-r`. Jangan menaikkan
micro-batch sebelum mengukur ulang.

## Batasan saat ini

- Belum ada LLM judge, jadi kualitas jawaban belum diukur langsung.
- `entity_grounded_rate` mencocokkan nama kartu dengan regex. Nama yang muncul
  di dalam kutipan teks kartu ikut terhitung, jadi angkanya batas atas.
- Refusal dideteksi dengan penanda teks, bukan klasifikasi.
- 3B adalah batas VRAM 6 GB; model 7B tidak realistis di mesin ini.
- Family relasional hanya 142 contoh setelah holdout, jadi B3 mungkin kurang
  terlatih pada level-up dan champion spell. Itu harus dilaporkan, bukan
  ditutupi dengan menambah contoh dari split evaluation.
- Prompt v2 dipilih setelah melihat kegagalan v1 pada 3B. Itu berarti prompt
  sudah disentuh dengan melihat data, jadi jangan mengklaim prompt ini
  dipilih secara buta. Catat sebagai keputusan rekayasa, bukan hasil tuning
  pada evaluation split.
