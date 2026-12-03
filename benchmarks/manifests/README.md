# Manifest artefak

Manifest mengikat artefak eksperimen ke checksum dan jumlah record. Notebook
tidak membaca path default; loader memeriksa manifest sebelum memakai file.

## Berkas

| Manifest | Isi |
|---|---|
| `frozen-v0.2.json` | query v0.2, hasil core/extended, request polos, audit klaim |
| `frozen-v0.3.json` | query v0.3 dan salinan kanonis hasil retrieval |
| `generation-frozen.json` | request, konfigurasi, jawaban G1-G4, diagnostik, ringkasan training |
| `local-corpus-and-adapter.json` | kartu, edge, train, dan adapter lokal yang tidak dilacak git |

## Perintah

```bash
make manifest-build
make manifest-verify
python -m benchmarks.manifest verify --manifest benchmarks/manifests/frozen-v0.2.json --strict
```

Run generation baru punya manifest sendiri di
`benchmarks/rag/runs/<run_id>/manifest.json` dan tidak boleh menimpa manifest
beku. `python -m benchmarks.validate --suite all` memeriksa manifest, kontrak
kondisi, kohort, retrieval, filter, metrik, dan klaim dokumen.

## Aturan

- Jangan menimpa artefak beku.
- Jangan memakai `requests_v0.3.jsonl` untuk G1/G2; berkas itu berisi penanda.
- Jangan mencampur hasil `benchmarks/results/v0.3.json` (140 query) dengan
  request generation 94 query tanpa menyebut perbedaannya.
- Jika checksum berbeda, perbaiki manifest hanya setelah memastikan file bukan
  hasil yang salah tulis.
