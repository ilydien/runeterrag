# Manifest artefak

Manifest mengikat artefak eksperimen ke checksum dan jumlah record.

## Berkas

| Manifest | Isi |
|---|---|
| `frozen-v0.2.json` | query v0.2, hasil core/extended |
| `frozen-v0.3.json` | query v0.3 dan salinan kanonis hasil retrieval |
| `local-corpus-and-adapter.json` | kartu, edge, train, dan adapter lokal yang tidak dilacak git |

Generation G1–G4 sudah dihapus; tidak ada manifest generation lagi.

## Perintah

```bash
make manifest-build
make manifest-verify
python -m benchmarks.manifest verify --manifest benchmarks/manifests/frozen-v0.2.json --strict
```

`python -m benchmarks.validate --suite all` memeriksa manifest, loader, dan
artefak retrieval.

## Aturan

- Jangan menimpa artefak beku.
- Jika checksum berbeda, perbaiki manifest hanya setelah memastikan file bukan
  hasil yang salah tulis.
