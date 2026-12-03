#!/usr/bin/env bash
# Rantai otomatis setelah training QLoRA selesai.
#
#   ./scripts/b3_after_training.sh 3381126
#
# Menunggu PID training selesai, lalu menjalankan:
#   1. B2c  : base model di stack transformers 4-bit (kontrol sebanding)
#   2. B3   : base + adapter di stack yang sama
#   3. Evaluasi berpasangan
#   4. Audit perubahan jawaban
set -uo pipefail

cd "$(dirname "$0")/.."
ROOT="$(pwd)"
LOG="$ROOT/benchmarks/rag/b3_pipeline.log"
ADAPTER="$ROOT/benchmarks/rag/adapter"
PID="${1:-}"

log() { printf '[%s] %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$*" | tee -a "$LOG"; }

log "pipeline mulai, menunggu training PID=${PID:-tidak ada}"
if [ -n "$PID" ]; then
  while kill -0 "$PID" 2>/dev/null; do sleep 60; done
  log "training PID $PID selesai"
fi

# Tunggu proses training lain (jika PID tidak diberikan atau PID induk beda).
while pgrep -f "benchmarks.rag.train_qlora" >/dev/null 2>&1; do
  log "masih ada proses train_qlora, menunggu 60 detik"
  sleep 60
done

if [ ! -f "$ADAPTER/adapter_config.json" ]; then
  latest="$(ls -d "$ADAPTER"/checkpoint-* 2>/dev/null | sort -V | tail -1 || true)"
  if [ -n "$latest" ] && [ -f "$latest/adapter_config.json" ]; then
    log "adapter final tidak ada, memakai checkpoint terakhir: $latest"
    ADAPTER="$latest"
  else
    log "GAGAL: tidak ada adapter maupun checkpoint di $ADAPTER"
    exit 1
  fi
fi
log "adapter: $ADAPTER"

if [ -f "$ADAPTER/train_summary.json" ]; then
  log "train_summary: $(cat "$ADAPTER/train_summary.json" | tr -d '\n')"
fi

log "generate B2c (base, 4-bit) - mulai"
.venv-train/bin/python -m benchmarks.rag.generate_peft \
  --output benchmarks/rag/answers_b2c.jsonl --resume >>"$LOG" 2>&1
rc=$?
log "generate B2c selesai rc=$rc"
[ $rc -ne 0 ] && exit $rc

log "generate B3 (adapter) - mulai"
.venv-train/bin/python -m benchmarks.rag.generate_peft \
  --adapter "$ADAPTER" \
  --output benchmarks/rag/answers_b3.jsonl --resume >>"$LOG" 2>&1
rc=$?
log "generate B3 selesai rc=$rc"
[ $rc -ne 0 ] && exit $rc

log "evaluasi B3 vs B2c - mulai"
.venv/bin/python -m benchmarks.rag.evaluate \
  --answers benchmarks/rag/answers_b3.jsonl \
  --compare benchmarks/rag/answers_b2c.jsonl \
  --output benchmarks/rag/eval_b3_vs_b2c.json >>"$LOG" 2>&1
log "evaluasi selesai rc=$?"

log "audit perubahan - mulai"
.venv/bin/python -m benchmarks.rag.audit \
  --answers benchmarks/rag/answers_b3.jsonl \
  --compare benchmarks/rag/answers_b2c.jsonl \
  --output benchmarks/rag/audit_b3_vs_b2c.json >>"$LOG" 2>&1
log "audit selesai rc=$?"

log "pipeline selesai"
