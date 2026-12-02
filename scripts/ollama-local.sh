#!/usr/bin/env bash
# Jalankan Ollama dari direktori pengguna, tanpa root dan tanpa systemd.
#
# Pasang sekali:
#   mkdir -p ~/opt/ollama && cd ~/opt/ollama
#   curl -fL -o ollama.tar.zst \
#     https://github.com/ollama/ollama/releases/latest/download/ollama-linux-amd64.tar.zst
#   tar --zstd -xf ollama.tar.zst && rm ollama.tar.zst
#
# Pakai:
#   ./scripts/ollama-local.sh start
#   ./scripts/ollama-local.sh pull qwen2.5:3b-instruct
#   ./scripts/ollama-local.sh status
set -euo pipefail

OLLAMA_HOME="${OLLAMA_HOME:-$HOME/opt/ollama}"
OLLAMA_MODELS="${OLLAMA_MODELS:-$HOME/opt/ollama-models}"
OLLAMA_ADDR="${OLLAMA_ADDR:-127.0.0.1:11434}"

export OLLAMA_MODELS
export OLLAMA_HOST="$OLLAMA_ADDR"
export LD_LIBRARY_PATH="$OLLAMA_HOME/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

BIN="$OLLAMA_HOME/bin/ollama"

if [ ! -x "$BIN" ]; then
  echo "ollama tidak ditemukan di $BIN" >&2
  exit 1
fi

case "${1:-status}" in
  start)
    if curl -sf "http://$OLLAMA_ADDR/api/version" >/dev/null 2>&1; then
      echo "sudah berjalan di http://$OLLAMA_ADDR"
      exit 0
    fi
    mkdir -p "$OLLAMA_HOME"
    nohup "$BIN" serve >"$OLLAMA_HOME/serve.log" 2>&1 &
    for _ in $(seq 1 30); do
      if curl -sf "http://$OLLAMA_ADDR/api/version" >/dev/null 2>&1; then
        echo "berjalan di http://$OLLAMA_ADDR"
        exit 0
      fi
      sleep 1
    done
    echo "gagal start, cek $OLLAMA_HOME/serve.log" >&2
    exit 1
    ;;
  pull)
    shift
    "$BIN" pull "$@"
    ;;
  status)
    curl -s "http://$OLLAMA_ADDR/api/version" || echo "belum berjalan"
    echo
    "$BIN" list
    ;;
  stop)
    pkill -f "$BIN serve" && echo "dihentikan" || echo "tidak berjalan"
    ;;
  *)
    echo "pemakaian: $0 {start|pull|status|stop}" >&2
    exit 2
    ;;
esac
