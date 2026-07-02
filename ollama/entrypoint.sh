#!/bin/sh
set -e

EMBED_MODEL="${OLLAMA_EMBED_MODEL:-nomic-embed-text}"
CHAT_MODEL="${OLLAMA_CHAT_MODEL:-llama3.2:1b}"

/bin/ollama serve &
SERVE_PID=$!

echo "Waiting for Ollama..."
until /bin/ollama list >/dev/null 2>&1; do
  sleep 1
done

echo "Pulling embed model: ${EMBED_MODEL}"
/bin/ollama pull "${EMBED_MODEL}"

echo "Pulling chat model: ${CHAT_MODEL}"
/bin/ollama pull "${CHAT_MODEL}"

echo "Ollama ready with ${EMBED_MODEL} and ${CHAT_MODEL}"
wait "${SERVE_PID}"
