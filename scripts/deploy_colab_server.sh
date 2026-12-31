#!/usr/bin/env bash
# Deploy the shared Qwen server to a Colab GPU with the Colab CLI, wait until the model
# is loaded, smoke-test it through the public tunnel and print URL + token.
#
#   scripts/deploy_colab_server.sh          # re-run any time to redeploy (URL changes)
#   colab stop -s chartlens-server          # release the GPU when done
set -euo pipefail

SESSION=${SESSION:-chartlens-server}
GPU=${GPU:-T4}
PYTHON=${PYTHON:-python3}
STATE=${XDG_CONFIG_HOME:-$HOME/.config}/chartlens
cd "$(dirname "$0")/.."

mkdir -p "$STATE"
[ -s "$STATE/token" ] || "$PYTHON" -c "import secrets; print(secrets.token_urlsafe(16))" > "$STATE/token"
chmod 600 "$STATE/token"
TOKEN=$(cat "$STATE/token")

if ! colab sessions 2>/dev/null | grep -q "$SESSION"; then
  echo ">> Creating $GPU session $SESSION"
  colab new -s "$SESSION" --gpu "$GPU"
fi

echo ">> Uploading code"
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
tar czf "$TMP/chartlens.tar.gz" --exclude=__pycache__ --exclude='*.egg-info' \
  pyproject.toml README.md configs notebooks src tests data/README.md data/example_questions.jsonl
printf '%s\n' "$TOKEN" > "$TMP/chartlens.env"
colab upload -s "$SESSION" "$TMP/chartlens.tar.gz" /content/chartlens.tar.gz
colab upload -s "$SESSION" "$TMP/chartlens.env" /content/chartlens.env

echo ">> Installing, starting server and tunnel"
OUT=$(colab exec -s "$SESSION" --timeout 0 -f scripts/colab_server_start.py | tee >(cat >&2))
URL=$(grep -o 'URL=https://[^[:space:]]*' <<<"$OUT" | tail -1 | cut -d= -f2)
[ -n "$URL" ] || { echo "No tunnel URL found"; exit 1; }
printf '%s\n' "$URL" > "$STATE/server_url"

echo ">> Waiting for the model to load at $URL (first run downloads ~7.5 GB)"
for _ in $(seq 1 120); do
  if curl -sf -H "Authorization: Bearer $TOKEN" "$URL/health"; then echo; break; fi
  sleep 10
done
curl -sf -H "Authorization: Bearer $TOKEN" "$URL/health" > /dev/null || {
  echo "Server not healthy; last log lines:"
  echo 'print(open("/content/server.log").read()[-3000:])' | colab exec -s "$SESSION" --timeout 0
  exit 1
}

echo ">> Smoke test through the tunnel"
CHARTLENS_URL=$URL CHARTLENS_TOKEN=$TOKEN PYTHONPATH=src "$PYTHON" -m chartlens.smoke

cat <<MSG

Server is up. Clients run (keep the token private):
  export CHARTLENS_URL=$URL
  export CHARTLENS_TOKEN=$TOKEN
Saved to $STATE/{token,server_url}. Stop with: colab stop -s $SESSION
MSG
