#!/usr/bin/env bash
# Controlled generation benchmark for one router preset.
# Usage: bash benchmark/gen-ab.sh <label> [reps] [model]
set -uo pipefail
HOST=http://localhost:8089
LABEL="${1:-gen}"
REPS="${2:-3}"
MODEL="${3:-qwen4-35b-a3b-q4k}"
TS=$(date +%Y%m%d-%H%M%S)
OUT="/opt/llama16/benchmark/gen-${LABEL}-${TS}"
mkdir -p "$OUT"

python3 - "$MODEL" > "$OUT/request.json" <<'PY'
import json,sys
prompt = (
    "Write a detailed technical explanation of at least 500 words about how a hybrid "
    "Gated DeltaNet and sparse-attention transformer can keep a one-million-token context "
    "affordable on a single GPU. Cover these topics in order: how a recurrent state differs "
    "from a KV cache, why block selection limits attention cost, what memory bandwidth does "
    "to token generation, and why mixture-of-experts weights can live in host RAM while the "
    "hot layers stay on the device. Do not use bullet points or headings. Keep writing in "
    "continuous prose until you have written at least 500 words."
)
json.dump({"model": sys.argv[1],
           "messages": [{"role":"user","content":prompt}],
           "max_tokens": 900, "temperature": 1.0, "top_p": 0.95,
           "top_k": 20, "min_p": 0.0, "presence_penalty": 0.0,
           "reasoning_effort": "low"}, sys.stdout)
PY

echo "=== preflight label=$LABEL reps=$REPS model=$MODEL ===" | tee "$OUT/progress.log"
docker inspect -f '{{.Config.Image}}' llama16-router | tee "$OUT/image.txt"
nvidia-smi --query-gpu=memory.used --format=csv,noheader -lms 500 > "$OUT/vram.csv" 2>/dev/null &
SAMPLER=$!

for i in $(seq 0 "$REPS"); do
  tag=$([[ "$i" -eq 0 ]] && echo warmup || echo "run-$i")
  echo "=== $tag $(date +%H:%M:%S) ===" | tee -a "$OUT/progress.log"
  curl -s --max-time 900 -o "$OUT/resp-$tag.json" -w "HTTP %{http_code} in %{time_total}s\n" \
    "$HOST/v1/chat/completions" -H 'Content-Type: application/json' -d @"$OUT/request.json" \
    | tee -a "$OUT/progress.log"
  python3 - "$tag" "$OUT" <<'PY'
import json,sys
tag, out = sys.argv[1], sys.argv[2]
raw=open(f"{out}/resp-{tag}.json").read()
if not raw.strip(): print(f"{tag} EMPTY"); raise SystemExit
d=json.loads(raw)
if "error" in d: print(f"{tag} ERROR {d['error']}"); raise SystemExit
t=d.get("timings",{}); c=d["choices"][0]
print(f"{tag} gen={round(t.get('predicted_per_second',0),2)} predicted_n={t.get('predicted_n')} "
      f"prompt_n={t.get('prompt_n')} finish={c.get('finish_reason')}")
PY
done

kill $SAMPLER 2>/dev/null || true
echo "=== summary (measured runs only) ===" | tee -a "$OUT/progress.log"
python3 - "$OUT" <<'PY'
import json,sys,glob,statistics,re
out=sys.argv[1]
g=[]; n=[]
for f in sorted(glob.glob(f"{out}/resp-run-*.json")):
    d=json.load(open(f)); t=d.get("timings",{})
    g.append(t.get("predicted_per_second",0)); n.append(t.get("predicted_n",0))
if g: print(f"median gen={statistics.median(g):.2f} tok/s  predicted_n={n}  all={[round(x,2) for x in g]}")
v=[int(m.group(1)) for l in open(f"{out}/vram.csv") if (m:=re.search(r"(\d+)",l))]
if v: print(f"VRAM peak={max(v)} MiB")
PY
echo "OUT=$OUT"
echo DONE
