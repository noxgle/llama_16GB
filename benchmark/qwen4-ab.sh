#!/usr/bin/env bash
# Qwen4 benchmark via router preset. Usage: bash benchmark/qwen4-ab.sh <label> [model] [units] [reps]
# UNITS controls prompt size (~120 chars/unit). Default 300 ~ 9K tokens.
set -uo pipefail
HOST=http://localhost:8089
LABEL="${1:-qwen4}"
MODEL="${2:-qwen4-35b-a3b-q4k}"
UNITS="${3:-300}"
REPS="${4:-3}"
TS=$(date +%Y%m%d-%H%M%S)
OUT="/opt/llama16/benchmark/qwen4-${LABEL}-${TS}"
mkdir -p "$OUT"

echo "=== preflight model=$MODEL units=$UNITS ===" | tee "$OUT/progress.log"
curl -sf "$HOST/health" | tee "$OUT/health-start.json" || exit 1
docker inspect -f '{{.Config.Image}}' llama16-router | tee "$OUT/image.txt"
echo "$MODEL" | tee "$OUT/model.txt"
nvidia-smi --query-gpu=memory.used --format=csv,noheader -lms 500 > "$OUT/vram.csv" 2>/dev/null &
SAMPLER=$!
free -m > "$OUT/ram-before.txt"

run_one() {
  local tag="$1" mode="$2" seed="${3:-0}" req="$OUT/req-$1.json"
  python3 - "$MODEL" "$mode" "$seed" "$UNITS" > "$req" <<'PY'
import json,sys
model, mode, seed, units = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
if mode == "long":
    unit = ("Record {s}-{i}: worker {i} published load telemetry value {v} through the shared bus; "
            "engineers reviewed the dashboard and recorded latency regression details. ").replace("{s}", str(seed))
    text = "".join(unit.format(i=i, v=(i*7919+seed) % 100000) for i in range(units))
    prompt = ("Read this reference text carefully. NEEDLE-CODE: ZEBRA-7781.\n\n" + text +
              "\n\nQuestion: in one sentence, what was the purpose of the dashboard reviews and what was the needle code?")
    max_tokens = 384
else:
    prompt = "Reply with OK"
    max_tokens = 96
json.dump({"model": model, "messages": [{"role":"user","content":prompt}],
           "max_tokens": max_tokens, "temperature": 1.0, "top_p": 0.95,
           "top_k": 20, "min_p": 0.0, "reasoning_effort": "low"}, sys.stdout)
print("chars=", len(prompt), file=sys.stderr)
PY
  echo "=== run $tag $(date +%H:%M:%S) ===" | tee -a "$OUT/progress.log"
  local t0 t1
  t0=$(date +%s)
  curl -s --max-time 5400 -o "$OUT/resp-$tag.json" -w "HTTP %{http_code} total=%{time_total}s\n" \
    "$HOST/v1/chat/completions" -H 'Content-Type: application/json' -d @"$req" \
    | tee -a "$OUT/progress.log"
  t1=$(date +%s)
  python3 - "$tag" "$((t1-t0))" "$OUT" <<'PY'
import json,sys
tag, elapsed, out = sys.argv[1], sys.argv[2], sys.argv[3]
raw=open(f"{out}/resp-{tag}.json").read()
if not raw.strip(): print(f"{tag} EMPTY"); raise SystemExit
d=json.loads(raw)
if "error" in d: print(f"{tag} ERROR {d['error']}"); raise SystemExit
t=d.get("timings",{}); c=d["choices"][0]
content=(c.get("message") or {}).get("content","")
json.dump(t, open(f"{out}/timings-{tag}.json","w"), indent=2)
print(f"{tag} elapsed={elapsed}s prompt_n={t.get('prompt_n')} predicted_n={t.get('predicted_n')} "
      f"prefill={round(t.get('prompt_per_second',0),1)} gen={round(t.get('predicted_per_second',0),1)} "
      f"draft={t.get('draft_n')} accepted={t.get('draft_n_accepted')} "
      f"finish={c.get('finish_reason')} needle={'ZEBRA-7781' in content} content={repr(content[:100])}")
PY
  curl -s "$HOST/metrics?model=$MODEL&autoload=false" 2>/dev/null \
    | grep -E 'spec_decode_num_(draft|accepted)_tokens_total' >> "$OUT/metrics.txt" || true
}

for seed in 11 22 33; do
  [[ "$seed" == 11 || "$REPS" -ge 2 && "$seed" == 22 || "$REPS" -ge 3 ]] || continue
  run_one "long-$seed" long "$seed"
done
run_one short short

kill $SAMPLER 2>/dev/null || true
free -m > "$OUT/ram-after.txt"
echo "=== summary ===" | tee -a "$OUT/progress.log"
python3 - "$OUT" <<'PY'
import json,sys,glob,statistics,re
out=sys.argv[1]
for label in ("long","short"):
    pre=[]; gen=[]; acc=[]
    for f in sorted(glob.glob(f"{out}/timings-{label}-*.json")):
        t=json.load(open(f))
        pre.append(t.get('prompt_per_second',0)); gen.append(t.get('predicted_per_second',0))
        if t.get('draft_n'): acc.append(round(t['draft_n_accepted']/t['draft_n'],3))
    if pre:
        line=f"{label}: median prefill={statistics.median(pre):.1f} gen={statistics.median(gen):.1f}"
        if acc: line+=f" acceptance={statistics.median(acc)}"
        print(line)
v=[int(m.group(1)) for l in open(f"{out}/vram.csv") if (m:=re.search(r"(\d+)",l))]
if v: print(f"VRAM peak={max(v)} MiB, samples={len(v)}")
PY
echo "OUT=$OUT"
echo DONE
