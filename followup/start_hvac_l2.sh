#!/usr/bin/env bash
set -euo pipefail
src=${HVAC_SOURCE:-/root/semiparametric-estimation-SDE}
export OUT=${HVAC_OUT:-/root/hvac-l2-v1}
export FMUPY=${FMUPY:-/usr/local/miniconda3/envs/pyfmi_pending/bin/python}
export FMU=${FMU:-/root/boptest-simulator/testcases/bestest_air/models/wrapped.fmu}
export FORTRAN_PREFIX=${FORTRAN_PREFIX:-/root/.dml-fortran}
export HVAC_WORKERS=${HVAC_WORKERS:-5} DEVICE=cuda MPLBACKEND=Agg
py=${HVAC_PY:-/usr/local/miniconda3/envs/py312/bin/python}
export PATH="$(dirname "$py"):$PATH"
mkdir -p "$OUT"
exec 8>"$OUT/launcher.lock"
flock -n 8 || { echo "HVAC already running"; exit 1; }
cd "$OUT"
base="$PWD/hvac-program"
if [[ ! -f "$base/.l2ready" ]]; then
  [[ ! -e "$base" && ! -e hvac ]] || { echo 'Use a fresh HVAC_OUT'; exit 1; }
  tmp=$(mktemp -d "$PWD/stage.XXXXXX")
  cp -r "$src/experiments" "$src/envs" "$src/run_all.sh" "$tmp/"
  cd "$tmp"
  "$py" - <<'PY'
from pathlib import Path
def replace(file,old,new):
 p=Path('experiments')/file
 s=p.read_text()
 if s.count(old)!=1: raise RuntimeError(f"Unexpected source version in {file}: {old}")
 s=s.replace(old,new)
 compile(s,str(p),'exec')
 p.write_text(s)
replace('learn.py','def mlp(x, target, tr, va, te, seed, epochs):','def mlp(x, target, tr, va, te, seed, epochs, lam=0.):')
replace('learn.py','    train(model, len(tr), epochs, lambda i: (model(a[i]) - b[i]).square().mean())','''    def loss(i):
        mse = (model(a[i]) - b[i]).square().mean()
        if not lam:
            return mse
        return mse + lam * sum(p.square().sum() for p in model.parameters() if p.ndim == 2)
    train(model, len(tr), epochs, loss)''')
p=Path('experiments/hvac.py')
s=p.read_text()
block=s[s.index('    all_rows = np.arange(len(y))'):s.index('    yield "mlp_iterative_full", theta')]
block=block[:block.index('        if i == 0:')] + block[block.index('        theta +='):]
assert block.count('seed + 10, epochs)')==1 and block.count('seed, epochs)')==1
block=block.replace('seed + 10, epochs)','seed + 10, epochs, lam=1e-3)').replace('seed, epochs)','seed, epochs, lam=1e-4)')
end='    yield "mlp_iterative_full", theta'
replace('hvac.py',end,end+'\n\n'+block+'    yield "mlp_iterative_full_l2", theta')
replace('pipeline.py','len(df) != 9 * len(seeds)','len(df) != 10 * len(seeds)')
PY
  touch .l2ready
  cd "$OUT"
  mv "$tmp" "$base"
fi
cd "$base"
echo "HVAC only. OUT=$OUT, lambda_eps=1e-4, lambda_G=1e-3, workers=$HVAC_WORKERS"
if [[ ${1:-} == --check-code ]]; then exit 0; fi
bash run_all.sh hvac
