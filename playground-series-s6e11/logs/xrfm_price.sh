# usage: bash logs/xrfm_price.sh <kernel-slug> <tag>
source ../.venv/bin/activate
R=ext/own_xrfm_raw_$2; mkdir -p $R ext/own_xrfm_$2
kaggle kernels output alessandrosanvito/$1 -p $R >/dev/null 2>&1
grep -ho "xrfm fold[^\"]*\|Error[^\"]*" $R/*.log | sort -u
python - "$R" "$2" <<'PY'
import sys, glob, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
R, tag = sys.argv[1], sys.argv[2]
y = pd.read_csv('data/train.csv', usecols=['is_fraud']).is_fraud.values
oof = np.full(len(y), np.nan)
for f in glob.glob(f'{R}/oof_f*.npy'):
    b, p = np.load(f); oof[b.astype(int)] = p
ok = ~np.isnan(oof); print('covered', ok.mean(), 'AUC', roc_auc_score(y[ok], oof[ok]) if ok.any() else None)
ts = [np.load(f) for f in glob.glob(f'{R}/test_f*.npy')]
if ok.all() and ts:
    np.save(f'ext/own_xrfm_{tag}/xrfm_{tag}_oof.npy', oof); np.save(f'ext/own_xrfm_{tag}/xrfm_{tag}_test.npy', np.mean(ts, 0))
PY
export POOL_CACHE=results/pool_lab_v15.npz NZ_BASE=0.952852 OMP_NUM_THREADS=4
[ -f ext/own_xrfm_$2/xrfm_$2_oof.npy ] && python src/pool_add_nz.py ext/own_xrfm_$2 2>&1 | tail -3
