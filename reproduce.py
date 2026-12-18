"""Replay the reported comparisons on CPU. Pass --bootstrap for 2,000 paired draws."""
from pathlib import Path
import argparse, json, zipfile, io, csv, hashlib
import numpy as np
from center_step_selection import fit
from metrics import SEEDS, RNG, CSS, REPLICATES, r40, describe

ROOT = Path(__file__).resolve().parent
archive = ROOT / "evidence.zip"

def read(name):
    return bundle.read(name)

def obj(name):
    return json.loads(read(name))

def arrays(name):
    return np.load(io.BytesIO(read(name)), allow_pickle=False)

def weights(blocks, bootstrap):
    units, idx = np.unique(blocks, return_inverse=True)
    w = np.ones((1, len(blocks)), dtype=np.int32)
    if not bootstrap:
        return w
    n = len(units)
    draws = np.random.default_rng(RNG).multinomial(n, np.full(n, 1/n), size=REPLICATES)
    return np.vstack([w, draws[:,idx]])

def replay(dataset, bootstrap):
    local = dataset in ('kitti','dair')
    base = 'events/review_control_' + dataset if local else 'events/' + dataset + '/'
    ref = obj(base + '.json')['seeds'] if local else obj(base+'results.json')
    expected = obj(base+'_bootstrap.json')['mean'] if local else ref['intervals']
    baseline = obj('events/kitti_baseline.json') if dataset=='kitti' else None
    scores = []
    for seed in SEEDS:
        if local:
            ev = arrays(base+'_s'+seed+'.npz')
            if not scores:
                ids = ev['ids']
                blocks = ev['cluster']
                w = weights(blocks, bootstrap)
            np.testing.assert_array_equal(ev['ids'],ids)
            np.testing.assert_array_equal(ev['cluster'],blocks)
            if bootstrap:
                np.testing.assert_array_equal(w[1],ev['verify_w'])
            arms = ['A','C','dense',CSS]
        else:
            if not scores:
                w = weights(arrays(base+'blocks.npy'), bootstrap)
            arms = ['A','C','Uniform','CSS']
        row = []
        for arm in arms:
            if baseline and arm=='A':
                f, prefix, target = arrays('events/baseline_'+seed+'.npz'), '', baseline[seed][1]
            else:
                target = ref[seed]['arms'][arm]['AP'][1]
                if local:
                    f, prefix = ev, arm+'_'
                else:
                    f, prefix = arrays(base+seed+'_'+arm+'.npz'), ''
            ap = r40(w, *(f[prefix+i] for i in ('ng','one','two')))
            np.testing.assert_allclose(ap[0],target,atol=1e-7,rtol=0)
            row.append(ap)
        scores.append(row)
        print(dataset,seed,'  '.join(f'{a[0]:.4f}' for a in row))
    avg = np.mean(scores,axis=0)
    for j,label in enumerate(['baseline','full','uniform']):
        diff = avg[3]-avg[j]
        target = (baseline['CSS_minus_baseline'] if baseline and j==0 else
                  expected['CSS_minus_'+arms[j] if local else arms[j]])
        result = describe(diff) if bootstrap else {'estimate':diff[0]}
        for key,value in result.items():
            np.testing.assert_allclose(value,target[key],atol=1e-7,rtol=0)
        ci = ' [%.4f, %.4f]'%(result['p025'],result['p975']) if bootstrap else ''
        print('  CSS minus',label, '%+.4f pp'%diff[0],ci)

def diagnostics():
    for dataset in ['kitti','dair']:
        coeffs = obj('calibration/'+dataset+'.json')
        for seed in SEEDS:
            f = arrays(f'calibration/{dataset}_{seed}.npz')
            beta = fit(f['x'],f['iou'],CSS)
            np.testing.assert_allclose(beta,coeffs[seed],atol=1e-8,rtol=0)
        rows = csv.DictReader(io.StringIO(read('pairs/'+dataset+'.csv').decode()))
        gains = [r for r in rows if float(r['raw'])<=.7<float(r['C'])]
        values = [len(gains)]+[sum(float(r[key])>.7 for r in gains) for key in [CSS,'half_step']]
        np.testing.assert_equal(values,[519,490,328] if dataset=='kitti' else [396,340,290])
        print(dataset,'CSS refits passed. Full gains / retained by CSS / half:',values)
    deltas = []
    for seed in SEEDS:
        areas = []
        for head in ['OriginalRecovery','Selected']:
            f = arrays(f'hard/hard_{seed}_{head}.npz')
            tp, fp, fn = f['tp'], f['fp'], f['fn']
            recall = tp/(tp+fn)
            order = np.argsort(recall)
            precision = (tp/np.maximum(1,tp+fp))[order]
            areas.append(100*np.diff(np.r_[0,recall[order]]) @ np.maximum.accumulate(precision[::-1])[::-1])
        deltas.append(areas[1]-areas[0])
    np.testing.assert_allclose(np.mean(deltas),0.12496660709354519,atol=1e-6)
    print('KITTI Hard recovery change, all points: %+.4f pp'%np.mean(deltas))

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bootstrap',action='store_true')
    args=parser.parse_args()
    if hashlib.sha256(archive.read_bytes()).hexdigest() != (ROOT/'SHA256.txt').read_text().split()[0]:
        raise ValueError('Unexpected evidence.zip checksum')
    with zipfile.ZipFile(archive) as bundle:
        diagnostics()
        print('Split / seed / LCF3D / full / uniform / CSS')
        for split in ['kitti','dair','2021-07-13','2021-07-14','pooled']:
            replay(split,args.bootstrap)
    print('All checks passed.')

