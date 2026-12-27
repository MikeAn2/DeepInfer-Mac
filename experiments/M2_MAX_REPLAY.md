# M2 Max indexer replays

These are component replays using the project's published M4 captures on an Apple M2 Max, 32 GiB unified memory, 1 TB internal SSD, macOS 15.7, Python 3.12.16 and MLX 0.33.0. No checkpoint inference or I/O benchmark. This branch keeps the raw numbers out of the upstream diff. The tested patch is [a1918dd](https://github.com/MikeAn2/DeepInfer-Mac/tree/a1918dd7376884256fbc579ef901af2c2da974dd) on [4f81793](https://github.com/haoruilee/DeepInfer-Mac/commit/4f817939da9709517d191f86d69bd33da773638d).

Four warmups per arm precede timing. Arms alternate in forward and reverse order on successive rounds. Each timing includes evaluation of the result on the GPU. Assertions against the ordered 512 positions run outside the timer. A positive percentage means lower latency. Compute a percentage from the per-arm medians for each shape, then take the median across shapes. Different experiments ran at different times. Compare arms within the same experiment. In particular the 131,200-key absolute times drifted across runs.

| Files | Work per sweep | Two sweeps | Checks |
| --- | --- | --- | --- |
| short-pilot | 19 published shapes with 20 rounds per arm | 4,000 calls | 12,984,320 ordered positions vs both the original MLX path and captured IDs |
| short-hold | 64 re-cut shapes with 12 rounds per arm | 5,376 calls | 18,579,456 positions vs recomputed stock IDs |
| short-low | 32 selector cases with 20 rounds per arm | 2,560 calls | 5,898,240 positions vs recomputed stock IDs |
| short-old | 24 historical selector cases with 40 pairs | 3,840 calls | 13,107,200 positions vs stock and captures |
| m2-cross | 47 groups with 20 rounds per arm on an earlier test tree | 5,520 calls | 18,800,640 positions vs stock, with published targets also checked where unchanged |

## What the comparisons show

- Published cases, full indexer, 1–8 rows. With both switches enabled, the median latency drop was 41.81% and 52.86% and all 480 paired calls were faster. Comparing against short scoring alone, the additional split step saved 11.54% and 13.34%.
- Re-cut cases with new visibility limits, including 0, 511, 512 and 513. The short path with both switches won 1,150/1,152 comparisons. Split alone lost one sweep at 8 × 196,693, 16 × 131,072 and 32 × 262,271. On the smaller selector-only sweep, split won 1,272/1,280 comparisons. Keep both switches opt-in.
- Historical selector runs. The four-byte split saved 3.27% / 2.11% against #28 (13 of 16 shapes faster twice), and 19.92% / 14.10% against #45 (all 8 faster twice). The historical files are pinned in short_old.py. It invokes the #28 short function directly and adjusts only the #45 device check in a local copy.
- On fb809df, the #44 four-block gather proxy was slower by 49.3% / 47.9% across the nine shapes, winning just 14/360 pairs. The same-layer candidate lists were constructed once per case outside timing. The test-only changes in this experiment enabled three M4-gated paths on actual M2 Max hardware. They do not ship in the patch. For 2, 4 and 8 rows, short31 means the #31 single group, short_q adds query packing, and combined means #31 plus split. In the short-pilot and short-hold files combined means the new M2 Max short scorer plus split.
- Cancellation tables list rows, keys, special position, differing BF16 score words, differing IDs and the two final IDs. The naive experiment using an MLX tail for one long row failed in 11 of 216 in-range probes. The corrected block tail passed all 216. The extra rows 9–16 are direct scorer probes outside the dispatch policy.

## Reproduce

Start in the tested checkout with a Python environment as in CONTRIBUTING.md. Unset any DEEPINFER_* overrides. These are the only two commands required for the published-case sweep.

~~~sh
export PYTHONPATH=.:scripts:experiments
python experiments/m4_radix_split_ab.py --rows 1 2 4 8 9 16 --pairs 20
python experiments/m4_radix_split_ab.py --rows 16 9 8 4 2 1 --pairs 20
~~~

The appendix embeds plain text files. For example, save this Markdown as M2_MAX_REPLAY.md, then extract the fenced blocks below to a fresh directory. Inspect the scripts before running. Previously recorded results stay in the extraction directory.

~~~sh
D=$(mktemp -d)
python - "$D" M2_MAX_REPLAY.md <<'PY'
from pathlib import Path
import re,sys
out=Path(sys.argv[1])
s=Path(sys.argv[2]).read_text()
for name,data in re.findall(r'^#### File ([a-zA-Z0-9_-]+[.](?:py|jsonl|txt))\n\n~~~[a-z]*\n(.*?)^~~~$',s,re.S|re.M):
    with (out/name).open('x') as f:
        f.write(data)
PY
python experiments/unpack_frontier_captures.py "$D/captures"
python "$D/short_holdout.py" "$D/captures"
python "$D/short_holdout.py" "$D/captures" --reverse
python "$D/quick_sweep.py" "$D/captures"
python "$D/quick_sweep.py" "$D/captures" --reverse
python "$D/short_edge_fixed.py"
~~~

For the historical controls, the git object database needs #28 (e85b495) and #45 (6b2d6cb) from haoruilee/DeepInfer-Mac. Use the repository's docs/review_index_1228_zh.md for the original procedure. The second sweep flips the first arm. In short-hold and short-low the second sweep reverses case order instead.

~~~sh
git fetch --no-tags https://github.com/haoruilee/DeepInfer-Mac.git refs/pull/28/head refs/pull/45/head
python "$D/short_old.py" "$D/captures"
python "$D/short_old.py" "$D/captures" --reverse
~~~

For the earlier experiments use a fresh detached worktree. The naive cancellation probe runs on the unmodified snapshot. Only the last two runs use the three test-only device gates.

~~~sh
git worktree add --detach "$D/comparison" fb809df63ed2758267af6d175b299515f546feff
(
  cd "$D/comparison" || exit 1
  python "$D/short_edge.py"
  python - <<'PY'
from pathlib import Path
f=Path("deepinfer_mac/model/flash_indexer_mlx.py")
s=f.read_text()
assert s.count('"Apple M4"')==3
f.write_text(s.replace('"Apple M4"','"Apple M2 Max"'))
PY
  python "$D/m2_cross.py" "$D/captures" --pairs 20
  python "$D/m2_cross.py" "$D/captures" --pairs 20 --reverse
)
~~~

Recompute the summaries of the embedded runs with the following commands. short-pilot, short-hold and short-low use microseconds rounded to one decimal place. short-old and m2-cross use nanoseconds. Memory fields are the largest extra MLX allocation in bytes above the active memory immediately before each timed call.

~~~sh
(
  cd "$D" || exit 1
  python ds-result.py short-pilot-
  python ds-result.py short-hold-
  python ds-result.py short-low-
  python short_older_stats.py
  python crossstats.py
)
~~~

Prepared with OpenAI Codex on behalf of the account holder. All timed runs were performed locally on the hardware named above.

## Supporting scripts and measurements

<details>
<summary>Measurement helpers and summaries</summary>

#### File short_holdout.py

~~~python
"""Hold out irregular lengths, row counts and masked scores against the stock tiled path."""
from pathlib import Path
from argparse import ArgumentParser
from types import SimpleNamespace
import os
import mlx.core as mx
import numpy as np
from deepinfer_mac.model import flash_indexer_mlx as ix
from m4_radix_split_ab import measure, switches

def check(path, cases, pairs):
    device = mx.device_info()['device_name']
    assert device == 'Apple M2 Max' and mx.default_device() == mx.gpu
    assert not any(k.startswith('DEEPINFER_') for k in os.environ)
    mx.set_cache_limit(96<<20)
    attn = SimpleNamespace(a=SimpleNamespace(index_topk=512, index_n_heads=32, index_head_dim=128,
                           candidate_block_size=8, candidate_topk_blocks=2048),
                           uses_candidates=False, is_candidate_source=False)
    with np.load(path, allow_pickle=False) as raw:
        queries, weights, keys = (mx.array(raw[t]).view(mx.bfloat16) for t in ('q','w','keys'))
    mx.eval(queries, weights, keys)
    for r,n in cases:
        switches(device,'stock')
        q,w,k=queries[-r:],weights[-r:],keys[:n]
        # Replace published visibilities and recompute truth. Original capture labels do not apply here.
        v=mx.array([n] if r==1 else [0,511,512,513,1,n-1,n-7][:min(7,r-1)]+[n]*(r-min(7,r-1)),mx.int32)
        mx.eval(q,w,k,v)
        scores=ix._dense_slc_scores(q,w,k)
        truth=np.asarray(ix.radix_topk_sorted(scores,v,512)).copy()
        if r<=8 and n>=65536:
            packed=ix._m2_max_short_dense_scores(q,w,k)
            assert mx.array_equal(packed.view(mx.uint16),scores.view(mx.uint16)).item()
            del packed
        del scores
        def run():
            return ix.run_flash_indexer(attn,q,w,v,k,n,None)
        for mode in ['combined','stock','split','short_dense']:
            switches(device,mode)
            prof={}
            got=ix.run_flash_indexer(attn,q,w,v,k,n,None,profile=prof)
            np.testing.assert_array_equal(np.asarray(got),truth,err_msg=f'{mode} {r} {n}')
            if r<=8:
                used='short_m2_max_packed_q' in prof['dense_mode']
                assert used == (n>=65536 and mode in ('combined','short_dense'))
            del got
        measure(run,truth,pairs,capture=path.name,part='indexer',rows=r,keys=n,mlx=mx.__version__,device=device)
if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('directory',type=Path)
    parser.add_argument('--reverse',action='store_true')
    args=parser.parse_args()
    inputs=[(r,n) for r in range(1,9) for n in (65536,65537,81919,131073,196693,262271)]
    inputs += [(r,n) for r in (9,16,24,32) for n in (131072,131073,196693,262271)]
    check(args.directory/'m4-layer2-524288.npz',list(reversed(inputs)) if args.reverse else inputs,12)
~~~

#### File quick_sweep.py

~~~python
"""Check lower visible-key limits of the short split selector on M2 Max."""
from pathlib import Path
import sys
import os
import mlx.core as mx
import numpy as np

from deepinfer_mac.model import flash_indexer_mlx as ix
from m4_radix_split_ab import measure, switches

def run(p, reverse):
    device=mx.device_info()['device_name']
    assert device=='Apple M2 Max' and mx.default_device()==mx.gpu
    assert not any(k.startswith('DEEPINFER_') for k in os.environ)
    mx.set_cache_limit(96<<20)
    with np.load(p,allow_pickle=False) as raw:
        q,w,k=(mx.array(raw[t]).view(mx.bfloat16)for t in ('q','w','keys'))
    cases=[(r,n)for r in (1,2,3,4,5,6,7,8)for n in (32768,32769,49151,65535)]
    for r,n in (cases[::-1] if reverse else cases):
        switches(device,'stock')
        scores=ix._dense_slc_scores(q[-r:],w[-r:],k[:n])
        v=mx.array(([0,511,512,513,n-1,n-4,1][:r-1]+[n]),mx.int32)
        truth=np.asarray(ix.radix_topk_sorted(scores,v,512)).copy()
        mx.eval(scores,v)
        measure(lambda:ix.radix_topk_sorted(scores,v,512),truth,20,part='select',device=device,
                rows=r,keys=n,mlx=mx.__version__,capture=p.name)
if __name__=='__main__':
    run(Path(sys.argv[1])/'m4-layer2-524288.npz','--reverse' in sys.argv)
~~~

#### File short_old.py

~~~python
"""Compare #28 and #45 to #53 on the M2 Max. Run on a1918dd with unpacked captures."""
from pathlib import Path
from statistics import median
from time import perf_counter_ns
import json
import os
import subprocess
import sys
import types

import mlx.core as mx
import numpy as np
from deepinfer_mac.model import flash_indexer_mlx as ix

def historical(name, commit):
    file='deepinfer_mac/model/flash_indexer_mlx.py'
    code = subprocess.check_output(['/usr/bin/git', 'show', commit+':'+file]).decode()
    if name=='pr45':
        gate='mx.device_info().get("device_name") == "Apple M4"'
        assert code.count(gate)==1
        code=code.replace(gate,gate.replace('Apple M4','Apple M2 Max'))
    m=types.ModuleType('deepinfer_mac.model.'+name)
    m.__package__='deepinfer_mac.model'
    sys.modules[m.__name__]=m
    exec(compile(code, name+'.py', 'exec'), m.__dict__)
    return m

def compare(path,rows,pairs,rev):
    with np.load(path,allow_pickle=False) as raw:
        q,w=(mx.array(raw[t][-rows:]).view(mx.bfloat16) for t in ('q','w'))
        vis=mx.array(raw['visible'][-rows:],mx.int32)
        width=int(vis.max().item())
        keys=mx.array(raw['keys'][:width]).view(mx.bfloat16)
        truth=raw['topk'][-rows:]
    s=ix._dense_slc_scores(q,w,keys)
    mx.eval(s,vis)
    os.environ['DEEPINFER_M2_MAX_RADIX_SPLIT']='0'
    np.testing.assert_array_equal(np.asarray(ix.radix_topk_sorted(s,vis,512)), truth)
    os.environ['DEEPINFER_M2_MAX_RADIX_SPLIT']='1'
    first,fn=('pr28',pr28._short_radix_topk) if rows<=8 else ('pr45',pr45.radix_topk_sorted)
    methods={first:fn,'packed':ix.radix_topk_sorted}
    order=list(methods)[::-1] if rev else list(methods)
    trials={m:[] for m in order}
    peaks=dict.fromkeys(order,0)
    for i in range(-4,pairs):
        for mode in order if not i%2 else order[::-1]:
            before=mx.get_active_memory()
            mx.reset_peak_memory()
            start=perf_counter_ns()
            ids=methods[mode](s,vis,512)
            mx.eval(ids)
            elapsed=perf_counter_ns()-start
            peak=mx.get_peak_memory()-before
            np.testing.assert_array_equal(np.asarray(ids),truth)
            del ids
            if i>=0:
                trials[mode].append(elapsed)
                peaks[mode]=max(peaks[mode],peak)
    print(json.dumps(dict(part='select',capture=path.name,rows=rows,keys=width,device=mx.device_info()['device_name'],
        mlx=mx.__version__,pairs=pairs,reverse=rev,reference=first,exact_ids=True,
        median_ns={k:median(v) for k,v in trials.items()},peak_extra_bytes=peaks,trials_ns=trials)),flush=True)

if __name__=='__main__':
    assert mx.device_info()['device_name']=='Apple M2 Max' and mx.default_device()==mx.gpu
    assert not any(k.startswith('DEEPINFER_') for k in os.environ)
    pr28=historical('pr28','e85b49587222a0c4dafa70114d3b1f9480ca0d9c')
    pr45=historical('pr45','6b2d6cbf7dd680bc5b7ba7e1e5310442f052f73a')
    os.environ['DEEPINFER_M4_RADIX_SPLIT']='1'
    mx.set_cache_limit(96<<20)
    for p in sorted(Path(sys.argv[1]).glob('m4-layer2-*.npz')):
        for r in (1,2,4,8,9,16):
            compare(p,r,40,'--reverse' in sys.argv)
~~~

#### File m2_cross.py

~~~python
"""Replicate the 2026-12-28 M4 shapes on M2 Max. Requires the three test-only device gates in d-cross.patch."""
from argparse import ArgumentParser
import json
import os
from pathlib import Path
from statistics import median
from time import perf_counter_ns
from types import SimpleNamespace

import mlx.core as mx
import numpy as np

from deepinfer_mac.model import flash_indexer_mlx as ix

STOCK = ix._m4_max_dense_scores
DEFAULTS = dict(index_topk=512, index_n_heads=32, index_head_dim=128,
                candidate_block_size=8, candidate_topk_blocks=2048)


def packed_short(q, w, keys, visible, *, single=False):
    # Keep the #31 remainder intact and change only the full-tile scorer.
    assert single
    return ix._dense32_scores(q, w, keys, visible, single=True, packed_q=True)


def configure(mode):
    ix._m4_max_dense_scores = packed_short if mode in ('short_q', 'short_q_split') else STOCK
    for name, active in (
        ('M4_GATHER', mode == 'gather44'),
        ('M4_RADIX_SPLIT', mode in ('split', 'combined', 'short_q_split', 'q54_split')),
        ('M4_SHORT_DENSE', mode in ('short31', 'combined', 'short_q', 'short_q_split')),
        ('M2_MAX_PACKED_Q', mode in ('q54', 'q54_split')),
    ):
        os.environ['DEEPINFER_'+name] = '1' if active else '0'


def measure(modes, fn, reference, metadata, args):
    if args.reverse:
        modes = modes[::-1]
    trials = {m: [] for m in modes}
    peaks = dict.fromkeys(modes, 0)
    for i in range(-4, args.pairs):
        for mode in modes if i % 2 == 0 else modes[::-1]:
            configure(mode)
            before = mx.get_active_memory()
            mx.reset_peak_memory()
            start = perf_counter_ns()
            ids = fn()
            mx.eval(ids)
            elapsed = perf_counter_ns() - start
            peak = mx.get_peak_memory() - before
            np.testing.assert_array_equal(np.asarray(ids), reference, err_msg=f'{mode} {metadata}')
            assert tuple(ids.shape) == (metadata['rows'], 512)
            del ids
            if i >= 0:
                trials[mode].append(elapsed)
                peaks[mode] = max(peaks[mode], peak)
    print(json.dumps(dict(**metadata, device=mx.device_info()['device_name'], mlx=mx.__version__,
                          pairs=args.pairs, reverse=args.reverse, exact_ids=True,
                          median_ns={k: median(v) for k, v in trials.items()},
                          peak_extra_bytes=peaks, trials_ns=trials)), flush=True)
    configure('stock')


def equal_bits(lhs, rhs, visible=None):
    a, b = lhs.view(mx.uint16), rhs.view(mx.uint16)
    if visible is not None:
        mask = mx.arange(lhs.shape[1])[None, :] < visible[:, None]
        assert not mx.any((a != b) & mask).item()
    else:
        assert mx.array_equal(a, b).item()


def replay(path, rows, args, drop=None):
    configure('stock')
    with np.load(path, allow_pickle=False) as data:
        q, w = (mx.array(data[key][-rows:]).view(mx.bfloat16) for key in ('q','w'))
        count = int(data['visible'][-rows:].max()) - (drop or 0)
        keys = mx.array(data['keys'][:count]).view(mx.bfloat16)
        vis = mx.minimum(mx.array(data['visible'][-rows:], mx.int32), count)
        captured = data['topk'][-rows:]
    mx.eval(q, w, keys, vis)
    meta = dict(capture=path.name, rows=rows, keys=count)
    scores = ix._dense_slc_scores(q, w, keys)
    ref = np.asarray(ix.radix_topk_sorted(scores, vis, 512)).copy()
    if not drop:
        np.testing.assert_array_equal(ref, captured)
    attn = SimpleNamespace(a=SimpleNamespace(**DEFAULTS), uses_candidates=drop is not None, is_candidate_source=False)
    shared = None
    if drop is not None:
        # As in experiments/m4_short_gather_ab.py, the candidate list is a proxy derived from the same layer.
        block_scores = ix._dense_block_scores(q, w, keys, vis)
        equal_bits(block_scores, scores, vis)
        blocks = ix.select_candidate_block_ids(block_scores, vis, 2048)
        assert mx.any(blocks == (count - 1) // 8).item()
        mx.eval(blocks)
        shared = SimpleNamespace(candidate_blocks=blocks)
        a = ix._gathered_scores(q, w, keys, blocks, vis)
        configure('gather44')
        b = ix._gathered_scores(q, w, keys, blocks, vis)
        equal_bits(a, b)
        del a, b, block_scores
        modes = ['stock', 'gather44']
        meta.update(drop=drop, part='gather', exact_scores=True)
    else:
        measure(['stock', 'split'], lambda x=scores: ix.radix_topk_sorted(x, vis, 512),
                ref, dict(**meta, part='select'), args)
        modes = ['stock', 'split']
        if 2 <= rows <= 8:
            for mode in ('short31', 'short_q'):
                configure(mode)
                equal_bits(ix._m4_short_dense_scores(q, w, keys), scores)
            modes += ['short31', 'combined', 'short_q', 'short_q_split']
            meta['exact_scores'] = True
        if rows == 16:
            equal_bits(ix._m2_max_dense_scores(q, w, keys, vis), scores, vis)
            modes += ['q54', 'q54_split']
            meta['exact_scores'] = True
        meta.update(part='indexer')
    del scores

    def indexer():
        return ix.run_flash_indexer(attn, q, w, vis, keys, count, shared)

    measure(modes, indexer, ref, meta, args)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument('captures', type=Path)
    p.add_argument('--pairs', type=int, default=20)
    p.add_argument('--reverse', action='store_true')
    args = p.parse_args()
    if args.pairs < 2 or args.pairs % 2:
        p.error('use a positive even number of pairs')
    if mx.device_info()['device_name'] != 'Apple M2 Max' or mx.default_device() != mx.gpu:
        p.error('requires M2 Max Metal')
    if any(k.startswith('DEEPINFER_') for k in os.environ):
        p.error('unset DEEPINFER_* before the run')
    mx.set_cache_limit(96 << 20)
    for n in (262144, 393216, 524288):
        for rows in (1, 2, 4, 8, 9, 16):
            replay(args.captures / f'm4-layer2-{n}.npz', rows, args)
    replay(args.captures / 'm4-layer2-393216-coherent16.npz', 16, args)
    for drop in (0, 1, 7):
        for rows in (1, 4, 8):
            replay(args.captures / 'm4-layer2-262144.npz', rows, args, drop=drop)


if __name__ == '__main__':
    main()
~~~

#### File short_edge.py

~~~python
from pathlib import Path
import json
import mlx.core as mx
import numpy as np
from deepinfer_mac.model import flash_indexer_mlx as ix

def packed(q,w,keys):
    prefix = len(keys)//ix.SLC_KEY_TILE*ix.SLC_KEY_TILE
    a=ix._dense32_scores(q,w,keys[:prefix],mx.full((len(q),),prefix,mx.int32),single=True,packed_q=True)
    return a if prefix==len(keys) else mx.concatenate([a,ix._dense_slc_scores(q,w,keys[prefix:])],axis=1)

def one(rows,n,last):
    q=np.zeros((rows,32,128),np.float32)
    w=np.zeros((rows,32),np.float32)
    k=np.zeros((n,128),np.float32)
    q[:,0]=1;w[:,0]=1
    k[:511,0]=1;k[511,0]=2**-27;k[last,[0,64,65]]=[1,-1,2**-26]
    q,w,k=[mx.array(x,mx.bfloat16) for x in (q,w,k)]
    vis=mx.full((rows,),n,mx.int32)
    expected=ix._dense_slc_scores(q,w,k)
    actual=packed(q,w,k)
    a=ix.radix_topk_sorted(expected,vis,512)
    b=ix._packed_radix_topk(actual,vis,512)
    print(rows,n,last,mx.sum(expected.view(mx.uint16)!=actual.view(mx.uint16)).item(),
          mx.sum(a!=b).item(),a[0,-1].item(),b[0,-1].item(),flush=True)
if __name__=='__main__':
    mx.set_cache_limit(96<<20)
    for r in range(1,17):
        for n in [65536,65537,65539,65567,65568,65664,81919,131072,131073,131103,131104,131200,196693,262272]:
            for last in dict.fromkeys([65535,n-1]):one(r,n,last)
~~~

#### File short_edge_fixed.py

~~~python
from pathlib import Path
import json
import mlx.core as mx
import numpy as np
from deepinfer_mac.model import flash_indexer_mlx as ix

def packed(q,w,keys):
    prefix = len(keys)//ix.SLC_KEY_TILE*ix.SLC_KEY_TILE
    a=ix._dense32_scores(q,w,keys[:prefix],mx.full((len(q),),prefix,mx.int32),single=True,packed_q=True)
    return a if prefix==len(keys) else mx.concatenate([a,ix._dense_slc_scores(q,w,keys[prefix:])],axis=1)

def one(rows,n,last):
    q=np.zeros((rows,32,128),np.float32)
    w=np.zeros((rows,32),np.float32)
    k=np.zeros((n,128),np.float32)
    q[:,0]=1;w[:,0]=1
    k[:511,0]=1;k[511,0]=2**-27;k[last,[0,64,65]]=[1,-1,2**-26]
    q,w,k=[mx.array(x,mx.bfloat16) for x in (q,w,k)]
    vis=mx.full((rows,),n,mx.int32)
    expected=ix._dense_slc_scores(q,w,k)
    actual=ix._short_dense32_scores(q,w,k,packed_q=True)
    a=ix.radix_topk_sorted(expected,vis,512)
    b=ix._packed_radix_topk(actual,vis,512)
    print(rows,n,last,mx.sum(expected.view(mx.uint16)!=actual.view(mx.uint16)).item(),
          mx.sum(a!=b).item(),a[0,-1].item(),b[0,-1].item(),flush=True)
if __name__=='__main__':
    mx.set_cache_limit(96<<20)
    for r in range(1,17):
        for n in [65536,65537,65539,65567,65568,65664,81919,131072,131073,131103,131104,131200,196693,262272]:
            for last in dict.fromkeys([65535,n-1]):one(r,n,last)
~~~

#### File ds-result.py

~~~python
from pathlib import Path
from statistics import median
import csv,json,sys
prefix=sys.argv[1] if len(sys.argv)>1 else "short-pilot-"
xy=[]
for side in ('a','b'):
 z={}
 for line in open(prefix+side+'.jsonl'):
  v=json.loads(line)
  key=(v['part'],v['rows'],v['keys'])
  assert v['exact'] and v['device']=='Apple M2 Max' and key not in z
  z[key]=v
 xy.append(z)
assert xy[0].keys()==xy[1].keys()
stats={}
nt=ids=0
out=Path(prefix+'trials.csv').open('w')
writer=csv.writer(out)
writer.writerow(['sweep','part','rows','keys','mode','round','microseconds','exact_ids','peak_extra_bytes_for_arm'])
for key in xy[0]:
 part,r,n=key
 both=[z[key] for z in xy]
 for num,v in zip('ab',both):
  for mode,trials in v['trials_us'].items():
   assert len(trials)==v['pairs']
   for index,us in enumerate(trials):
    writer.writerow([num,part,r,n,mode,index+1,us,True,v['peak_extra_bytes'][mode]])
    nt+=1;ids+=512*r
 for a,b in [('stock','split'),('stock','short_dense'),('stock','combined'),('short_dense','combined'),('split','combined')]:
  if b not in both[0]['median_us']:continue
  gains=[round(100*(1-x['median_us'][b]/x['median_us'][a]),2)for x in both]
  ps=sum(x['pairs']for x in both)
  wins=sum(t<u for x in both for u,t in zip(x['trials_us'][a],x['trials_us'][b]))
  stats.setdefault((part,a,b),[]).append((key,gains,ps,wins))
  if part=='indexer' and a=='stock' and b==('combined'if r<=8 else 'split'):
   print(r,n,*[v['median_us'][mode]for v in both for mode in (a,b)],*gains,wins,ps,max(v['peak_extra_bytes'][a]for v in both),max(v['peak_extra_bytes'][b]for v in both))
print('timed',nt,'ids',ids)
for target,v in stats.items():
 print(*target,'shapes',len(v),'med',*[round(median(s[1][j]for s in v),2)for j in (0,1)], 'both',sum(min(g)>0 for _,g,*_ in v),'pairs',sum(r[3] for r in v),sum(r[2]for r in v),'slower',[(k[1:],g)for k,g,*_ in v if min(g)<=0][:5])
out.close()
~~~

#### File short_older_stats.py

~~~python
import json
from statistics import median
ab=[]
for letter in 'ab':
    s={}
    for line in open('short-old-'+letter+'.jsonl'):
        v=json.loads(line)
        assert v['exact_ids'] and v['reverse']==(letter=='b') and v['device']=='Apple M2 Max'
        key=(v['capture'],v['rows'],v['keys'],v['reference'])
        assert key not in s and v['pairs']==40
        for name in (v['reference'],'packed'):
            assert median(v['trials_ns'][name])==v['median_ns'][name] and len(v['trials_ns'][name])==40
        s[key]=v
    ab.append(s)
assert ab[0].keys()==ab[1].keys()
for name in ('pr28','pr45'):
    gains=[[],[]]
    wins=both=tot=count=ids=0
    for key in ab[0]:
        c,r,n,m=key
        if m!=name:continue
        one=0
        count+=1
        for j,s in enumerate(ab):
            v=s[key]
            ids+=2*r*512*v['pairs']
            g=100*(1-v['median_ns']['packed']/v['median_ns'][m])
            gains[j].append(g)
            one+=int(g>0)
            wins+=sum(x<y for x,y in zip(v['trials_ns']['packed'],v['trials_ns'][m]))
            tot+=v['pairs']
        both+=int(one==2)
        print(m,r,n,*[round(x[-1],2)for x in gains])
    print('result',name,'shapes',count,'both',both,'wins',wins,'pairs',tot,'improvement',*[round(median(x),2) for x in gains],'IDs',ids)
~~~

#### File crossstats.py

~~~python
import json,sys
from pathlib import Path
from statistics import median
from collections import Counter,defaultdict
root=sys.argv[1] if len(sys.argv)>1 else "m2-cross-"
ds=[[json.loads(l)for l in Path(root+i+'.jsonl').read_text().splitlines()]for i in 'ab']
counts,ids=0,0
groups=defaultdict(list)
for a,b in zip(*ds):
 assert a['exact_ids'] and b['exact_ids'] and a['keys']==b['keys'] and a['rows']==b['rows'] and a['part']==b['part']
 assert all(len(v)==item['pairs']for item in (a,b)for v in item['trials_ns'].values())
 assert set(a['median_ns'])==set(b['median_ns'])
 n=a['pairs']+b['pairs']
 counts+=n*len(a['median_ns'])
 ids+=n*len(a['median_ns'])*a['rows']*512
 print(a['part'][0],a['rows'],a['keys'],end=' ')
 for target in list(a['median_ns'])[1:]:
  base='stock'
  gains=[round(100*(1-x['median_ns'][target]/x['median_ns'][base]),1)for x in [a,b]]
  wins=sum(t<s for x in (a,b)for s,t in zip(x['trials_ns'][base],x['trials_ns'][target]))
  print(f'{target} {gains[0]}/{gains[1]} ({wins})',end=' ')
  groups[(a['part'],target)].append((gains,wins,n))
 print()
print('total cases', len(ds[0]), counts, ids)
for metric,z in groups.items():
 print(metric,len(z),*[round(median(l[0][i]for l in z),2)for i in [0,1]],sum(min(l[0])>0 for l in z),sum(l[1]for l in z),sum(l[2]for l in z))
~~~

</details>

<details>
<summary>Published captures</summary>

#### File short-pilot-a.jsonl

~~~jsonl
{"part": "select", "capture": "m4-layer2-262144.npz", "rows": 1, "keys": 131200, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 20, "median_us": {"stock": 645.2, "split": 474.85}, "peak_extra_bytes": {"stock": 483020, "split": 34828}, "exact": true, "trials_us": {"stock": [915.0, 884.2, 906.4, 630.5, 626.9, 881.4, 632.2, 897.8, 878.1, 625.9, 692.8, 646.0, 647.0, 644.2, 641.2, 644.4, 640.8, 715.2, 635.3, 624.1], "split": [795.3, 806.5, 779.8, 475.0, 474.7, 470.5, 811.6, 791.8, 465.9, 503.6, 470.1, 467.0, 468.1, 461.8, 473.6, 486.1, 469.4, 464.8, 478.8, 475.2]}}
{"part": "indexer", "capture": "m4-layer2-262144.npz", "rows": 1, "keys": 131200, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 20, "median_us": {"stock": 1373.4, "split": 1243.2, "short_dense": 1135.85, "combined": 992.75}, "peak_extra_bytes": {"stock": 843480, "split": 395288, "short_dense": 794460, "combined": 346268}, "exact": true, "trials_us": {"stock": [1447.5, 1481.6, 1266.0, 1124.5, 1635.2, 1409.0, 1465.8, 1508.5, 1493.8, 1498.6, 1497.2, 1510.8, 1337.8, 1213.2, 1133.3, 1158.6, 1221.7, 1017.0, 956.5, 1055.5], "split": [1293.2, 1319.9, 1256.1, 1430.1, 1305.2, 1026.2, 1334.0, 1252.4, 1328.4, 1332.0, 1083.3, 1333.3, 1043.5, 1234.0, 1081.6, 1098.5, 1030.6, 812.8, 845.8, 965.8], "short_dense": [1131.5, 1121.6, 1161.4, 1167.7, 1145.3, 1017.1, 1177.5, 943.7, 1140.2, 1249.8, 949.3, 1202.2, 1092.2, 1159.0, 1219.1, 1199.4, 938.7, 920.8, 965.8, 917.8], "combined": [995.8, 990.6, 1002.3, 1025.6, 994.9, 979.9, 1022.7, 835.2, 822.0, 810.4, 813.8, 1017.3, 1053.2, 1041.0, 1048.8, 1033.9, 796.8, 799.6, 787.6, 793.4]}}
{"part": "select", "capture": "m4-layer2-262144.npz", "rows": 2, "keys": 131200, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 20, "median_us": {"stock": 367.0, "split": 264.25}, "peak_extra_bytes": {"stock": 931096, "split": 69644}, "exact": true, "trials_us": {"stock": [539.8, 608.7, 615.2, 679.5, 614.9, 615.5, 634.7, 584.3, 372.9, 360.1, 364.2, 361.5, 350.6, 366.8, 348.0, 351.2, 364.5, 357.0, 367.2, 354.4], "split": [474.7, 474.0, 476.8, 512.0, 463.0, 460.6, 400.7, 382.0, 256.4, 265.8, 254.7, 262.7, 271.5, 256.2, 249.4, 246.1, 258.3, 262.0, 255.6, 258.7]}}
{"part": "indexer", "capture": "m4-layer2-262144.npz", "rows": 2, "keys": 131200, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 20, "median_us": {"stock": 803.4, "split": 710.25, "short_dense": 696.35, "combined": 607.7}, "peak_extra_bytes": {"stock": 18855708, "split": 18027032, "short_dense": 2177068, "combined": 1299236}, "exact": true, "trials_us": {"stock": [814.8, 802.7, 833.8, 811.0, 804.1, 802.3, 836.5, 794.5, 795.1, 797.5, 799.6, 806.5, 806.2, 797.8, 793.8, 801.5, 791.9, 833.4, 897.1, 826.5], "split": [714.4, 693.4, 708.1, 725.0, 710.0, 693.4, 718.3, 713.5, 701.5, 728.2, 711.7, 705.9, 705.1, 701.9, 710.5, 719.2, 704.0, 705.8, 715.2, 740.6], "short_dense": [694.8, 711.9, 689.0, 737.8, 756.8, 695.1, 694.0, 689.2, 689.8, 699.2, 688.4, 687.4, 703.0, 703.6, 736.9, 678.7, 681.7, 702.4, 702.4, 697.6], "combined": [599.0, 640.0, 589.2, 609.0, 607.2, 605.5, 613.2, 613.5, 622.0, 641.8, 594.0, 604.1, 582.7, 578.1, 608.2, 635.9, 602.2, 611.6, 600.9, 619.5]}}
{"part": "select", "capture": "m4-layer2-262144.npz", "rows": 4, "keys": 131200, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 20, "median_us": {"stock": 627.4, "split": 475.2}, "peak_extra_bytes": {"stock": 1715872, "split": 139276}, "exact": true, "trials_us": {"stock": [643.5, 633.5, 639.5, 653.2, 653.2, 639.2, 632.0, 653.8, 636.4, 622.8, 642.5, 355.9, 356.3, 352.1, 358.8, 348.7, 364.8, 379.1, 362.8, 368.2], "split": [484.0, 604.9, 480.9, 476.7, 486.3, 477.2, 492.0, 477.2, 484.2, 473.7, 500.7, 273.9, 263.5, 261.6, 255.6, 246.2, 259.2, 259.5, 312.9, 263.7]}}
{"part": "indexer", "capture": "m4-layer2-262144.npz", "rows": 4, "keys": 131200, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 20, "median_us": {"stock": 1099.45, "split": 1004.1, "short_dense": 969.55, "combined": 884.7}, "peak_extra_bytes": {"stock": 37548468, "split": 35988512, "short_dense": 4142024, "combined": 2565684}, "exact": true, "trials_us": {"stock": [1129.9, 1262.2, 1121.8, 1072.6, 1087.2, 1121.8, 1084.2, 1158.5, 1097.5, 1092.6, 1104.8, 1096.7, 1096.7, 1101.4, 1094.1, 1103.8, 1088.9, 1135.8, 1109.4, 1087.5], "split": [1086.2, 998.0, 1066.3, 968.1, 999.2, 1033.5, 1007.8, 1016.9, 996.6, 1041.9, 997.5, 1016.5, 993.8, 1008.0, 984.5, 1030.0, 1005.2, 1003.0, 998.7, 988.2], "short_dense": [980.0, 975.2, 990.3, 947.6, 1040.0, 981.2, 967.8, 982.4, 970.2, 972.3, 971.1, 968.8, 1026.2, 967.7, 957.4, 968.9, 965.2, 964.0, 954.3, 954.5], "combined": [886.2, 886.1, 870.1, 870.5, 873.9, 882.4, 875.9, 885.6, 888.8, 884.4, 889.2, 885.5, 959.8, 876.6, 924.8, 869.8, 894.1, 885.0, 866.0, 877.7]}}
{"part": "select", "capture": "m4-layer2-262144.npz", "rows": 8, "keys": 131200, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 20, "median_us": {"stock": 365.05, "split": 266.85}, "peak_extra_bytes": {"stock": 1102526, "split": 278540}, "exact": true, "trials_us": {"stock": [360.2, 905.9, 371.0, 364.4, 361.9, 356.2, 359.9, 367.4, 360.2, 357.8, 361.0, 376.2, 368.4, 368.8, 365.7, 373.5, 369.0, 362.6, 359.8, 372.8], "split": [260.3, 257.4, 268.3, 267.0, 271.6, 261.0, 274.0, 257.7, 257.8, 270.2, 262.0, 284.4, 288.8, 260.0, 266.3, 269.7, 285.1, 266.7, 230.9, 278.0]}}
{"part": "indexer", "capture": "m4-layer2-262144.npz", "rows": 8, "keys": 131200, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 20, "median_us": {"stock": 1691.9, "split": 1595.1, "short_dense": 1543.1, "combined": 1457.3}, "peak_extra_bytes": {"stock": 72489666, "split": 71665712, "short_dense": 5660390, "combined": 4836436}, "exact": true, "trials_us": {"stock": [1695.0, 1691.3, 1698.5, 1686.1, 1694.0, 1674.7, 1703.4, 1682.2, 1694.2, 1676.3, 1688.4, 1678.1, 1688.3, 1670.0, 1669.0, 1695.7, 1703.4, 1724.2, 1698.0, 1692.5], "split": [1603.2, 1583.7, 1586.7, 1589.0, 1606.2, 1578.5, 1595.4, 1583.5, 1599.3, 1597.8, 1614.1, 1594.4, 1594.8, 1586.2, 1590.2, 1624.2, 1601.1, 1603.3, 1603.5, 1572.5], "short_dense": [1544.0, 1548.8, 1516.6, 1546.3, 1550.5, 1601.9, 1575.5, 1529.9, 1518.0, 1556.4, 1523.6, 1528.9, 1510.9, 1524.6, 1544.4, 1541.8, 1532.5, 1542.2, 1555.9, 1647.2], "combined": [1411.5, 1457.5, 1483.4, 1462.2, 1428.6, 1539.9, 1444.8, 1436.8, 1468.6, 1456.4, 1481.8, 1457.1, 1456.2, 1415.7, 1503.6, 1445.2, 1437.9, 1507.5, 1496.1, 1460.9]}}
{"part": "select", "capture": "m4-layer2-262144.npz", "rows": 9, "keys": 131200, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 20, "median_us": {"stock": 786.7, "split": 288.9}, "peak_extra_bytes": {"stock": 32772, "split": 180236}, "exact": true, "trials_us": {"stock": [1557.5, 1777.9, 1551.0, 1274.3, 900.9, 783.5, 803.8, 785.6, 788.9, 778.4, 786.5, 774.1, 775.5, 786.4, 781.5, 786.9, 789.4, 776.9, 780.2, 796.2], "split": [421.2, 425.0, 437.9, 419.4, 283.7, 290.4, 289.5, 277.5, 306.4, 260.7, 279.0, 276.6, 276.8, 277.2, 284.4, 288.3, 428.7, 290.3, 340.8, 286.5]}}
{"part": "indexer", "capture": "m4-layer2-262144.npz", "rows": 9, "keys": 131200, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 20, "median_us": {"stock": 2393.0, "split": 1896.25}, "peak_extra_bytes": {"stock": 80349444, "split": 80496908}, "exact": true, "trials_us": {"stock": [2447.6, 2380.0, 2391.6, 2385.6, 2393.1, 2377.5, 2408.2, 2392.7, 2392.9, 2459.7, 2393.2, 2385.8, 2403.3, 2535.7, 2392.8, 2428.0, 2379.0, 2404.2, 2381.1, 2416.6], "split": [1920.3, 1873.7, 1886.8, 1901.0, 1894.5, 1879.5, 1899.3, 1896.5, 1907.2, 1896.5, 1892.7, 1969.9, 1898.2, 1884.9, 1896.0, 1870.9, 1904.4, 1881.1, 1894.9, 1993.7]}}
{"part": "select", "capture": "m4-layer2-262144.npz", "rows": 16, "keys": 131200, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 20, "median_us": {"stock": 779.75, "split": 292.0}, "peak_extra_bytes": {"stock": 32772, "split": 294924}, "exact": true, "trials_us": {"stock": [894.1, 1307.4, 788.8, 784.5, 780.0, 782.3, 784.5, 772.2, 770.7, 794.6, 779.5, 779.2, 769.0, 757.3, 777.0, 781.3, 778.7, 792.8, 778.1, 773.6], "split": [791.8, 812.1, 288.5, 375.0, 292.5, 280.8, 293.5, 287.6, 296.5, 804.9, 291.5, 289.2, 361.0, 296.8, 285.2, 301.7, 285.9, 286.3, 290.1, 284.0]}}
{"part": "indexer", "capture": "m4-layer2-262144.npz", "rows": 16, "keys": 131200, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 20, "median_us": {"stock": 3925.1, "split": 3488.8}, "peak_extra_bytes": {"stock": 142790660, "split": 143052812}, "exact": true, "trials_us": {"stock": [4523.7, 4713.1, 3731.4, 3975.2, 4231.0, 3998.2, 3867.5, 3723.7, 4293.2, 3875.0, 3836.9, 4076.2, 3862.4, 3790.6, 3791.5, 3800.0, 3713.2, 4194.6, 4117.6, 4570.4], "split": [4118.0, 4143.2, 3502.8, 3346.4, 3284.1, 3343.5, 3470.2, 3561.8, 4153.2, 3213.6, 3499.9, 3960.6, 3307.9, 3297.3, 3576.0, 3477.7, 3347.2, 3328.9, 3583.2, 3771.5]}}
{"part": "select", "capture": "m4-layer2-393216.npz", "rows": 1, "keys": 196736, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 20, "median_us": {"stock": 577.1, "split": 392.85}, "peak_extra_bytes": {"stock": 671500, "split": 34828}, "exact": true, "trials_us": {"stock": [861.4, 905.3, 897.7, 580.2, 624.2, 654.4, 587.7, 574.0, 640.0, 652.9, 620.2, 556.7, 567.4, 550.5, 560.4, 542.6, 556.6, 457.1, 450.6, 428.1], "split": [793.2, 783.0, 404.8, 413.1, 399.6, 385.6, 387.2, 401.0, 360.7, 411.1, 390.2, 395.5, 383.8, 511.2, 370.2, 377.0, 378.4, 453.4, 289.2, 290.2]}}
{"part": "indexer", "capture": "m4-layer2-393216.npz", "rows": 1, "keys": 196736, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 20, "median_us": {"stock": 852.35, "split": 720.4, "short_dense": 709.75, "combined": 585.4}, "peak_extra_bytes": {"stock": 1195800, "split": 0, "short_dense": 1114012, "combined": 475292}, "exact": true, "trials_us": {"stock": [853.2, 848.0, 859.0, 854.3, 865.9, 817.5, 915.8, 909.1, 846.4, 851.5, 898.9, 842.5, 873.1, 841.8, 859.0, 842.0, 851.1, 847.5, 877.9, 846.2], "split": [728.3, 704.2, 791.9, 738.2, 717.0, 712.9, 726.9, 727.8, 714.7, 724.4, 720.7, 720.1, 735.5, 750.5, 715.2, 710.5, 715.5, 727.0, 719.5, 716.0], "short_dense": [698.7, 710.2, 709.7, 683.0, 703.2, 711.7, 709.8, 767.2, 725.5, 779.4, 711.6, 683.8, 685.3, 736.4, 698.1, 715.5, 700.7, 686.7, 714.8, 693.2], "combined": [593.9, 583.1, 580.7, 572.1, 583.6, 574.5, 582.8, 619.8, 642.1, 587.7, 599.5, 571.9, 667.8, 576.6, 604.9, 587.2, 590.5, 570.1, 598.2, 572.7]}}
{"part": "select", "capture": "m4-layer2-393216.npz", "rows": 2, "keys": 196736, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 20, "median_us": {"stock": 847.65, "split": 565.05}, "peak_extra_bytes": {"stock": 1291640, "split": 69644}, "exact": true, "trials_us": {"stock": [865.2, 817.5, 903.0, 821.2, 860.4, 820.7, 870.8, 871.6, 853.8, 817.9, 857.0, 813.4, 843.3, 814.5, 882.5, 852.0, 924.7, 474.7, 497.0, 473.5], "split": [568.0, 566.7, 598.0, 572.5, 554.1, 628.7, 555.7, 560.6, 562.6, 579.7, 574.5, 557.8, 565.7, 567.5, 564.4, 569.0, 305.8, 315.8, 314.9, 305.7]}}
{"part": "indexer", "capture": "m4-layer2-393216.npz", "rows": 2, "keys": 196736, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 20, "median_us": {"stock": 1859.5, "split": 1745.9, "short_dense": 1045.3, "combined": 886.9}, "peak_extra_bytes": {"stock": 26837838, "split": 24222900, "short_dense": 2959496, "combined": 82188}, "exact": true, "trials_us": {"stock": [1865.6, 1893.9, 1859.7, 1885.0, 1858.5, 1864.2, 1859.3, 1948.3, 1843.8, 1855.0, 1850.5, 1851.8, 1881.2, 1935.0, 1837.8, 1866.1, 1837.8, 1851.9, 1846.1, 2007.8], "split": [1808.2, 1723.5, 1758.6, 1835.2, 1758.8, 1729.0, 1762.9, 1735.7, 1753.8, 1720.8, 1752.0, 1734.5, 1763.8, 1707.6, 1749.1, 1707.7, 1742.7, 1736.8, 1732.0, 1883.6], "short_dense": [1048.8, 1030.9, 1060.5, 1032.4, 1073.9, 1038.6, 1104.8, 1044.9, 1043.3, 1025.5, 1052.1, 1032.3, 1052.4, 1039.2, 1057.3, 1021.8, 1047.1, 1051.2, 1045.7, 1025.0], "combined": [885.5, 880.2, 896.2, 877.6, 881.1, 876.0, 913.1, 946.9, 894.8, 879.9, 904.6, 888.3, 907.4, 939.2, 899.9, 877.2, 875.6, 876.8, 889.8, 883.3]}}
{"part": "select", "capture": "m4-layer2-393216.npz", "rows": 4, "keys": 196736, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 20, "median_us": {"stock": 897.65, "split": 560.95}, "peak_extra_bytes": {"stock": 2501200, "split": 139276}, "exact": true, "trials_us": {"stock": [1107.8, 904.0, 929.7, 890.7, 918.6, 870.0, 906.6, 876.5, 902.1, 909.0, 897.9, 838.3, 879.2, 905.6, 897.4, 886.5, 893.7, 870.4, 985.0, 857.6], "split": [841.1, 572.6, 560.4, 561.5, 581.0, 571.8, 558.7, 555.6, 593.0, 569.3, 553.8, 542.8, 594.6, 587.0, 543.9, 556.8, 548.6, 549.2, 559.9, 565.2]}}
{"part": "indexer", "capture": "m4-layer2-393216.npz", "rows": 4, "keys": 196736, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 20, "median_us": {"stock": 3459.95, "split": 3007.55, "short_dense": 1573.6, "combined": 1357.4}, "peak_extra_bytes": {"stock": 55805496, "split": 53787676, "short_dense": 2527308, "combined": 3597876}, "exact": true, "trials_us": {"stock": [4728.8, 4262.5, 3989.0, 3832.8, 3525.7, 3466.7, 3753.1, 3481.3, 3079.8, 3072.9, 3478.8, 3008.6, 3028.4, 3453.2, 2978.0, 3375.9, 3235.6, 3048.5, 3114.5, 3525.4], "split": [4642.0, 3905.2, 3677.1, 3375.0, 3138.6, 3093.9, 3022.0, 2993.1, 2895.4, 2938.6, 2881.1, 2950.9, 2836.2, 2859.2, 3351.7, 2972.6, 3301.6, 2926.7, 3051.6, 2851.5], "short_dense": [3440.5, 2485.4, 1983.9, 2177.4, 1870.9, 1838.8, 1635.8, 1544.8, 1566.2, 1587.9, 1557.6, 1567.3, 1550.5, 1526.3, 1542.9, 1527.5, 1572.2, 1607.6, 1575.0, 1534.2], "combined": [2612.9, 2618.0, 1801.0, 1851.7, 1631.4, 1603.1, 1425.9, 1453.6, 1350.0, 1365.0, 1356.4, 1349.7, 1358.4, 1334.6, 1330.2, 1330.6, 1342.0, 1347.3, 1356.0, 1354.0]}}
{"part": "select", "capture": "m4-layer2-393216.npz", "rows": 8, "keys": 196736, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 20, "median_us": {"stock": 496.7, "split": 318.65}, "peak_extra_bytes": {"stock": 1102522, "split": 278540}, "exact": true, "trials_us": {"stock": [913.8, 486.2, 495.2, 475.4, 501.1, 480.8, 509.7, 880.6, 1033.0, 494.2, 518.5, 473.7, 509.7, 490.7, 492.9, 468.2, 505.0, 498.2, 524.9, 477.0], "split": [327.6, 409.4, 312.3, 306.1, 777.2, 882.4, 318.7, 806.6, 336.2, 321.8, 318.2, 317.5, 305.7, 553.3, 320.5, 315.5, 318.6, 313.2, 312.5, 304.9]}}
{"part": "indexer", "capture": "m4-layer2-393216.npz", "rows": 8, "keys": 196736, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 20, "median_us": {"stock": 5134.6, "split": 4990.0, "short_dense": 2444.4, "combined": 2280.1}, "peak_extra_bytes": {"stock": 108141246, "split": 107317296, "short_dense": 7741154, "combined": 6917204}, "exact": true, "trials_us": {"stock": [5141.3, 5834.4, 5053.0, 5967.7, 5751.2, 5026.2, 5025.5, 4988.0, 5047.8, 5015.7, 5160.3, 5839.1, 5993.2, 5812.9, 5127.9, 5070.6, 5021.2, 5041.0, 5731.7, 5989.8], "split": [4950.8, 4963.7, 6039.6, 4943.5, 4987.5, 5083.8, 5028.8, 4919.1, 4892.0, 5011.5, 5055.9, 4998.4, 5048.1, 4992.5, 4947.5, 5069.1, 5409.7, 4946.8, 4898.6, 4969.3], "short_dense": [3476.0, 2575.7, 2467.7, 2410.8, 2438.7, 2510.2, 2428.8, 2390.2, 2426.0, 2413.5, 2458.5, 2428.7, 2439.7, 2483.0, 3330.0, 2649.2, 2431.6, 2466.6, 2449.1, 2411.8], "combined": [2236.9, 2278.1, 2244.8, 2339.1, 2283.9, 2416.4, 2242.6, 2263.0, 2305.6, 2266.0, 2532.0, 2290.4, 2254.4, 2498.2, 2252.8, 2252.3, 2457.1, 2375.6, 2282.1, 2251.1]}}
{"part": "select", "capture": "m4-layer2-393216.npz", "rows": 9, "keys": 196736, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 20, "median_us": {"stock": 1113.75, "split": 348.45}, "peak_extra_bytes": {"stock": 32772, "split": 180236}, "exact": true, "trials_us": {"stock": [1506.3, 1497.3, 1316.5, 1127.1, 1110.3, 1109.6, 1100.5, 1125.6, 1113.8, 1118.2, 1115.0, 1110.6, 1101.5, 1113.7, 1121.4, 1110.8, 1101.6, 1112.8, 1132.9, 1112.0], "split": [419.5, 408.4, 346.3, 354.5, 348.2, 345.9, 339.8, 361.2, 333.7, 348.7, 397.2, 363.2, 344.0, 422.2, 339.6, 347.2, 339.3, 349.3, 341.0, 352.7]}}
{"part": "indexer", "capture": "m4-layer2-393216.npz", "rows": 9, "keys": 196736, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 20, "median_us": {"stock": 6346.15, "split": 5829.45}, "peak_extra_bytes": {"stock": 120457476, "split": 120604940}, "exact": true, "trials_us": {"stock": [6090.0, 6804.0, 6303.8, 7286.4, 6206.8, 6201.6, 6154.8, 6592.2, 6388.5, 6191.9, 6217.8, 6723.6, 6899.8, 6119.5, 6300.4, 6146.6, 6655.5, 6567.6, 6984.5, 7208.9], "split": [6353.9, 6471.3, 5359.2, 5897.7, 5721.2, 6249.3, 5404.7, 5972.8, 5407.5, 5380.0, 5761.2, 6539.2, 5354.5, 6461.2, 6456.4, 5433.6, 6068.7, 6276.2, 5331.9, 5454.7]}}
{"part": "select", "capture": "m4-layer2-393216.npz", "rows": 16, "keys": 196736, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 20, "median_us": {"stock": 1095.85, "split": 351.1}, "peak_extra_bytes": {"stock": 32772, "split": 294924}, "exact": true, "trials_us": {"stock": [1101.5, 1102.8, 1128.5, 1098.4, 1155.4, 1083.4, 1071.3, 1153.5, 1086.6, 1075.9, 1084.8, 1089.1, 1092.9, 1160.6, 1089.6, 1124.7, 1101.9, 1093.3, 1154.8, 1089.1], "split": [361.8, 356.1, 357.0, 359.6, 347.9, 360.7, 327.6, 329.0, 343.1, 345.0, 338.5, 329.8, 342.0, 351.9, 351.4, 368.2, 343.9, 366.0, 350.8, 352.8]}}
{"part": "indexer", "capture": "m4-layer2-393216.npz", "rows": 16, "keys": 196736, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 20, "median_us": {"stock": 6500.9, "split": 5623.4}, "peak_extra_bytes": {"stock": 214093828, "split": 214355980}, "exact": true, "trials_us": {"stock": [6240.7, 6448.9, 7323.3, 7779.2, 8353.2, 8175.6, 7423.6, 6436.1, 6630.4, 6176.5, 6529.5, 6589.4, 6599.6, 6146.2, 5986.8, 5968.8, 6034.0, 6472.3, 5698.0, 6663.2], "split": [5894.6, 6572.3, 6245.0, 7091.1, 7340.4, 6436.8, 5563.0, 5683.8, 5838.7, 5540.0, 5305.9, 5294.4, 5778.0, 5223.8, 5229.2, 5913.9, 5218.1, 5007.9, 5472.7, 5485.7]}}
{"part": "select", "capture": "m4-layer2-524288.npz", "rows": 1, "keys": 262272, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 20, "median_us": {"stock": 482.0, "split": 337.8}, "peak_extra_bytes": {"stock": 269122, "split": 34828}, "exact": true, "trials_us": {"stock": [503.2, 483.5, 508.8, 477.4, 636.2, 964.5, 505.4, 477.3, 505.0, 475.0, 480.5, 455.5, 454.9, 511.0, 506.8, 463.0, 473.1, 529.9, 467.0, 467.2], "split": [341.5, 334.6, 345.5, 330.3, 340.7, 342.3, 337.9, 338.5, 381.4, 335.2, 326.6, 361.6, 312.9, 423.9, 339.3, 322.2, 325.8, 322.2, 331.0, 337.7]}}
{"part": "indexer", "capture": "m4-layer2-524288.npz", "rows": 1, "keys": 262272, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 20, "median_us": {"stock": 1039.75, "split": 924.05, "short_dense": 841.0, "combined": 733.1}, "peak_extra_bytes": {"stock": 922430, "split": 0, "short_dense": 842706, "combined": 608412}, "exact": true, "trials_us": {"stock": [1193.1, 1297.2, 1331.0, 1202.2, 1227.8, 1146.8, 1171.9, 996.9, 1020.7, 1031.4, 1066.4, 1007.5, 1036.8, 979.5, 1042.7, 983.5, 1056.5, 979.8, 1028.5, 1006.2], "split": [1085.4, 1152.8, 1086.6, 1032.7, 1038.3, 1080.2, 933.2, 909.8, 981.0, 971.5, 911.1, 886.1, 950.3, 891.6, 914.9, 876.4, 874.6, 876.6, 877.9, 870.5], "short_dense": [1059.3, 1032.8, 956.3, 942.6, 975.2, 920.2, 845.8, 835.0, 826.5, 858.1, 840.4, 808.7, 824.6, 883.2, 823.7, 817.1, 813.8, 829.5, 841.6, 814.8], "combined": [923.1, 884.2, 834.0, 825.6, 806.0, 798.5, 750.1, 718.4, 748.2, 745.3, 723.4, 716.3, 712.1, 696.7, 696.0, 687.3, 732.7, 733.5, 706.5, 712.5]}}
{"part": "select", "capture": "m4-layer2-524288.npz", "rows": 2, "keys": 262272, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 20, "median_us": {"stock": 479.1, "split": 328.75}, "peak_extra_bytes": {"stock": 538058, "split": 69644}, "exact": true, "trials_us": {"stock": [1082.2, 1062.2, 1101.3, 831.1, 860.0, 684.7, 494.4, 465.8, 496.5, 458.2, 486.9, 474.2, 484.0, 458.6, 464.9, 457.2, 470.5, 448.4, 472.7, 459.2], "split": [928.3, 605.8, 616.8, 589.6, 904.9, 608.0, 326.8, 317.6, 319.9, 324.0, 328.8, 318.5, 328.7, 337.6, 312.7, 381.9, 305.2, 327.6, 325.5, 399.4]}}
{"part": "indexer", "capture": "m4-layer2-524288.npz", "rows": 2, "keys": 262272, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 20, "median_us": {"stock": 2253.05, "split": 2182.0, "short_dense": 1185.2, "combined": 1060.95}, "peak_extra_bytes": {"stock": 36288462, "split": 35577334, "short_dense": 2799834, "combined": 2265892}, "exact": true, "trials_us": {"stock": [2256.8, 2243.9, 2265.2, 2249.8, 2290.1, 2245.5, 2249.1, 2296.0, 2239.7, 2227.5, 2256.3, 2248.7, 2263.8, 2329.3, 2299.6, 2261.6, 2269.1, 2233.0, 2247.6, 2216.1], "split": [2212.8, 2176.9, 2216.0, 2150.0, 2170.8, 2179.0, 2188.4, 2198.5, 2181.1, 2174.3, 2197.1, 2177.0, 2200.6, 2132.0, 2174.9, 2182.9, 2183.3, 2182.9, 2216.8, 2136.6], "short_dense": [1216.5, 1176.0, 1226.8, 1177.8, 1197.9, 1182.6, 1218.7, 1181.6, 1187.8, 1170.7, 1189.5, 1173.1, 1198.2, 1166.2, 1181.4, 1191.8, 1195.9, 1176.7, 1205.8, 1155.3], "combined": [1083.4, 1047.4, 1087.2, 1052.5, 1071.8, 1083.0, 1059.3, 1062.6, 1049.8, 1049.0, 1071.2, 1039.9, 1051.3, 1035.0, 1073.2, 1066.5, 1080.2, 1138.7, 1050.5, 1039.6]}}
{"part": "select", "capture": "m4-layer2-524288.npz", "rows": 4, "keys": 262272, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 20, "median_us": {"stock": 506.6, "split": 311.85}, "peak_extra_bytes": {"stock": 1075930, "split": 139276}, "exact": true, "trials_us": {"stock": [850.8, 844.8, 855.0, 852.7, 870.0, 845.2, 855.1, 465.1, 482.6, 467.7, 484.5, 472.5, 482.1, 523.8, 554.8, 477.2, 553.6, 466.8, 489.4, 480.0], "split": [970.5, 963.9, 572.8, 908.2, 584.0, 576.0, 484.8, 309.6, 312.8, 299.4, 303.2, 324.7, 301.7, 301.8, 286.6, 307.0, 313.3, 302.5, 309.3, 310.9]}}
{"part": "indexer", "capture": "m4-layer2-524288.npz", "rows": 4, "keys": 262272, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 20, "median_us": {"stock": 3657.5, "split": 3570.3, "short_dense": 1796.6, "combined": 1634.25}, "peak_extra_bytes": {"stock": 72560350, "split": 68762610, "short_dense": 1034962, "combined": 4515380}, "exact": true, "trials_us": {"stock": [4046.1, 3658.1, 3647.5, 3639.5, 3636.0, 3641.2, 3624.6, 3646.7, 3662.0, 3694.8, 3722.9, 3646.3, 3696.4, 3642.2, 3656.9, 3666.5, 3627.1, 3988.2, 3715.6, 3788.5], "split": [3603.7, 3539.6, 3720.7, 3543.8, 3567.5, 3542.6, 3555.8, 3561.2, 3633.5, 3573.1, 3624.1, 3588.0, 3597.3, 3552.8, 3675.4, 3556.7, 3596.3, 3566.2, 3579.3, 3566.8], "short_dense": [1786.8, 1795.4, 1798.9, 1781.8, 1802.2, 1786.3, 1794.1, 1892.8, 1800.3, 1797.8, 2033.2, 1846.8, 1806.7, 1781.4, 1790.4, 1795.0, 1799.5, 1793.8, 1805.0, 1784.0], "combined": [1634.0, 1628.9, 1644.9, 1618.1, 1649.8, 1623.9, 1620.8, 1614.7, 1653.5, 1623.8, 1732.6, 1620.8, 1645.3, 1609.9, 1642.5, 1627.5, 1683.8, 1634.5, 1642.5, 1636.0]}}
{"part": "select", "capture": "m4-layer2-524288.npz", "rows": 8, "keys": 262272, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 20, "median_us": {"stock": 555.15, "split": 353.05}, "peak_extra_bytes": {"stock": 1102522, "split": 278540}, "exact": true, "trials_us": {"stock": [980.7, 934.2, 1143.1, 882.2, 974.3, 908.4, 938.0, 509.0, 542.4, 521.0, 573.0, 514.9, 569.1, 488.5, 515.2, 502.0, 529.8, 567.9, 526.4, 484.0], "split": [667.2, 684.6, 624.2, 665.5, 666.9, 640.2, 591.3, 353.8, 352.3, 356.2, 592.4, 349.5, 329.5, 340.6, 326.8, 315.8, 323.4, 323.6, 327.6, 319.0]}}
{"part": "indexer", "capture": "m4-layer2-524288.npz", "rows": 8, "keys": 262272, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 20, "median_us": {"stock": 6195.95, "split": 5536.95, "short_dense": 3060.9, "combined": 2953.05}, "peak_extra_bytes": {"stock": 138479672, "split": 137656302, "short_dense": 9838306, "combined": 9014356}, "exact": true, "trials_us": {"stock": [6173.2, 5577.5, 6319.1, 6327.8, 5577.5, 5972.8, 6253.2, 6588.5, 5826.1, 6195.9, 5764.6, 6579.0, 6088.4, 6196.0, 6236.0, 5544.4, 6148.4, 6556.8, 6317.3, 6363.0], "split": [5464.0, 5570.2, 5932.7, 5714.0, 5543.3, 5526.6, 5436.0, 5444.0, 5913.2, 5547.0, 5525.7, 5458.1, 6374.0, 5476.7, 5474.5, 5530.6, 5942.7, 5644.5, 6120.0, 5524.1], "short_dense": [4201.5, 3066.2, 3031.3, 3073.6, 3040.1, 3051.5, 2991.2, 3063.0, 3735.6, 3068.5, 3020.0, 3038.3, 3594.3, 3011.5, 3011.3, 3066.7, 3003.9, 3058.8, 4023.3, 3084.4], "combined": [2885.5, 2927.8, 3048.6, 3032.0, 3042.1, 3023.3, 2849.8, 2921.5, 3026.2, 2961.0, 2858.4, 2895.2, 3061.1, 2844.5, 2945.1, 3019.4, 2871.4, 2921.5, 2965.5, 3000.7]}}
{"part": "select", "capture": "m4-layer2-524288.npz", "rows": 9, "keys": 262272, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 20, "median_us": {"stock": 1409.15, "split": 379.85}, "peak_extra_bytes": {"stock": 32772, "split": 180236}, "exact": true, "trials_us": {"stock": [2003.0, 1924.5, 1892.9, 1905.7, 1401.5, 1497.3, 1407.3, 1406.4, 1402.0, 1428.2, 1419.7, 1415.2, 1404.6, 1405.9, 1407.3, 1420.2, 1411.0, 1386.3, 1386.6, 1380.2], "split": [430.6, 433.7, 439.4, 442.5, 375.3, 392.7, 371.7, 370.8, 378.1, 369.7, 369.5, 383.7, 412.2, 379.7, 376.2, 384.1, 380.0, 419.6, 353.1, 363.9]}}
{"part": "indexer", "capture": "m4-layer2-524288.npz", "rows": 9, "keys": 262272, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 20, "median_us": {"stock": 8176.6, "split": 7055.2}, "peak_extra_bytes": {"stock": 160532740, "split": 155502848}, "exact": true, "trials_us": {"stock": [7223.0, 8166.0, 8346.7, 8290.0, 7840.2, 8187.2, 8238.2, 7923.1, 7813.2, 7271.8, 7790.1, 7712.0, 7737.2, 7961.8, 8325.9, 8782.1, 8988.9, 9099.0, 9039.7, 8699.7], "split": [7127.5, 7692.7, 7057.2, 7497.4, 6400.5, 6773.9, 7053.2, 6805.7, 6692.2, 6824.8, 6182.4, 7022.4, 6597.7, 6758.3, 7881.8, 7612.0, 8026.3, 8522.5, 7204.5, 7587.0]}}
{"part": "select", "capture": "m4-layer2-524288.npz", "rows": 16, "keys": 262272, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 20, "median_us": {"stock": 1424.25, "split": 393.2}, "peak_extra_bytes": {"stock": 32772, "split": 294924}, "exact": true, "trials_us": {"stock": [1457.7, 1411.6, 1427.5, 1416.1, 1412.3, 1424.7, 1411.3, 1443.3, 1421.5, 1448.2, 1410.8, 1426.6, 1413.2, 1456.7, 1419.5, 1423.8, 1426.5, 1422.5, 1428.8, 1569.6], "split": [378.4, 388.2, 396.1, 386.8, 458.0, 394.8, 441.5, 409.6, 381.4, 391.1, 385.8, 446.6, 375.3, 402.7, 385.8, 398.2, 391.6, 404.2, 379.8, 395.5]}}
{"part": "indexer", "capture": "m4-layer2-524288.npz", "rows": 16, "keys": 262272, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 20, "median_us": {"stock": 8992.35, "split": 8250.2}, "peak_extra_bytes": {"stock": 285396996, "split": 285659148}, "exact": true, "trials_us": {"stock": [9605.3, 11488.9, 12970.3, 11038.1, 10487.4, 9333.7, 9634.5, 8898.3, 9827.7, 8632.0, 9012.7, 8972.0, 8938.0, 8884.0, 8499.6, 9528.7, 8535.0, 8702.8, 8784.8, 8659.2], "split": [8784.5, 9804.3, 10688.8, 12112.2, 8688.8, 8562.9, 8126.7, 8537.9, 8313.7, 7546.5, 7450.4, 7494.5, 8228.2, 8285.2, 7433.0, 7629.8, 8126.9, 8272.2, 8083.7, 7627.6]}}
{"part": "select", "capture": "m4-layer2-393216-coherent16.npz", "rows": 16, "keys": 196693, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 20, "median_us": {"stock": 1786.1, "split": 484.5}, "peak_extra_bytes": {"stock": 32772, "split": 294924}, "exact": true, "trials_us": {"stock": [1770.7, 1772.5, 1910.1, 1770.0, 1783.5, 1791.5, 1788.2, 1765.4, 1766.9, 1758.5, 2248.3, 1768.4, 1766.8, 2137.8, 2055.0, 1802.8, 1808.6, 1911.9, 1801.2, 1784.0], "split": [457.8, 457.4, 441.8, 461.7, 468.9, 501.2, 484.2, 474.5, 457.0, 484.8, 473.8, 481.0, 486.1, 493.2, 498.9, 502.7, 560.2, 526.8, 490.9, 514.7]}}
{"part": "indexer", "capture": "m4-layer2-393216-coherent16.npz", "rows": 16, "keys": 196693, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 20, "median_us": {"stock": 6757.9, "split": 6064.6}, "peak_extra_bytes": {"stock": 214059684, "split": 214321836}, "exact": true, "trials_us": {"stock": [7950.2, 7338.7, 7358.4, 7311.1, 7232.4, 6872.2, 6818.2, 6314.2, 6917.4, 6619.2, 7085.9, 6772.5, 6660.5, 6457.1, 6045.0, 6566.9, 6224.0, 6634.2, 6254.2, 6743.3], "split": [6842.0, 7074.1, 5659.3, 6626.3, 5897.6, 6187.3, 5900.2, 6203.5, 6067.1, 5278.6, 6071.8, 6149.1, 6062.1, 6018.4, 6049.2, 6217.9, 5315.8, 5680.5, 6140.2, 5286.4]}}
~~~

#### File short-pilot-b.jsonl

~~~jsonl
{"part": "select", "capture": "m4-layer2-262144.npz", "rows": 16, "keys": 131200, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 20, "median_us": {"stock": 940.15, "split": 335.2}, "peak_extra_bytes": {"stock": 32772, "split": 294924}, "exact": true, "trials_us": {"stock": [1820.8, 1232.3, 1227.4, 1234.3, 1416.4, 964.5, 942.9, 943.4, 949.8, 913.7, 945.4, 937.4, 923.5, 925.7, 921.2, 862.5, 852.2, 825.0, 807.1, 841.0], "split": [762.2, 450.7, 388.8, 386.0, 762.6, 370.8, 363.2, 335.4, 330.5, 321.8, 335.0, 331.0, 325.6, 394.8, 429.0, 324.8, 314.5, 312.5, 300.6, 301.0]}}
{"part": "indexer", "capture": "m4-layer2-262144.npz", "rows": 16, "keys": 131200, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 20, "median_us": {"stock": 3784.1, "split": 3325.75}, "peak_extra_bytes": {"stock": 137498624, "split": 143052812}, "exact": true, "trials_us": {"stock": [3745.5, 3713.5, 3717.7, 3922.3, 3772.8, 3783.9, 3784.3, 3735.0, 4045.6, 3746.5, 3733.4, 3746.5, 3799.6, 3846.5, 3773.8, 3974.5, 4217.2, 3823.8, 3805.4, 3803.7], "split": [3269.5, 3213.5, 3201.5, 3387.9, 3466.8, 3219.1, 3336.7, 3454.5, 3310.8, 3308.0, 3300.5, 3360.5, 3286.4, 3314.8, 3647.7, 3397.4, 3372.8, 3527.4, 3311.4, 3489.0]}}
{"part": "select", "capture": "m4-layer2-262144.npz", "rows": 9, "keys": 131200, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 20, "median_us": {"stock": 823.5, "split": 315.35}, "peak_extra_bytes": {"stock": 32772, "split": 180236}, "exact": true, "trials_us": {"stock": [1544.7, 1271.4, 1285.8, 1603.1, 1595.4, 1321.3, 1276.9, 822.0, 825.0, 798.3, 792.9, 790.5, 785.6, 853.4, 783.4, 785.7, 923.0, 795.4, 781.1, 791.6], "split": [410.0, 418.4, 577.9, 479.0, 473.5, 478.6, 433.8, 358.2, 301.1, 315.8, 303.0, 321.1, 278.8, 288.7, 283.2, 314.9, 299.7, 303.3, 298.0, 264.5]}}
{"part": "indexer", "capture": "m4-layer2-262144.npz", "rows": 9, "keys": 131200, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 20, "median_us": {"stock": 4971.7, "split": 4493.35}, "peak_extra_bytes": {"stock": 76613880, "split": 77498632}, "exact": true, "trials_us": {"stock": [4835.0, 4741.1, 5470.5, 4680.2, 5250.1, 4726.5, 4739.5, 5496.6, 4751.0, 4834.6, 5178.5, 5382.7, 5288.2, 4496.8, 4413.7, 4433.7, 5184.0, 5110.4, 5153.3, 5108.4], "split": [4368.9, 4299.9, 4326.0, 4964.5, 4927.3, 5060.6, 4264.8, 4920.8, 4289.4, 4499.3, 4550.5, 4309.3, 5135.2, 3995.0, 4487.4, 3908.3, 4727.4, 4705.7, 3910.5, 4561.0]}}
{"part": "select", "capture": "m4-layer2-262144.npz", "rows": 8, "keys": 131200, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 20, "median_us": {"stock": 506.55, "split": 319.85}, "peak_extra_bytes": {"stock": 1102522, "split": 278540}, "exact": true, "trials_us": {"stock": [984.5, 747.3, 801.5, 745.1, 770.6, 747.5, 1023.9, 471.0, 534.6, 469.6, 523.4, 479.2, 523.0, 470.5, 490.1, 443.0, 482.4, 408.6, 475.5, 444.1], "split": [813.2, 854.2, 516.3, 518.0, 527.3, 516.2, 820.9, 345.7, 320.2, 319.5, 318.2, 320.6, 310.4, 314.0, 281.0, 290.1, 293.2, 277.2, 289.6, 287.3]}}
{"part": "indexer", "capture": "m4-layer2-262144.npz", "rows": 8, "keys": 131200, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 20, "median_us": {"stock": 4112.15, "split": 3442.5, "short_dense": 1794.05, "combined": 1656.55}, "peak_extra_bytes": {"stock": 67998350, "split": 68777970, "short_dense": 5644002, "combined": 4820052}, "exact": true, "trials_us": {"stock": [3583.8, 4187.7, 4146.3, 4049.8, 3638.6, 3960.4, 4544.0, 4224.0, 4290.5, 4107.6, 4109.5, 4225.7, 4242.5, 4008.0, 3562.4, 4114.8, 3584.5, 4197.5, 3585.9, 4125.8], "split": [3417.1, 3439.0, 3416.1, 3455.7, 3415.8, 3459.8, 3991.6, 3430.3, 3422.0, 3446.0, 3411.8, 3446.4, 4004.2, 3468.3, 4090.8, 3593.0, 3401.2, 3493.0, 3402.5, 3403.5], "short_dense": [1784.0, 1818.5, 1774.7, 1799.7, 1784.4, 1788.4, 1784.6, 1849.0, 2423.3, 1822.8, 1783.2, 1784.9, 1785.2, 1830.7, 1763.1, 1825.7, 1757.1, 1828.8, 2121.1, 1808.2], "combined": [1659.9, 1621.5, 1656.5, 1629.8, 1656.6, 1623.5, 1646.1, 1628.3, 1669.8, 1656.4, 1645.9, 1608.2, 1660.7, 1667.0, 1673.5, 1669.3, 1674.6, 1713.5, 1666.2, 1638.7]}}
{"part": "select", "capture": "m4-layer2-262144.npz", "rows": 4, "keys": 131200, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 20, "median_us": {"stock": 511.15, "split": 308.8}, "peak_extra_bytes": {"stock": 1714608, "split": 139276}, "exact": true, "trials_us": {"stock": [995.0, 975.5, 799.7, 866.9, 797.4, 753.9, 772.0, 731.0, 542.9, 487.1, 522.1, 476.3, 498.9, 467.5, 500.2, 450.8, 467.2, 460.9, 460.0, 453.6], "split": [812.7, 812.2, 511.0, 520.8, 505.6, 508.9, 505.6, 518.9, 297.2, 331.0, 296.3, 286.0, 280.7, 286.1, 281.0, 277.6, 267.8, 268.4, 263.8, 320.4]}}
{"part": "indexer", "capture": "m4-layer2-262144.npz", "rows": 4, "keys": 131200, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 20, "median_us": {"stock": 2297.4, "split": 2146.55, "short_dense": 1192.5, "combined": 1032.3}, "peak_extra_bytes": {"stock": 37111178, "split": 35585020, "short_dense": 4124616, "combined": 2549300}, "exact": true, "trials_us": {"stock": [2333.5, 2346.0, 2724.7, 2461.8, 2246.2, 2217.9, 2294.5, 2228.0, 2380.2, 2216.7, 2297.3, 2287.0, 2366.2, 2198.7, 2373.4, 2297.5, 2295.0, 2331.1, 2319.2, 2173.2], "split": [2224.6, 2700.8, 2091.6, 2084.9, 2212.1, 2036.5, 2232.6, 2016.1, 2225.2, 2020.8, 2201.5, 2034.1, 2285.1, 1984.3, 2237.9, 2021.4, 2218.2, 2039.1, 2316.8, 2013.3], "short_dense": [1187.7, 1262.4, 1303.9, 1182.0, 1217.9, 1257.7, 1198.0, 1196.6, 1425.4, 1161.9, 1192.4, 1171.2, 1192.6, 1156.3, 1172.3, 1167.6, 1193.5, 1172.0, 1602.3, 1175.1], "combined": [1149.3, 1171.5, 1065.0, 1054.7, 1031.8, 1086.6, 1050.9, 1032.8, 1024.6, 1004.9, 1033.5, 1019.3, 1003.1, 1014.1, 1068.5, 1008.1, 1034.5, 1001.2, 1020.2, 1017.4]}}
{"part": "select", "capture": "m4-layer2-262144.npz", "rows": 2, "keys": 131200, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 20, "median_us": {"stock": 538.55, "split": 299.55}, "peak_extra_bytes": {"stock": 914712, "split": 69644}, "exact": true, "trials_us": {"stock": [1003.9, 719.5, 866.7, 800.6, 766.8, 704.7, 844.1, 711.0, 734.0, 445.4, 511.4, 448.7, 475.3, 441.7, 462.2, 437.3, 565.7, 442.1, 460.4, 441.6], "split": [522.2, 526.7, 507.7, 597.5, 523.3, 529.2, 499.9, 491.9, 419.0, 307.3, 272.5, 285.0, 272.1, 285.2, 279.6, 272.1, 289.5, 288.5, 279.4, 291.8]}}
{"part": "indexer", "capture": "m4-layer2-262144.npz", "rows": 2, "keys": 131200, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 20, "median_us": {"stock": 1525.6, "split": 1338.6, "short_dense": 884.9, "combined": 725.7}, "peak_extra_bytes": {"stock": 18596602, "split": 17751548, "short_dense": 2062376, "combined": 1217316}, "exact": true, "trials_us": {"stock": [1550.4, 1548.7, 1527.2, 1524.0, 1564.2, 1451.5, 1546.9, 1564.9, 1551.5, 1606.1, 1461.2, 1455.1, 1599.8, 1507.7, 1484.8, 1654.9, 1521.8, 1510.9, 1516.3, 1517.0], "split": [1338.0, 1330.8, 1406.5, 1344.3, 1414.5, 1325.0, 1463.5, 1337.3, 1311.9, 1286.0, 1336.3, 1279.0, 1340.5, 1392.1, 1383.0, 1305.0, 1339.2, 1306.6, 1372.8, 1340.0], "short_dense": [902.5, 967.8, 939.6, 855.2, 991.6, 902.2, 908.9, 900.0, 888.3, 854.2, 911.9, 870.7, 860.4, 857.2, 881.5, 852.1, 862.2, 869.4, 926.7, 867.5], "combined": [738.0, 741.8, 768.9, 736.3, 754.8, 719.3, 749.1, 701.2, 723.9, 716.0, 722.1, 723.5, 715.8, 740.2, 717.8, 727.5, 730.3, 708.8, 728.7, 701.6]}}
{"part": "select", "capture": "m4-layer2-262144.npz", "rows": 1, "keys": 131200, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 20, "median_us": {"stock": 433.25, "split": 294.75}, "peak_extra_bytes": {"stock": 483020, "split": 34828}, "exact": true, "trials_us": {"stock": [735.9, 679.5, 703.4, 696.2, 733.2, 695.9, 657.2, 413.2, 442.8, 425.6, 447.7, 430.0, 436.5, 416.5, 424.0, 420.1, 423.0, 409.8, 404.2, 421.1], "split": [577.5, 495.4, 493.9, 496.8, 506.1, 509.2, 302.7, 293.5, 296.0, 291.8, 287.2, 301.2, 267.3, 285.0, 283.0, 277.0, 274.4, 296.4, 278.6, 272.5]}}
{"part": "indexer", "capture": "m4-layer2-262144.npz", "rows": 1, "keys": 131200, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 20, "median_us": {"stock": 708.05, "split": 588.0, "short_dense": 607.95, "combined": 493.55}, "peak_extra_bytes": {"stock": 841432, "split": 0, "short_dense": 794460, "combined": 311436}, "exact": true, "trials_us": {"stock": [706.0, 751.8, 736.7, 687.4, 746.3, 717.2, 695.6, 683.3, 732.7, 683.3, 703.0, 685.2, 786.6, 704.1, 710.1, 683.9, 714.8, 691.5, 739.2, 753.6], "split": [585.8, 584.0, 583.0, 582.7, 583.6, 598.5, 592.2, 569.8, 594.2, 581.8, 585.5, 578.2, 590.2, 599.3, 593.8, 600.7, 595.0, 569.2, 590.7, 638.1], "short_dense": [610.7, 602.9, 610.9, 605.7, 595.6, 650.3, 619.3, 594.6, 615.4, 599.5, 596.3, 602.1, 613.1, 610.2, 599.3, 616.8, 599.4, 591.0, 665.2, 617.8], "combined": [496.3, 481.2, 504.6, 492.7, 489.4, 580.4, 490.2, 475.6, 496.7, 485.2, 502.4, 501.8, 497.1, 477.9, 494.4, 551.4, 489.2, 480.0, 517.9, 487.2]}}
{"part": "select", "capture": "m4-layer2-393216.npz", "rows": 16, "keys": 196736, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 20, "median_us": {"stock": 1097.0, "split": 349.45}, "peak_extra_bytes": {"stock": 32772, "split": 294924}, "exact": true, "trials_us": {"stock": [1087.6, 1099.2, 1087.5, 1266.4, 1225.0, 1091.6, 1097.3, 1092.7, 1096.7, 1233.8, 1096.5, 1098.8, 1086.0, 1089.9, 1092.6, 1102.5, 1117.3, 1104.0, 1087.9, 1107.9], "split": [337.8, 343.1, 352.7, 358.5, 348.8, 346.3, 347.5, 357.7, 377.5, 351.8, 350.1, 354.2, 347.7, 357.0, 353.7, 347.2, 317.3, 346.9, 341.7, 363.7]}}
{"part": "indexer", "capture": "m4-layer2-393216.npz", "rows": 16, "keys": 196736, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 20, "median_us": {"stock": 6129.65, "split": 5433.8}, "peak_extra_bytes": {"stock": 214093828, "split": 214355980}, "exact": true, "trials_us": {"stock": [6365.5, 7700.8, 7362.1, 7181.2, 7608.9, 6533.3, 6250.2, 6172.8, 6209.0, 5727.5, 5797.1, 5941.0, 6061.8, 5890.5, 5979.6, 6006.3, 6263.2, 6086.5, 5716.4, 6033.2], "split": [5676.4, 6471.3, 6247.2, 6351.2, 6530.2, 5829.0, 5840.3, 5473.5, 5164.4, 4937.7, 4931.9, 5166.0, 5301.8, 4947.7, 5528.8, 5665.6, 5216.7, 4937.7, 5394.1, 5018.6]}}
{"part": "select", "capture": "m4-layer2-393216.npz", "rows": 9, "keys": 196736, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 20, "median_us": {"stock": 1307.9, "split": 354.75}, "peak_extra_bytes": {"stock": 32772, "split": 180236}, "exact": true, "trials_us": {"stock": [1701.4, 1205.1, 1246.2, 1312.5, 1271.1, 1224.3, 1199.2, 1307.8, 1324.2, 1326.5, 1281.3, 1239.8, 1270.0, 1330.1, 1341.5, 1308.0, 1246.2, 1358.8, 1320.8, 1337.8], "split": [334.5, 319.6, 373.0, 355.5, 346.4, 346.8, 344.5, 345.4, 354.0, 385.3, 340.4, 350.6, 366.2, 369.1, 377.4, 366.8, 350.8, 454.0, 367.4, 355.5]}}
{"part": "indexer", "capture": "m4-layer2-393216.npz", "rows": 9, "keys": 196736, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 20, "median_us": {"stock": 6168.6, "split": 5394.75}, "peak_extra_bytes": {"stock": 120457476, "split": 120604940}, "exact": true, "trials_us": {"stock": [6200.1, 6173.2, 6169.4, 6115.3, 6115.2, 6140.3, 6190.7, 6167.8, 6157.8, 6198.4, 6094.8, 6290.0, 6100.5, 6177.3, 6178.2, 6187.4, 6128.8, 6139.7, 6143.1, 6487.4], "split": [5394.2, 5400.9, 5314.1, 5386.2, 5462.2, 5318.0, 5368.6, 5395.3, 5437.3, 5446.8, 5336.3, 5957.5, 5369.2, 5390.2, 5381.3, 5543.2, 5551.1, 5462.6, 5406.3, 5380.5]}}
{"part": "select", "capture": "m4-layer2-393216.npz", "rows": 8, "keys": 196736, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 20, "median_us": {"stock": 690.25, "split": 467.95}, "peak_extra_bytes": {"stock": 1102522, "split": 278540}, "exact": true, "trials_us": {"stock": [939.8, 685.4, 695.1, 702.0, 747.8, 875.8, 1017.0, 682.0, 706.2, 680.0, 712.4, 867.8, 714.2, 491.8, 512.5, 474.5, 489.8, 452.9, 503.5, 496.2], "split": [900.5, 852.7, 474.2, 474.6, 804.4, 796.6, 593.0, 461.3, 493.2, 461.7, 477.3, 502.9, 328.0, 332.5, 331.8, 301.0, 296.8, 299.2, 304.1, 309.4]}}
{"part": "indexer", "capture": "m4-layer2-393216.npz", "rows": 8, "keys": 196736, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 20, "median_us": {"stock": 5074.9, "split": 4965.8, "short_dense": 2451.4, "combined": 2320.5}, "peak_extra_bytes": {"stock": 108124862, "split": 107317296, "short_dense": 7741154, "combined": 6917204}, "exact": true, "trials_us": {"stock": [5071.8, 5931.5, 5868.5, 5889.1, 5066.1, 6159.3, 5078.0, 6082.4, 5034.1, 5859.2, 5037.7, 5016.2, 5086.5, 5039.5, 4998.6, 4964.9, 5014.9, 6210.6, 4997.7, 6091.5], "split": [4998.2, 4942.3, 4870.8, 4972.5, 4977.0, 4962.7, 5711.5, 5019.0, 4921.1, 4980.2, 4977.2, 4960.0, 4912.5, 4952.0, 4962.1, 5073.2, 5775.6, 4955.8, 4896.1, 4968.9], "short_dense": [2426.4, 2437.2, 3579.2, 2451.1, 3552.8, 2410.8, 2607.2, 2639.0, 2425.4, 2451.7, 3167.6, 2410.2, 2428.3, 2669.2, 3109.8, 2422.1, 3407.5, 2438.6, 2492.7, 2442.2], "combined": [2377.7, 2319.0, 2266.0, 2254.8, 2265.7, 2239.3, 2462.7, 2318.2, 2376.0, 2304.6, 2504.5, 2322.0, 2255.4, 2398.8, 2512.4, 2354.0, 2537.5, 2341.8, 2289.3, 2280.9]}}
{"part": "select", "capture": "m4-layer2-393216.npz", "rows": 4, "keys": 196736, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 20, "median_us": {"stock": 861.55, "split": 564.25}, "peak_extra_bytes": {"stock": 2501200, "split": 139276}, "exact": true, "trials_us": {"stock": [1080.0, 1051.5, 1069.4, 880.0, 873.7, 855.9, 907.8, 862.0, 964.4, 861.1, 903.0, 859.8, 907.6, 853.7, 837.2, 533.3, 562.8, 529.2, 558.3, 512.0], "split": [854.9, 852.3, 565.4, 564.0, 559.2, 565.7, 558.0, 565.5, 566.2, 567.2, 560.1, 567.8, 584.9, 564.5, 294.1, 332.7, 311.9, 313.7, 302.7, 311.9]}}
{"part": "indexer", "capture": "m4-layer2-393216.npz", "rows": 4, "keys": 196736, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 20, "median_us": {"stock": 2986.95, "split": 2815.05, "short_dense": 1544.65, "combined": 1334.85}, "peak_extra_bytes": {"stock": 55805488, "split": 53779484, "short_dense": 5689432, "combined": 3466804}, "exact": true, "trials_us": {"stock": [2946.1, 2930.8, 2946.8, 2916.4, 3009.1, 2954.2, 2988.8, 2943.2, 2948.2, 2985.1, 3029.4, 2974.0, 3133.8, 3244.8, 3121.0, 3492.9, 2971.1, 3247.8, 2991.7, 3208.6], "split": [2793.1, 2781.1, 2807.4, 2800.3, 3387.0, 2797.1, 2816.4, 2869.2, 2809.7, 2884.1, 2789.4, 2805.2, 3233.1, 2789.8, 2842.7, 2870.8, 2813.7, 2948.6, 3323.0, 2867.9], "short_dense": [1542.1, 1539.6, 1541.5, 1525.0, 1544.5, 1518.7, 1646.9, 1522.8, 1564.8, 1541.5, 1635.2, 1544.8, 1563.4, 1526.4, 1574.5, 1609.4, 1632.1, 1562.1, 1531.8, 1631.3], "combined": [1326.3, 1328.4, 1329.0, 1357.4, 1586.3, 1332.0, 1329.1, 1324.9, 1325.9, 1335.0, 1330.8, 1389.2, 1336.0, 1334.7, 1345.1, 1332.0, 1356.5, 1348.1, 1407.0, 1415.1]}}
{"part": "select", "capture": "m4-layer2-393216.npz", "rows": 2, "keys": 196736, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 20, "median_us": {"stock": 818.65, "split": 543.15}, "peak_extra_bytes": {"stock": 1291640, "split": 69644}, "exact": true, "trials_us": {"stock": [866.4, 832.7, 883.0, 932.6, 851.5, 802.2, 846.1, 797.0, 902.9, 804.6, 799.2, 857.8, 846.8, 772.2, 858.0, 734.5, 536.5, 496.7, 514.8, 475.5], "split": [564.2, 615.8, 563.5, 558.7, 542.9, 546.6, 536.2, 539.0, 537.6, 553.6, 547.4, 556.8, 529.8, 545.4, 543.4, 542.9, 314.8, 321.1, 290.3, 303.4]}}
{"part": "indexer", "capture": "m4-layer2-393216.npz", "rows": 2, "keys": 196736, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 20, "median_us": {"stock": 1853.35, "split": 1750.15, "short_dense": 1049.05, "combined": 893.9}, "peak_extra_bytes": {"stock": 25707032, "split": 26902036, "short_dense": 2893940, "combined": 1741604}, "exact": true, "trials_us": {"stock": [1861.8, 1854.2, 1869.0, 1842.2, 1865.2, 1857.2, 1847.9, 1822.8, 1826.8, 1845.6, 1857.4, 1883.4, 1849.0, 1860.7, 1844.5, 1851.7, 1845.6, 1862.8, 1879.8, 1852.5], "split": [1840.7, 1751.3, 1754.9, 1744.0, 1762.5, 1731.9, 1750.4, 1732.0, 1829.0, 1725.8, 1727.2, 1782.4, 1749.9, 1734.2, 1777.8, 1746.2, 1744.5, 1727.0, 1751.4, 1755.9], "short_dense": [1055.4, 1040.1, 1064.9, 1046.0, 1057.0, 1032.8, 1040.6, 1053.7, 1052.9, 1016.5, 1090.5, 1025.0, 1052.1, 1039.1, 1058.2, 1034.6, 1092.7, 1044.4, 1052.5, 1034.4], "combined": [891.2, 947.5, 897.8, 920.0, 948.4, 889.4, 885.7, 893.5, 883.2, 894.3, 923.9, 883.8, 897.7, 881.5, 905.8, 879.5, 894.9, 882.0, 902.7, 882.8]}}
{"part": "select", "capture": "m4-layer2-393216.npz", "rows": 1, "keys": 196736, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 20, "median_us": {"stock": 458.45, "split": 295.7}, "peak_extra_bytes": {"stock": 671500, "split": 34828}, "exact": true, "trials_us": {"stock": [798.2, 986.6, 1019.3, 838.5, 525.5, 466.9, 495.5, 463.9, 490.1, 444.9, 453.0, 435.9, 439.3, 434.1, 592.3, 438.7, 442.1, 446.3, 449.6, 439.6], "split": [543.2, 825.6, 848.1, 851.7, 313.2, 320.5, 306.8, 353.3, 310.6, 294.9, 289.5, 291.1, 292.0, 283.8, 296.5, 279.9, 289.4, 269.7, 287.6, 285.8]}}
{"part": "indexer", "capture": "m4-layer2-393216.npz", "rows": 1, "keys": 196736, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 20, "median_us": {"stock": 853.25, "split": 725.15, "short_dense": 709.4, "combined": 587.75}, "peak_extra_bytes": {"stock": 1195800, "split": 0, "short_dense": 1114012, "combined": 477340}, "exact": true, "trials_us": {"stock": [902.9, 839.1, 855.0, 841.4, 859.4, 860.6, 860.8, 851.5, 848.1, 847.0, 857.0, 838.2, 864.5, 860.4, 863.2, 850.2, 846.9, 838.0, 862.8, 850.8], "split": [728.2, 713.5, 706.6, 727.9, 715.1, 726.2, 725.1, 724.0, 722.0, 754.2, 725.5, 728.8, 720.4, 738.5, 723.6, 725.9, 716.8, 737.3, 718.8, 725.2], "short_dense": [727.4, 709.3, 730.0, 696.5, 703.4, 707.3, 809.8, 708.8, 720.0, 722.8, 709.5, 810.1, 708.0, 707.3, 709.3, 703.2, 758.1, 709.5, 711.7, 706.2], "combined": [578.0, 634.0, 587.3, 573.0, 594.1, 590.5, 588.8, 571.8, 591.4, 586.4, 593.9, 618.5, 588.2, 573.1, 581.4, 582.5, 590.8, 580.6, 594.2, 564.5]}}
{"part": "select", "capture": "m4-layer2-524288.npz", "rows": 16, "keys": 262272, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 20, "median_us": {"stock": 1469.1, "split": 390.8}, "peak_extra_bytes": {"stock": 32772, "split": 294924}, "exact": true, "trials_us": {"stock": [2383.8, 1833.8, 1490.0, 2151.8, 1439.2, 1479.9, 1479.6, 1995.6, 1468.3, 1459.7, 1469.9, 1521.8, 1440.6, 1463.4, 1456.7, 1598.1, 1457.8, 1461.0, 1458.1, 1459.1], "split": [852.0, 482.9, 395.1, 395.9, 390.0, 386.4, 388.8, 393.2, 381.8, 387.8, 387.1, 390.5, 383.0, 392.0, 391.1, 393.5, 399.5, 385.5, 393.5, 385.0]}}
{"part": "indexer", "capture": "m4-layer2-524288.npz", "rows": 16, "keys": 262272, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 20, "median_us": {"stock": 10713.45, "split": 9538.05}, "peak_extra_bytes": {"stock": 285396996, "split": 285659148}, "exact": true, "trials_us": {"stock": [13186.2, 13075.1, 12131.4, 12960.6, 12832.5, 13040.5, 10387.3, 11989.0, 10210.4, 11892.2, 9904.0, 10635.4, 9841.9, 10312.7, 11107.4, 10791.5, 10162.7, 9641.2, 10402.6, 10273.0], "split": [11326.0, 9824.1, 10451.3, 11720.4, 10274.2, 10360.0, 9336.0, 10552.2, 8683.9, 10767.3, 8787.3, 9735.3, 9917.6, 9297.3, 7768.5, 9340.8, 8262.7, 8876.7, 8792.2, 9203.5]}}
{"part": "select", "capture": "m4-layer2-524288.npz", "rows": 9, "keys": 262272, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 20, "median_us": {"stock": 1807.5, "split": 441.3}, "peak_extra_bytes": {"stock": 32772, "split": 180236}, "exact": true, "trials_us": {"stock": [1912.5, 1984.4, 1920.2, 1793.1, 1823.8, 2143.9, 1921.3, 1764.3, 1956.7, 1943.0, 1821.9, 1792.0, 1719.5, 1742.1, 1741.7, 1765.7, 1726.2, 1752.4, 1854.2, 1779.2], "split": [491.1, 436.4, 440.1, 433.4, 445.1, 442.5, 425.8, 432.8, 452.2, 482.6, 426.6, 434.0, 436.5, 446.0, 476.3, 453.8, 456.8, 445.7, 398.0, 401.8]}}
{"part": "indexer", "capture": "m4-layer2-524288.npz", "rows": 9, "keys": 262272, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 20, "median_us": {"stock": 8184.1, "split": 7254.75}, "peak_extra_bytes": {"stock": 160565508, "split": 160712972}, "exact": true, "trials_us": {"stock": [8118.8, 8325.2, 7851.5, 8053.8, 7205.5, 8415.6, 7876.1, 8394.7, 8123.2, 8013.5, 8221.5, 8294.9, 7971.0, 8631.7, 8475.2, 7746.0, 8533.2, 8523.2, 8146.7, 9745.5], "split": [7259.1, 7618.5, 7477.3, 7870.7, 7178.6, 7634.3, 7007.5, 6550.5, 7022.1, 7155.4, 7250.4, 7652.3, 7023.7, 7148.7, 7140.6, 7815.3, 7678.3, 7340.5, 7264.9, 6504.0]}}
{"part": "select", "capture": "m4-layer2-524288.npz", "rows": 8, "keys": 262272, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 20, "median_us": {"stock": 649.6, "split": 418.05}, "peak_extra_bytes": {"stock": 1102522, "split": 278540}, "exact": true, "trials_us": {"stock": [986.9, 993.6, 688.7, 624.9, 663.2, 607.2, 654.7, 604.6, 787.9, 674.6, 668.2, 592.6, 644.5, 585.5, 635.9, 583.7, 678.8, 644.2, 666.0, 576.3], "split": [771.6, 800.9, 412.8, 396.0, 418.8, 435.6, 419.1, 417.3, 573.9, 494.5, 481.2, 402.3, 396.7, 396.9, 407.0, 390.3, 431.3, 426.3, 394.9, 387.8]}}
{"part": "indexer", "capture": "m4-layer2-524288.npz", "rows": 8, "keys": 262272, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 20, "median_us": {"stock": 7218.35, "split": 6784.6, "short_dense": 4013.6, "combined": 3498.3}, "peak_extra_bytes": {"stock": 138779282, "split": 137918446, "short_dense": 9838306, "combined": 9014356}, "exact": true, "trials_us": {"stock": [7641.2, 8002.8, 8014.2, 7665.5, 8201.0, 7794.0, 7981.9, 6883.4, 7223.0, 7450.9, 6687.5, 5991.1, 5951.8, 7213.7, 7788.5, 6655.7, 6135.2, 6302.1, 6512.9, 5932.6], "split": [8327.1, 7124.3, 7735.2, 7249.7, 7783.3, 7195.9, 7757.7, 7347.2, 7406.6, 6762.2, 6390.3, 5496.0, 5859.8, 6307.9, 6807.0, 6080.0, 5966.9, 5836.8, 6179.8, 5986.0], "short_dense": [4905.6, 4265.8, 6061.8, 4204.8, 5835.5, 4343.8, 4071.6, 4324.8, 5225.3, 4053.8, 3164.5, 3131.0, 3446.6, 3139.7, 3130.0, 3087.4, 3191.5, 3076.6, 3973.4, 3193.9], "combined": [4028.3, 4295.3, 4091.9, 4254.9, 4109.3, 4327.3, 4094.2, 3754.6, 3849.8, 4038.8, 3242.0, 3153.7, 2986.4, 2987.8, 2992.3, 2903.5, 2953.5, 2901.6, 2953.6, 2979.8]}}
{"part": "select", "capture": "m4-layer2-524288.npz", "rows": 4, "keys": 262272, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 20, "median_us": {"stock": 735.1, "split": 480.35}, "peak_extra_bytes": {"stock": 1075930, "split": 139276}, "exact": true, "trials_us": {"stock": [1098.1, 993.0, 877.4, 1066.7, 1095.6, 868.3, 890.2, 871.0, 931.4, 891.0, 601.9, 511.2, 529.7, 512.2, 553.7, 494.2, 524.6, 491.5, 525.6, 479.7], "split": [906.3, 589.8, 585.0, 587.5, 938.5, 602.9, 598.7, 615.5, 616.0, 604.5, 337.7, 338.3, 330.2, 375.7, 320.0, 321.6, 326.4, 320.8, 313.4, 358.2]}}
{"part": "indexer", "capture": "m4-layer2-524288.npz", "rows": 4, "keys": 262272, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 20, "median_us": {"stock": 3688.5, "split": 3612.15, "short_dense": 1822.3, "combined": 1648.1}, "peak_extra_bytes": {"stock": 72560350, "split": 71138298, "short_dense": 5583090, "combined": 4507188}, "exact": true, "trials_us": {"stock": [3722.7, 4029.2, 3664.3, 3685.2, 3667.7, 3663.1, 3710.7, 4194.7, 3668.5, 3663.4, 3672.8, 4245.4, 3677.3, 4307.2, 3691.8, 4151.8, 3698.0, 4003.3, 3643.2, 3676.6], "split": [3641.8, 3669.6, 3582.3, 3659.2, 3601.7, 3610.5, 3613.8, 3595.1, 3599.4, 3581.0, 3614.7, 3591.3, 3587.8, 3662.5, 3567.3, 3536.0, 4188.0, 3633.3, 3662.7, 3658.4], "short_dense": [1815.6, 1840.1, 2391.4, 1887.6, 2350.6, 1843.0, 1815.5, 1804.7, 1783.2, 1830.8, 1916.6, 1814.5, 1815.3, 1849.1, 1823.0, 1855.5, 1817.6, 1808.5, 1821.6, 1820.0], "combined": [1668.7, 1667.8, 1647.0, 1649.2, 1635.7, 1627.0, 1652.0, 1639.2, 1645.0, 1633.0, 1633.8, 1628.0, 1662.5, 1652.0, 1674.1, 1674.8, 1652.5, 1631.6, 1654.9, 1629.7]}}
{"part": "select", "capture": "m4-layer2-524288.npz", "rows": 2, "keys": 262272, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 20, "median_us": {"stock": 819.3, "split": 589.4}, "peak_extra_bytes": {"stock": 538058, "split": 69644}, "exact": true, "trials_us": {"stock": [1105.9, 827.5, 873.7, 828.3, 862.6, 864.9, 839.8, 814.8, 830.6, 823.8, 829.1, 652.7, 501.2, 491.8, 560.1, 485.2, 516.3, 489.4, 510.2, 457.8], "split": [949.0, 623.5, 628.1, 649.7, 882.7, 907.8, 589.9, 587.9, 609.1, 588.9, 597.4, 598.1, 339.2, 332.3, 347.3, 339.8, 337.1, 346.3, 320.6, 313.8]}}
{"part": "indexer", "capture": "m4-layer2-524288.npz", "rows": 2, "keys": 262272, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 20, "median_us": {"stock": 2254.25, "split": 2188.85, "short_dense": 1189.05, "combined": 1052.65}, "peak_extra_bytes": {"stock": 36218810, "split": 34512374, "short_dense": 2730202, "combined": 2261796}, "exact": true, "trials_us": {"stock": [2267.5, 2241.2, 2276.2, 2245.7, 2248.1, 2248.5, 2277.0, 2254.3, 2290.2, 2255.8, 2282.2, 2235.8, 2251.3, 2254.2, 2315.8, 2274.2, 2247.4, 2243.7, 2285.7, 2247.0], "split": [2189.5, 2138.2, 2193.1, 2157.8, 2240.7, 2181.6, 2208.3, 2162.2, 2202.5, 2161.8, 2188.2, 2194.2, 4064.8, 2272.0, 2297.0, 2164.4, 2276.5, 2140.0, 2183.1, 2162.5], "short_dense": [1208.4, 1167.7, 1182.8, 1179.3, 1189.7, 1170.8, 1203.5, 1184.0, 1255.1, 1174.2, 1232.6, 1188.8, 1220.3, 1381.0, 1189.3, 1172.8, 1194.8, 1206.9, 1183.1, 1176.7], "combined": [1055.5, 1045.1, 1055.1, 1057.8, 1098.8, 1037.3, 1050.2, 1041.7, 1048.0, 1048.7, 1063.8, 1039.2, 1085.2, 1035.4, 1078.5, 1055.3, 1085.9, 1040.4, 1059.8, 1046.6]}}
{"part": "select", "capture": "m4-layer2-524288.npz", "rows": 1, "keys": 262272, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 20, "median_us": {"stock": 759.65, "split": 565.75}, "peak_extra_bytes": {"stock": 269122, "split": 34828}, "exact": true, "trials_us": {"stock": [1102.8, 758.0, 865.2, 777.0, 798.1, 858.8, 804.0, 971.4, 800.9, 761.3, 819.0, 661.4, 461.6, 455.2, 455.4, 447.1, 471.3, 446.3, 467.6, 433.6], "split": [842.6, 897.7, 571.1, 576.2, 567.0, 574.5, 584.5, 579.5, 573.2, 570.4, 564.5, 560.9, 308.5, 309.4, 311.7, 310.6, 313.3, 307.8, 303.2, 301.5]}}
{"part": "indexer", "capture": "m4-layer2-524288.npz", "rows": 1, "keys": 262272, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 20, "median_us": {"stock": 1006.95, "split": 879.6, "short_dense": 813.65, "combined": 705.9}, "peak_extra_bytes": {"stock": 957262, "split": 8, "short_dense": 842706, "combined": 573596}, "exact": true, "trials_us": {"stock": [1108.4, 989.0, 998.8, 982.3, 1008.9, 981.7, 1040.7, 1094.0, 1025.9, 991.9, 1027.7, 993.8, 1023.5, 966.8, 1016.8, 1005.0, 1035.9, 1107.6, 992.3, 993.1], "split": [856.8, 880.7, 879.7, 869.1, 846.8, 893.3, 890.2, 896.9, 887.0, 872.0, 879.5, 880.2, 881.7, 853.3, 854.8, 880.7, 909.8, 861.7, 861.3, 866.6], "short_dense": [814.9, 876.1, 812.4, 799.6, 793.0, 793.2, 828.0, 844.2, 825.3, 811.9, 835.8, 834.2, 831.5, 812.0, 793.0, 800.8, 850.7, 823.2, 766.9, 790.0], "combined": [701.7, 679.1, 666.4, 765.6, 683.7, 680.7, 730.8, 786.6, 709.5, 698.8, 725.3, 711.5, 710.0, 678.2, 703.3, 686.2, 761.6, 823.9, 708.5, 699.8]}}
{"part": "select", "capture": "m4-layer2-393216-coherent16.npz", "rows": 16, "keys": 196693, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 20, "median_us": {"stock": 1110.85, "split": 355.0}, "peak_extra_bytes": {"stock": 32772, "split": 294924}, "exact": true, "trials_us": {"stock": [1473.2, 1505.6, 1159.7, 1148.0, 1112.1, 1109.6, 1103.5, 1117.6, 1096.5, 1137.8, 1108.2, 1090.5, 1100.5, 1117.0, 1096.2, 1199.4, 1102.0, 1101.2, 1096.8, 1179.4], "split": [408.3, 411.6, 347.3, 362.1, 347.2, 355.1, 348.0, 366.9, 340.3, 356.1, 339.0, 359.0, 364.5, 348.3, 335.9, 366.6, 346.3, 354.9, 353.2, 357.0]}}
{"part": "indexer", "capture": "m4-layer2-393216-coherent16.npz", "rows": 16, "keys": 196693, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 20, "median_us": {"stock": 8129.2, "split": 7004.15}, "peak_extra_bytes": {"stock": 214059684, "split": 214321836}, "exact": true, "trials_us": {"stock": [7137.5, 7414.8, 7896.8, 8567.7, 7653.5, 8182.7, 8145.2, 8811.4, 8246.0, 7401.8, 8229.0, 8211.9, 7709.3, 8650.0, 7933.2, 8113.2, 8272.5, 7173.8, 7797.5, 8353.0], "split": [6386.5, 6890.5, 6991.2, 7865.6, 7109.8, 7263.3, 6607.8, 6311.5, 6985.8, 7963.2, 7172.2, 7213.6, 6811.9, 7228.9, 6937.8, 6540.1, 7017.1, 6712.9, 7114.6, 7074.3]}}
~~~

</details>

<details>
<summary>Re-cut captures</summary>

#### File short-hold-a.jsonl

~~~jsonl
{"capture": "m4-layer2-524288.npz", "part": "indexer", "rows": 1, "keys": 65536, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 12, "median_us": {"stock": 1017.0, "split": 887.05, "short_dense": 836.45, "combined": 707.7}, "peak_extra_bytes": {"stock": 236174, "split": 182296, "short_dense": 236306, "combined": 182428}, "exact": true, "trials_us": {"stock": [1003.9, 1031.5, 1041.9, 1035.6, 1021.7, 987.3, 1012.3, 1040.5, 1009.0, 974.5, 978.2, 1042.3], "split": [909.8, 876.4, 903.0, 878.4, 885.2, 888.9, 945.8, 897.9, 873.8, 875.2, 870.5, 908.9], "short_dense": [1106.5, 844.0, 836.4, 821.3, 867.3, 803.5, 836.5, 799.0, 867.1, 801.2, 802.5, 850.8], "combined": [971.5, 1017.1, 706.0, 709.4, 704.0, 704.5, 713.2, 692.1, 721.0, 681.4, 693.2, 721.6]}}
{"capture": "m4-layer2-524288.npz", "part": "indexer", "rows": 1, "keys": 65537, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 12, "median_us": {"stock": 1260.7, "split": 1121.35, "short_dense": 906.45, "combined": 780.75}, "peak_extra_bytes": {"stock": 494744, "split": 247832, "short_dense": 593204, "combined": 346292}, "exact": true, "trials_us": {"stock": [1314.7, 1401.1, 1360.8, 1263.0, 1258.4, 1227.3, 1244.5, 1237.5, 1231.5, 1263.8, 1267.5, 1235.0], "split": [1179.0, 1146.3, 1145.1, 1105.5, 1107.0, 1119.6, 1123.1, 1116.1, 1107.1, 1139.2, 1127.6, 1111.3], "short_dense": [951.3, 920.5, 892.4, 922.2, 888.0, 954.8, 887.8, 876.3, 877.0, 846.0, 941.0, 929.4], "combined": [803.6, 782.5, 771.0, 785.2, 761.0, 765.4, 827.2, 779.0, 760.9, 759.9, 862.2, 838.6]}}
{"capture": "m4-layer2-524288.npz", "part": "indexer", "rows": 1, "keys": 81919, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 12, "median_us": {"stock": 1144.85, "split": 1024.4, "short_dense": 868.9, "combined": 714.5}, "peak_extra_bytes": {"stock": 528032, "split": 262168, "short_dense": 659308, "combined": 395492}, "exact": true, "trials_us": {"stock": [1365.5, 1461.1, 1483.6, 1486.7, 1248.5, 1071.4, 1169.6, 1120.1, 1082.1, 869.8, 906.2, 887.9], "split": [1263.8, 1309.8, 1303.2, 1315.9, 1072.5, 953.6, 990.6, 1042.5, 1006.3, 777.0, 787.7, 750.5], "short_dense": [1249.5, 1101.7, 1077.6, 1132.6, 958.1, 789.9, 828.0, 909.8, 704.0, 676.8, 682.2, 690.3], "combined": [907.1, 924.2, 942.0, 973.8, 757.2, 699.1, 722.8, 706.2, 617.2, 596.0, 628.7, 605.0]}}
{"capture": "m4-layer2-524288.npz", "part": "indexer", "rows": 1, "keys": 131073, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 12, "median_us": {"stock": 843.75, "split": 757.25, "short_dense": 601.7, "combined": 538.55}, "peak_extra_bytes": {"stock": 875284, "split": 393240, "short_dense": 1104816, "combined": 624820}, "exact": true, "trials_us": {"stock": [1005.7, 908.1, 902.2, 846.8, 1002.1, 831.7, 852.0, 782.3, 802.2, 840.7, 798.2, 751.0], "split": [900.1, 810.0, 807.0, 755.2, 846.0, 765.1, 759.3, 699.6, 686.2, 665.7, 686.1, 718.0], "short_dense": [683.6, 634.1, 621.6, 604.4, 662.7, 632.9, 599.0, 582.6, 561.3, 548.3, 562.8, 552.0], "combined": [569.8, 567.0, 527.4, 534.2, 586.0, 591.5, 542.9, 549.6, 483.1, 479.8, 495.4, 473.0]}}
{"capture": "m4-layer2-524288.npz", "part": "indexer", "rows": 1, "keys": 196693, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 12, "median_us": {"stock": 970.0, "split": 889.0, "short_dense": 670.75, "combined": 590.75}, "peak_extra_bytes": {"stock": 1219380, "split": 575512, "short_dense": 1530880, "combined": 887012}, "exact": true, "trials_us": {"stock": [984.5, 961.9, 971.3, 958.4, 968.7, 961.2, 978.2, 972.0, 974.0, 966.5, 955.2, 994.9], "split": [913.3, 888.2, 906.7, 881.9, 882.0, 880.1, 889.8, 898.9, 882.2, 896.1, 888.2, 906.5], "short_dense": [706.8, 628.4, 673.3, 669.7, 682.5, 653.6, 691.0, 665.8, 678.3, 665.6, 664.0, 671.8], "combined": [595.0, 584.6, 602.3, 616.2, 587.0, 577.7, 580.9, 566.9, 594.5, 586.8, 640.4, 597.1]}}
{"capture": "m4-layer2-524288.npz", "part": "indexer", "rows": 1, "keys": 262271, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 12, "median_us": {"stock": 1185.85, "split": 1102.8, "short_dense": 770.85, "combined": 681.95}, "peak_extra_bytes": {"stock": 1497936, "split": 617988, "short_dense": 1924124, "combined": 1149156}, "exact": true, "trials_us": {"stock": [1188.8, 1188.5, 1186.8, 1173.0, 1229.8, 1172.9, 1191.7, 1171.0, 1186.7, 1182.6, 1185.0, 1174.7], "split": [1157.5, 1089.4, 1111.9, 1089.5, 1154.8, 1096.8, 1180.3, 1093.9, 1101.1, 1104.5, 1097.7, 1216.5], "short_dense": [764.2, 768.2, 785.9, 768.3, 753.1, 768.1, 785.8, 778.5, 773.2, 768.5, 777.4, 804.9], "combined": [681.0, 680.1, 699.4, 675.8, 691.0, 693.3, 712.4, 678.7, 683.3, 682.9, 677.6, 680.8]}}
{"capture": "m4-layer2-524288.npz", "part": "indexer", "rows": 2, "keys": 65536, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 12, "median_us": {"stock": 549.8, "split": 492.75, "short_dense": 495.95, "combined": 421.25}, "peak_extra_bytes": {"stock": 9090734, "split": 8982556, "short_dense": 522170, "combined": 381224}, "exact": true, "trials_us": {"stock": [623.1, 597.0, 550.3, 558.0, 539.3, 625.5, 533.2, 549.4, 533.3, 549.0, 550.2, 547.7], "split": [487.7, 532.4, 461.5, 496.9, 499.5, 551.4, 474.9, 477.2, 551.3, 487.4, 494.3, 491.2], "short_dense": [486.4, 498.0, 492.0, 504.5, 490.8, 487.2, 505.1, 495.7, 496.4, 491.3, 499.0, 496.2], "combined": [468.5, 446.0, 421.0, 431.8, 425.4, 421.5, 426.8, 412.8, 417.4, 413.8, 417.4, 419.3]}}
{"capture": "m4-layer2-524288.npz", "part": "indexer", "rows": 2, "keys": 65537, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 12, "median_us": {"stock": 561.45, "split": 520.4, "short_dense": 516.7, "combined": 458.75}, "peak_extra_bytes": {"stock": 9451356, "split": 8999068, "short_dense": 1128556, "combined": 676264}, "exact": true, "trials_us": {"stock": [552.5, 648.2, 559.0, 549.8, 546.0, 614.5, 572.2, 563.9, 538.2, 568.1, 539.9, 588.6], "split": [469.7, 487.7, 466.7, 559.2, 464.4, 523.3, 537.3, 583.2, 473.0, 608.4, 596.2, 517.5], "short_dense": [511.6, 518.8, 549.5, 523.2, 503.5, 510.5, 504.0, 514.6, 493.7, 526.5, 592.9, 614.9], "combined": [519.9, 440.4, 468.0, 436.6, 437.2, 424.6, 449.5, 488.0, 471.1, 448.2, 477.1, 483.7]}}
{"capture": "m4-layer2-524288.npz", "part": "indexer", "rows": 2, "keys": 81919, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 12, "median_us": {"stock": 614.0, "split": 529.8, "short_dense": 566.05, "combined": 525.2}, "peak_extra_bytes": {"stock": 11712220, "split": 11210776, "short_dense": 3389420, "combined": 2887972}, "exact": true, "trials_us": {"stock": [624.6, 624.2, 593.2, 643.4, 604.0, 626.0, 618.0, 604.6, 596.3, 684.3, 606.6, 610.0], "split": [568.9, 525.7, 531.5, 551.5, 529.9, 558.5, 637.2, 524.6, 522.4, 529.7, 510.9, 511.6], "short_dense": [596.7, 559.8, 565.3, 625.2, 578.9, 582.3, 827.1, 555.6, 566.8, 559.3, 563.5, 562.8], "combined": [534.2, 524.7, 496.3, 683.6, 525.7, 530.3, 528.7, 502.0, 494.2, 504.3, 494.9, 540.0]}}
{"capture": "m4-layer2-524288.npz", "part": "indexer", "rows": 2, "keys": 131073, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 12, "median_us": {"stock": 778.85, "split": 698.25, "short_dense": 680.9, "combined": 600.7}, "peak_extra_bytes": {"stock": 18769824, "split": 17944732, "short_dense": 2078896, "combined": 1216936}, "exact": true, "trials_us": {"stock": [783.0, 771.5, 799.0, 762.6, 776.5, 798.9, 778.1, 780.3, 779.6, 831.3, 770.7, 774.7], "split": [693.0, 710.8, 689.0, 688.3, 677.5, 663.9, 696.7, 704.1, 782.7, 699.8, 701.8, 705.3], "short_dense": [681.6, 665.8, 685.1, 681.0, 680.8, 689.3, 672.0, 671.0, 688.0, 678.5, 734.7, 654.1], "combined": [590.5, 600.1, 608.1, 603.1, 603.3, 598.0, 598.4, 593.5, 600.3, 604.4, 674.0, 601.1]}}
{"capture": "m4-layer2-524288.npz", "part": "indexer", "rows": 2, "keys": 196693, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 12, "median_us": {"stock": 997.55, "split": 925.6, "short_dense": 871.15, "combined": 774.35}, "peak_extra_bytes": {"stock": 28260732, "split": 26939928, "short_dense": 3062412, "combined": 1807140}, "exact": true, "trials_us": {"stock": [991.6, 974.7, 1056.7, 991.5, 995.5, 1004.1, 999.8, 1035.0, 990.6, 999.6, 999.8, 977.1], "split": [922.9, 919.4, 930.8, 915.8, 988.3, 920.4, 937.2, 924.4, 930.4, 923.4, 926.8, 945.3], "short_dense": [883.9, 860.0, 848.5, 883.8, 953.2, 871.9, 863.6, 870.4, 849.2, 861.9, 891.2, 881.0], "combined": [760.8, 758.6, 761.0, 776.9, 794.8, 778.1, 774.2, 804.4, 803.5, 766.7, 767.2, 774.5]}}
{"capture": "m4-layer2-524288.npz", "part": "indexer", "rows": 2, "keys": 262271, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 12, "median_us": {"stock": 1189.8, "split": 1134.95, "short_dense": 1012.4, "combined": 912.85}, "peak_extra_bytes": {"stock": 37435856, "split": 35885592, "short_dense": 3914464, "combined": 2347812}, "exact": true, "trials_us": {"stock": [1202.9, 1206.0, 1188.7, 1220.0, 1173.0, 1207.0, 1177.3, 1158.3, 1219.6, 1181.3, 1183.1, 1190.9], "split": [1138.5, 1128.2, 1136.8, 1135.0, 1125.6, 1134.9, 1133.2, 1124.9, 1131.8, 1147.7, 1137.6, 1137.0], "short_dense": [1019.3, 1003.8, 1029.8, 1065.7, 1011.5, 1025.5, 995.7, 1011.4, 1013.3, 1019.5, 1009.9, 993.3], "combined": [913.1, 941.0, 912.6, 906.7, 900.3, 910.8, 900.3, 911.7, 920.7, 928.4, 940.5, 928.2]}}
{"capture": "m4-layer2-524288.npz", "part": "indexer", "rows": 3, "keys": 65536, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 12, "median_us": {"stock": 691.5, "split": 626.75, "short_dense": 571.05, "combined": 500.4}, "peak_extra_bytes": {"stock": 13656282, "split": 13383700, "short_dense": 778990, "combined": 563760}, "exact": true, "trials_us": {"stock": [675.4, 683.5, 687.2, 697.9, 688.2, 757.7, 705.0, 719.5, 681.4, 686.9, 694.8, 698.2], "split": [699.9, 621.8, 708.8, 627.7, 621.0, 625.2, 625.8, 621.5, 630.0, 633.2, 629.6, 621.0], "short_dense": [607.2, 562.5, 569.9, 569.1, 696.5, 573.9, 561.4, 572.2, 580.5, 566.7, 566.0, 596.6], "combined": [487.6, 485.0, 503.2, 503.4, 513.5, 498.0, 493.2, 500.6, 503.1, 500.2, 498.8, 501.8]}}
{"capture": "m4-layer2-524288.npz", "part": "indexer", "rows": 3, "keys": 65537, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 12, "median_us": {"stock": 712.3, "split": 633.95, "short_dense": 593.05, "combined": 522.8}, "peak_extra_bytes": {"stock": 14115276, "split": 13490412, "short_dense": 1614816, "combined": 989952}, "exact": true, "trials_us": {"stock": [693.6, 734.4, 704.8, 736.3, 719.5, 719.7, 733.5, 708.5, 684.3, 699.4, 697.3, 716.1], "split": [639.8, 745.4, 632.8, 638.4, 641.7, 642.2, 635.1, 629.1, 603.2, 614.2, 620.9, 604.3], "short_dense": [604.9, 595.4, 593.3, 596.3, 592.8, 603.6, 592.5, 652.5, 588.9, 583.7, 578.0, 577.3], "combined": [526.0, 536.0, 522.1, 528.3, 545.0, 534.2, 511.5, 523.5, 513.0, 507.8, 502.6, 499.8]}}
{"capture": "m4-layer2-524288.npz", "part": "indexer", "rows": 3, "keys": 81919, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 12, "median_us": {"stock": 783.25, "split": 712.85, "short_dense": 685.25, "combined": 621.75}, "peak_extra_bytes": {"stock": 17522944, "split": 16816156, "short_dense": 5022484, "combined": 4315696}, "exact": true, "trials_us": {"stock": [787.6, 783.6, 779.4, 803.8, 782.9, 769.5, 786.7, 771.7, 771.7, 788.4, 776.8, 795.0], "split": [724.6, 710.7, 747.2, 719.9, 705.9, 696.1, 699.4, 698.2, 704.2, 740.5, 715.0, 730.7], "short_dense": [696.4, 689.0, 687.3, 697.3, 668.9, 683.0, 663.3, 660.8, 697.8, 683.2, 677.9, 762.7], "combined": [628.6, 629.7, 618.3, 644.2, 630.0, 669.8, 609.3, 587.3, 619.2, 609.3, 607.2, 624.3]}}
{"capture": "m4-layer2-524288.npz", "part": "indexer", "rows": 3, "keys": 131073, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 12, "median_us": {"stock": 1064.5, "split": 976.6, "short_dense": 826.35, "combined": 743.8}, "peak_extra_bytes": {"stock": 28107372, "split": 26908908, "short_dense": 3007616, "combined": 1809152}, "exact": true, "trials_us": {"stock": [1081.0, 1052.1, 1048.5, 1056.6, 1060.5, 1079.3, 1088.1, 1073.2, 1069.6, 1055.8, 1058.8, 1068.5], "split": [966.8, 976.3, 965.6, 979.0, 983.8, 987.1, 979.4, 976.9, 986.7, 973.4, 970.5, 947.7], "short_dense": [822.3, 817.0, 826.5, 835.0, 828.6, 823.6, 826.2, 829.6, 829.2, 879.7, 811.7, 820.6], "combined": [727.6, 732.7, 715.8, 758.2, 818.9, 744.0, 775.0, 833.1, 764.1, 736.7, 739.1, 743.6]}}
{"capture": "m4-layer2-524288.npz", "part": "indexer", "rows": 3, "keys": 196693, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 12, "median_us": {"stock": 1407.2, "split": 1333.45, "short_dense": 1071.65, "combined": 975.8}, "peak_extra_bytes": {"stock": 42149048, "split": 40376858, "short_dense": 4482764, "combined": 2677804}, "exact": true, "trials_us": {"stock": [1389.0, 1406.7, 1408.0, 1385.2, 1407.7, 1401.5, 1423.0, 1463.4, 1412.8, 1408.8, 1404.9, 1393.7], "split": [1330.1, 1336.8, 1355.0, 1306.2, 1340.8, 1327.4, 1389.4, 1323.3, 1320.0, 1387.8, 1340.3, 1313.2], "short_dense": [1087.6, 1072.5, 1070.8, 1053.8, 1084.8, 1068.6, 1076.0, 1061.7, 1076.0, 1061.0, 1075.4, 1069.7], "combined": [976.6, 977.9, 963.7, 966.9, 977.6, 967.1, 970.4, 977.0, 975.0, 971.7, 980.0, 1007.5]}}
{"capture": "m4-layer2-524288.npz", "part": "indexer", "rows": 3, "keys": 262271, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 12, "median_us": {"stock": 1731.7, "split": 1676.05, "short_dense": 1300.1, "combined": 1209.8}, "peak_extra_bytes": {"stock": 56038864, "split": 53730070, "short_dense": 5855202, "combined": 3530024}, "exact": true, "trials_us": {"stock": [1722.8, 1719.6, 1776.8, 1720.2, 1733.3, 1730.1, 1775.2, 1719.0, 1735.6, 1742.5, 1723.5, 1738.6], "split": [1726.8, 1675.7, 1705.4, 1663.7, 1681.6, 1662.2, 1739.0, 1657.4, 1663.8, 1670.9, 1698.4, 1676.4], "short_dense": [1331.2, 1296.0, 1298.1, 1292.5, 1291.6, 1301.6, 1321.2, 1305.7, 1280.8, 1307.9, 1298.6, 1306.2], "combined": [1185.6, 1193.0, 1198.7, 1200.5, 1213.4, 1215.0, 1209.5, 1210.7, 1189.3, 1227.5, 1214.1, 1210.1]}}
{"capture": "m4-layer2-524288.npz", "part": "indexer", "rows": 4, "keys": 65536, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 12, "median_us": {"stock": 707.2, "split": 630.6, "short_dense": 645.8, "combined": 561.5}, "peak_extra_bytes": {"stock": 18114886, "split": 17899552, "short_dense": 944986, "combined": 729652}, "exact": true, "trials_us": {"stock": [731.0, 711.7, 699.0, 707.4, 702.4, 817.2, 707.0, 712.0, 693.2, 706.4, 697.8, 723.3], "split": [624.3, 631.8, 631.2, 634.7, 630.5, 644.2, 619.3, 630.7, 646.5, 624.8, 613.8, 626.8], "short_dense": [641.9, 667.2, 646.6, 638.3, 648.3, 648.2, 637.1, 642.1, 645.0, 649.3, 618.5, 647.4], "combined": [567.2, 581.2, 565.8, 554.2, 561.8, 556.0, 564.0, 560.7, 555.2, 566.6, 561.2, 541.9]}}
{"capture": "m4-layer2-524288.npz", "part": "indexer", "rows": 4, "keys": 65537, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 12, "median_us": {"stock": 728.7, "split": 644.15, "short_dense": 662.05, "combined": 593.25}, "peak_extra_bytes": {"stock": 18770572, "split": 17774856, "short_dense": 2124960, "combined": 1286972}, "exact": true, "trials_us": {"stock": [705.3, 736.3, 717.4, 738.5, 783.3, 724.7, 707.9, 724.3, 715.9, 733.4, 732.7, 738.0], "split": [675.6, 646.5, 639.2, 721.3, 647.9, 646.4, 638.1, 638.9, 640.8, 645.0, 641.3, 643.3], "short_dense": [661.6, 659.8, 657.6, 652.6, 668.7, 668.5, 672.8, 661.0, 663.5, 651.1, 665.0, 662.5], "combined": [588.0, 595.0, 591.5, 590.2, 589.9, 606.6, 583.2, 601.2, 602.5, 584.5, 613.0, 597.9]}}
{"capture": "m4-layer2-524288.npz", "part": "indexer", "rows": 4, "keys": 81919, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 12, "median_us": {"stock": 804.9, "split": 732.45, "short_dense": 757.2, "combined": 685.75}, "peak_extra_bytes": {"stock": 23325064, "split": 21444594, "short_dense": 6679452, "combined": 5726772}, "exact": true, "trials_us": {"stock": [805.5, 808.7, 803.7, 795.8, 805.8, 896.1, 803.0, 803.4, 805.3, 804.5, 793.8, 817.7], "split": [717.1, 748.2, 724.1, 733.6, 723.4, 722.4, 719.7, 735.9, 751.1, 750.3, 731.3, 734.4], "short_dense": [768.4, 754.4, 760.0, 812.6, 750.5, 751.2, 747.6, 763.5, 787.2, 749.5, 748.1, 787.2], "combined": [684.5, 699.5, 682.1, 713.0, 681.9, 685.5, 675.3, 683.0, 714.5, 698.5, 686.0, 771.5]}}
{"capture": "m4-layer2-524288.npz", "part": "indexer", "rows": 4, "keys": 131073, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 12, "median_us": {"stock": 1083.6, "split": 1002.3, "short_dense": 956.15, "combined": 881.3}, "peak_extra_bytes": {"stock": 37415850, "split": 35823912, "short_dense": 4009406, "combined": 2401084}, "exact": true, "trials_us": {"stock": [1104.5, 1083.7, 1083.5, 1198.5, 1115.6, 1056.7, 1080.3, 1086.7, 1080.4, 1086.8, 1077.4, 1073.5], "split": [1002.5, 1036.3, 993.6, 983.2, 1009.7, 1009.2, 1002.1, 1039.1, 991.5, 1055.0, 985.1, 988.3], "short_dense": [960.5, 964.4, 956.5, 944.5, 955.8, 961.5, 946.1, 969.0, 950.8, 964.1, 955.7, 946.4], "combined": [910.7, 894.5, 879.0, 880.0, 894.0, 889.5, 882.0, 946.6, 867.8, 880.6, 879.2, 861.7]}}
{"capture": "m4-layer2-524288.npz", "part": "indexer", "rows": 4, "keys": 196693, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 12, "median_us": {"stock": 1431.55, "split": 1364.7, "short_dense": 1270.05, "combined": 1170.8}, "peak_extra_bytes": {"stock": 56126716, "split": 53764812, "short_dense": 5926840, "combined": 3564936}, "exact": true, "trials_us": {"stock": [1443.4, 1430.1, 1438.0, 1427.2, 1430.0, 1430.0, 1433.0, 1433.1, 1457.3, 1574.8, 1429.0, 1417.8], "split": [1340.1, 1345.0, 1358.7, 1353.9, 1388.7, 1370.0, 1373.1, 1373.8, 1368.5, 1360.9, 1358.2, 1393.4], "short_dense": [1272.3, 1264.5, 1263.6, 1272.4, 1337.6, 1276.2, 1272.8, 1267.4, 1267.8, 1266.6, 1265.8, 1279.7], "combined": [1163.6, 1160.0, 1171.5, 1167.5, 1205.5, 1182.8, 1257.8, 1187.0, 1290.2, 1150.0, 1170.1, 1168.5]}}
{"capture": "m4-layer2-524288.npz", "part": "indexer", "rows": 4, "keys": 262271, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 12, "median_us": {"stock": 1768.3, "split": 1732.75, "short_dense": 1573.2, "combined": 1474.55}, "peak_extra_bytes": {"stock": 74673880, "split": 71623708, "short_dense": 7696788, "combined": 4646448}, "exact": true, "trials_us": {"stock": [1765.2, 1775.9, 1766.5, 1764.4, 1773.4, 1777.7, 1790.6, 1767.9, 1751.7, 1768.7, 1753.8, 1768.9], "split": [1755.4, 1814.6, 1727.3, 1783.7, 1713.7, 1788.9, 1719.8, 1720.2, 1692.0, 1701.2, 1738.2, 1801.3], "short_dense": [1549.9, 1560.0, 1579.2, 1581.3, 1616.6, 1566.8, 1593.0, 1617.9, 1601.4, 1567.2, 1557.0, 1549.8], "combined": [1458.3, 1467.2, 1518.2, 1488.8, 1480.2, 1464.8, 1540.3, 1467.2, 1468.9, 1546.2, 1460.3, 1503.8]}}
{"capture": "m4-layer2-524288.npz", "part": "indexer", "rows": 5, "keys": 65536, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 12, "median_us": {"stock": 834.85, "split": 755.95, "short_dense": 698.2, "combined": 626.7}, "peak_extra_bytes": {"stock": 22807430, "split": 22390824, "short_dense": 1377878, "combined": 961256}, "exact": true, "trials_us": {"stock": [836.5, 831.1, 831.0, 889.9, 841.8, 849.8, 812.0, 867.5, 828.9, 833.2, 832.1, 848.1], "split": [767.0, 754.0, 741.1, 780.5, 743.3, 751.8, 752.6, 757.9, 764.5, 752.1, 763.8, 758.5], "short_dense": [701.2, 718.6, 688.1, 704.7, 689.2, 691.2, 703.8, 687.2, 695.2, 690.2, 702.4, 707.3], "combined": [620.3, 612.2, 612.4, 616.7, 646.8, 633.1, 640.5, 641.2, 615.6, 639.8, 612.0, 660.5]}}
{"capture": "m4-layer2-524288.npz", "part": "indexer", "rows": 5, "keys": 65537, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 12, "median_us": {"stock": 869.1, "split": 782.7, "short_dense": 732.35, "combined": 659.85}, "peak_extra_bytes": {"stock": 23496104, "split": 22210568, "short_dense": 2721908, "combined": 1633540}, "exact": true, "trials_us": {"stock": [849.5, 870.9, 847.8, 853.7, 905.8, 874.7, 841.8, 872.2, 880.9, 867.3, 852.0, 914.4], "split": [761.2, 855.5, 804.4, 786.5, 800.6, 767.9, 778.9, 768.0, 778.8, 793.2, 808.9, 765.1], "short_dense": [731.0, 723.0, 739.3, 748.5, 744.1, 733.2, 730.5, 739.8, 731.5, 740.3, 721.2, 718.3], "combined": [657.2, 650.5, 706.1, 663.2, 659.2, 659.1, 694.6, 676.7, 660.5, 657.8, 685.0, 658.6]}}
{"capture": "m4-layer2-524288.npz", "part": "indexer", "rows": 5, "keys": 81919, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 12, "median_us": {"stock": 980.05, "split": 896.3, "short_dense": 858.35, "combined": 793.65}, "peak_extra_bytes": {"stock": 29360996, "split": 27994152, "short_dense": 8586800, "combined": 7219956}, "exact": true, "trials_us": {"stock": [976.6, 971.3, 1005.8, 989.0, 973.0, 981.5, 978.6, 957.5, 987.3, 985.5, 972.2, 997.5], "split": [888.5, 896.2, 882.1, 933.5, 910.6, 881.6, 896.8, 882.7, 896.4, 900.6, 876.9, 944.7], "short_dense": [847.5, 873.3, 850.6, 855.8, 856.5, 860.2, 868.5, 854.1, 860.4, 894.5, 873.3, 847.1], "combined": [784.2, 789.0, 818.2, 813.1, 775.3, 797.4, 812.6, 807.3, 791.9, 787.0, 795.4, 791.4]}}
{"capture": "m4-layer2-524288.npz", "part": "indexer", "rows": 5, "keys": 131073, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 12, "median_us": {"stock": 1356.9, "split": 1278.05, "short_dense": 1099.6, "combined": 1023.55}, "peak_extra_bytes": {"stock": 46646578, "split": 44755314, "short_dense": 4917246, "combined": 3025970}, "exact": true, "trials_us": {"stock": [1362.6, 1367.7, 1366.5, 1356.5, 1355.0, 1357.6, 1342.9, 1356.0, 1356.1, 1352.9, 1357.3, 1381.1], "split": [1290.0, 1276.0, 1284.8, 1286.5, 1275.7, 1272.8, 1267.0, 1266.0, 1297.0, 1295.3, 1280.1, 1270.5], "short_dense": [1092.0, 1091.5, 1100.7, 1208.5, 1134.1, 1078.8, 1084.2, 1098.5, 1101.3, 1119.5, 1103.7, 1092.8], "combined": [1022.8, 1017.0, 1008.2, 1030.1, 1037.8, 1017.1, 1036.3, 1012.5, 1024.3, 1025.8, 1025.5, 1018.7]}}
{"capture": "m4-layer2-524288.npz", "part": "indexer", "rows": 5, "keys": 196693, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 12, "median_us": {"stock": 1837.9, "split": 1771.65, "short_dense": 1482.9, "combined": 1404.6}, "peak_extra_bytes": {"stock": 69601082, "split": 67070842, "short_dense": 6900230, "combined": 4369978}, "exact": true, "trials_us": {"stock": [1836.6, 1919.5, 1808.9, 1826.0, 1815.1, 1825.2, 1839.2, 1859.8, 1909.6, 1841.5, 1824.8, 1902.3], "split": [1735.7, 1882.5, 1735.9, 1767.4, 1873.0, 1899.0, 1763.9, 1849.0, 1765.1, 1775.6, 1767.7, 1845.2], "short_dense": [1476.2, 1469.0, 1475.1, 1484.1, 1482.6, 1491.4, 1466.5, 1485.8, 1471.7, 1551.8, 1520.2, 1483.2], "combined": [1403.7, 1404.2, 1422.2, 1414.4, 1405.0, 1399.1, 1395.5, 1405.0, 1387.3, 1392.2, 1408.9, 1415.4]}}
{"capture": "m4-layer2-524288.npz", "part": "indexer", "rows": 5, "keys": 262271, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 12, "median_us": {"stock": 2313.5, "split": 2246.95, "short_dense": 1841.6, "combined": 1767.95}, "peak_extra_bytes": {"stock": 92539102, "split": 89369890, "short_dense": 8833950, "combined": 5648354}, "exact": true, "trials_us": {"stock": [2302.7, 2309.8, 2386.5, 2299.2, 2339.4, 2284.9, 2379.2, 2293.3, 2312.6, 2372.7, 2331.8, 2314.4], "split": [2248.1, 2230.6, 2250.8, 2228.8, 2247.5, 2252.2, 2247.5, 2243.6, 2246.4, 2255.7, 2233.4, 2244.0], "short_dense": [1812.0, 1814.9, 1845.3, 1840.8, 1852.8, 1841.2, 1844.9, 1826.8, 1835.0, 1847.0, 1842.0, 1846.7], "combined": [1798.0, 1759.7, 1754.8, 1755.3, 1987.3, 1767.7, 1774.4, 1759.3, 1771.0, 1768.2, 1829.7, 1745.8]}}
{"capture": "m4-layer2-524288.npz", "part": "indexer", "rows": 6, "keys": 65536, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 12, "median_us": {"stock": 859.95, "split": 781.0, "short_dense": 771.7, "combined": 702.15}, "peak_extra_bytes": {"stock": 27204942, "split": 26849328, "short_dense": 1450592, "combined": 1094978}, "exact": true, "trials_us": {"stock": [851.5, 861.5, 867.7, 853.4, 842.4, 880.0, 839.7, 858.9, 860.9, 869.0, 859.0, 906.5], "split": [778.8, 780.5, 777.1, 810.2, 775.5, 775.8, 769.1, 781.5, 782.2, 790.7, 795.8, 781.8], "short_dense": [771.9, 770.5, 776.3, 780.6, 750.7, 758.8, 772.8, 773.2, 784.0, 766.1, 768.5, 771.5], "combined": [692.1, 704.1, 702.0, 709.3, 685.2, 691.8, 704.8, 704.6, 695.7, 710.7, 702.3, 701.2]}}
{"capture": "m4-layer2-524288.npz", "part": "indexer", "rows": 6, "keys": 65537, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 12, "median_us": {"stock": 879.3, "split": 791.4, "short_dense": 796.4, "combined": 721.1}, "peak_extra_bytes": {"stock": 28090140, "split": 26882500, "short_dense": 3122222, "combined": 1914582}, "exact": true, "trials_us": {"stock": [855.7, 889.4, 863.3, 882.8, 875.8, 890.7, 871.8, 894.8, 860.5, 892.0, 875.7, 882.9], "split": [790.0, 788.0, 780.2, 825.2, 787.7, 799.8, 790.3, 796.1, 788.8, 792.5, 795.3, 812.2], "short_dense": [789.4, 787.0, 797.0, 806.3, 800.2, 792.2, 796.5, 814.2, 792.9, 841.5, 796.3, 794.6], "combined": [705.4, 716.9, 724.0, 719.7, 721.7, 721.8, 716.7, 741.8, 720.5, 735.3, 713.4, 724.8]}}
{"capture": "m4-layer2-524288.npz", "part": "indexer", "rows": 6, "keys": 81919, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 12, "median_us": {"stock": 990.2, "split": 917.0, "short_dense": 924.45, "combined": 864.35}, "peak_extra_bytes": {"stock": 34987568, "split": 33566768, "short_dense": 10019650, "combined": 8598850}, "exact": true, "trials_us": {"stock": [990.0, 964.2, 972.7, 990.6, 999.4, 997.5, 979.6, 1001.4, 990.4, 984.1, 991.0, 988.8], "split": [919.0, 897.6, 908.8, 915.0, 898.6, 930.6, 919.0, 1024.0, 904.4, 935.9, 923.5, 902.8], "short_dense": [941.5, 916.1, 918.5, 991.3, 915.3, 934.2, 923.7, 966.6, 909.5, 926.0, 925.2, 917.9], "combined": [900.3, 864.9, 861.8, 848.2, 863.8, 861.1, 862.6, 874.6, 873.9, 865.3, 856.4, 867.6]}}
{"capture": "m4-layer2-524288.npz", "part": "indexer", "rows": 6, "keys": 131073, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 12, "median_us": {"stock": 1654.45, "split": 1551.15, "short_dense": 1493.45, "combined": 1398.7}, "peak_extra_bytes": {"stock": 55926716, "split": 53703092, "short_dense": 5809366, "combined": 3585734}, "exact": true, "trials_us": {"stock": [1413.5, 1540.5, 1528.0, 1658.0, 1659.0, 1852.1, 1781.0, 1652.2, 1653.7, 1918.3, 1655.2, 1635.3], "split": [1470.9, 1425.9, 1453.8, 1557.8, 1572.3, 1582.8, 1568.3, 1574.4, 1624.3, 1518.8, 1544.5, 1536.3], "short_dense": [1381.1, 1350.8, 1370.0, 1642.9, 1653.8, 1485.6, 1501.3, 1543.4, 1571.6, 1469.4, 1465.0, 1526.2], "combined": [1292.9, 1268.6, 1277.8, 1302.9, 1400.7, 1396.7, 1405.4, 1500.1, 1413.2, 1382.8, 1453.1, 1649.7]}}
{"capture": "m4-layer2-524288.npz", "part": "indexer", "rows": 6, "keys": 196693, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 12, "median_us": {"stock": 1958.0, "split": 1884.05, "short_dense": 1784.3, "combined": 1670.55}, "peak_extra_bytes": {"stock": 83468844, "split": 80475172, "short_dense": 8201544, "combined": 5191488}, "exact": true, "trials_us": {"stock": [2179.0, 2153.0, 2263.8, 2044.3, 1969.2, 1946.8, 1937.9, 1978.5, 1927.8, 1867.8, 1896.0, 1886.2], "split": [2161.4, 2338.4, 2053.3, 1975.2, 2083.2, 1893.4, 1874.7, 1840.1, 1804.5, 1811.5, 1808.8, 1808.1], "short_dense": [2044.0, 2018.0, 1973.5, 1845.3, 1852.9, 1821.8, 1746.8, 1708.4, 1684.5, 1684.2, 1682.4, 1692.8], "combined": [1988.6, 1911.3, 1809.2, 1763.8, 1672.7, 1659.7, 1669.1, 1672.0, 1640.1, 1607.2, 1594.3, 1619.1]}}
{"capture": "m4-layer2-524288.npz", "part": "indexer", "rows": 6, "keys": 262271, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 12, "median_us": {"stock": 2796.25, "split": 2711.0, "short_dense": 2596.2, "combined": 2345.75}, "peak_extra_bytes": {"stock": 111010852, "split": 107230748, "short_dense": 10544960, "combined": 6764856}, "exact": true, "trials_us": {"stock": [2903.7, 2780.5, 2762.3, 2794.8, 2777.3, 2757.7, 2809.9, 2906.7, 2797.7, 2715.0, 2803.1, 2846.5], "split": [2697.0, 2774.8, 2857.8, 2659.4, 2663.6, 2687.8, 2684.5, 2667.2, 2726.5, 2725.0, 2778.8, 2829.4], "short_dense": [2591.7, 2527.0, 2740.2, 2542.5, 2638.0, 2669.0, 2653.7, 2600.7, 2587.5, 2551.4, 2513.5, 2656.3], "combined": [2291.6, 2332.5, 2424.1, 2464.2, 2351.4, 2412.0, 2515.9, 2340.1, 2372.5, 2313.6, 2318.3, 2334.0]}}
{"capture": "m4-layer2-524288.npz", "part": "indexer", "rows": 7, "keys": 65536, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 12, "median_us": {"stock": 2364.9, "split": 2184.75, "short_dense": 1221.9, "combined": 1025.55}, "peak_extra_bytes": {"stock": 31717238, "split": 31064566, "short_dense": 1669910, "combined": 1276876}, "exact": true, "trials_us": {"stock": [2164.2, 2399.2, 2129.2, 2214.2, 2235.2, 2330.6, 2256.3, 2652.3, 2722.6, 2803.1, 2559.5, 2735.0], "split": [2039.6, 2067.4, 1976.8, 2185.7, 2090.7, 2299.1, 2158.0, 2183.8, 2277.8, 2449.7, 2687.0, 2534.2], "short_dense": [1112.6, 1051.9, 1292.8, 1173.0, 1124.0, 1075.5, 1363.0, 1164.5, 1381.9, 1270.8, 1491.3, 1392.1], "combined": [944.5, 901.2, 1027.8, 992.6, 1004.8, 925.8, 1069.2, 1023.3, 1122.0, 1080.7, 1165.1, 1212.4]}}
{"capture": "m4-layer2-524288.npz", "part": "indexer", "rows": 7, "keys": 65537, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 12, "median_us": {"stock": 1967.45, "split": 1815.45, "short_dense": 1058.9, "combined": 903.25}, "peak_extra_bytes": {"stock": 31637822, "split": 30016448, "short_dense": 3587334, "combined": 2227610}, "exact": true, "trials_us": {"stock": [1982.0, 1971.9, 1963.0, 2022.2, 1958.5, 2035.5, 1960.2, 1927.7, 1923.2, 1944.1, 2003.5, 2042.0], "split": [1820.6, 1786.5, 1895.2, 1837.3, 1837.0, 1790.2, 1768.7, 1804.2, 1748.7, 1810.3, 1832.2, 1907.2], "short_dense": [1048.0, 1056.1, 1059.9, 1052.4, 1072.3, 1036.5, 1283.1, 1066.9, 1063.8, 1053.5, 1058.6, 1059.2], "combined": [918.4, 913.3, 903.9, 902.6, 901.0, 891.5, 907.6, 902.3, 922.0, 902.5, 916.8, 902.2]}}
{"capture": "m4-layer2-524288.npz", "part": "indexer", "rows": 7, "keys": 81919, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 12, "median_us": {"stock": 2485.55, "split": 2110.7, "short_dense": 1435.6, "combined": 1305.1}, "peak_extra_bytes": {"stock": 40810424, "split": 35045532, "short_dense": 11680600, "combined": 10025932}, "exact": true, "trials_us": {"stock": [2266.1, 2443.1, 2265.3, 2444.2, 2552.5, 2672.4, 2529.2, 2670.0, 2526.9, 2395.7, 2270.2, 2621.2], "split": [2109.0, 2066.4, 2099.5, 2083.1, 2421.5, 2232.4, 2579.5, 2112.4, 2415.7, 2080.5, 2192.2, 2106.5], "short_dense": [1752.5, 1430.3, 1418.9, 1430.8, 1424.2, 1454.3, 1724.5, 1431.0, 1451.5, 1440.2, 1443.4, 1425.2], "combined": [1278.5, 1274.5, 1333.8, 1267.9, 1381.4, 1319.8, 1403.2, 1305.7, 1319.7, 1298.8, 1272.1, 1304.5]}}
{"capture": "m4-layer2-524288.npz", "part": "indexer", "rows": 7, "keys": 131073, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 12, "median_us": {"stock": 3892.55, "split": 3223.3, "short_dense": 1691.85, "combined": 1461.7}, "peak_extra_bytes": {"stock": 39289356, "split": 59818872, "short_dense": 6749670, "combined": 4160922}, "exact": true, "trials_us": {"stock": [4097.3, 3910.6, 4010.7, 3859.7, 3405.2, 3981.8, 3387.7, 3836.5, 4090.3, 3365.8, 3945.8, 3874.5], "split": [3177.2, 3163.4, 3767.4, 3238.5, 3574.3, 3218.6, 3192.5, 3214.0, 3569.5, 3281.5, 3186.7, 3228.0], "short_dense": [2276.5, 1643.4, 2298.3, 1694.0, 1699.0, 1636.2, 1678.0, 1625.0, 2309.0, 1689.7, 1630.8, 1697.8], "combined": [1513.5, 1445.9, 1481.2, 1470.5, 1453.5, 1461.2, 1441.1, 1447.7, 1462.2, 1494.5, 1464.8, 1449.4]}}
{"capture": "m4-layer2-524288.npz", "part": "indexer", "rows": 7, "keys": 196693, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 12, "median_us": {"stock": 5384.4, "split": 4615.15, "short_dense": 2285.1, "combined": 2077.35}, "peak_extra_bytes": {"stock": 97402142, "split": 87377030, "short_dense": 9552062, "combined": 6045810}, "exact": true, "trials_us": {"stock": [5597.4, 4749.0, 5671.8, 5676.7, 4777.8, 5445.0, 4834.3, 5603.2, 4784.4, 5323.8, 5677.2, 5185.4], "split": [4589.5, 4671.5, 4589.2, 4621.7, 4608.6, 4704.6, 4608.4, 4745.7, 4552.6, 4655.5, 4560.8, 5058.0], "short_dense": [2462.7, 2259.5, 3269.8, 2270.0, 2281.0, 2271.1, 2516.6, 2246.9, 2242.8, 2289.2, 2573.3, 2370.1], "combined": [2077.4, 2089.4, 2101.1, 2060.2, 2248.5, 2071.8, 2126.3, 2026.1, 2139.6, 2055.6, 2077.3, 2051.8]}}
{"capture": "m4-layer2-524288.npz", "part": "indexer", "rows": 7, "keys": 262271, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 12, "median_us": {"stock": 5772.6, "split": 5553.8, "short_dense": 2843.3, "combined": 2642.0}, "peak_extra_bytes": {"stock": 129531754, "split": 116754588, "short_dense": 12321546, "combined": 7897790}, "exact": true, "trials_us": {"stock": [5971.6, 5784.4, 5800.1, 6279.5, 5911.8, 5559.6, 5708.0, 5760.8, 5647.2, 6144.8, 5689.3, 5676.5], "split": [5841.0, 5683.2, 5528.9, 5578.7, 5422.3, 5415.9, 5582.7, 5386.3, 5747.5, 5455.5, 5609.0, 5493.7], "short_dense": [3148.4, 2953.5, 3927.3, 2824.3, 3114.5, 2855.5, 2837.0, 2849.6, 2812.7, 2834.6, 2794.2, 2787.1], "combined": [2727.0, 2752.7, 2583.8, 2706.6, 2576.5, 2580.0, 2562.2, 2553.9, 2724.4, 2639.0, 2645.0, 2652.2]}}
{"capture": "m4-layer2-524288.npz", "part": "indexer", "rows": 8, "keys": 65536, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 12, "median_us": {"stock": 2024.55, "split": 1860.3, "short_dense": 1049.95, "combined": 920.3}, "peak_extra_bytes": {"stock": 36229534, "split": 34303982, "short_dense": 1889730, "combined": 1459284}, "exact": true, "trials_us": {"stock": [1991.9, 2298.2, 1994.5, 2173.7, 2191.7, 1990.4, 2004.2, 1998.6, 2044.9, 2088.2, 1976.0, 2274.7], "split": [2211.1, 1883.1, 1854.9, 1899.7, 1842.0, 1859.8, 1860.8, 1807.0, 1848.2, 1891.1, 1859.4, 1937.7], "short_dense": [1144.3, 1059.8, 1047.3, 1037.6, 1052.6, 1036.8, 1132.2, 1639.3, 1150.5, 1036.1, 1040.0, 1032.0], "combined": [914.5, 929.3, 936.8, 910.9, 920.1, 920.5, 920.6, 902.0, 930.8, 925.5, 909.0, 914.7]}}
{"capture": "m4-layer2-524288.npz", "part": "indexer", "rows": 8, "keys": 65537, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 12, "median_us": {"stock": 2040.2, "split": 1877.05, "short_dense": 1130.65, "combined": 985.65}, "peak_extra_bytes": {"stock": 36180904, "split": 33026226, "short_dense": 2889676, "combined": 2377272}, "exact": true, "trials_us": {"stock": [2238.4, 2015.2, 2027.9, 2024.1, 2040.4, 2053.9, 2040.2, 2040.2, 2030.5, 2019.0, 2068.9, 2270.3], "split": [1904.9, 1883.4, 1874.6, 1872.6, 1859.1, 1866.6, 2098.8, 1862.2, 2120.6, 1857.4, 1916.8, 1879.5], "short_dense": [1132.7, 1138.2, 1142.8, 1128.6, 1147.0, 1124.0, 1127.0, 1127.5, 1219.2, 1116.0, 1150.4, 1126.0], "combined": [998.4, 984.1, 978.5, 976.4, 987.2, 978.7, 999.9, 983.3, 995.9, 1008.6, 1028.2, 972.6]}}
{"capture": "m4-layer2-524288.npz", "part": "indexer", "rows": 8, "keys": 81919, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 12, "median_us": {"stock": 2455.5, "split": 2232.75, "short_dense": 1541.55, "combined": 1374.05}, "peak_extra_bytes": {"stock": 46600680, "split": 40873592, "short_dense": 13309452, "combined": 11453524}, "exact": true, "trials_us": {"stock": [2511.5, 2446.5, 2424.0, 2553.0, 2415.9, 2783.9, 2441.3, 2464.5, 2424.5, 2745.6, 2405.2, 2574.0], "split": [2280.4, 2254.5, 2239.7, 2221.3, 2212.0, 2217.7, 2507.0, 2208.8, 2227.5, 2213.8, 2246.7, 2238.0], "short_dense": [1911.2, 1593.1, 1530.6, 1540.1, 1570.5, 1519.6, 1914.7, 1536.1, 1525.5, 1543.0, 1546.3, 1532.4], "combined": [1486.1, 1371.6, 1376.5, 1356.7, 1397.0, 1366.5, 1377.5, 1387.0, 1370.0, 1365.5, 1341.8, 1400.5]}}
{"capture": "m4-layer2-524288.npz", "part": "indexer", "rows": 8, "keys": 131073, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 12, "median_us": {"stock": 4150.4, "split": 3454.1, "short_dense": 1835.95, "combined": 1611.0}, "peak_extra_bytes": {"stock": 58720812, "split": 66269104, "short_dense": 7690484, "combined": 2360888}, "exact": true, "trials_us": {"stock": [4105.3, 4366.6, 4189.8, 3638.1, 3681.5, 4223.8, 4111.0, 3645.7, 4411.6, 4239.7, 3631.2, 4376.3], "split": [3435.4, 3599.1, 3939.6, 3445.7, 3384.0, 3434.0, 3402.1, 3457.5, 3455.0, 3484.0, 4242.7, 3453.2], "short_dense": [1817.8, 1839.7, 1825.4, 1887.8, 1832.2, 1803.2, 2250.9, 1846.0, 2443.4, 1860.8, 1821.9, 1824.5], "combined": [1610.8, 1606.5, 1611.2, 1590.8, 1598.5, 1588.2, 1620.0, 1626.5, 1642.1, 1639.7, 1631.4, 1609.1]}}
{"capture": "m4-layer2-524288.npz", "part": "indexer", "rows": 8, "keys": 196693, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 12, "median_us": {"stock": 5733.85, "split": 5762.55, "short_dense": 2549.4, "combined": 2353.85}, "peak_extra_bytes": {"stock": 110839812, "split": 107283840, "short_dense": 10886196, "combined": 6900132}, "exact": true, "trials_us": {"stock": [5163.2, 5186.3, 5104.9, 6053.0, 5075.2, 6193.1, 5981.3, 5263.7, 5486.4, 6998.4, 6789.7, 10585.8], "split": [5748.3, 4934.0, 5776.8, 4959.1, 5920.3, 5120.2, 5833.8, 4938.6, 5186.1, 6155.8, 7163.9, 7955.0], "short_dense": [2553.6, 2479.3, 3816.3, 2516.8, 2536.6, 2488.0, 3751.7, 2508.3, 2601.2, 2545.2, 4261.2, 4705.2], "combined": [2350.7, 2313.2, 2367.2, 2329.3, 2357.0, 2276.8, 2454.8, 2389.2, 2305.1, 2316.9, 4224.6, 4176.2]}}
{"capture": "m4-layer2-524288.npz", "part": "indexer", "rows": 8, "keys": 262271, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 12, "median_us": {"stock": 6769.75, "split": 5957.2, "short_dense": 3348.95, "combined": 3169.6}, "peak_extra_bytes": {"stock": 148003504, "split": 137983970, "short_dense": 14048980, "combined": 9014340}, "exact": true, "trials_us": {"stock": [9184.4, 8114.0, 8263.2, 7219.2, 6850.8, 6688.7, 6242.9, 6886.4, 6474.0, 6191.5, 6104.0, 5868.8], "split": [8682.4, 7358.8, 8378.5, 6111.8, 6528.7, 5947.2, 5704.6, 5472.5, 5610.8, 5524.2, 5967.2, 5568.1], "short_dense": [5901.6, 4430.2, 5365.8, 3754.2, 3711.8, 3399.5, 3117.0, 3298.4, 3200.2, 3222.3, 3117.5, 3159.8], "combined": [4456.8, 4088.3, 3711.8, 3595.8, 3497.5, 3292.8, 2883.9, 3046.4, 2976.9, 2973.4, 2895.7, 3046.1]}}
{"capture": "m4-layer2-524288.npz", "part": "indexer", "rows": 9, "keys": 131072, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 12, "median_us": {"stock": 5151.9, "split": 4690.5}, "peak_extra_bytes": {"stock": 75792384, "split": 77266944}, "exact": true, "trials_us": {"stock": [5324.6, 4930.4, 4384.0, 5251.8, 5260.6, 5078.0, 5174.2, 5288.0, 5129.6, 4410.2, 5019.7, 5264.9], "split": [3999.8, 3937.3, 4731.3, 4658.7, 4651.3, 4637.1, 4928.2, 4876.3, 4572.4, 4743.6, 4722.3, 4928.7]}}
{"capture": "m4-layer2-524288.npz", "part": "indexer", "rows": 9, "keys": 131073, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 12, "median_us": {"stock": 5179.0, "split": 4689.9}, "peak_extra_bytes": {"stock": 37749312, "split": 77709914}, "exact": true, "trials_us": {"stock": [4471.2, 5172.7, 4541.0, 5210.7, 5598.6, 5185.3, 5138.2, 5419.3, 5449.9, 5159.1, 4469.2, 5292.2], "split": [4900.2, 3926.9, 4508.4, 4843.2, 3991.5, 4800.6, 4695.6, 4924.1, 5006.0, 3921.0, 4684.2, 3934.3]}}
{"capture": "m4-layer2-524288.npz", "part": "indexer", "rows": 9, "keys": 196693, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 12, "median_us": {"stock": 6237.55, "split": 5467.55}, "peak_extra_bytes": {"stock": 120423934, "split": 120571398}, "exact": true, "trials_us": {"stock": [6150.4, 6213.7, 6218.8, 6479.2, 6249.8, 6276.9, 6178.1, 6226.9, 6377.4, 6243.3, 6231.8, 6700.8], "split": [5435.3, 5501.6, 5694.8, 5776.1, 5458.4, 5383.0, 5476.7, 5422.8, 5356.7, 5650.8, 5511.7, 5445.6]}}
{"capture": "m4-layer2-524288.npz", "part": "indexer", "rows": 9, "keys": 262271, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 12, "median_us": {"stock": 8373.95, "split": 7085.3}, "peak_extra_bytes": {"stock": 155355366, "split": 160712954}, "exact": true, "trials_us": {"stock": [8031.3, 8424.0, 8044.7, 8290.6, 8378.3, 7980.7, 8449.0, 8862.0, 8401.8, 8369.6, 8084.8, 8402.4], "split": [7297.0, 6265.7, 7209.8, 6936.8, 7027.7, 6854.0, 7029.6, 7302.7, 7141.0, 7446.7, 7169.9, 6973.1]}}
{"capture": "m4-layer2-524288.npz", "part": "indexer", "rows": 16, "keys": 131072, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 12, "median_us": {"stock": 7016.05, "split": 7065.7}, "peak_extra_bytes": {"stock": 142639108, "split": 142901260}, "exact": true, "trials_us": {"stock": [7856.4, 8321.0, 7405.3, 8132.4, 7038.2, 7093.3, 6993.9, 6848.0, 6852.3, 6174.7, 6426.3, 6119.2], "split": [7269.9, 7564.5, 7192.9, 7577.6, 6938.5, 7780.3, 7376.0, 6079.4, 6129.0, 5883.8, 5567.2, 6193.7]}}
{"capture": "m4-layer2-524288.npz", "part": "indexer", "rows": 16, "keys": 131073, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 12, "median_us": {"stock": 6708.85, "split": 6264.5}, "peak_extra_bytes": {"stock": 142656548, "split": 142918700}, "exact": true, "trials_us": {"stock": [6699.8, 7054.5, 6680.6, 7160.8, 7091.2, 6579.5, 6530.6, 6525.6, 6717.9, 6880.8, 6625.3, 6777.1], "split": [6050.8, 6640.2, 6077.8, 6666.5, 5873.5, 6667.0, 6053.9, 6326.8, 6109.3, 6454.9, 6202.2, 6501.7]}}
{"capture": "m4-layer2-524288.npz", "part": "indexer", "rows": 16, "keys": 196693, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 12, "median_us": {"stock": 8695.3, "split": 8166.55}, "peak_extra_bytes": {"stock": 214059684, "split": 214321836}, "exact": true, "trials_us": {"stock": [9139.9, 8550.8, 8477.5, 8913.2, 8487.3, 9571.6, 8728.1, 8637.6, 8609.5, 8662.5, 9260.5, 9174.5], "split": [8183.6, 8182.8, 8223.0, 8112.0, 8282.1, 8677.4, 8148.5, 8150.3, 7910.2, 7915.9, 8045.7, 8990.5]}}
{"capture": "m4-layer2-524288.npz", "part": "indexer", "rows": 16, "keys": 262271, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 12, "median_us": {"stock": 12870.3, "split": 11442.0}, "peak_extra_bytes": {"stock": 285396964, "split": 285659116}, "exact": true, "trials_us": {"stock": [12456.6, 11961.8, 12701.5, 11833.7, 11954.6, 13292.5, 12501.0, 13871.8, 13039.1, 14021.9, 13129.1, 14346.3], "split": [11182.3, 11268.3, 11081.8, 10768.2, 11097.8, 11497.2, 11386.8, 11558.9, 11520.1, 11511.4, 12166.1, 12542.2]}}
{"capture": "m4-layer2-524288.npz", "part": "indexer", "rows": 24, "keys": 131072, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 12, "median_us": {"stock": 6732.85, "split": 6134.75}, "peak_extra_bytes": {"stock": 213958660, "split": 214351884}, "exact": true, "trials_us": {"stock": [6595.2, 7333.9, 5904.4, 7105.5, 6822.9, 7169.7, 6692.7, 7078.3, 6773.0, 5877.2, 5658.7, 6046.9], "split": [6207.8, 6714.8, 5713.4, 6668.7, 5562.7, 5818.9, 6178.0, 6262.9, 5428.2, 6091.5, 5627.3, 6277.5]}}
{"capture": "m4-layer2-524288.npz", "part": "indexer", "rows": 24, "keys": 131073, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 12, "median_us": {"stock": 6177.9, "split": 5760.9}, "peak_extra_bytes": {"stock": 213976628, "split": 214369852}, "exact": true, "trials_us": {"stock": [5730.4, 6430.8, 5919.8, 6326.8, 5911.4, 6541.1, 5979.9, 6881.4, 6029.0, 7057.2, 5968.4, 7145.3], "split": [5732.5, 5490.8, 5319.3, 6000.5, 6301.9, 6167.7, 5646.6, 6069.2, 5498.0, 6182.7, 5478.1, 5789.3]}}
{"capture": "m4-layer2-524288.npz", "part": "indexer", "rows": 24, "keys": 196693, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 12, "median_us": {"stock": 9606.85, "split": 8697.9}, "peak_extra_bytes": {"stock": 321064948, "split": 321458172}, "exact": true, "trials_us": {"stock": [9585.5, 9506.5, 9628.2, 9866.5, 10173.3, 9436.8, 10099.5, 9762.4, 9297.2, 9125.0, 9226.9, 10194.2], "split": [8621.5, 10270.8, 8670.0, 8725.8, 8748.3, 9469.2, 9755.8, 9552.7, 8275.3, 8348.3, 8271.5, 8101.5]}}
{"capture": "m4-layer2-524288.npz", "part": "indexer", "rows": 24, "keys": 262271, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 12, "median_us": {"stock": 14395.15, "split": 12995.25}, "peak_extra_bytes": {"stock": 428087252, "split": 428480476}, "exact": true, "trials_us": {"stock": [15008.9, 16667.6, 15107.7, 14374.4, 13983.4, 13515.5, 13194.1, 16047.6, 14415.9, 14294.0, 12839.3, 15457.0], "split": [13504.7, 15112.9, 13890.4, 12994.2, 13868.0, 12129.7, 11956.3, 11975.8, 12943.3, 11492.1, 12996.3, 13723.0]}}
{"capture": "m4-layer2-524288.npz", "part": "indexer", "rows": 32, "keys": 131072, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 12, "median_us": {"stock": 12292.2, "split": 11641.15}, "peak_extra_bytes": {"stock": 285278212, "split": 285802508}, "exact": true, "trials_us": {"stock": [12328.6, 14848.2, 13111.6, 13441.8, 12970.8, 11608.5, 12298.6, 12285.8, 11036.1, 11086.7, 11228.7, 11023.6], "split": [11805.5, 13959.8, 12720.1, 12567.4, 11626.3, 11656.0, 10695.3, 11216.8, 11790.8, 10647.4, 10697.5, 10624.5]}}
{"capture": "m4-layer2-524288.npz", "part": "indexer", "rows": 32, "keys": 131073, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 12, "median_us": {"stock": 13332.95, "split": 12514.7}, "peak_extra_bytes": {"stock": 285296708, "split": 285821004}, "exact": true, "trials_us": {"stock": [12879.8, 13442.3, 13071.7, 13222.4, 12908.9, 14483.2, 13962.4, 14224.2, 14169.9, 13576.6, 13223.6, 12714.4], "split": [11297.8, 12536.0, 10923.8, 12259.8, 13178.5, 13102.3, 13249.9, 13963.8, 12471.1, 12667.3, 11806.2, 12493.4]}}
{"capture": "m4-layer2-524288.npz", "part": "indexer", "rows": 32, "keys": 196693, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 12, "median_us": {"stock": 17454.25, "split": 15374.4}, "peak_extra_bytes": {"stock": 428086596, "split": 428610892}, "exact": true, "trials_us": {"stock": [14818.2, 18073.5, 15622.1, 18154.1, 15667.9, 17558.3, 16978.0, 17350.2, 15530.1, 18467.7, 18068.8, 20433.7], "split": [14117.9, 14118.5, 14715.9, 14748.5, 14121.9, 16672.8, 16000.3, 14482.2, 16379.2, 17553.5, 18510.8, 19449.4]}}
{"capture": "m4-layer2-524288.npz", "part": "indexer", "rows": 32, "keys": 262271, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 12, "median_us": {"stock": 20920.85, "split": 21915.5}, "peak_extra_bytes": {"stock": 570777540, "split": 571301836}, "exact": true, "trials_us": {"stock": [23788.7, 23785.2, 20545.2, 20809.2, 23089.9, 20239.3, 19670.2, 25629.2, 19135.6, 25514.7, 20271.5, 21032.5], "split": [22529.8, 24981.1, 19222.1, 24835.7, 21413.4, 25146.5, 22198.5, 17898.0, 21632.5, 18931.2, 19347.7, 24977.0]}}
~~~

#### File short-hold-b.jsonl

~~~jsonl
{"capture": "m4-layer2-524288.npz", "part": "indexer", "rows": 32, "keys": 262271, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 12, "median_us": {"stock": 20391.6, "split": 18362.85}, "peak_extra_bytes": {"stock": 570777540, "split": 549199816}, "exact": true, "trials_us": {"stock": [17020.9, 17417.0, 20406.0, 19253.3, 19604.2, 22513.8, 21587.8, 20512.0, 20377.2, 23413.4, 19852.2, 20882.3], "split": [15977.1, 15827.3, 16997.6, 17201.9, 18390.9, 19770.7, 19776.4, 19502.8, 18720.0, 18334.8, 18315.5, 18649.3]}}
{"capture": "m4-layer2-524288.npz", "part": "indexer", "rows": 32, "keys": 196693, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 12, "median_us": {"stock": 13674.75, "split": 13666.75}, "peak_extra_bytes": {"stock": 428086596, "split": 428610892}, "exact": true, "trials_us": {"stock": [14944.8, 14466.6, 14068.8, 16095.7, 13574.9, 14415.1, 13095.3, 13377.5, 13440.5, 13774.6, 13528.0, 12930.3], "split": [14255.3, 13762.6, 12712.9, 12176.5, 11956.3, 15295.3, 14508.6, 13570.9, 12317.2, 14664.7, 11988.6, 15008.0]}}
{"capture": "m4-layer2-524288.npz", "part": "indexer", "rows": 32, "keys": 131073, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 12, "median_us": {"stock": 9504.2, "split": 9463.8}, "peak_extra_bytes": {"stock": 285296708, "split": 285821004}, "exact": true, "trials_us": {"stock": [8126.7, 10220.4, 9825.3, 8507.8, 10081.5, 8848.0, 8879.9, 9077.2, 10322.8, 9183.1, 10406.0, 11264.7], "split": [7453.8, 9133.0, 9551.2, 10051.6, 9918.5, 9376.4, 9848.2, 8520.4, 8462.3, 8549.5, 9911.7, 10049.0]}}
{"capture": "m4-layer2-524288.npz", "part": "indexer", "rows": 32, "keys": 131072, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 12, "median_us": {"stock": 10966.7, "split": 10291.95}, "peak_extra_bytes": {"stock": 285278212, "split": 285802508}, "exact": true, "trials_us": {"stock": [13285.3, 13206.6, 12007.0, 10051.5, 11284.2, 10485.2, 10439.8, 9955.0, 11423.9, 11480.0, 10649.2, 10289.7], "split": [10987.2, 10677.9, 12345.3, 10334.8, 9502.1, 9450.6, 10042.5, 10433.8, 10249.1, 10483.7, 9444.0, 9929.0]}}
{"capture": "m4-layer2-524288.npz", "part": "indexer", "rows": 24, "keys": 262271, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 12, "median_us": {"stock": 16787.55, "split": 15240.6}, "peak_extra_bytes": {"stock": 428087252, "split": 428480476}, "exact": true, "trials_us": {"stock": [16272.9, 18761.9, 17022.1, 16837.7, 18258.5, 16768.9, 16806.2, 17056.3, 16144.2, 16122.1, 16009.0, 15702.1], "split": [14860.6, 16473.8, 15057.2, 15356.0, 16068.8, 15125.2, 15361.2, 16134.4, 16600.1, 14603.6, 14006.6, 14399.2]}}
{"capture": "m4-layer2-524288.npz", "part": "indexer", "rows": 24, "keys": 196693, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 12, "median_us": {"stock": 11762.05, "split": 10994.4}, "peak_extra_bytes": {"stock": 321064948, "split": 321458172}, "exact": true, "trials_us": {"stock": [12842.9, 13796.5, 13644.5, 11890.6, 11633.5, 11379.2, 12748.8, 11238.2, 11232.4, 11025.8, 11270.5, 12257.9], "split": [12018.1, 12581.2, 11984.7, 11077.0, 11772.0, 10725.8, 10265.7, 10457.6, 11606.8, 10911.8, 10442.0, 10457.5]}}
{"capture": "m4-layer2-524288.npz", "part": "indexer", "rows": 24, "keys": 131073, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 12, "median_us": {"stock": 10406.6, "split": 9863.9}, "peak_extra_bytes": {"stock": 213976628, "split": 214369852}, "exact": true, "trials_us": {"stock": [10310.0, 12498.3, 13124.2, 11565.2, 10503.2, 10772.7, 9876.7, 9561.8, 9718.8, 10665.3, 9714.8, 9135.9], "split": [10736.7, 9973.4, 10256.8, 11177.7, 9874.5, 9853.3, 10274.4, 8878.5, 8733.8, 9478.5, 8562.5, 9748.0]}}
{"capture": "m4-layer2-524288.npz", "part": "indexer", "rows": 24, "keys": 131072, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 12, "median_us": {"stock": 8438.8, "split": 7601.2}, "peak_extra_bytes": {"stock": 213958660, "split": 214351884}, "exact": true, "trials_us": {"stock": [8450.8, 9166.1, 8401.2, 7793.3, 7870.0, 7987.8, 8925.1, 8286.9, 8682.1, 9253.4, 8426.8, 9243.3], "split": [8443.9, 8851.1, 7535.8, 7322.1, 7501.3, 8315.2, 7839.2, 8704.6, 7494.4, 7666.6, 7427.8, 7453.4]}}
{"capture": "m4-layer2-524288.npz", "part": "indexer", "rows": 16, "keys": 262271, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 12, "median_us": {"stock": 12672.0, "split": 11158.1}, "peak_extra_bytes": {"stock": 285396964, "split": 285659116}, "exact": true, "trials_us": {"stock": [11877.4, 11975.3, 12581.1, 14090.2, 13828.3, 12974.1, 13006.3, 11572.0, 12454.6, 12762.9, 12233.4, 13606.9], "split": [10818.8, 10625.8, 11644.9, 11904.2, 12541.6, 11228.2, 10994.8, 11278.8, 11088.0, 10899.2, 11073.0, 12355.0]}}
{"capture": "m4-layer2-524288.npz", "part": "indexer", "rows": 16, "keys": 196693, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 12, "median_us": {"stock": 11031.3, "split": 10000.35}, "peak_extra_bytes": {"stock": 214059684, "split": 214321836}, "exact": true, "trials_us": {"stock": [9457.8, 9853.8, 10296.4, 10899.0, 11338.1, 12917.2, 12796.5, 12729.5, 12697.2, 11095.1, 10666.6, 10967.5], "split": [8546.7, 8565.2, 9827.4, 9395.1, 10415.5, 10550.1, 11345.4, 11856.0, 10291.5, 10130.1, 9870.6, 9503.5]}}
{"capture": "m4-layer2-524288.npz", "part": "indexer", "rows": 16, "keys": 131073, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 12, "median_us": {"stock": 8466.7, "split": 7886.05}, "peak_extra_bytes": {"stock": 142656548, "split": 142918700}, "exact": true, "trials_us": {"stock": [8989.3, 7963.8, 7396.3, 8621.2, 8677.6, 9033.6, 8632.9, 9800.8, 8272.0, 8013.9, 8200.9, 8312.2], "split": [7809.5, 8557.9, 7781.3, 8005.0, 7751.7, 8409.7, 8165.6, 7822.8, 7894.3, 7704.9, 7877.8, 7949.4]}}
{"capture": "m4-layer2-524288.npz", "part": "indexer", "rows": 16, "keys": 131072, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 12, "median_us": {"stock": 8581.75, "split": 7602.85}, "peak_extra_bytes": {"stock": 142639108, "split": 142901260}, "exact": true, "trials_us": {"stock": [8516.5, 8647.0, 8372.6, 7113.5, 6673.8, 7624.6, 7286.8, 9245.4, 8681.2, 10242.7, 9791.2, 9982.5], "split": [7581.3, 6627.0, 7314.5, 6499.8, 7420.5, 8007.1, 7882.2, 8467.0, 7624.4, 9212.6, 7246.6, 8019.6]}}
{"capture": "m4-layer2-524288.npz", "part": "indexer", "rows": 9, "keys": 262271, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 12, "median_us": {"stock": 10747.5, "split": 9322.15}, "peak_extra_bytes": {"stock": 160565490, "split": 160712954}, "exact": true, "trials_us": {"stock": [9690.0, 8684.8, 8946.3, 9543.2, 9517.6, 10429.8, 11065.2, 11488.7, 12277.8, 14345.6, 11880.1, 11454.5], "split": [9126.6, 7766.2, 7427.0, 7831.3, 8292.0, 12538.8, 8902.2, 9517.7, 10177.5, 10951.2, 9818.5, 10411.2]}}
{"capture": "m4-layer2-524288.npz", "part": "indexer", "rows": 9, "keys": 196693, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 12, "median_us": {"stock": 6567.6, "split": 5785.05}, "peak_extra_bytes": {"stock": 120423934, "split": 120571398}, "exact": true, "trials_us": {"stock": [6690.1, 6625.0, 6218.0, 7438.2, 7455.2, 9266.2, 7274.2, 6510.2, 6471.1, 6369.8, 6415.2, 6317.0], "split": [5344.5, 5899.7, 5832.9, 5908.2, 8156.8, 8868.9, 5737.2, 5723.2, 5630.2, 5591.9, 5678.5, 5971.0]}}
{"capture": "m4-layer2-524288.npz", "part": "indexer", "rows": 9, "keys": 131073, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 12, "median_us": {"stock": 4504.45, "split": 4043.0}, "peak_extra_bytes": {"stock": 66060864, "split": 76530266}, "exact": true, "trials_us": {"stock": [4446.1, 4431.1, 4559.3, 4510.5, 4478.6, 4419.1, 4498.4, 5166.2, 5317.5, 4411.3, 5165.9, 5387.0], "split": [4668.5, 3951.5, 3994.8, 4020.8, 3909.8, 4008.7, 3906.3, 4630.5, 4873.5, 4065.2, 4593.8, 4846.9]}}
{"capture": "m4-layer2-524288.npz", "part": "indexer", "rows": 9, "keys": 131072, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 12, "median_us": {"stock": 5138.5, "split": 4832.7}, "peak_extra_bytes": {"stock": 76382208, "split": 75644936}, "exact": true, "trials_us": {"stock": [4937.0, 5147.2, 5116.5, 4884.9, 5322.8, 4421.4, 5107.9, 5173.7, 5129.8, 5352.8, 5401.5, 5495.1], "split": [4976.4, 4567.9, 4884.9, 4831.8, 4904.7, 4783.8, 4833.6, 4866.1, 4556.8, 4905.8, 4818.1, 4535.0]}}
{"capture": "m4-layer2-524288.npz", "part": "indexer", "rows": 8, "keys": 262271, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 12, "median_us": {"stock": 5857.3, "split": 5588.45, "short_dense": 3154.6, "combined": 2938.3}, "peak_extra_bytes": {"stock": 148003504, "split": 137983970, "short_dense": 14048980, "combined": 9014340}, "exact": true, "trials_us": {"stock": [5918.4, 5940.1, 5708.9, 6116.8, 6487.5, 6105.6, 5826.8, 5887.8, 5754.8, 5559.9, 5608.9, 5795.8], "split": [5528.1, 5566.8, 5569.8, 5858.2, 5681.8, 5607.1, 6015.9, 5686.8, 5518.5, 5535.7, 5955.2, 5469.3], "short_dense": [3852.2, 3142.5, 4135.6, 3251.0, 3248.2, 3343.6, 3166.1, 3143.1, 3124.7, 3137.3, 3125.5, 3126.7], "combined": [3024.8, 2903.5, 2934.9, 2906.4, 3018.2, 2894.0, 2891.6, 2998.6, 2966.8, 2941.7, 2974.8, 2866.4]}}
{"capture": "m4-layer2-524288.npz", "part": "indexer", "rows": 8, "keys": 196693, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 12, "median_us": {"stock": 5220.05, "split": 4973.15, "short_dense": 2663.1, "combined": 2383.85}, "peak_extra_bytes": {"stock": 110970888, "split": 107279740, "short_dense": 4299784, "combined": 6900132}, "exact": true, "trials_us": {"stock": [5077.8, 5073.7, 5918.5, 5088.0, 5972.5, 5097.8, 5153.5, 5914.2, 5286.6, 6026.3, 5080.2, 5966.2], "split": [4917.5, 4965.2, 4981.1, 5038.2, 5010.2, 4941.8, 4956.6, 4996.9, 4938.6, 5008.3, 6015.9, 4961.0], "short_dense": [3467.8, 2508.2, 2478.3, 2623.4, 2494.5, 2516.0, 3616.1, 2576.7, 3470.8, 2702.8, 3491.0, 2759.2], "combined": [2392.9, 2314.0, 2250.2, 2384.5, 2436.5, 2531.5, 2395.5, 2347.3, 2253.5, 2383.2, 2360.4, 2567.8]}}
{"capture": "m4-layer2-524288.npz", "part": "indexer", "rows": 8, "keys": 131073, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 12, "median_us": {"stock": 4157.0, "split": 3442.65, "short_dense": 1814.4, "combined": 1618.45}, "peak_extra_bytes": {"stock": 70046864, "split": 71086598, "short_dense": 7690484, "combined": 4752996}, "exact": true, "trials_us": {"stock": [3621.6, 4481.3, 4063.2, 4109.8, 3661.6, 4307.2, 3624.7, 3654.1, 4280.5, 4494.8, 4204.2, 4365.7], "split": [3407.0, 3442.2, 3454.2, 3401.7, 3421.1, 3452.3, 3411.7, 3449.8, 3423.9, 3443.1, 3935.1, 3573.0], "short_dense": [2417.5, 1807.7, 2199.2, 1799.9, 1806.2, 1875.6, 2320.3, 1872.2, 1815.5, 1804.9, 1813.3, 1796.9], "combined": [1597.6, 1575.4, 1621.8, 1638.5, 1616.2, 1627.8, 1607.5, 1642.9, 1917.6, 1611.9, 1620.7, 1605.6]}}
{"capture": "m4-layer2-524288.npz", "part": "indexer", "rows": 8, "keys": 81919, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 12, "median_us": {"stock": 2610.9, "split": 2279.95, "short_dense": 1618.45, "combined": 1392.35}, "peak_extra_bytes": {"stock": 44323260, "split": 42708970, "short_dense": 13309452, "combined": 11453524}, "exact": true, "trials_us": {"stock": [2941.2, 2468.8, 2539.4, 2569.5, 2511.7, 2653.0, 2447.5, 2652.1, 2618.8, 2643.2, 2750.3, 2603.0], "split": [2375.0, 2270.9, 2264.8, 2256.5, 2287.9, 2301.2, 2271.0, 2248.3, 2272.0, 2413.7, 2628.1, 2433.5], "short_dense": [1939.9, 1573.3, 1762.3, 1568.5, 1776.8, 1564.5, 1794.6, 1558.3, 1663.6, 1566.6, 1757.6, 1568.2], "combined": [1651.1, 1507.2, 1435.4, 1386.9, 1381.4, 1397.8, 1468.5, 1384.0, 1372.8, 1413.5, 1379.6, 1384.2]}}
{"capture": "m4-layer2-524288.npz", "part": "indexer", "rows": 8, "keys": 65537, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 12, "median_us": {"stock": 2221.5, "split": 2014.25, "short_dense": 1216.6, "combined": 1015.4}, "peak_extra_bytes": {"stock": 37409748, "split": 34091478, "short_dense": 4118520, "combined": 2541156}, "exact": true, "trials_us": {"stock": [2069.2, 2029.1, 2037.3, 2174.0, 2107.2, 2270.4, 2253.5, 2347.8, 2215.5, 2315.4, 2227.5, 2297.4], "split": [1896.6, 1883.9, 1863.7, 1879.8, 1923.3, 2093.5, 2065.7, 2000.4, 2028.1, 2107.9, 2346.8, 2054.2], "short_dense": [1207.0, 1129.5, 1138.5, 1131.4, 1167.8, 1346.0, 1234.8, 1226.2, 1228.5, 1169.2, 1402.8, 1255.5], "combined": [985.4, 985.7, 1009.7, 982.9, 1030.4, 1008.0, 1042.2, 1021.6, 1021.1, 1005.1, 1109.7, 1083.6]}}
{"capture": "m4-layer2-524288.npz", "part": "indexer", "rows": 8, "keys": 65536, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 12, "median_us": {"stock": 2570.1, "split": 2315.6, "short_dense": 1470.05, "combined": 1256.1}, "peak_extra_bytes": {"stock": 36213150, "split": 35516406, "short_dense": 1889730, "combined": 1459284}, "exact": true, "trials_us": {"stock": [2313.2, 2293.3, 2453.1, 2594.2, 2451.8, 2546.0, 2429.7, 2683.9, 2618.1, 3106.2, 2889.5, 3011.7], "split": [2477.3, 2135.0, 2322.6, 2239.4, 2136.2, 2189.5, 2299.0, 2308.6, 2600.3, 2528.2, 2830.6, 2468.2], "short_dense": [1371.5, 1152.8, 1706.5, 1273.7, 1354.5, 1341.0, 1708.5, 1402.3, 1650.5, 1542.9, 1996.7, 1537.8], "combined": [1056.4, 1008.7, 1128.3, 1111.5, 1219.7, 1221.4, 1387.6, 1407.7, 1290.8, 1409.5, 1799.2, 1589.0]}}
{"capture": "m4-layer2-524288.npz", "part": "indexer", "rows": 7, "keys": 262271, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 12, "median_us": {"stock": 6559.5, "split": 6454.55, "short_dense": 3036.2, "combined": 2814.9}, "peak_extra_bytes": {"stock": 129531754, "split": 124651752, "short_dense": 12321546, "combined": 7897790}, "exact": true, "trials_us": {"stock": [7605.1, 9389.5, 9308.8, 8373.5, 7421.0, 6705.1, 6413.9, 6267.8, 6158.6, 6350.6, 5654.3, 5643.0], "split": [8218.1, 9144.8, 9839.4, 8239.9, 7176.5, 6560.9, 6348.2, 6129.5, 5557.5, 5523.5, 5532.3, 5533.8], "short_dense": [5197.0, 4916.4, 5944.4, 5151.0, 4717.9, 2948.9, 2927.9, 2897.3, 3123.5, 2832.0, 2812.5, 2932.0], "combined": [4815.5, 4175.9, 4918.3, 4176.1, 3017.0, 2884.7, 2612.7, 2745.1, 2674.3, 2576.9, 2569.7, 2693.8]}}
{"capture": "m4-layer2-524288.npz", "part": "indexer", "rows": 7, "keys": 196693, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 12, "median_us": {"stock": 4803.85, "split": 4630.6, "short_dense": 2271.5, "combined": 2095.7}, "peak_extra_bytes": {"stock": 97402142, "split": 93619910, "short_dense": 9552062, "combined": 6045810}, "exact": true, "trials_us": {"stock": [4765.9, 5337.0, 4841.8, 4715.0, 4746.5, 5904.0, 5577.3, 5671.0, 4743.2, 5310.8, 4714.6, 4724.8], "split": [4663.5, 4645.2, 4600.1, 4611.3, 4720.5, 4646.4, 4600.0, 4709.5, 4577.1, 4616.0, 5387.8, 4609.8], "short_dense": [2285.6, 2280.0, 2282.2, 2275.8, 2256.6, 2246.9, 2248.7, 2294.1, 2229.6, 2264.4, 2841.3, 2267.2], "combined": [2118.5, 2059.9, 2037.6, 2092.6, 2091.9, 2034.1, 2164.0, 2130.5, 2083.5, 2120.5, 2183.4, 2098.8]}}
{"capture": "m4-layer2-524288.npz", "part": "indexer", "rows": 7, "keys": 131073, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 12, "median_us": {"stock": 3883.9, "split": 3229.45, "short_dense": 1692.7, "combined": 1471.35}, "peak_extra_bytes": {"stock": 61768222, "split": 57967480, "short_dense": 6749670, "combined": 4160922}, "exact": true, "trials_us": {"stock": [3404.1, 3878.1, 3999.0, 3854.1, 3889.7, 4261.1, 3867.7, 3902.0, 3381.6, 3374.0, 4056.2, 3896.0], "split": [3181.1, 3210.6, 3192.8, 3235.4, 3965.5, 3305.5, 3230.4, 3219.7, 3252.6, 3247.3, 3199.2, 3228.5], "short_dense": [2076.4, 1696.2, 1634.7, 1688.5, 2237.3, 1943.8, 2316.9, 1681.4, 1627.2, 1689.2, 2339.5, 1642.5], "combined": [1447.2, 1461.0, 1899.5, 1432.2, 1473.5, 1471.3, 1482.1, 1477.1, 1451.3, 1467.6, 1475.3, 1471.4]}}
{"capture": "m4-layer2-524288.npz", "part": "indexer", "rows": 7, "keys": 81919, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 12, "median_us": {"stock": 2386.1, "split": 2118.55, "short_dense": 1444.15, "combined": 1306.6}, "peak_extra_bytes": {"stock": 40810424, "split": 35504288, "short_dense": 11680600, "combined": 10025932}, "exact": true, "trials_us": {"stock": [2241.2, 2262.5, 2352.2, 2394.7, 2377.5, 2511.4, 2511.7, 2424.5, 2367.6, 2395.5, 2292.1, 2497.5], "split": [2111.6, 2078.6, 2099.2, 2099.5, 2358.0, 2192.6, 2170.4, 2095.8, 2125.5, 2178.1, 2259.0, 2104.8], "short_dense": [1671.6, 1419.4, 1753.3, 1443.5, 1443.3, 1413.2, 1667.4, 1425.9, 1802.2, 1444.8, 1693.3, 1437.9], "combined": [1311.7, 1243.7, 1331.7, 1280.4, 1276.1, 1275.6, 1341.6, 1263.0, 1301.5, 1390.3, 1340.4, 1389.3]}}
{"capture": "m4-layer2-524288.npz", "part": "indexer", "rows": 7, "keys": 65537, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 12, "median_us": {"stock": 2011.95, "split": 1759.5, "short_dense": 1052.35, "combined": 903.7}, "peak_extra_bytes": {"stock": 32702822, "split": 28918676, "short_dense": 3587334, "combined": 2082162}, "exact": true, "trials_us": {"stock": [2136.5, 1892.2, 2004.0, 1897.2, 2030.8, 2057.9, 2026.1, 1912.2, 1937.3, 2019.9, 2149.5, 1895.2], "split": [1758.9, 1772.4, 1760.1, 1758.2, 1981.5, 1750.0, 1751.5, 1737.8, 1760.1, 1746.5, 1768.8, 1818.5], "short_dense": [1054.6, 1044.0, 1050.1, 1035.2, 1305.9, 1047.2, 1186.4, 1114.0, 1083.4, 1031.8, 1101.2, 1025.5], "combined": [905.1, 889.5, 917.0, 910.6, 919.5, 902.3, 913.8, 887.5, 895.2, 985.1, 899.0, 895.2]}}
{"capture": "m4-layer2-524288.npz", "part": "indexer", "rows": 7, "keys": 65536, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 12, "median_us": {"stock": 1860.3, "split": 1739.35, "short_dense": 981.7, "combined": 842.7}, "peak_extra_bytes": {"stock": 31588214, "split": 31177252, "short_dense": 1669910, "combined": 1276876}, "exact": true, "trials_us": {"stock": [1858.2, 1856.2, 1837.7, 1968.6, 1862.4, 2085.0, 1936.7, 1842.7, 1843.0, 1963.0, 2144.4, 1846.1], "split": [1732.3, 1740.0, 1725.1, 1730.4, 1741.0, 1740.7, 1769.3, 1756.2, 1735.0, 1730.8, 1927.3, 1738.7], "short_dense": [961.6, 965.1, 1095.5, 1089.7, 951.9, 1033.2, 1048.3, 997.6, 965.8, 952.1, 1045.0, 952.2], "combined": [845.8, 842.5, 913.1, 836.2, 842.9, 822.0, 840.9, 835.8, 846.0, 838.2, 909.5, 853.2]}}
{"capture": "m4-layer2-524288.npz", "part": "indexer", "rows": 6, "keys": 262271, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 12, "median_us": {"stock": 5097.85, "split": 5024.9, "short_dense": 2502.8, "combined": 2372.7}, "peak_extra_bytes": {"stock": 111010852, "split": 107230748, "short_dense": 10544960, "combined": 6764856}, "exact": true, "trials_us": {"stock": [5153.5, 5045.5, 5076.5, 6047.2, 6214.9, 5100.5, 5092.0, 6078.8, 5201.7, 5053.1, 5095.2, 5075.8], "split": [4980.8, 5023.2, 5956.5, 5082.9, 4997.0, 5033.1, 4992.9, 5042.4, 5010.0, 5098.5, 4947.3, 5026.6], "short_dense": [2489.6, 2526.6, 2485.4, 2507.1, 2484.2, 2502.1, 2491.0, 2516.2, 2619.9, 2487.1, 2503.5, 2505.0], "combined": [2376.1, 2369.3, 2248.9, 2296.8, 2491.7, 2355.2, 2380.6, 2423.2, 2255.6, 2253.5, 2525.1, 2392.4]}}
{"capture": "m4-layer2-524288.npz", "part": "indexer", "rows": 6, "keys": 196693, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 12, "median_us": {"stock": 4662.2, "split": 3896.9, "short_dense": 1999.45, "combined": 1802.05}, "peak_extra_bytes": {"stock": 83468844, "split": 77272998, "short_dense": 8168776, "combined": 5175104}, "exact": true, "trials_us": {"stock": [4692.9, 4781.6, 4801.4, 4681.0, 3994.1, 4016.4, 4012.7, 4784.5, 4643.4, 4624.8, 4023.2, 4688.6], "split": [3867.3, 3937.2, 3857.9, 3986.3, 3862.8, 3896.8, 4503.0, 3897.0, 3862.5, 3963.0, 3866.0, 3919.7], "short_dense": [1992.1, 2237.0, 2091.5, 2007.1, 1982.7, 2006.8, 1989.5, 2017.1, 1990.8, 2030.7, 1986.1, 1991.7], "combined": [1825.7, 1822.8, 1805.3, 1779.7, 1798.9, 1782.0, 1800.3, 1840.6, 1803.8, 1792.0, 1790.8, 1833.5]}}
{"capture": "m4-layer2-524288.npz", "part": "indexer", "rows": 6, "keys": 131073, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 12, "median_us": {"stock": 3292.25, "split": 2732.6, "short_dense": 1507.45, "combined": 1309.75}, "peak_extra_bytes": {"stock": 21081992, "split": 51533182, "short_dense": 5776088, "combined": 3568848}, "exact": true, "trials_us": {"stock": [3293.7, 3398.3, 3305.5, 2897.7, 2873.0, 3358.4, 2970.1, 3460.4, 2912.2, 3290.8, 2889.2, 3363.8], "split": [2708.1, 2730.5, 2733.7, 2785.0, 2718.0, 2731.5, 3198.6, 2703.4, 3304.3, 2747.6, 2691.0, 2775.4], "short_dense": [1508.6, 1518.4, 2064.5, 1523.4, 1506.3, 1481.7, 1876.7, 1495.4, 1566.1, 1501.8, 1486.6, 1463.5], "combined": [1309.1, 1333.5, 1302.5, 1334.6, 1324.0, 1290.9, 1329.2, 1322.8, 1300.6, 1291.2, 1310.4, 1296.2]}}
{"capture": "m4-layer2-524288.npz", "part": "indexer", "rows": 6, "keys": 81919, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 12, "median_us": {"stock": 1955.2, "split": 1796.9, "short_dense": 1282.8, "combined": 1129.85}, "peak_extra_bytes": {"stock": 33451364, "split": 32019394, "short_dense": 10002596, "combined": 8598340}, "exact": true, "trials_us": {"stock": [1955.6, 1941.0, 1953.5, 2084.7, 1954.2, 1977.2, 2185.0, 1943.8, 1945.5, 2123.5, 1954.8, 2190.8], "split": [2073.1, 1788.3, 2071.4, 1791.8, 1799.0, 1790.4, 1817.0, 1794.8, 1778.5, 1794.6, 1869.9, 1807.0], "short_dense": [1278.3, 1276.4, 1354.3, 1336.2, 1660.5, 1283.0, 1259.5, 1272.3, 1558.2, 1282.6, 1281.7, 1308.0], "combined": [1225.2, 1120.6, 1140.0, 1124.5, 1163.5, 1127.7, 1131.8, 1123.5, 1125.5, 1140.6, 1127.9, 1172.9]}}
{"capture": "m4-layer2-524288.npz", "part": "indexer", "rows": 6, "keys": 65537, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 12, "median_us": {"stock": 1684.45, "split": 1515.55, "short_dense": 967.9, "combined": 832.75}, "peak_extra_bytes": {"stock": 28061432, "split": 24761462, "short_dense": 3105300, "combined": 1914064}, "exact": true, "trials_us": {"stock": [1669.7, 1756.2, 1745.6, 1804.6, 1690.6, 1682.8, 1654.8, 1660.3, 1667.3, 1670.9, 1857.6, 1686.1], "split": [1576.8, 1500.8, 1508.9, 1500.7, 1511.8, 1521.6, 1494.7, 1524.7, 1510.0, 1519.3, 1724.9, 1528.2], "short_dense": [975.5, 959.1, 961.6, 973.8, 1152.3, 979.3, 971.2, 959.2, 1011.8, 958.4, 964.6, 957.2], "combined": [913.0, 833.0, 855.1, 821.0, 832.5, 821.2, 831.4, 820.8, 837.9, 847.3, 834.4, 818.5]}}
{"capture": "m4-layer2-524288.npz", "part": "indexer", "rows": 6, "keys": 65536, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 12, "median_us": {"stock": 1612.05, "split": 1502.9, "short_dense": 885.75, "combined": 788.1}, "peak_extra_bytes": {"stock": 27176270, "split": 26711068, "short_dense": 1433706, "combined": 1094468}, "exact": true, "trials_us": {"stock": [1607.3, 1590.9, 1648.2, 1596.2, 1595.3, 1856.5, 1675.3, 1616.8, 1601.0, 1622.1, 1606.7, 1660.2], "split": [1630.4, 1491.7, 1493.5, 1465.2, 1546.9, 1506.1, 1570.3, 1499.7, 1494.1, 1519.3, 1560.5, 1491.7], "short_dense": [894.6, 878.4, 924.3, 871.5, 884.7, 974.4, 873.7, 875.3, 916.7, 886.8, 1010.0, 880.8], "combined": [774.8, 814.8, 798.3, 774.2, 793.7, 785.8, 790.4, 766.8, 779.4, 766.3, 799.7, 814.2]}}
{"capture": "m4-layer2-524288.npz", "part": "indexer", "rows": 5, "keys": 262271, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 12, "median_us": {"stock": 4660.7, "split": 4590.7, "short_dense": 2199.65, "combined": 1990.65}, "peak_extra_bytes": {"stock": 92539102, "split": 86026912, "short_dense": 8817526, "combined": 5648306}, "exact": true, "trials_us": {"stock": [4669.7, 5530.0, 4651.7, 4719.0, 4622.1, 5167.9, 4602.3, 4617.5, 4688.7, 4598.4, 4606.7, 5293.3], "split": [4597.7, 4613.1, 4536.8, 4573.3, 4554.2, 4573.6, 4538.7, 4608.5, 4645.3, 4609.0, 4621.2, 4583.7], "short_dense": [2168.8, 2175.6, 2398.0, 2210.2, 2164.8, 2220.2, 2860.1, 2213.9, 2169.5, 2195.7, 2175.0, 2203.6], "combined": [2017.8, 1990.6, 1990.7, 2041.7, 1978.9, 2036.6, 1972.8, 1984.6, 1988.4, 2052.1, 2038.5, 1987.7]}}
{"capture": "m4-layer2-524288.npz", "part": "indexer", "rows": 5, "keys": 196693, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 12, "median_us": {"stock": 4059.9, "split": 3578.15, "short_dense": 1761.15, "combined": 1587.65}, "peak_extra_bytes": {"stock": 69584698, "split": 67070838, "short_dense": 6824402, "combined": 4320782}, "exact": true, "trials_us": {"stock": [4096.1, 4277.1, 4253.9, 4314.4, 3645.9, 3697.4, 4023.7, 3658.2, 4180.1, 4368.0, 3638.2, 3661.2], "split": [3520.6, 3565.3, 4184.8, 3592.1, 3835.1, 3591.0, 3560.1, 3666.1, 3542.9, 3553.6, 4149.7, 3507.8], "short_dense": [1753.1, 1825.0, 1764.5, 1785.3, 1764.4, 1754.2, 1765.2, 1757.9, 1754.9, 1819.7, 1752.6, 1756.2], "combined": [1586.0, 1594.7, 1591.0, 1573.0, 1584.2, 1594.3, 1571.8, 1564.5, 1590.1, 1589.3, 1553.8, 1670.3]}}
{"capture": "m4-layer2-524288.npz", "part": "indexer", "rows": 5, "keys": 131073, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 12, "median_us": {"stock": 2642.25, "split": 2457.5, "short_dense": 1310.8, "combined": 1155.1}, "peak_extra_bytes": {"stock": 12344580, "split": 41395626, "short_dense": 4835274, "combined": 2976774}, "exact": true, "trials_us": {"stock": [2638.1, 3024.0, 2633.5, 2608.6, 2577.5, 2656.1, 2651.6, 2655.1, 2694.3, 2646.4, 2625.3, 2597.5], "split": [2441.8, 2481.2, 2445.6, 2451.3, 2458.0, 2462.6, 2439.0, 2553.8, 2457.0, 2459.6, 2439.0, 2475.7], "short_dense": [1317.6, 1324.5, 1285.2, 1300.5, 1329.0, 1307.5, 1319.0, 1298.8, 1313.9, 1313.0, 1308.6, 1298.0], "combined": [1136.1, 1141.5, 1153.4, 1141.3, 1179.0, 1149.2, 1166.8, 1157.1, 1163.9, 1152.3, 1187.1, 1156.8]}}
{"capture": "m4-layer2-524288.npz", "part": "indexer", "rows": 5, "keys": 81919, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 12, "median_us": {"stock": 1794.9, "split": 1648.75, "short_dense": 1168.5, "combined": 1030.65}, "peak_extra_bytes": {"stock": 16931636, "split": 26764782, "short_dense": 6938064, "combined": 7170748}, "exact": true, "trials_us": {"stock": [1810.4, 1793.5, 1762.5, 1795.8, 1785.1, 1804.9, 1798.0, 1800.1, 1791.6, 1794.0, 1816.0, 1783.0], "split": [1669.5, 1658.7, 1654.9, 1644.8, 1671.5, 1652.7, 1631.1, 1641.8, 1641.5, 1631.3, 1665.3, 1638.4], "short_dense": [1162.4, 1165.5, 1155.8, 1258.8, 1167.5, 1178.4, 1172.8, 1296.0, 1344.5, 1167.5, 1156.6, 1169.5], "combined": [1034.8, 1039.5, 1030.9, 1045.6, 1034.8, 1017.3, 1018.4, 1029.0, 1030.4, 1009.0, 1079.0, 1020.0]}}
{"capture": "m4-layer2-524288.npz", "part": "indexer", "rows": 5, "keys": 65537, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 12, "median_us": {"stock": 1542.6, "split": 1389.25, "short_dense": 885.8, "combined": 754.1}, "peak_extra_bytes": {"stock": 21978204, "split": 20620882, "short_dense": 2596642, "combined": 1491942}, "exact": true, "trials_us": {"stock": [1591.0, 1629.0, 1627.7, 1628.8, 1540.8, 1520.3, 1544.4, 1513.7, 1536.9, 1508.1, 1546.9, 1510.4], "split": [1383.1, 1406.8, 1381.2, 1412.3, 1376.7, 1402.1, 1367.2, 1406.2, 1384.2, 1394.3, 1378.5, 1396.9], "short_dense": [880.4, 938.6, 902.1, 867.8, 1053.0, 880.1, 887.2, 884.5, 1013.0, 873.0, 887.1, 858.2], "combined": [756.6, 795.8, 754.5, 751.8, 772.2, 749.0, 769.4, 742.9, 775.7, 750.5, 753.7, 740.0]}}
{"capture": "m4-layer2-524288.npz", "part": "indexer", "rows": 5, "keys": 65536, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 12, "median_us": {"stock": 1489.45, "split": 1377.55, "short_dense": 806.85, "combined": 705.85}, "peak_extra_bytes": {"stock": 21928710, "split": 21325290, "short_dense": 1203646, "combined": 901820}, "exact": true, "trials_us": {"stock": [1475.2, 1490.2, 1479.4, 1488.7, 1484.9, 1589.4, 1523.3, 1487.5, 1501.8, 1470.0, 1493.9, 1504.4], "split": [1373.2, 1407.9, 1382.8, 1372.1, 1378.4, 1403.5, 1360.0, 1376.7, 1378.4, 1373.1, 1384.0, 1369.1], "short_dense": [972.4, 785.8, 819.3, 802.0, 970.2, 911.6, 945.6, 805.2, 803.6, 808.5, 800.8, 790.4], "combined": [707.3, 700.5, 705.5, 700.7, 708.2, 661.2, 694.5, 694.9, 755.2, 723.0, 774.0, 706.2]}}
{"capture": "m4-layer2-524288.npz", "part": "indexer", "rows": 4, "keys": 262271, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 12, "median_us": {"stock": 3780.85, "split": 3660.5, "short_dense": 1896.3, "combined": 1654.7}, "peak_extra_bytes": {"stock": 74673880, "split": 71334924, "short_dense": 7426268, "combined": 164376}, "exact": true, "trials_us": {"stock": [3675.1, 3781.0, 3674.9, 4235.0, 3672.4, 3807.1, 3732.8, 4068.5, 3737.7, 4240.9, 3898.8, 3780.7], "split": [3627.8, 3702.2, 3607.7, 3624.5, 3663.2, 3771.2, 3639.3, 3642.6, 3660.3, 3695.2, 3809.4, 3660.7], "short_dense": [1900.2, 1871.5, 1893.9, 1888.2, 1887.8, 1898.7, 1888.8, 1912.4, 1911.3, 1893.0, 1911.5, 1907.0], "combined": [1654.1, 1626.3, 1721.8, 1654.1, 1655.3, 1684.4, 1651.9, 1648.6, 1699.6, 1653.7, 1664.1, 1719.2]}}
{"capture": "m4-layer2-524288.npz", "part": "indexer", "rows": 4, "keys": 196693, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 12, "median_us": {"stock": 2957.7, "split": 2848.95, "short_dense": 1538.6, "combined": 1346.8}, "peak_extra_bytes": {"stock": 46170140, "split": 49576090, "short_dense": 5828368, "combined": 3564764}, "exact": true, "trials_us": {"stock": [2972.5, 3102.6, 2941.8, 2969.5, 2955.4, 3085.3, 2956.5, 3218.5, 2937.4, 2947.5, 2958.9, 2928.0], "split": [2831.8, 2865.9, 2839.2, 2858.7, 2866.2, 2838.7, 2911.5, 2875.2, 2877.5, 2835.7, 2801.5, 2823.9], "short_dense": [1528.8, 1568.6, 1541.8, 1558.0, 1527.8, 1558.6, 1521.9, 1528.5, 1553.6, 1608.2, 1531.8, 1535.4], "combined": [1378.8, 1357.2, 1341.4, 1315.3, 1359.7, 1330.2, 1352.2, 1355.9, 1331.4, 1339.8, 1360.4, 1340.2]}}
{"capture": "m4-layer2-524288.npz", "part": "indexer", "rows": 4, "keys": 131073, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 12, "median_us": {"stock": 2141.3, "split": 1966.05, "short_dense": 1155.6, "combined": 1005.3}, "peak_extra_bytes": {"stock": 9964180, "split": 31979400, "short_dense": 3951824, "combined": 2376508}, "exact": true, "trials_us": {"stock": [2191.0, 2134.6, 2331.2, 2148.5, 2140.7, 2133.5, 2126.2, 2227.6, 2141.6, 2141.0, 2143.7, 2120.6], "split": [1964.8, 1982.6, 1974.9, 1987.5, 1942.1, 1967.2, 1959.5, 1964.7, 1964.9, 1984.0, 1956.7, 1972.5], "short_dense": [1167.9, 1152.5, 1470.1, 1159.0, 1161.0, 1137.0, 1153.0, 1141.5, 1153.6, 1181.3, 1157.6, 1151.4], "combined": [1001.3, 1005.2, 1010.0, 991.3, 1032.2, 995.4, 999.9, 1006.3, 1034.3, 1090.3, 1005.4, 1004.4]}}
{"capture": "m4-layer2-524288.npz", "part": "indexer", "rows": 4, "keys": 81919, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 12, "median_us": {"stock": 1476.5, "split": 1344.35, "short_dense": 1030.05, "combined": 883.45}, "peak_extra_bytes": {"stock": 9341192, "split": 20018964, "short_dense": 6589216, "combined": 4981272}, "exact": true, "trials_us": {"stock": [1476.5, 1465.1, 1490.0, 1467.8, 1483.6, 1464.8, 1545.6, 1446.7, 1491.2, 1503.4, 1476.5, 1476.1], "split": [1329.1, 1350.3, 1343.9, 1344.8, 1326.3, 1337.7, 1346.7, 1354.8, 1331.7, 1362.0, 1333.1, 1364.9], "short_dense": [1012.0, 1025.0, 1032.0, 1033.7, 1030.9, 1019.1, 1002.9, 1029.2, 1022.6, 1050.7, 1135.5, 1068.7], "combined": [889.6, 884.2, 891.2, 887.5, 881.8, 880.7, 874.4, 879.9, 882.7, 891.4, 903.1, 870.4]}}
{"capture": "m4-layer2-524288.npz", "part": "indexer", "rows": 4, "keys": 65537, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 12, "median_us": {"stock": 1285.5, "split": 1153.0, "short_dense": 829.9, "combined": 677.6}, "peak_extra_bytes": {"stock": 18762268, "split": 16463924, "short_dense": 2034708, "combined": 1196832}, "exact": true, "trials_us": {"stock": [1284.0, 1274.6, 1301.2, 1270.6, 1289.5, 1398.8, 1287.0, 1281.5, 1292.3, 1268.3, 1326.4, 1265.5], "split": [1138.2, 1163.3, 1130.1, 1163.3, 1132.6, 1161.2, 1152.5, 1164.6, 1138.4, 1169.8, 1150.8, 1153.5], "short_dense": [805.2, 882.5, 879.5, 790.5, 885.3, 795.0, 875.5, 854.6, 876.9, 804.3, 804.0, 798.5], "combined": [678.9, 673.4, 677.6, 673.0, 684.5, 692.5, 673.2, 678.0, 703.8, 668.0, 671.5, 677.6]}}
{"capture": "m4-layer2-524288.npz", "part": "indexer", "rows": 4, "keys": 65536, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 12, "median_us": {"stock": 1241.75, "split": 1130.3, "short_dense": 739.7, "combined": 640.25}, "peak_extra_bytes": {"stock": 12798174, "split": 17086410, "short_dense": 944914, "combined": 729652}, "exact": true, "trials_us": {"stock": [1232.7, 1229.0, 1265.0, 1252.9, 1241.9, 1229.1, 1259.6, 1232.2, 1266.6, 1261.7, 1241.6, 1240.8], "split": [1141.9, 1122.4, 1125.8, 1127.3, 1133.3, 1135.4, 1134.8, 1163.3, 1124.2, 1122.5, 1126.2, 1137.5], "short_dense": [749.4, 733.3, 857.5, 728.5, 770.2, 721.7, 769.8, 739.2, 747.2, 735.7, 740.2, 733.4], "combined": [724.4, 736.4, 642.3, 629.0, 642.2, 620.9, 640.8, 635.8, 643.3, 628.5, 628.0, 639.7]}}
{"capture": "m4-layer2-524288.npz", "part": "indexer", "rows": 3, "keys": 262271, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 12, "median_us": {"stock": 3220.85, "split": 3141.9, "short_dense": 1552.35, "combined": 1361.85}, "peak_extra_bytes": {"stock": 52951866, "split": 53366004, "short_dense": 5788898, "combined": 3294362}, "exact": true, "trials_us": {"stock": [3201.8, 3208.5, 3218.2, 3201.0, 3270.2, 3291.2, 3224.1, 3188.0, 3223.5, 3206.6, 3273.0, 3224.5], "split": [3216.8, 3165.1, 3158.6, 3129.9, 3130.0, 3111.8, 3343.8, 3119.2, 3153.5, 3137.7, 3144.8, 3139.0], "short_dense": [1555.2, 1565.3, 1547.3, 1553.9, 1598.5, 1550.8, 1550.2, 1547.4, 1546.1, 1554.4, 2031.3, 1535.4], "combined": [1361.1, 1352.4, 1370.4, 1412.0, 1362.5, 1365.6, 1356.6, 1373.2, 1361.2, 1359.6, 1375.8, 1345.8]}}
{"capture": "m4-layer2-524288.npz", "part": "indexer", "rows": 3, "keys": 196693, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 12, "median_us": {"stock": 2578.4, "split": 2467.2, "short_dense": 1296.75, "combined": 1113.5}, "peak_extra_bytes": {"stock": 40371064, "split": 36276750, "short_dense": 4274974, "combined": 2661226}, "exact": true, "trials_us": {"stock": [2604.2, 2570.8, 2577.3, 2607.9, 2572.5, 2575.5, 2670.0, 2579.5, 2570.8, 2789.0, 2577.2, 2592.9], "split": [2469.0, 2435.4, 2469.8, 2449.2, 2540.0, 2540.8, 2471.5, 2448.0, 2464.8, 2465.4, 2449.5, 2483.3], "short_dense": [1298.5, 1279.6, 1283.5, 1272.8, 1297.6, 1295.2, 1295.9, 1290.6, 1299.9, 1331.7, 1685.2, 1304.8], "combined": [1110.9, 1095.1, 1112.2, 1115.5, 1142.3, 1128.7, 1111.5, 1114.8, 1136.8, 1102.6, 1137.4, 1107.7]}}
{"capture": "m4-layer2-524288.npz", "part": "indexer", "rows": 3, "keys": 131073, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 12, "median_us": {"stock": 1895.2, "split": 1736.35, "short_dense": 992.3, "combined": 854.25}, "peak_extra_bytes": {"stock": 7485452, "split": 24758678, "short_dense": 2079142, "combined": 1792626}, "exact": true, "trials_us": {"stock": [1898.0, 1981.0, 1910.6, 1870.6, 1912.4, 1892.4, 1951.5, 1865.6, 1878.5, 1886.9, 1942.9, 1870.2], "split": [1782.9, 1731.7, 1734.4, 1750.6, 1806.3, 1738.3, 1763.0, 1714.2, 1725.2, 1726.2, 1728.2, 1750.1], "short_dense": [995.3, 1012.0, 1012.7, 972.7, 1081.4, 996.1, 990.6, 974.1, 994.0, 967.8, 986.8, 985.3], "combined": [855.2, 849.7, 868.8, 848.9, 858.0, 861.0, 859.7, 841.8, 852.9, 837.2, 860.7, 853.3]}}
{"capture": "m4-layer2-524288.npz", "part": "indexer", "rows": 3, "keys": 81919, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 12, "median_us": {"stock": 1329.6, "split": 1198.9, "short_dense": 917.15, "combined": 786.8}, "peak_extra_bytes": {"stock": 16428764, "split": 15520064, "short_dense": 4999304, "combined": 4293036}, "exact": true, "trials_us": {"stock": [1315.8, 1336.1, 1328.3, 1330.9, 1342.3, 1342.3, 1321.0, 1308.1, 1345.4, 1327.0, 1345.0, 1314.7], "split": [1180.4, 1208.3, 1194.3, 1231.3, 1269.5, 1199.0, 1217.9, 1194.0, 1198.8, 1198.3, 1193.9, 1220.5], "short_dense": [902.9, 905.4, 980.0, 931.3, 919.6, 962.5, 909.7, 910.9, 976.0, 909.9, 975.1, 914.7], "combined": [786.2, 792.7, 783.3, 791.7, 776.0, 804.5, 791.6, 768.0, 787.4, 778.8, 843.5, 772.9]}}
{"capture": "m4-layer2-524288.npz", "part": "indexer", "rows": 3, "keys": 65537, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 12, "median_us": {"stock": 1168.9, "split": 1040.5, "short_dense": 720.4, "combined": 599.65}, "peak_extra_bytes": {"stock": 13394838, "split": 12770956, "short_dense": 1588542, "combined": 901722}, "exact": true, "trials_us": {"stock": [1191.1, 1163.5, 1188.2, 1172.3, 1154.5, 1266.5, 1165.0, 1147.6, 1183.7, 1154.2, 1171.2, 1166.6], "split": [1020.8, 1090.3, 1039.4, 1005.3, 1020.4, 1021.9, 1090.8, 1040.3, 1082.6, 1040.7, 1041.7, 1092.3], "short_dense": [709.2, 728.0, 722.9, 690.4, 772.8, 707.8, 723.7, 710.1, 734.8, 717.9, 733.8, 716.3], "combined": [597.0, 584.4, 594.9, 585.2, 618.4, 586.5, 699.8, 602.3, 607.0, 574.4, 608.8, 608.4]}}
{"capture": "m4-layer2-524288.npz", "part": "indexer", "rows": 3, "keys": 65536, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 12, "median_us": {"stock": 1129.8, "split": 1036.15, "short_dense": 655.5, "combined": 555.3}, "peak_extra_bytes": {"stock": 13047486, "split": 12806602, "short_dense": 716902, "combined": 547244}, "exact": true, "trials_us": {"stock": [1201.7, 1117.9, 1119.5, 1101.8, 1131.2, 1176.3, 1128.4, 1136.4, 1158.2, 1177.4, 1107.1, 1126.2], "split": [1024.5, 1001.5, 1055.8, 1052.2, 1133.2, 1020.5, 1002.0, 1024.3, 1047.8, 1097.5, 1096.9, 1009.2], "short_dense": [708.4, 644.2, 657.6, 653.4, 686.8, 651.7, 662.6, 652.3, 672.5, 648.5, 708.2, 627.9], "combined": [553.8, 589.8, 554.2, 552.1, 565.1, 549.5, 559.2, 550.8, 560.1, 556.4, 566.5, 551.5]}}
{"capture": "m4-layer2-524288.npz", "part": "indexer", "rows": 2, "keys": 262271, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 12, "median_us": {"stock": 2260.15, "split": 2198.3, "short_dense": 1229.3, "combined": 1052.1}, "peak_extra_bytes": {"stock": 37353292, "split": 35577208, "short_dense": 3864664, "combined": 82572}, "exact": true, "trials_us": {"stock": [2274.8, 2265.3, 2253.3, 2245.1, 2251.0, 2251.8, 2386.0, 2283.5, 2344.6, 2255.1, 2249.3, 2265.2], "split": [2305.0, 2214.7, 2232.2, 2196.2, 2186.2, 2201.7, 2171.8, 2166.4, 2200.4, 2160.4, 2206.8, 2192.0], "short_dense": [1246.0, 1216.6, 1219.2, 1338.1, 1245.6, 1215.3, 1226.1, 1227.5, 1235.3, 1231.1, 1461.2, 1217.4], "combined": [1055.2, 1016.5, 1099.4, 1042.2, 1048.1, 1038.1, 1063.8, 1102.1, 1039.0, 1049.0, 1134.9, 1056.8]}}
{"capture": "m4-layer2-524288.npz", "part": "indexer", "rows": 2, "keys": 196693, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 12, "median_us": {"stock": 1846.2, "split": 1745.25, "short_dense": 1040.75, "combined": 887.5}, "peak_extra_bytes": {"stock": 26815678, "split": 24413832, "short_dense": 3007068, "combined": 863460}, "exact": true, "trials_us": {"stock": [1852.3, 1852.4, 1845.1, 1839.6, 1944.6, 1855.4, 1819.6, 1844.0, 1836.1, 1833.5, 1853.2, 1847.3], "split": [1759.6, 1770.0, 1759.2, 1764.4, 1740.0, 1746.3, 1744.2, 1741.7, 1757.8, 1742.0, 1735.9, 1734.6], "short_dense": [1049.6, 1093.2, 1059.0, 1039.0, 1034.2, 1012.4, 1042.5, 1031.2, 1040.0, 1034.5, 1041.5, 1064.5], "combined": [889.6, 923.7, 891.8, 884.7, 885.4, 869.9, 944.2, 895.9, 878.4, 872.8, 898.0, 873.8]}}
{"capture": "m4-layer2-524288.npz", "part": "indexer", "rows": 2, "keys": 131073, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 12, "median_us": {"stock": 1410.15, "split": 1266.45, "short_dense": 830.9, "combined": 699.25}, "peak_extra_bytes": {"stock": 5039492, "split": 16456600, "short_dense": 2045612, "combined": 590228}, "exact": true, "trials_us": {"stock": [1414.5, 1411.0, 1398.8, 1409.3, 1405.4, 1415.0, 1404.7, 1406.5, 1415.1, 1399.0, 1429.4, 1412.2], "split": [1272.6, 1272.4, 1262.6, 1242.5, 1251.6, 1281.2, 1277.2, 1282.0, 1259.4, 1269.6, 1263.3, 1256.7], "short_dense": [834.7, 814.4, 829.2, 831.0, 830.8, 924.3, 849.2, 816.7, 863.8, 809.6, 858.7, 826.5], "combined": [688.0, 690.5, 714.2, 691.9, 719.2, 683.0, 710.7, 692.0, 701.7, 733.5, 696.8, 749.5]}}
{"capture": "m4-layer2-524288.npz", "part": "indexer", "rows": 2, "keys": 81919, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 12, "median_us": {"stock": 1025.0, "split": 917.15, "short_dense": 762.1, "combined": 654.35}, "peak_extra_bytes": {"stock": 6780080, "split": 10324840, "short_dense": 3360212, "combined": 2162956}, "exact": true, "trials_us": {"stock": [1024.9, 1028.0, 1035.0, 1016.8, 1024.1, 1025.1, 1029.2, 1024.1, 1017.6, 1057.2, 1075.3, 1020.2], "split": [943.9, 915.6, 885.3, 961.2, 890.7, 926.9, 904.1, 980.2, 880.4, 910.4, 930.7, 918.7], "short_dense": [772.0, 752.9, 758.0, 750.2, 760.2, 806.0, 768.1, 759.0, 792.0, 745.2, 764.0, 777.5], "combined": [663.1, 643.1, 658.2, 659.3, 667.2, 661.9, 647.8, 654.1, 649.5, 651.7, 651.1, 654.6]}}
{"capture": "m4-layer2-524288.npz", "part": "indexer", "rows": 2, "keys": 65537, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 12, "median_us": {"stock": 917.6, "split": 785.6, "short_dense": 639.4, "combined": 517.2}, "peak_extra_bytes": {"stock": 6728996, "split": 8213506, "short_dense": 765496, "combined": 328084}, "exact": true, "trials_us": {"stock": [921.2, 915.9, 912.5, 909.6, 900.2, 917.5, 950.6, 924.9, 941.1, 917.7, 906.0, 991.1], "split": [785.3, 789.2, 793.1, 798.9, 785.9, 788.5, 779.0, 775.5, 793.5, 780.5, 772.6, 772.2], "short_dense": [643.3, 613.5, 640.3, 705.6, 652.2, 624.0, 642.7, 621.0, 638.5, 695.8, 623.2, 634.6], "combined": [537.0, 515.8, 531.0, 511.0, 522.5, 509.4, 545.1, 511.2, 517.0, 517.4, 523.4, 516.3]}}
{"capture": "m4-layer2-524288.npz", "part": "indexer", "rows": 2, "keys": 65536, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 12, "median_us": {"stock": 881.85, "split": 780.9, "short_dense": 586.05, "combined": 480.05}, "peak_extra_bytes": {"stock": 9020570, "split": 8575982, "short_dense": 472506, "combined": 360740}, "exact": true, "trials_us": {"stock": [895.9, 889.5, 874.2, 880.5, 886.1, 871.5, 972.5, 883.2, 871.5, 872.1, 875.3, 896.6], "split": [827.2, 752.4, 780.3, 789.0, 782.8, 760.3, 781.5, 768.6, 752.9, 797.5, 810.1, 760.8], "short_dense": [602.8, 567.4, 594.0, 569.1, 581.5, 583.6, 595.8, 565.0, 588.5, 593.8, 609.5, 564.6], "combined": [478.0, 492.5, 484.0, 479.2, 485.2, 480.9, 473.4, 466.6, 472.4, 492.4, 483.5, 471.8]}}
{"capture": "m4-layer2-524288.npz", "part": "indexer", "rows": 1, "keys": 262271, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 12, "median_us": {"stock": 1345.9, "split": 1176.35, "short_dense": 945.3, "combined": 795.4}, "peak_extra_bytes": {"stock": 1497936, "split": 0, "short_dense": 1924124, "combined": 1114324}, "exact": true, "trials_us": {"stock": [1320.2, 1324.9, 1379.9, 1343.0, 1378.9, 1332.0, 1458.8, 1303.8, 1348.8, 1424.0, 1355.0, 1341.9], "split": [1172.8, 1179.9, 1168.4, 1189.4, 1182.4, 1185.5, 1242.6, 1164.8, 1197.2, 1166.0, 1168.1, 1170.3], "short_dense": [894.8, 945.8, 944.8, 939.5, 940.1, 952.4, 987.5, 981.6, 931.2, 955.5, 945.8, 935.7], "combined": [774.2, 813.0, 803.2, 791.7, 810.0, 800.0, 817.0, 794.7, 796.1, 782.8, 779.9, 769.8]}}
{"capture": "m4-layer2-524288.npz", "part": "indexer", "rows": 1, "keys": 196693, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 12, "median_us": {"stock": 2538.1, "split": 2341.35, "short_dense": 1652.6, "combined": 1459.0}, "peak_extra_bytes": {"stock": 1195800, "split": 31738, "short_dense": 1523668, "combined": 852176}, "exact": true, "trials_us": {"stock": [2025.8, 1979.9, 2206.9, 2608.5, 2191.6, 2499.2, 2577.0, 2333.8, 2646.7, 2580.9, 2614.9, 2589.9], "split": [1844.5, 1934.2, 2322.7, 2136.1, 2016.8, 1769.5, 2381.5, 2401.0, 2370.1, 2360.0, 2367.9, 2400.7], "short_dense": [1325.5, 1644.6, 1680.0, 1319.0, 1637.3, 1597.2, 1380.8, 1682.0, 1677.9, 1681.2, 1660.6, 1709.5], "combined": [1135.2, 1170.1, 1192.5, 1165.2, 1458.2, 1434.3, 1503.1, 1459.8, 1511.0, 1476.5, 1512.8, 1510.9]}}
{"capture": "m4-layer2-524288.npz", "part": "indexer", "rows": 1, "keys": 131073, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 12, "median_us": {"stock": 1938.0, "split": 1745.4, "short_dense": 1328.25, "combined": 1128.2}, "peak_extra_bytes": {"stock": 843480, "split": 0, "short_dense": 1056628, "combined": 608436}, "exact": true, "trials_us": {"stock": [2084.0, 2012.2, 2040.2, 1875.5, 2244.2, 1728.8, 1918.0, 2065.2, 1907.4, 1514.4, 1958.0, 1626.1], "split": [1806.0, 1832.0, 2167.1, 1752.3, 1716.3, 1774.6, 1738.5, 1723.6, 1583.5, 1312.4, 1797.5, 1412.2], "short_dense": [1455.1, 1410.2, 1528.4, 1422.6, 1267.6, 1255.7, 1443.7, 1388.5, 1268.0, 1149.6, 1177.9, 1129.6], "combined": [1215.6, 1190.0, 1206.6, 1192.5, 1130.3, 1094.8, 1124.8, 1145.0, 1126.1, 1012.8, 973.2, 939.0]}}
{"capture": "m4-layer2-524288.npz", "part": "indexer", "rows": 1, "keys": 81919, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 12, "median_us": {"stock": 864.45, "split": 718.1, "short_dense": 745.7, "combined": 614.75}, "peak_extra_bytes": {"stock": 502432, "split": 0, "short_dense": 650092, "combined": 360676}, "exact": true, "trials_us": {"stock": [938.2, 905.1, 916.4, 873.9, 887.6, 890.4, 855.0, 840.5, 825.0, 734.8, 771.0, 758.1], "split": [744.5, 848.6, 769.2, 741.7, 697.3, 952.4, 718.9, 717.3, 705.3, 701.4, 631.0, 648.0], "short_dense": [849.5, 851.2, 752.0, 759.3, 744.0, 739.0, 747.4, 712.2, 761.4, 652.0, 626.6, 655.3], "combined": [729.4, 684.8, 660.5, 852.8, 636.6, 614.0, 615.5, 577.6, 550.3, 526.0, 555.7, 532.9]}}
{"capture": "m4-layer2-524288.npz", "part": "indexer", "rows": 1, "keys": 65537, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 12, "median_us": {"stock": 641.85, "split": 539.5, "short_dense": 545.45, "combined": 460.35}, "peak_extra_bytes": {"stock": 467608, "split": 0, "short_dense": 580404, "combined": 311460}, "exact": true, "trials_us": {"stock": [655.8, 618.2, 646.6, 616.9, 641.0, 668.9, 646.0, 629.1, 651.8, 642.7, 631.8, 637.2], "split": [527.7, 542.7, 596.0, 551.0, 538.2, 532.2, 519.8, 543.9, 540.8, 531.0, 544.5, 528.3], "short_dense": [545.9, 568.2, 557.1, 539.2, 547.4, 544.2, 559.0, 551.5, 541.2, 535.5, 535.8, 545.0], "combined": [463.2, 521.0, 470.0, 431.2, 459.9, 440.8, 468.2, 437.9, 470.8, 457.9, 460.8, 447.5]}}
{"capture": "m4-layer2-524288.npz", "part": "indexer", "rows": 1, "keys": 65536, "mlx": "0.33.0", "device": "Apple M2 Max", "pairs": 12, "median_us": {"stock": 552.35, "split": 465.3, "short_dense": 490.8, "combined": 410.45}, "peak_extra_bytes": {"stock": 234126, "split": 0, "short_dense": 236306, "combined": 182428}, "exact": true, "trials_us": {"stock": [549.1, 537.8, 541.5, 600.9, 567.0, 554.4, 541.3, 555.3, 639.0, 555.1, 548.5, 550.3], "split": [461.9, 463.0, 464.4, 469.2, 457.0, 479.0, 536.5, 476.2, 464.0, 466.1, 472.4, 464.5], "short_dense": [490.2, 492.8, 511.6, 482.4, 493.2, 491.4, 499.6, 489.9, 476.5, 481.0, 487.6, 498.5], "combined": [409.8, 399.4, 429.9, 424.7, 424.6, 402.1, 425.2, 398.5, 424.1, 398.5, 411.1, 404.2]}}
~~~

#### File short-low-a.jsonl

~~~jsonl
{"part": "select", "device": "Apple M2 Max", "rows": 1, "keys": 32768, "mlx": "0.33.0", "capture": "m4-layer2-524288.npz", "pairs": 20, "median_us": {"stock": 616.65, "split": 478.65}, "peak_extra_bytes": {"stock": 39522, "split": 10256}, "exact": true, "trials_us": {"stock": [719.9, 748.5, 852.0, 611.3, 495.8, 756.2, 1349.7, 665.4, 551.5, 525.7, 948.9, 747.2, 805.8, 622.0, 536.9, 582.0, 531.8, 485.8, 487.7, 481.1], "split": [654.1, 691.6, 438.9, 396.3, 1476.0, 769.5, 718.7, 679.2, 590.5, 392.2, 687.6, 682.1, 416.9, 518.4, 386.9, 427.8, 368.2, 361.8, 361.7, 359.5]}}
{"part": "select", "device": "Apple M2 Max", "rows": 1, "keys": 32769, "mlx": "0.33.0", "capture": "m4-layer2-524288.npz", "pairs": 20, "median_us": {"stock": 475.35, "split": 348.2}, "peak_extra_bytes": {"stock": 140396, "split": 12304}, "exact": true, "trials_us": {"stock": [476.0, 462.2, 472.8, 475.8, 478.6, 495.1, 513.2, 485.5, 490.5, 471.9, 490.0, 471.4, 483.9, 467.6, 474.9, 534.2, 471.8, 470.8, 465.8, 470.2], "split": [348.5, 341.4, 357.6, 344.0, 344.0, 345.8, 354.9, 347.9, 356.8, 346.5, 354.7, 345.5, 354.5, 347.0, 348.7, 351.3, 346.9, 423.4, 340.3, 350.3]}}
{"part": "select", "device": "Apple M2 Max", "rows": 1, "keys": 49151, "mlx": "0.33.0", "capture": "m4-layer2-524288.npz", "pairs": 20, "median_us": {"stock": 533.25, "split": 388.6}, "peak_extra_bytes": {"stock": 161396, "split": 14352}, "exact": true, "trials_us": {"stock": [519.0, 530.1, 533.7, 540.0, 553.3, 551.0, 538.8, 525.7, 573.5, 575.0, 501.5, 533.5, 532.2, 530.4, 504.8, 533.0, 525.1, 543.8, 530.8, 542.6], "split": [377.2, 457.4, 405.1, 402.1, 431.5, 400.0, 433.8, 388.2, 358.8, 374.6, 394.4, 392.2, 380.9, 374.1, 389.0, 383.1, 402.6, 378.4, 383.2, 379.4]}}
{"part": "select", "device": "Apple M2 Max", "rows": 1, "keys": 65535, "mlx": "0.33.0", "capture": "m4-layer2-524288.npz", "pairs": 20, "median_us": {"stock": 567.7, "split": 413.6}, "peak_extra_bytes": {"stock": 203396, "split": 18448}, "exact": true, "trials_us": {"stock": [561.7, 557.6, 552.6, 579.7, 599.3, 596.1, 562.4, 567.4, 522.7, 563.2, 552.3, 574.5, 607.1, 577.5, 603.4, 549.8, 568.0, 569.6, 572.5, 545.7], "split": [393.2, 431.1, 423.2, 413.2, 404.1, 419.8, 407.6, 403.0, 430.8, 447.4, 416.0, 430.0, 418.7, 414.0, 410.5, 420.2, 407.9, 409.2, 409.9, 403.9]}}
{"part": "select", "device": "Apple M2 Max", "rows": 2, "keys": 32768, "mlx": "0.33.0", "capture": "m4-layer2-524288.npz", "pairs": 20, "median_us": {"stock": 549.15, "split": 410.05}, "peak_extra_bytes": {"stock": 78970, "split": 20496}, "exact": true, "trials_us": {"stock": [539.0, 549.0, 546.1, 546.9, 519.1, 611.7, 521.8, 587.5, 569.4, 549.3, 563.0, 556.3, 548.0, 556.1, 535.6, 638.1, 548.9, 554.5, 542.8, 561.2], "split": [406.0, 393.6, 418.3, 397.3, 399.3, 403.4, 448.5, 411.1, 412.1, 398.5, 412.6, 417.6, 409.0, 419.2, 482.7, 394.1, 412.3, 411.3, 390.7, 402.6]}}
{"part": "select", "device": "Apple M2 Max", "rows": 2, "keys": 32769, "mlx": "0.33.0", "capture": "m4-layer2-524288.npz", "pairs": 20, "median_us": {"stock": 550.55, "split": 406.85}, "peak_extra_bytes": {"stock": 285832, "split": 36880}, "exact": true, "trials_us": {"stock": [541.9, 562.5, 552.9, 544.6, 553.8, 545.2, 493.9, 560.2, 547.8, 548.2, 528.3, 532.6, 561.1, 487.9, 4047.4, 1865.1, 820.0, 1012.2, 674.6, 497.2], "split": [404.9, 408.8, 444.3, 400.2, 391.2, 385.7, 529.4, 451.4, 428.0, 413.6, 378.7, 369.0, 359.1, 392.0, 683.8, 544.9, 541.7, 640.6, 299.7, 404.5]}}
{"part": "select", "device": "Apple M2 Max", "rows": 2, "keys": 49151, "mlx": "0.33.0", "capture": "m4-layer2-524288.npz", "pairs": 20, "median_us": {"stock": 557.5, "split": 353.0}, "peak_extra_bytes": {"stock": 337044, "split": 36880}, "exact": true, "trials_us": {"stock": [686.2, 547.5, 404.9, 567.5, 753.6, 489.9, 600.6, 595.8, 542.3, 417.4, 385.5, 745.4, 1059.7, 471.8, 586.3, 538.6, 411.5, 573.5, 766.1, 399.2], "split": [354.2, 351.8, 277.2, 304.5, 622.3, 462.5, 314.6, 314.7, 371.9, 271.6, 358.8, 443.2, 379.0, 410.5, 336.3, 339.5, 287.7, 282.8, 372.4, 785.1]}}
{"part": "select", "device": "Apple M2 Max", "rows": 2, "keys": 65535, "mlx": "0.33.0", "capture": "m4-layer2-524288.npz", "pairs": 20, "median_us": {"stock": 358.75, "split": 247.2}, "peak_extra_bytes": {"stock": 406700, "split": 36880}, "exact": true, "trials_us": {"stock": [374.4, 377.8, 410.6, 364.2, 344.5, 372.2, 356.0, 364.4, 368.5, 364.4, 418.4, 323.2, 342.5, 326.4, 361.5, 327.5, 318.3, 344.7, 352.8, 346.7], "split": [243.8, 257.8, 271.8, 265.2, 268.1, 275.1, 245.7, 252.0, 252.2, 248.7, 249.7, 242.8, 219.5, 229.1, 251.8, 226.8, 223.1, 231.8, 240.2, 243.8]}}
{"part": "select", "device": "Apple M2 Max", "rows": 3, "keys": 32768, "mlx": "0.33.0", "capture": "m4-layer2-524288.npz", "pairs": 20, "median_us": {"stock": 332.0, "split": 232.8}, "peak_extra_bytes": {"stock": 157858, "split": 40976}, "exact": true, "trials_us": {"stock": [359.2, 335.3, 330.1, 336.0, 330.7, 323.2, 333.9, 332.2, 331.8, 328.0, 327.1, 297.0, 322.3, 334.8, 335.7, 332.4, 329.4, 306.3, 351.6, 346.9], "split": [222.5, 228.7, 234.5, 234.1, 237.4, 236.4, 236.9, 233.3, 242.2, 243.1, 227.9, 221.9, 225.1, 226.8, 232.5, 233.1, 233.3, 216.0, 232.1, 225.9]}}
{"part": "select", "device": "Apple M2 Max", "rows": 3, "keys": 32769, "mlx": "0.33.0", "capture": "m4-layer2-524288.npz", "pairs": 20, "median_us": {"stock": 311.25, "split": 215.4}, "peak_extra_bytes": {"stock": 374964, "split": 40976}, "exact": true, "trials_us": {"stock": [307.1, 339.2, 392.3, 321.9, 339.0, 315.8, 308.5, 326.3, 332.7, 305.0, 309.8, 310.3, 328.9, 271.4, 308.8, 308.0, 312.2, 312.4, 302.9, 309.2], "split": [217.2, 259.1, 214.8, 225.4, 222.4, 222.8, 211.2, 211.9, 207.0, 209.4, 218.7, 214.1, 212.2, 212.3, 213.9, 212.2, 221.1, 216.0, 224.0, 220.4]}}
{"part": "select", "device": "Apple M2 Max", "rows": 3, "keys": 49151, "mlx": "0.33.0", "capture": "m4-layer2-524288.npz", "pairs": 20, "median_us": {"stock": 318.75, "split": 228.05}, "peak_extra_bytes": {"stock": 538872, "split": 57360}, "exact": true, "trials_us": {"stock": [315.9, 312.8, 323.3, 325.0, 310.8, 320.0, 325.0, 313.8, 314.7, 329.7, 336.8, 320.2, 317.5, 317.2, 324.7, 318.0, 309.9, 323.0, 319.5, 310.8], "split": [231.5, 223.0, 227.3, 220.3, 225.3, 285.8, 225.5, 228.8, 219.6, 224.3, 245.8, 238.1, 230.5, 224.2, 223.3, 229.5, 291.2, 237.1, 283.7, 218.4]}}
{"part": "select", "device": "Apple M2 Max", "rows": 3, "keys": 65535, "mlx": "0.33.0", "capture": "m4-layer2-524288.npz", "pairs": 20, "median_us": {"stock": 324.85, "split": 228.4}, "peak_extra_bytes": {"stock": 641280, "split": 57360}, "exact": true, "trials_us": {"stock": [318.8, 325.8, 330.8, 327.2, 320.4, 331.3, 322.2, 317.3, 326.8, 327.1, 323.5, 329.5, 318.0, 329.1, 332.0, 316.0, 323.9, 364.9, 319.8, 318.7], "split": [225.7, 226.3, 236.0, 231.8, 266.6, 230.8, 225.0, 290.1, 224.8, 227.0, 221.0, 231.2, 237.6, 225.3, 229.9, 220.9, 222.8, 229.8, 293.8, 224.5]}}
{"part": "select", "device": "Apple M2 Max", "rows": 4, "keys": 32768, "mlx": "0.33.0", "capture": "m4-layer2-524288.npz", "pairs": 20, "median_us": {"stock": 304.6, "split": 213.35}, "peak_extra_bytes": {"stock": 161970, "split": 40976}, "exact": true, "trials_us": {"stock": [296.8, 303.8, 307.5, 315.5, 305.2, 293.1, 301.8, 314.4, 307.6, 314.7, 354.0, 293.2, 303.6, 294.0, 298.8, 298.5, 304.0, 310.2, 307.4, 307.4], "split": [212.1, 216.8, 212.2, 211.2, 214.6, 214.5, 210.0, 210.4, 227.7, 212.9, 240.1, 223.5, 208.7, 219.8, 210.9, 214.7, 216.3, 212.5, 213.8, 211.1]}}
{"part": "select", "device": "Apple M2 Max", "rows": 4, "keys": 32769, "mlx": "0.33.0", "capture": "m4-layer2-524288.npz", "pairs": 20, "median_us": {"stock": 310.1, "split": 213.25}, "peak_extra_bytes": {"stock": 538868, "split": 57360}, "exact": true, "trials_us": {"stock": [318.1, 310.5, 303.8, 298.5, 312.4, 299.3, 317.5, 322.0, 316.0, 307.1, 303.6, 337.3, 308.6, 320.0, 371.0, 299.3, 309.7, 306.3, 315.0, 307.1], "split": [213.5, 219.8, 213.0, 208.5, 204.6, 218.7, 221.4, 238.2, 212.5, 216.8, 213.8, 215.1, 207.1, 219.2, 216.9, 203.6, 208.5, 212.6, 208.4, 210.2]}}
{"part": "select", "device": "Apple M2 Max", "rows": 4, "keys": 49151, "mlx": "0.33.0", "capture": "m4-layer2-524288.npz", "pairs": 20, "median_us": {"stock": 318.6, "split": 223.15}, "peak_extra_bytes": {"stock": 641272, "split": 57360}, "exact": true, "trials_us": {"stock": [410.6, 330.3, 322.8, 322.0, 314.3, 315.0, 317.9, 316.0, 318.6, 315.1, 315.2, 329.3, 306.7, 318.6, 348.5, 321.5, 312.8, 329.5, 325.8, 316.9], "split": [218.9, 228.2, 225.1, 274.3, 222.8, 225.0, 216.2, 223.5, 222.1, 214.1, 219.9, 217.1, 216.3, 216.1, 228.5, 314.6, 231.5, 265.6, 215.4, 225.9]}}
{"part": "select", "device": "Apple M2 Max", "rows": 4, "keys": 65535, "mlx": "0.33.0", "capture": "m4-layer2-524288.npz", "pairs": 20, "median_us": {"stock": 326.55, "split": 229.45}, "peak_extra_bytes": {"stock": 829696, "split": 73744}, "exact": true, "trials_us": {"stock": [332.1, 327.1, 324.1, 326.0, 330.2, 331.9, 335.8, 327.2, 318.5, 321.6, 334.1, 331.9, 321.8, 323.0, 321.1, 337.5, 323.3, 331.4, 324.7, 324.6], "split": [233.7, 230.9, 245.4, 234.6, 224.9, 256.6, 243.8, 241.6, 223.1, 227.0, 216.9, 225.4, 224.9, 223.7, 236.9, 222.9, 223.9, 259.4, 228.0, 248.8]}}
{"part": "select", "device": "Apple M2 Max", "rows": 5, "keys": 32768, "mlx": "0.33.0", "capture": "m4-layer2-524288.npz", "pairs": 20, "median_us": {"stock": 304.55, "split": 216.05}, "peak_extra_bytes": {"stock": 260854, "split": 59408}, "exact": true, "trials_us": {"stock": [310.8, 308.3, 302.4, 301.0, 299.7, 305.2, 304.8, 309.2, 311.0, 304.3, 304.0, 316.2, 308.0, 302.2, 298.0, 297.0, 294.3, 304.2, 307.2, 339.9], "split": [216.5, 224.5, 209.8, 215.6, 291.4, 222.8, 214.8, 209.8, 216.5, 214.2, 213.0, 218.3, 236.3, 224.2, 213.5, 211.2, 212.7, 218.5, 215.2, 218.3]}}
{"part": "select", "device": "Apple M2 Max", "rows": 5, "keys": 32769, "mlx": "0.33.0", "capture": "m4-layer2-524288.npz", "pairs": 20, "median_us": {"stock": 308.45, "split": 212.45}, "peak_extra_bytes": {"stock": 658176, "split": 75792}, "exact": true, "trials_us": {"stock": [301.3, 312.0, 305.0, 309.2, 306.8, 307.7, 307.7, 325.0, 315.9, 318.2, 318.9, 304.4, 305.4, 321.5, 313.3, 317.0, 303.2, 322.9, 303.9, 304.2], "split": [212.5, 222.2, 215.2, 214.3, 204.4, 207.6, 212.4, 216.5, 224.9, 206.5, 205.7, 261.8, 212.5, 220.2, 210.8, 210.2, 207.3, 208.2, 221.6, 209.0]}}
{"part": "select", "device": "Apple M2 Max", "rows": 5, "keys": 49151, "mlx": "0.33.0", "capture": "m4-layer2-524288.npz", "pairs": 20, "median_us": {"stock": 319.5, "split": 222.6}, "peak_extra_bytes": {"stock": 805632, "split": 75792}, "exact": true, "trials_us": {"stock": [317.6, 321.5, 317.6, 327.0, 311.9, 322.6, 321.5, 315.2, 315.4, 324.6, 319.9, 320.2, 349.8, 319.1, 317.5, 312.5, 318.0, 330.1, 311.4, 320.2], "split": [216.1, 222.7, 222.5, 238.2, 225.7, 215.2, 223.5, 215.5, 227.1, 221.6, 230.4, 213.0, 214.6, 243.8, 225.7, 215.4, 227.5, 216.3, 219.8, 225.2]}}
{"part": "select", "device": "Apple M2 Max", "rows": 5, "keys": 65535, "mlx": "0.33.0", "capture": "m4-layer2-524288.npz", "pairs": 20, "median_us": {"stock": 326.75, "split": 229.75}, "peak_extra_bytes": {"stock": 1067848, "split": 92176}, "exact": true, "trials_us": {"stock": [329.2, 321.5, 325.8, 329.0, 337.1, 327.2, 322.8, 321.3, 332.1, 336.5, 326.3, 313.1, 322.1, 325.1, 331.4, 330.4, 328.0, 310.4, 328.7, 312.5], "split": [219.1, 225.0, 229.3, 235.0, 233.2, 231.2, 216.2, 221.0, 250.7, 261.1, 216.7, 228.3, 231.9, 282.8, 226.0, 234.8, 222.5, 221.1, 243.0, 230.2]}}
{"part": "select", "device": "Apple M2 Max", "rows": 6, "keys": 32768, "mlx": "0.33.0", "capture": "m4-layer2-524288.npz", "pairs": 20, "median_us": {"stock": 304.4, "split": 215.25}, "peak_extra_bytes": {"stock": 273666, "split": 61456}, "exact": true, "trials_us": {"stock": [311.1, 311.8, 280.3, 318.6, 303.6, 319.5, 300.2, 304.8, 303.3, 304.0, 305.0, 314.3, 300.3, 309.5, 293.7, 309.9, 300.6, 293.1, 302.7, 312.2], "split": [212.5, 216.0, 300.3, 207.1, 266.2, 213.9, 206.5, 213.7, 211.6, 214.5, 218.0, 224.1, 217.4, 224.5, 216.6, 219.4, 214.5, 222.9, 210.9, 212.5]}}
{"part": "select", "device": "Apple M2 Max", "rows": 6, "keys": 32769, "mlx": "0.33.0", "capture": "m4-layer2-524288.npz", "pairs": 20, "median_us": {"stock": 308.0, "split": 213.15}, "peak_extra_bytes": {"stock": 732424, "split": 77840}, "exact": true, "trials_us": {"stock": [311.5, 313.4, 309.9, 301.8, 307.0, 302.3, 308.7, 313.2, 305.6, 295.7, 310.3, 307.1, 303.5, 321.2, 307.1, 311.5, 308.9, 309.2, 307.3, 302.6], "split": [213.4, 204.7, 209.8, 213.0, 213.3, 217.3, 256.8, 206.0, 214.1, 213.4, 209.8, 214.2, 236.5, 302.3, 209.7, 212.4, 203.1, 214.0, 210.8, 208.3]}}
{"part": "select", "device": "Apple M2 Max", "rows": 6, "keys": 49151, "mlx": "0.33.0", "capture": "m4-layer2-524288.npz", "pairs": 20, "median_us": {"stock": 317.1, "split": 222.5}, "peak_extra_bytes": {"stock": 1011028, "split": 94224}, "exact": true, "trials_us": {"stock": [311.5, 324.9, 320.5, 309.9, 310.7, 313.7, 320.4, 316.4, 311.9, 321.0, 317.1, 318.3, 316.0, 321.2, 329.8, 319.0, 317.1, 309.8, 425.2, 303.4], "split": [217.9, 227.3, 210.8, 223.1, 222.1, 222.9, 223.3, 215.2, 220.0, 306.2, 215.0, 285.0, 219.8, 224.1, 225.1, 212.5, 218.2, 214.2, 232.2, 228.5]}}
{"part": "select", "device": "Apple M2 Max", "rows": 6, "keys": 65535, "mlx": "0.33.0", "capture": "m4-layer2-524288.npz", "pairs": 20, "median_us": {"stock": 329.6, "split": 227.45}, "peak_extra_bytes": {"stock": 1240404, "split": 110608}, "exact": true, "trials_us": {"stock": [328.7, 316.7, 317.3, 350.2, 642.3, 325.0, 317.6, 326.1, 329.3, 334.3, 334.5, 330.0, 329.9, 324.1, 330.1, 326.8, 335.6, 329.2, 332.0, 331.4], "split": [224.4, 221.7, 235.5, 228.9, 234.7, 227.0, 227.4, 227.4, 224.5, 224.3, 256.9, 237.5, 227.5, 224.0, 223.3, 236.7, 228.9, 233.2, 234.0, 220.7]}}
{"part": "select", "device": "Apple M2 Max", "rows": 7, "keys": 32768, "mlx": "0.33.0", "capture": "m4-layer2-524288.npz", "pairs": 20, "median_us": {"stock": 302.75, "split": 212.4}, "peak_extra_bytes": {"stock": 327954, "split": 79888}, "exact": true, "trials_us": {"stock": [317.8, 302.8, 319.2, 308.6, 308.3, 299.4, 300.6, 298.0, 303.4, 302.7, 301.8, 313.5, 298.5, 294.0, 299.0, 310.7, 299.2, 302.8, 290.8, 311.4], "split": [217.1, 214.8, 207.7, 218.8, 212.2, 213.1, 212.0, 215.9, 211.2, 208.4, 206.9, 210.4, 212.9, 212.0, 226.7, 210.7, 218.9, 214.5, 208.0, 212.6]}}
{"part": "select", "device": "Apple M2 Max", "rows": 7, "keys": 32769, "mlx": "0.33.0", "capture": "m4-layer2-524288.npz", "pairs": 20, "median_us": {"stock": 309.95, "split": 212.4}, "peak_extra_bytes": {"stock": 917848, "split": 96272}, "exact": true, "trials_us": {"stock": [306.6, 307.9, 300.9, 325.9, 312.1, 306.1, 302.1, 300.4, 312.2, 314.0, 380.8, 316.8, 301.5, 310.2, 305.8, 330.8, 314.1, 384.7, 300.6, 309.7], "split": [199.3, 300.8, 213.0, 213.4, 213.2, 212.0, 205.5, 209.6, 208.0, 225.7, 295.3, 210.4, 213.0, 209.1, 220.5, 206.0, 232.0, 209.5, 212.8, 207.6]}}
{"part": "select", "device": "Apple M2 Max", "rows": 7, "keys": 49151, "mlx": "0.33.0", "capture": "m4-layer2-524288.npz", "pairs": 20, "median_us": {"stock": 324.45, "split": 221.8}, "peak_extra_bytes": {"stock": 1147228, "split": 112656}, "exact": true, "trials_us": {"stock": [315.1, 320.0, 305.3, 328.5, 332.9, 358.6, 394.1, 320.8, 320.6, 305.0, 326.1, 332.7, 325.9, 383.7, 318.5, 376.0, 345.7, 316.8, 323.0, 315.0], "split": [222.1, 227.5, 217.6, 229.2, 233.4, 215.6, 232.8, 219.6, 221.5, 217.8, 219.8, 224.3, 214.6, 223.6, 215.3, 294.0, 250.0, 264.2, 213.2, 216.4]}}
{"part": "select", "device": "Apple M2 Max", "rows": 7, "keys": 65535, "mlx": "0.33.0", "capture": "m4-layer2-524288.npz", "pairs": 20, "median_us": {"stock": 325.8, "split": 227.95}, "peak_extra_bytes": {"stock": 1474976, "split": 129040}, "exact": true, "trials_us": {"stock": [319.4, 332.1, 326.9, 321.2, 317.8, 325.1, 331.8, 326.2, 324.0, 329.7, 334.0, 321.5, 329.6, 323.6, 378.0, 331.4, 325.4, 309.5, 323.7, 336.9], "split": [222.4, 298.1, 224.0, 224.6, 233.4, 224.6, 230.1, 222.0, 225.6, 225.8, 222.7, 232.2, 223.7, 231.0, 237.4, 233.8, 225.6, 256.4, 234.6, 234.6]}}
{"part": "select", "device": "Apple M2 Max", "rows": 8, "keys": 32768, "mlx": "0.33.0", "capture": "m4-layer2-524288.npz", "pairs": 20, "median_us": {"stock": 301.9, "split": 213.45}, "peak_extra_bytes": {"stock": 332050, "split": 81936}, "exact": true, "trials_us": {"stock": [288.7, 301.8, 303.6, 302.0, 318.2, 306.5, 290.2, 302.5, 288.7, 299.3, 300.4, 293.2, 301.7, 306.2, 301.2, 324.2, 330.3, 311.4, 317.6, 301.5], "split": [233.3, 208.1, 221.3, 212.2, 234.8, 227.0, 211.4, 223.6, 212.5, 217.7, 208.1, 223.8, 213.8, 211.2, 213.1, 211.8, 229.8, 211.5, 220.0, 212.6]}}
{"part": "select", "device": "Apple M2 Max", "rows": 8, "keys": 32769, "mlx": "0.33.0", "capture": "m4-layer2-524288.npz", "pairs": 20, "median_us": {"stock": 301.25, "split": 215.95}, "peak_extra_bytes": {"stock": 971096, "split": 98320}, "exact": true, "trials_us": {"stock": [303.1, 306.8, 296.4, 304.5, 295.5, 296.6, 302.5, 304.4, 312.4, 299.8, 309.5, 300.0, 294.8, 300.0, 300.0, 297.0, 303.7, 304.8, 308.3, 276.5], "split": [212.1, 214.5, 222.0, 227.1, 251.0, 209.1, 223.4, 219.1, 216.0, 214.0, 257.3, 219.6, 218.3, 216.9, 207.9, 211.3, 209.2, 215.9, 215.7, 206.6]}}
{"part": "select", "device": "Apple M2 Max", "rows": 8, "keys": 49151, "mlx": "0.33.0", "capture": "m4-layer2-524288.npz", "pairs": 20, "median_us": {"stock": 316.9, "split": 221.2}, "peak_extra_bytes": {"stock": 1249628, "split": 114704}, "exact": true, "trials_us": {"stock": [323.7, 321.1, 314.2, 334.7, 307.9, 324.5, 319.0, 315.5, 320.7, 316.8, 450.9, 305.0, 310.8, 329.7, 308.8, 317.0, 305.0, 316.0, 330.5, 313.5], "split": [221.2, 217.5, 217.4, 224.1, 226.6, 217.9, 214.8, 302.8, 219.2, 221.2, 221.8, 221.5, 242.6, 231.8, 219.3, 227.4, 220.7, 222.7, 213.8, 218.4]}}
{"part": "select", "device": "Apple M2 Max", "rows": 8, "keys": 65535, "mlx": "0.33.0", "capture": "m4-layer2-524288.npz", "pairs": 20, "median_us": {"stock": 322.0, "split": 225.7}, "peak_extra_bytes": {"stock": 1626532, "split": 147472}, "exact": true, "trials_us": {"stock": [378.3, 320.7, 322.7, 315.4, 328.2, 321.3, 326.4, 348.2, 354.0, 318.8, 330.2, 328.5, 325.0, 320.4, 316.3, 316.8, 319.2, 314.8, 312.9, 346.8], "split": [222.4, 303.8, 225.4, 227.3, 222.6, 221.1, 218.6, 223.8, 230.4, 227.2, 235.0, 226.0, 228.0, 225.1, 221.8, 229.2, 235.9, 216.8, 226.5, 216.6]}}
~~~

#### File short-low-b.jsonl

~~~jsonl
{"part": "select", "device": "Apple M2 Max", "rows": 8, "keys": 65535, "mlx": "0.33.0", "capture": "m4-layer2-524288.npz", "pairs": 20, "median_us": {"stock": 331.65, "split": 227.15}, "peak_extra_bytes": {"stock": 1626524, "split": 147468}, "exact": true, "trials_us": {"stock": [549.9, 368.7, 377.7, 704.7, 999.8, 320.3, 321.3, 311.9, 397.8, 323.3, 319.3, 306.2, 306.5, 340.2, 339.7, 323.4, 401.8, 323.6, 349.8, 321.0], "split": [306.6, 260.7, 356.5, 403.4, 264.8, 240.4, 226.8, 225.2, 226.3, 222.5, 221.1, 226.8, 227.6, 227.5, 221.2, 237.1, 225.5, 256.0, 224.9, 223.1]}}
{"part": "select", "device": "Apple M2 Max", "rows": 8, "keys": 49151, "mlx": "0.33.0", "capture": "m4-layer2-524288.npz", "pairs": 20, "median_us": {"stock": 315.6, "split": 221.15}, "peak_extra_bytes": {"stock": 1266076, "split": 114700}, "exact": true, "trials_us": {"stock": [323.2, 332.3, 321.5, 317.8, 323.7, 314.3, 316.2, 320.2, 315.0, 310.1, 312.7, 313.0, 309.8, 283.8, 312.4, 312.6, 314.0, 401.0, 318.2, 316.4], "split": [235.7, 222.2, 219.1, 217.2, 214.9, 226.0, 212.5, 227.7, 273.0, 222.0, 219.0, 220.3, 216.0, 234.3, 222.2, 219.9, 235.0, 223.3, 217.7, 220.1]}}
{"part": "select", "device": "Apple M2 Max", "rows": 8, "keys": 32769, "mlx": "0.33.0", "capture": "m4-layer2-524288.npz", "pairs": 20, "median_us": {"stock": 329.25, "split": 223.9}, "peak_extra_bytes": {"stock": 1003932, "split": 114700}, "exact": true, "trials_us": {"stock": [293.6, 382.2, 341.6, 446.3, 354.3, 340.4, 366.1, 380.6, 411.4, 357.7, 334.3, 324.2, 309.0, 309.8, 315.8, 308.9, 302.2, 297.7, 306.0, 295.8], "split": [285.4, 237.7, 234.8, 224.2, 320.5, 308.5, 239.7, 290.0, 333.5, 228.5, 223.5, 223.6, 213.6, 223.0, 215.5, 219.6, 215.0, 212.5, 211.1, 209.3]}}
{"part": "select", "device": "Apple M2 Max", "rows": 8, "keys": 32768, "mlx": "0.33.0", "capture": "m4-layer2-524288.npz", "pairs": 20, "median_us": {"stock": 306.15, "split": 218.8}, "peak_extra_bytes": {"stock": 315658, "split": 81932}, "exact": true, "trials_us": {"stock": [305.8, 304.9, 301.3, 321.0, 307.3, 307.9, 302.4, 296.6, 300.5, 311.7, 299.2, 306.5, 311.8, 312.8, 308.9, 303.5, 307.0, 307.8, 294.2, 300.9], "split": [222.2, 222.7, 210.6, 214.2, 219.2, 218.4, 216.5, 222.2, 216.9, 220.0, 219.8, 216.6, 219.5, 225.9, 228.3, 213.1, 221.4, 215.5, 212.8, 207.6]}}
{"part": "select", "device": "Apple M2 Max", "rows": 7, "keys": 65535, "mlx": "0.33.0", "capture": "m4-layer2-524288.npz", "pairs": 20, "median_us": {"stock": 329.65, "split": 227.5}, "peak_extra_bytes": {"stock": 1495452, "split": 147468}, "exact": true, "trials_us": {"stock": [338.9, 330.5, 336.0, 323.2, 335.7, 328.5, 332.1, 322.6, 335.0, 323.0, 328.8, 390.0, 324.1, 349.1, 332.4, 316.9, 323.7, 328.5, 314.9, 335.8], "split": [230.1, 224.5, 226.2, 224.9, 236.3, 223.5, 230.0, 229.1, 239.3, 226.0, 221.9, 228.6, 232.8, 218.1, 240.9, 218.2, 226.4, 230.0, 224.1, 306.9]}}
{"part": "select", "device": "Apple M2 Max", "rows": 7, "keys": 49151, "mlx": "0.33.0", "capture": "m4-layer2-524288.npz", "pairs": 20, "median_us": {"stock": 321.0, "split": 221.85}, "peak_extra_bytes": {"stock": 1151388, "split": 114700}, "exact": true, "trials_us": {"stock": [326.2, 316.3, 316.8, 322.9, 320.3, 328.0, 321.8, 321.7, 312.6, 338.7, 323.1, 325.7, 316.5, 328.3, 319.5, 317.8, 318.1, 316.8, 317.1, 332.2], "split": [225.8, 221.9, 224.2, 222.8, 223.4, 221.5, 216.5, 233.9, 226.5, 249.5, 217.5, 220.2, 225.9, 219.8, 218.8, 220.0, 228.8, 221.8, 219.4, 215.7]}}
{"part": "select", "device": "Apple M2 Max", "rows": 7, "keys": 32769, "mlx": "0.33.0", "capture": "m4-layer2-524288.npz", "pairs": 20, "median_us": {"stock": 310.95, "split": 215.6}, "peak_extra_bytes": {"stock": 1020316, "split": 98316}, "exact": true, "trials_us": {"stock": [310.0, 304.8, 327.4, 301.5, 296.7, 317.5, 303.7, 311.8, 305.6, 310.1, 304.7, 312.2, 313.5, 488.0, 329.9, 308.2, 342.7, 313.3, 306.9, 312.1], "split": [215.6, 216.7, 217.8, 205.9, 208.0, 209.8, 225.9, 211.5, 218.5, 216.6, 206.2, 289.8, 209.8, 207.8, 243.4, 215.6, 217.6, 209.4, 217.2, 215.5]}}
{"part": "select", "device": "Apple M2 Max", "rows": 7, "keys": 32768, "mlx": "0.33.0", "capture": "m4-layer2-524288.npz", "pairs": 20, "median_us": {"stock": 307.25, "split": 215.0}, "peak_extra_bytes": {"stock": 315658, "split": 81932}, "exact": true, "trials_us": {"stock": [330.1, 304.7, 310.4, 304.3, 298.2, 380.7, 306.3, 305.6, 310.5, 295.8, 309.4, 308.6, 297.9, 295.4, 383.7, 293.8, 308.2, 310.5, 303.8, 313.8], "split": [217.5, 214.0, 212.1, 218.4, 210.7, 222.8, 220.2, 219.0, 213.8, 215.1, 213.3, 212.7, 209.9, 211.6, 217.2, 219.5, 215.8, 213.2, 214.9, 219.1]}}
{"part": "select", "device": "Apple M2 Max", "rows": 6, "keys": 65535, "mlx": "0.33.0", "capture": "m4-layer2-524288.npz", "pairs": 20, "median_us": {"stock": 326.65, "split": 226.2}, "peak_extra_bytes": {"stock": 1249692, "split": 114700}, "exact": true, "trials_us": {"stock": [333.2, 323.1, 325.1, 349.4, 349.8, 326.7, 331.8, 322.4, 327.6, 326.6, 321.3, 330.7, 321.4, 326.2, 311.5, 320.4, 321.8, 327.8, 330.3, 331.4], "split": [202.2, 208.1, 220.4, 276.2, 219.5, 226.2, 229.9, 298.2, 222.6, 222.9, 230.4, 250.0, 235.0, 219.7, 300.8, 217.2, 226.2, 223.7, 236.0, 233.4]}}
{"part": "select", "device": "Apple M2 Max", "rows": 6, "keys": 49151, "mlx": "0.33.0", "capture": "m4-layer2-524288.npz", "pairs": 20, "median_us": {"stock": 321.0, "split": 220.75}, "peak_extra_bytes": {"stock": 1135004, "split": 98316}, "exact": true, "trials_us": {"stock": [326.5, 322.2, 325.1, 323.5, 400.6, 323.7, 330.5, 312.6, 311.3, 326.9, 343.1, 319.8, 314.3, 314.8, 316.8, 317.0, 319.1, 334.5, 312.0, 317.2], "split": [219.9, 222.2, 222.0, 220.2, 227.2, 227.2, 215.7, 238.9, 224.4, 217.8, 216.0, 221.2, 218.0, 224.1, 231.0, 221.0, 220.5, 219.9, 216.2, 219.5]}}
{"part": "select", "device": "Apple M2 Max", "rows": 6, "keys": 32769, "mlx": "0.33.0", "capture": "m4-layer2-524288.npz", "pairs": 20, "median_us": {"stock": 308.3, "split": 215.25}, "peak_extra_bytes": {"stock": 725276, "split": 81932}, "exact": true, "trials_us": {"stock": [302.2, 300.8, 319.1, 307.3, 309.8, 301.1, 308.0, 304.5, 308.6, 313.1, 308.7, 305.9, 307.5, 313.0, 309.0, 318.2, 305.0, 317.4, 303.7, 312.5], "split": [210.6, 210.8, 203.0, 213.6, 216.8, 220.2, 216.5, 208.4, 206.7, 211.7, 216.8, 218.1, 241.6, 216.2, 216.8, 209.2, 233.9, 211.0, 214.3, 221.5]}}
{"part": "select", "device": "Apple M2 Max", "rows": 6, "keys": 32768, "mlx": "0.33.0", "capture": "m4-layer2-524288.npz", "pairs": 20, "median_us": {"stock": 307.75, "split": 213.4}, "peak_extra_bytes": {"stock": 299274, "split": 65548}, "exact": true, "trials_us": {"stock": [301.9, 301.5, 306.0, 311.1, 314.0, 301.5, 314.6, 309.5, 313.0, 299.9, 299.3, 316.5, 310.3, 311.8, 302.4, 306.0, 311.7, 294.3, 312.9, 305.8], "split": [214.1, 214.4, 217.5, 213.0, 215.0, 206.0, 208.4, 221.4, 213.3, 219.9, 226.0, 215.7, 207.9, 213.5, 208.7, 209.3, 237.8, 213.0, 212.9, 211.6]}}
{"part": "select", "device": "Apple M2 Max", "rows": 5, "keys": 65535, "mlx": "0.33.0", "capture": "m4-layer2-524288.npz", "pairs": 20, "median_us": {"stock": 326.1, "split": 227.3}, "peak_extra_bytes": {"stock": 1102236, "split": 98316}, "exact": true, "trials_us": {"stock": [326.3, 329.2, 318.4, 326.8, 324.0, 340.4, 343.5, 325.9, 320.4, 319.5, 326.9, 330.7, 320.1, 326.5, 322.0, 318.6, 338.4, 329.5, 324.4, 324.9], "split": [228.7, 239.2, 224.6, 231.3, 229.3, 226.1, 237.7, 226.4, 219.3, 226.6, 222.5, 303.2, 223.2, 238.8, 222.4, 223.8, 243.3, 224.8, 228.0, 231.1]}}
{"part": "select", "device": "Apple M2 Max", "rows": 5, "keys": 49151, "mlx": "0.33.0", "capture": "m4-layer2-524288.npz", "pairs": 20, "median_us": {"stock": 321.3, "split": 222.3}, "peak_extra_bytes": {"stock": 801040, "split": 75788}, "exact": true, "trials_us": {"stock": [309.8, 329.5, 322.4, 314.3, 378.8, 329.6, 324.5, 330.8, 308.4, 329.6, 321.7, 333.8, 317.8, 275.4, 320.3, 320.9, 314.6, 316.5, 326.4, 309.4], "split": [214.8, 218.1, 216.9, 222.7, 225.2, 223.2, 219.1, 224.6, 221.9, 224.5, 223.3, 217.0, 219.8, 209.8, 224.2, 215.5, 219.3, 223.6, 223.2, 226.8]}}
{"part": "select", "device": "Apple M2 Max", "rows": 5, "keys": 32769, "mlx": "0.33.0", "capture": "m4-layer2-524288.npz", "pairs": 20, "median_us": {"stock": 312.35, "split": 214.05}, "peak_extra_bytes": {"stock": 653596, "split": 75788}, "exact": true, "trials_us": {"stock": [312.0, 312.7, 345.2, 302.7, 313.5, 304.4, 305.7, 313.9, 321.6, 320.8, 308.4, 305.2, 311.0, 310.6, 316.4, 300.2, 314.9, 314.2, 347.2, 306.0], "split": [213.4, 218.5, 216.4, 213.4, 213.0, 222.4, 216.2, 224.9, 209.0, 212.1, 201.8, 215.2, 214.9, 213.8, 214.3, 216.8, 210.0, 208.6, 229.8, 207.0]}}
{"part": "select", "device": "Apple M2 Max", "rows": 5, "keys": 32768, "mlx": "0.33.0", "capture": "m4-layer2-524288.npz", "pairs": 20, "median_us": {"stock": 308.2, "split": 214.85}, "peak_extra_bytes": {"stock": 358654, "split": 59404}, "exact": true, "trials_us": {"stock": [307.6, 301.0, 308.8, 309.9, 317.4, 315.8, 321.9, 296.1, 295.5, 301.1, 305.3, 305.3, 312.4, 338.4, 315.6, 307.0, 298.7, 309.1, 310.4, 293.1], "split": [208.2, 220.9, 210.4, 214.7, 225.2, 214.7, 213.5, 220.7, 217.9, 214.5, 220.1, 219.1, 219.5, 209.9, 210.7, 213.9, 219.3, 216.0, 211.6, 215.0]}}
{"part": "select", "device": "Apple M2 Max", "rows": 4, "keys": 65535, "mlx": "0.33.0", "capture": "m4-layer2-524288.npz", "pairs": 20, "median_us": {"stock": 325.25, "split": 231.5}, "peak_extra_bytes": {"stock": 815360, "split": 73740}, "exact": true, "trials_us": {"stock": [319.8, 324.2, 334.7, 324.1, 327.1, 320.1, 327.8, 329.1, 406.4, 315.9, 319.3, 445.5, 320.7, 324.4, 320.8, 328.2, 329.0, 326.1, 313.5, 346.9], "split": [251.9, 261.0, 235.1, 223.5, 236.9, 221.5, 225.8, 239.0, 234.5, 234.5, 225.5, 215.9, 221.5, 234.0, 240.0, 231.9, 220.8, 218.8, 223.6, 231.1]}}
{"part": "select", "device": "Apple M2 Max", "rows": 4, "keys": 49151, "mlx": "0.33.0", "capture": "m4-layer2-524288.npz", "pairs": 20, "median_us": {"stock": 321.0, "split": 224.6}, "peak_extra_bytes": {"stock": 684288, "split": 57356}, "exact": true, "trials_us": {"stock": [316.7, 314.9, 321.2, 344.4, 312.6, 316.9, 320.8, 331.0, 317.7, 322.9, 314.6, 315.9, 331.7, 309.2, 338.6, 325.8, 322.3, 370.8, 314.4, 332.6], "split": [233.0, 217.1, 227.1, 219.3, 210.7, 233.5, 218.0, 230.8, 230.2, 226.2, 215.5, 229.4, 214.0, 223.8, 245.5, 221.3, 219.3, 220.7, 225.4, 226.0]}}
{"part": "select", "device": "Apple M2 Max", "rows": 4, "keys": 32769, "mlx": "0.33.0", "capture": "m4-layer2-524288.npz", "pairs": 20, "median_us": {"stock": 311.75, "split": 215.8}, "peak_extra_bytes": {"stock": 610544, "split": 57356}, "exact": true, "trials_us": {"stock": [302.4, 306.0, 314.0, 312.3, 313.5, 320.4, 311.2, 304.0, 306.5, 321.9, 326.4, 308.2, 312.6, 313.1, 300.5, 310.6, 309.7, 298.0, 335.2, 332.7], "split": [211.4, 288.2, 216.1, 219.0, 219.4, 213.4, 257.0, 212.2, 213.3, 222.8, 208.1, 213.0, 210.0, 220.8, 233.5, 217.0, 207.8, 215.5, 228.6, 212.4]}}
{"part": "select", "device": "Apple M2 Max", "rows": 4, "keys": 32768, "mlx": "0.33.0", "capture": "m4-layer2-524288.npz", "pairs": 20, "median_us": {"stock": 308.25, "split": 216.4}, "peak_extra_bytes": {"stock": 176302, "split": 40972}, "exact": true, "trials_us": {"stock": [310.4, 310.3, 308.3, 308.8, 306.4, 278.8, 317.9, 311.9, 294.8, 300.7, 308.2, 302.5, 316.2, 305.9, 301.2, 324.8, 309.0, 304.8, 302.7, 371.8], "split": [216.6, 218.4, 218.7, 214.1, 213.2, 210.7, 215.4, 215.4, 204.1, 216.2, 249.8, 223.5, 213.0, 220.0, 245.1, 224.4, 212.6, 228.8, 218.2, 210.1]}}
{"part": "select", "device": "Apple M2 Max", "rows": 3, "keys": 65535, "mlx": "0.33.0", "capture": "m4-layer2-524288.npz", "pairs": 20, "median_us": {"stock": 326.9, "split": 230.45}, "peak_extra_bytes": {"stock": 682236, "split": 57360}, "exact": true, "trials_us": {"stock": [341.0, 323.4, 311.1, 311.0, 323.1, 331.8, 330.1, 333.8, 323.5, 328.5, 318.5, 330.8, 325.7, 323.5, 328.1, 312.1, 322.2, 330.0, 332.3, 348.2], "split": [242.0, 229.3, 230.0, 221.5, 230.8, 234.6, 311.3, 233.0, 226.1, 228.0, 230.5, 234.0, 292.0, 220.4, 227.3, 232.8, 230.4, 227.5, 230.0, 241.4]}}
{"part": "select", "device": "Apple M2 Max", "rows": 3, "keys": 49151, "mlx": "0.33.0", "capture": "m4-layer2-524288.npz", "pairs": 20, "median_us": {"stock": 319.55, "split": 219.7}, "peak_extra_bytes": {"stock": 626936, "split": 57356}, "exact": true, "trials_us": {"stock": [328.2, 325.2, 325.8, 319.0, 318.4, 321.7, 320.1, 309.8, 320.2, 317.1, 310.7, 323.7, 327.6, 314.7, 315.2, 300.5, 314.6, 316.0, 320.4, 322.9], "split": [217.7, 267.5, 222.2, 223.0, 233.2, 218.7, 217.0, 213.6, 212.2, 218.0, 235.5, 216.8, 230.0, 225.8, 216.8, 234.5, 212.6, 220.7, 214.9, 223.3]}}
{"part": "select", "device": "Apple M2 Max", "rows": 3, "keys": 32769, "mlx": "0.33.0", "capture": "m4-layer2-524288.npz", "pairs": 20, "median_us": {"stock": 308.75, "split": 213.95}, "peak_extra_bytes": {"stock": 405680, "split": 40976}, "exact": true, "trials_us": {"stock": [315.6, 325.4, 305.2, 307.1, 313.0, 308.7, 304.9, 308.8, 308.0, 305.3, 306.6, 321.2, 320.7, 310.3, 309.7, 299.8, 308.5, 296.0, 350.2, 317.6], "split": [203.5, 230.6, 214.9, 215.2, 234.9, 216.3, 207.2, 225.0, 208.5, 213.0, 220.7, 208.8, 206.5, 211.9, 210.7, 218.3, 208.7, 210.2, 226.0, 215.7]}}
{"part": "select", "device": "Apple M2 Max", "rows": 3, "keys": 32768, "mlx": "0.33.0", "capture": "m4-layer2-524288.npz", "pairs": 20, "median_us": {"stock": 306.7, "split": 214.7}, "peak_extra_bytes": {"stock": 176294, "split": 40972}, "exact": true, "trials_us": {"stock": [304.5, 338.3, 304.8, 306.4, 309.0, 295.9, 295.2, 327.0, 312.4, 300.9, 307.9, 298.9, 307.0, 313.0, 298.2, 309.6, 303.7, 293.8, 377.6, 322.7], "split": [221.0, 215.4, 218.9, 214.9, 212.8, 212.8, 214.3, 208.8, 213.9, 275.4, 203.9, 216.0, 215.2, 214.0, 216.7, 219.0, 214.5, 216.5, 212.7, 207.7]}}
{"part": "select", "device": "Apple M2 Max", "rows": 2, "keys": 65535, "mlx": "0.33.0", "capture": "m4-layer2-524288.npz", "pairs": 20, "median_us": {"stock": 326.0, "split": 228.4}, "peak_extra_bytes": {"stock": 439468, "split": 36880}, "exact": true, "trials_us": {"stock": [320.2, 320.9, 327.8, 321.9, 330.9, 325.1, 359.4, 330.5, 322.5, 326.9, 335.4, 324.2, 317.3, 318.7, 334.2, 319.9, 328.8, 332.9, 327.4, 321.5], "split": [221.8, 235.1, 235.5, 235.8, 225.0, 223.0, 222.0, 228.5, 233.5, 228.3, 232.6, 237.3, 220.2, 224.1, 222.9, 231.6, 229.1, 232.9, 226.4, 222.2]}}
{"part": "select", "device": "Apple M2 Max", "rows": 2, "keys": 49151, "mlx": "0.33.0", "capture": "m4-layer2-524288.npz", "pairs": 20, "median_us": {"stock": 318.25, "split": 223.95}, "peak_extra_bytes": {"stock": 357552, "split": 36876}, "exact": true, "trials_us": {"stock": [310.0, 317.1, 324.0, 329.0, 320.8, 325.3, 309.2, 315.1, 390.2, 310.5, 322.1, 316.5, 311.0, 331.0, 311.6, 324.4, 321.9, 319.4, 312.8, 314.3], "split": [285.5, 223.8, 218.5, 209.6, 229.2, 220.4, 225.1, 217.7, 219.8, 216.4, 219.0, 221.3, 231.1, 224.1, 259.6, 233.0, 233.4, 235.1, 217.2, 224.6]}}
{"part": "select", "device": "Apple M2 Max", "rows": 2, "keys": 32769, "mlx": "0.33.0", "capture": "m4-layer2-524288.npz", "pairs": 20, "median_us": {"stock": 305.9, "split": 214.9}, "peak_extra_bytes": {"stock": 318628, "split": 36876}, "exact": true, "trials_us": {"stock": [294.6, 301.9, 307.5, 320.7, 310.4, 306.8, 296.5, 321.4, 305.0, 320.8, 303.5, 301.6, 346.2, 297.3, 293.2, 300.2, 393.0, 311.7, 303.5, 319.0], "split": [223.0, 211.6, 215.4, 235.5, 217.0, 225.0, 210.2, 214.4, 225.4, 211.3, 212.6, 222.0, 207.9, 213.6, 207.9, 212.8, 217.5, 212.3, 282.8, 216.6]}}
{"part": "select", "device": "Apple M2 Max", "rows": 2, "keys": 32768, "mlx": "0.33.0", "capture": "m4-layer2-524288.npz", "pairs": 20, "median_us": {"stock": 309.75, "split": 214.1}, "peak_extra_bytes": {"stock": 78974, "split": 20492}, "exact": true, "trials_us": {"stock": [301.1, 311.8, 336.2, 300.7, 309.7, 309.3, 301.0, 307.8, 309.8, 328.1, 290.5, 314.5, 297.5, 317.6, 303.0, 306.0, 313.5, 385.3, 312.5, 316.9], "split": [212.3, 217.8, 211.8, 205.4, 213.8, 214.9, 217.5, 214.8, 238.1, 212.6, 218.0, 209.0, 219.1, 216.2, 213.9, 215.1, 213.0, 214.2, 214.0, 212.0]}}
{"part": "select", "device": "Apple M2 Max", "rows": 1, "keys": 65535, "mlx": "0.33.0", "capture": "m4-layer2-524288.npz", "pairs": 20, "median_us": {"stock": 324.0, "split": 227.75}, "peak_extra_bytes": {"stock": 203396, "split": 18444}, "exact": true, "trials_us": {"stock": [331.6, 325.8, 320.9, 325.3, 330.7, 323.0, 319.4, 320.0, 326.8, 335.9, 310.3, 315.0, 311.4, 325.0, 329.5, 318.0, 322.5, 319.2, 330.0, 374.2], "split": [232.0, 223.2, 229.0, 228.1, 225.8, 282.5, 222.8, 230.8, 224.4, 246.1, 291.7, 225.8, 227.4, 228.2, 233.6, 245.7, 226.6, 220.1, 224.9, 222.2]}}
{"part": "select", "device": "Apple M2 Max", "rows": 1, "keys": 49151, "mlx": "0.33.0", "capture": "m4-layer2-524288.npz", "pairs": 20, "median_us": {"stock": 313.25, "split": 220.6}, "peak_extra_bytes": {"stock": 170628, "split": 18444}, "exact": true, "trials_us": {"stock": [317.2, 318.5, 309.7, 309.5, 309.3, 309.0, 313.9, 309.8, 337.6, 315.0, 310.5, 333.1, 306.6, 317.8, 385.2, 309.0, 312.6, 314.0, 312.0, 317.5], "split": [242.0, 220.0, 222.5, 213.6, 220.9, 229.3, 214.0, 219.7, 223.5, 225.8, 226.0, 213.8, 213.2, 216.8, 219.9, 228.2, 216.4, 221.5, 220.3, 221.7]}}
{"part": "select", "device": "Apple M2 Max", "rows": 1, "keys": 32769, "mlx": "0.33.0", "capture": "m4-layer2-524288.npz", "pairs": 20, "median_us": {"stock": 309.55, "split": 214.15}, "peak_extra_bytes": {"stock": 164472, "split": 12300}, "exact": true, "trials_us": {"stock": [363.5, 310.0, 298.7, 308.6, 307.0, 307.8, 317.4, 310.9, 305.2, 311.5, 292.9, 299.5, 309.1, 316.2, 302.2, 312.8, 303.2, 327.4, 317.4, 311.4], "split": [248.8, 218.7, 206.2, 207.5, 213.5, 215.3, 222.8, 217.5, 210.5, 208.0, 210.5, 299.9, 214.6, 218.8, 232.1, 211.7, 210.9, 214.2, 213.3, 214.1]}}
{"part": "select", "device": "Apple M2 Max", "rows": 1, "keys": 32768, "mlx": "0.33.0", "capture": "m4-layer2-524288.npz", "pairs": 20, "median_us": {"stock": 303.1, "split": 216.55}, "peak_extra_bytes": {"stock": 39522, "split": 10252}, "exact": true, "trials_us": {"stock": [301.0, 297.7, 277.8, 316.3, 318.5, 292.8, 311.5, 348.0, 301.8, 302.0, 306.4, 310.3, 294.3, 297.0, 304.2, 300.4, 324.9, 299.5, 306.7, 309.5], "split": [223.3, 220.2, 242.5, 225.5, 225.4, 212.0, 214.9, 221.2, 210.5, 216.0, 214.6, 219.1, 224.3, 246.7, 214.7, 212.4, 214.6, 211.1, 217.1, 215.5]}}
~~~

</details>

<details>
<summary>Historical selectors</summary>

#### File short-old-a.jsonl

~~~jsonl
{"part": "select", "capture": "m4-layer2-262144.npz", "rows": 1, "keys": 131200, "device": "Apple M2 Max", "mlx": "0.33.0", "pairs": 40, "reverse": false, "reference": "pr28", "exact_ids": true, "median_ns": {"pr28": 356375.5, "packed": 347646.0}, "peak_extra_bytes": {"pr28": 51208, "packed": 34828}, "trials_ns": {"pr28": [501334, 837625, 834500, 504542, 501708, 627583, 517542, 890584, 850666, 521667, 505167, 554083, 508625, 509250, 598792, 371208, 826291, 339042, 329875, 320708, 323167, 309292, 366291, 335083, 322125, 348459, 364292, 368167, 342875, 321500, 320292, 325417, 336959, 334042, 340375, 339792, 331500, 317792, 301417, 315333], "packed": [802334, 797542, 809750, 792125, 477375, 480917, 862209, 816458, 803375, 822000, 492542, 489708, 501625, 496000, 364959, 361292, 338167, 330000, 325458, 329084, 329833, 322167, 383625, 323292, 318000, 362709, 357125, 367667, 307583, 310333, 299334, 300333, 326750, 315458, 328000, 326792, 334584, 326792, 297792, 299459]}}
{"part": "select", "capture": "m4-layer2-262144.npz", "rows": 2, "keys": 131200, "device": "Apple M2 Max", "mlx": "0.33.0", "pairs": 40, "reverse": false, "reference": "pr28", "exact_ids": true, "median_ns": {"pr28": 292750.5, "packed": 283229.5}, "peak_extra_bytes": {"pr28": 102408, "packed": 69644}, "trials_ns": {"pr28": [516125, 516209, 498083, 506041, 510958, 496375, 511625, 560583, 584500, 576375, 460709, 253417, 277791, 263667, 267125, 293542, 259625, 301625, 272459, 275500, 293084, 292417, 275708, 276292, 337667, 272666, 280458, 289792, 261959, 282333, 276208, 275625, 362542, 283167, 273833, 296958, 298916, 296041, 341541, 270709], "packed": [491875, 491708, 493041, 470041, 482958, 495083, 474750, 470166, 479708, 467000, 427583, 257125, 268209, 269125, 280291, 282334, 287209, 270417, 273375, 276916, 254750, 277500, 263625, 260875, 273541, 265334, 274375, 280875, 284125, 293125, 270875, 263250, 292709, 291584, 288542, 271000, 273291, 284917, 294833, 285667]}}
{"part": "select", "capture": "m4-layer2-262144.npz", "rows": 4, "keys": 131200, "device": "Apple M2 Max", "mlx": "0.33.0", "pairs": 40, "reverse": false, "reference": "pr28", "exact_ids": true, "median_ns": {"pr28": 397791.5, "packed": 401083.0}, "peak_extra_bytes": {"pr28": 204808, "packed": 139276}, "trials_ns": {"pr28": [506958, 512667, 502791, 517792, 499042, 504458, 507041, 480708, 507375, 512208, 507875, 572625, 507584, 513916, 495334, 530458, 601750, 497000, 503459, 515750, 305000, 253792, 264709, 288000, 268959, 276583, 291167, 284042, 288292, 308292, 269833, 294792, 283542, 314875, 283083, 288500, 282000, 274333, 276500, 285875], "packed": [488750, 484833, 484083, 551750, 480000, 471291, 491000, 475166, 470750, 486667, 486209, 471583, 480125, 488209, 483750, 473459, 485125, 466458, 574500, 493500, 275500, 256792, 276959, 274584, 276500, 274458, 254125, 335708, 257416, 263333, 291667, 253959, 285750, 253250, 279959, 273458, 264750, 254916, 277375, 287583]}}
{"part": "select", "capture": "m4-layer2-262144.npz", "rows": 8, "keys": 131200, "device": "Apple M2 Max", "mlx": "0.33.0", "pairs": 40, "reverse": false, "reference": "pr28", "exact_ids": true, "median_ns": {"pr28": 297958.5, "packed": 284916.5}, "peak_extra_bytes": {"pr28": 409608, "packed": 278540}, "trials_ns": {"pr28": [824125, 830209, 544250, 524459, 542292, 814292, 851542, 527667, 548041, 523417, 518958, 521916, 512625, 268125, 261084, 286458, 295208, 279084, 302917, 281375, 261125, 279208, 287000, 293917, 298459, 278709, 268667, 290084, 298375, 308167, 276292, 298583, 278750, 357667, 289250, 277292, 298750, 297542, 282875, 277625], "packed": [820583, 793833, 593291, 507042, 825625, 834167, 829584, 507792, 581708, 503292, 489209, 575625, 288292, 264917, 257625, 275500, 284125, 263666, 267333, 272375, 285542, 280667, 269000, 302041, 281500, 287416, 266125, 278042, 285208, 272125, 284542, 284625, 269208, 280000, 290500, 297083, 283542, 281084, 346042, 276500]}}
{"part": "select", "capture": "m4-layer2-262144.npz", "rows": 9, "keys": 131200, "device": "Apple M2 Max", "mlx": "0.33.0", "pairs": 40, "reverse": false, "reference": "pr45", "exact_ids": true, "median_ns": {"pr45": 341562.5, "packed": 296104.5}, "peak_extra_bytes": {"pr45": 545382, "packed": 180236}, "trials_ns": {"pr45": [397167, 435833, 433792, 401917, 395958, 398542, 395250, 407667, 397833, 407875, 388417, 369416, 376625, 325875, 328833, 334833, 342333, 326167, 333042, 339791, 325625, 350083, 332166, 343417, 336584, 343083, 340792, 329208, 340416, 350584, 331250, 346834, 355041, 329167, 329542, 339250, 333458, 327834, 322750, 324666], "packed": [405833, 347792, 390500, 356916, 352625, 324375, 311375, 323583, 315875, 335750, 336334, 320625, 286292, 274583, 283375, 288208, 288084, 291750, 291708, 290458, 305500, 309209, 289583, 310958, 282833, 293708, 293416, 290792, 296000, 277791, 291500, 343375, 296209, 284542, 301458, 302084, 343333, 269375, 272292, 278334]}}
{"part": "select", "capture": "m4-layer2-262144.npz", "rows": 16, "keys": 131200, "device": "Apple M2 Max", "mlx": "0.33.0", "pairs": 40, "reverse": false, "reference": "pr45", "exact_ids": true, "median_ns": {"pr45": 375042.0, "packed": 341083.5}, "peak_extra_bytes": {"pr45": 827494, "packed": 294924}, "trials_ns": {"pr45": [435459, 427625, 424000, 421541, 440167, 422334, 430625, 403375, 402083, 417417, 431167, 426375, 421833, 432708, 492791, 430625, 453458, 494208, 401417, 358541, 329250, 338167, 343458, 333584, 337542, 338167, 369875, 341209, 333583, 356416, 337208, 337042, 346875, 332041, 340333, 331708, 329791, 380209, 356375, 348458], "packed": [376500, 370083, 367958, 814958, 362958, 367458, 420375, 339959, 342208, 334166, 372542, 365334, 366375, 370375, 346875, 372167, 389875, 391750, 344833, 370458, 288208, 295833, 293334, 297333, 297333, 348125, 289625, 301750, 307625, 296292, 291209, 354292, 286167, 293500, 290792, 286958, 275375, 279750, 280500, 290125]}}
{"part": "select", "capture": "m4-layer2-393216-coherent16.npz", "rows": 1, "keys": 196693, "device": "Apple M2 Max", "mlx": "0.33.0", "pairs": 40, "reverse": false, "reference": "pr28", "exact_ids": true, "median_ns": {"pr28": 293042.0, "packed": 285416.5}, "peak_extra_bytes": {"pr28": 51208, "packed": 34828}, "trials_ns": {"pr28": [460167, 432708, 445500, 434209, 452250, 525084, 519709, 515791, 517417, 551208, 505625, 427208, 501041, 274667, 275792, 271292, 273000, 295167, 444667, 271542, 291334, 274958, 362958, 293875, 299666, 278292, 288875, 288250, 287584, 291041, 292209, 289541, 275041, 285250, 327750, 287667, 309125, 287875, 287750, 289500], "packed": [479875, 435667, 426000, 432583, 501291, 488958, 497917, 515333, 503916, 522375, 423083, 423709, 309750, 273000, 277542, 278709, 271500, 282959, 329208, 269625, 331750, 264459, 285083, 278375, 282917, 275709, 277375, 267375, 276625, 283584, 269167, 274875, 265125, 277709, 352375, 324667, 285750, 285959, 267167, 319042]}}
{"part": "select", "capture": "m4-layer2-393216-coherent16.npz", "rows": 2, "keys": 196693, "device": "Apple M2 Max", "mlx": "0.33.0", "pairs": 40, "reverse": false, "reference": "pr28", "exact_ids": true, "median_ns": {"pr28": 387417.0, "packed": 374688.0}, "peak_extra_bytes": {"pr28": 102412, "packed": 69644}, "trials_ns": {"pr28": [545625, 542000, 527292, 528125, 529959, 573291, 530375, 535916, 579583, 525916, 535792, 534917, 529708, 530708, 529625, 618125, 545667, 552000, 541458, 288750, 292166, 284041, 298708, 288417, 292542, 293500, 466167, 289542, 281917, 287625, 297791, 280083, 308667, 280250, 277833, 281541, 283500, 258333, 276834, 273458], "packed": [523708, 539250, 937166, 504792, 505458, 502458, 503500, 493333, 505041, 505292, 495708, 531292, 518375, 509125, 520083, 571625, 515333, 534916, 515708, 449834, 288292, 284916, 284125, 286375, 286208, 280917, 263916, 268875, 282333, 299542, 290500, 273459, 270750, 270500, 280125, 276959, 276625, 271542, 291041, 296792]}}
{"part": "select", "capture": "m4-layer2-393216-coherent16.npz", "rows": 4, "keys": 196693, "device": "Apple M2 Max", "mlx": "0.33.0", "pairs": 40, "reverse": false, "reference": "pr28", "exact_ids": true, "median_ns": {"pr28": 314250.0, "packed": 298021.5}, "peak_extra_bytes": {"pr28": 204808, "packed": 139276}, "trials_ns": {"pr28": [557000, 946625, 894958, 550417, 537542, 567250, 557333, 547458, 556292, 552709, 537667, 558875, 550458, 526791, 594209, 275375, 321042, 295417, 308459, 308333, 283166, 307375, 300750, 306291, 306750, 313542, 310250, 314417, 283209, 317000, 290458, 309291, 314083, 302250, 322458, 283792, 317042, 291416, 299167, 306334], "packed": [519666, 531458, 537917, 529042, 546792, 581916, 525125, 526417, 536208, 503625, 504958, 533834, 508708, 501834, 428916, 294834, 291375, 304250, 278667, 289041, 277542, 257875, 263958, 292000, 293208, 292792, 295625, 276292, 314125, 300334, 293666, 294125, 288000, 288417, 264000, 278250, 289458, 304834, 308875, 295709]}}
{"part": "select", "capture": "m4-layer2-393216-coherent16.npz", "rows": 8, "keys": 196693, "device": "Apple M2 Max", "mlx": "0.33.0", "pairs": 40, "reverse": false, "reference": "pr28", "exact_ids": true, "median_ns": {"pr28": 316500.5, "packed": 312791.5}, "peak_extra_bytes": {"pr28": 409608, "packed": 278540}, "trials_ns": {"pr28": [362125, 366792, 367125, 347500, 545500, 389625, 362833, 378959, 365375, 358500, 361416, 383333, 355084, 354041, 351750, 312209, 316417, 299042, 310833, 299375, 304583, 320667, 313000, 313500, 309459, 315416, 308542, 299791, 298667, 297917, 302166, 319084, 316584, 288708, 317000, 300333, 307916, 320333, 308000, 300083], "packed": [353208, 355667, 366084, 343750, 385958, 371666, 357166, 351208, 343917, 347667, 361667, 342333, 331584, 348834, 353708, 301917, 305167, 293042, 313708, 301416, 284958, 366250, 300917, 294791, 299750, 314959, 297625, 328709, 294375, 296500, 293291, 313625, 290959, 291292, 311958, 305416, 291792, 286709, 296625, 291541]}}
{"part": "select", "capture": "m4-layer2-393216-coherent16.npz", "rows": 9, "keys": 196693, "device": "Apple M2 Max", "mlx": "0.33.0", "pairs": 40, "reverse": false, "reference": "pr45", "exact_ids": true, "median_ns": {"pr45": 385041.5, "packed": 330896.0}, "peak_extra_bytes": {"pr45": 545350, "packed": 180236}, "trials_ns": {"pr45": [499958, 556041, 558083, 492208, 487667, 493250, 489042, 499917, 500333, 555583, 554083, 549125, 499917, 474625, 470292, 474834, 482750, 387875, 371333, 382208, 346250, 368708, 357125, 379666, 368417, 389458, 356916, 359083, 409875, 363417, 378125, 357500, 364875, 352167, 344417, 353709, 376750, 378583, 360000, 370375], "packed": [851209, 900125, 885750, 858791, 439875, 404917, 427792, 421958, 473750, 507083, 500125, 500208, 449500, 436042, 412708, 422666, 399584, 472458, 324541, 326000, 303125, 295334, 293417, 364708, 321334, 324250, 314458, 325167, 331292, 330500, 321375, 315375, 314542, 311125, 324208, 314125, 313250, 327417, 310916, 309958]}}
{"part": "select", "capture": "m4-layer2-393216-coherent16.npz", "rows": 16, "keys": 196693, "device": "Apple M2 Max", "mlx": "0.33.0", "pairs": 40, "reverse": false, "reference": "pr45", "exact_ids": true, "median_ns": {"pr45": 451916.0, "packed": 359000.5}, "peak_extra_bytes": {"pr45": 827490, "packed": 294924}, "trials_ns": {"pr45": [494042, 493375, 501625, 459333, 528125, 457083, 487209, 467625, 493834, 429042, 470459, 435708, 458792, 425750, 448042, 450708, 469833, 419500, 444875, 437000, 534667, 431583, 440125, 451041, 437000, 440875, 439292, 454875, 466875, 453083, 460042, 443959, 462875, 448208, 441833, 432875, 452791, 456709, 431083, 443958], "packed": [863875, 866291, 364208, 361458, 368542, 373708, 351375, 395083, 828666, 829791, 376208, 344875, 364500, 344291, 327500, 402917, 360542, 332334, 359417, 359417, 358542, 346750, 364459, 361041, 344708, 354416, 350416, 349000, 344750, 330750, 348458, 329625, 357375, 358584, 361583, 359959, 346417, 362542, 329750, 357084]}}
{"part": "select", "capture": "m4-layer2-393216.npz", "rows": 1, "keys": 196736, "device": "Apple M2 Max", "mlx": "0.33.0", "pairs": 40, "reverse": false, "reference": "pr28", "exact_ids": true, "median_ns": {"pr28": 331125.0, "packed": 322271.0}, "peak_extra_bytes": {"pr28": 51208, "packed": 34828}, "trials_ns": {"pr28": [883209, 579042, 876583, 548208, 577750, 603708, 588208, 578875, 575958, 584375, 586416, 584750, 595417, 591125, 579333, 323125, 332625, 346000, 333666, 329167, 330375, 321125, 330166, 326875, 314583, 322834, 311542, 312916, 349166, 318458, 319958, 311375, 328208, 315583, 308416, 309500, 331875, 305667, 309625, 316459], "packed": [901916, 574584, 860541, 543084, 554125, 556500, 556042, 543875, 553000, 550458, 583125, 556916, 553417, 551167, 525208, 302708, 319542, 311292, 317791, 314417, 328667, 309708, 300750, 313167, 315875, 296459, 376709, 311834, 295292, 325000, 329625, 307417, 264084, 277875, 289208, 285792, 326000, 308292, 297875, 294625]}}
{"part": "select", "capture": "m4-layer2-393216.npz", "rows": 2, "keys": 196736, "device": "Apple M2 Max", "mlx": "0.33.0", "pairs": 40, "reverse": false, "reference": "pr28", "exact_ids": true, "median_ns": {"pr28": 340604.0, "packed": 331645.5}, "peak_extra_bytes": {"pr28": 102408, "packed": 69644}, "trials_ns": {"pr28": [869042, 589209, 593125, 653708, 604834, 611083, 606333, 604625, 702708, 607625, 606584, 463958, 341000, 365417, 348125, 340250, 364958, 340958, 349000, 305209, 339666, 341375, 338583, 340167, 335125, 334375, 358916, 318125, 338708, 338208, 330625, 327958, 325292, 315083, 308208, 315250, 317834, 314458, 307958, 313584], "packed": [560333, 567167, 582709, 548625, 907167, 570875, 566833, 566875, 571750, 572958, 562583, 563083, 340042, 338375, 341791, 325334, 337666, 330708, 339042, 319417, 318625, 330459, 323875, 383833, 316750, 332583, 322666, 308458, 310458, 307250, 318625, 313459, 303542, 303625, 298834, 358500, 308750, 299709, 310792, 290500]}}
{"part": "select", "capture": "m4-layer2-393216.npz", "rows": 4, "keys": 196736, "device": "Apple M2 Max", "mlx": "0.33.0", "pairs": 40, "reverse": false, "reference": "pr28", "exact_ids": true, "median_ns": {"pr28": 330416.5, "packed": 310812.5}, "peak_extra_bytes": {"pr28": 204808, "packed": 139276}, "trials_ns": {"pr28": [654000, 599875, 567291, 324708, 344834, 310375, 319458, 307042, 306917, 302709, 311875, 342542, 342750, 324333, 388417, 307292, 315750, 329292, 333917, 336625, 331833, 331208, 328541, 338417, 338000, 328041, 405208, 318000, 332334, 312917, 337875, 327959, 337375, 335208, 329625, 322833, 335042, 326917, 404375, 310583], "packed": [566625, 579625, 323334, 309292, 293958, 297041, 300583, 282792, 322584, 294291, 329583, 323541, 334083, 316708, 305166, 286583, 309334, 305125, 308958, 311750, 312167, 320375, 422166, 304792, 312875, 319125, 316708, 301167, 309833, 309875, 319167, 305417, 407458, 321584, 352208, 274125, 316791, 302291, 304584, 299000]}}
{"part": "select", "capture": "m4-layer2-393216.npz", "rows": 8, "keys": 196736, "device": "Apple M2 Max", "mlx": "0.33.0", "pairs": 40, "reverse": false, "reference": "pr28", "exact_ids": true, "median_ns": {"pr28": 402292.0, "packed": 375000.0}, "peak_extra_bytes": {"pr28": 409608, "packed": 278540}, "trials_ns": {"pr28": [407041, 431834, 422750, 389167, 574666, 398292, 407333, 478625, 395625, 401792, 402792, 424042, 426667, 573000, 452208, 422209, 403917, 409083, 428791, 434750, 416375, 425750, 406042, 338292, 345291, 342250, 339750, 366541, 337375, 338458, 339166, 361000, 355500, 329458, 421167, 345292, 346541, 345584, 340291, 353500], "packed": [473417, 396500, 393791, 368875, 421042, 405084, 379583, 378333, 408667, 401958, 373875, 391916, 387541, 364125, 432250, 409458, 383500, 398667, 440541, 376125, 384417, 370958, 372500, 412666, 331875, 326417, 319208, 332500, 327916, 415875, 351750, 293291, 341417, 329375, 320167, 322875, 326458, 322750, 293375, 292750]}}
{"part": "select", "capture": "m4-layer2-393216.npz", "rows": 9, "keys": 196736, "device": "Apple M2 Max", "mlx": "0.33.0", "pairs": 40, "reverse": false, "reference": "pr45", "exact_ids": true, "median_ns": {"pr45": 469875.0, "packed": 369771.5}, "peak_extra_bytes": {"pr45": 528966, "packed": 180236}, "trials_ns": {"pr45": [687250, 553333, 640250, 540500, 511375, 442375, 529209, 431417, 512875, 451000, 523334, 452625, 515917, 458500, 534291, 461041, 522458, 446625, 617750, 450834, 549083, 449291, 518666, 428292, 518792, 452167, 464625, 467708, 464084, 422792, 493000, 473541, 448916, 434875, 520208, 437417, 610792, 465916, 472042, 448750], "packed": [503541, 533750, 482333, 461834, 362291, 374500, 352084, 361709, 352750, 464709, 368709, 368667, 436792, 394792, 368208, 388792, 361625, 407667, 356834, 394500, 352334, 371333, 361292, 384833, 363750, 365125, 374625, 357625, 357750, 359708, 333917, 492542, 365250, 370834, 318041, 393583, 376583, 397667, 363000, 387459]}}
{"part": "select", "capture": "m4-layer2-393216.npz", "rows": 16, "keys": 196736, "device": "Apple M2 Max", "mlx": "0.33.0", "pairs": 40, "reverse": false, "reference": "pr45", "exact_ids": true, "median_ns": {"pr45": 490604.5, "packed": 382500.0}, "peak_extra_bytes": {"pr45": 827490, "packed": 294924}, "trials_ns": {"pr45": [520458, 477292, 550292, 427958, 543208, 483917, 525583, 486958, 526333, 473792, 572959, 444167, 530458, 489791, 491166, 475958, 576000, 483083, 561209, 447208, 531375, 479542, 491125, 471250, 541958, 438292, 543500, 491875, 471083, 475208, 511541, 490084, 504250, 457541, 542709, 461917, 553000, 457875, 547834, 455250], "packed": [877417, 403542, 345417, 390916, 358167, 398625, 370834, 392833, 360625, 395875, 379167, 378792, 373792, 373917, 400042, 390167, 394291, 402625, 368542, 393917, 385833, 396500, 393750, 406541, 372958, 378500, 360875, 360042, 391083, 389291, 342792, 370459, 373333, 395083, 356000, 386583, 363458, 361959, 333167, 396875]}}
{"part": "select", "capture": "m4-layer2-524288.npz", "rows": 1, "keys": 262272, "device": "Apple M2 Max", "mlx": "0.33.0", "pairs": 40, "reverse": false, "reference": "pr28", "exact_ids": true, "median_ns": {"pr28": 333125.0, "packed": 325291.5}, "peak_extra_bytes": {"pr28": 51208, "packed": 34828}, "trials_ns": {"pr28": [947125, 633416, 618834, 497250, 470416, 905166, 927209, 661083, 731917, 626250, 613708, 328166, 341500, 314459, 337292, 345708, 329500, 348292, 342625, 337667, 333459, 332084, 344666, 332791, 327667, 318250, 336958, 310084, 319709, 313833, 323125, 315792, 317291, 317041, 314458, 318125, 310125, 321417, 316417, 318792], "packed": [890167, 912959, 597375, 580583, 457000, 917458, 926542, 596750, 578666, 657334, 650333, 386417, 324458, 326500, 330666, 326125, 326959, 347500, 319334, 321958, 320083, 310542, 384000, 308709, 316500, 309209, 308000, 302250, 351000, 308459, 304333, 299208, 303083, 300958, 298583, 344584, 301916, 300292, 315041, 305000]}}
{"part": "select", "capture": "m4-layer2-524288.npz", "rows": 2, "keys": 262272, "device": "Apple M2 Max", "mlx": "0.33.0", "pairs": 40, "reverse": false, "reference": "pr28", "exact_ids": true, "median_ns": {"pr28": 362895.5, "packed": 340479.0}, "peak_extra_bytes": {"pr28": 102408, "packed": 69644}, "trials_ns": {"pr28": [651417, 638583, 646208, 644459, 642084, 646334, 676791, 366416, 363208, 346167, 361125, 362583, 367167, 350209, 452709, 356292, 384958, 350666, 381833, 378834, 384167, 366625, 367708, 368375, 423958, 351459, 351500, 352250, 347916, 347500, 358583, 344167, 358667, 347958, 343792, 346375, 365000, 357875, 347833, 352666], "packed": [896208, 1013917, 891375, 891250, 602416, 602208, 591666, 621625, 349500, 316708, 324209, 338500, 352625, 335167, 344167, 341000, 349208, 343875, 345833, 339625, 344292, 344125, 336834, 329875, 351375, 347459, 326750, 326250, 336667, 321500, 331459, 327583, 337375, 324917, 318500, 351709, 333000, 330708, 324166, 339958]}}
{"part": "select", "capture": "m4-layer2-524288.npz", "rows": 4, "keys": 262272, "device": "Apple M2 Max", "mlx": "0.33.0", "pairs": 40, "reverse": false, "reference": "pr28", "exact_ids": true, "median_ns": {"pr28": 406083.5, "packed": 360145.5}, "peak_extra_bytes": {"pr28": 204808, "packed": 139276}, "trials_ns": {"pr28": [419958, 837917, 873666, 412417, 410042, 401167, 417708, 429500, 405500, 421875, 424833, 474833, 470917, 406667, 409541, 410167, 409291, 413334, 435792, 412666, 465917, 363417, 356791, 341916, 353417, 351292, 346333, 342666, 342750, 347334, 391625, 372791, 337458, 365375, 363292, 344791, 336083, 415833, 353375, 330667], "packed": [401958, 392292, 835667, 395917, 379250, 370041, 387541, 393084, 399167, 382375, 439333, 467333, 408292, 387542, 407125, 386250, 401709, 385583, 403625, 389917, 338709, 324375, 339083, 332625, 334334, 325542, 350250, 323292, 328500, 327542, 320417, 301750, 317708, 306292, 335042, 319958, 336500, 305708, 331000, 306667]}}
{"part": "select", "capture": "m4-layer2-524288.npz", "rows": 8, "keys": 262272, "device": "Apple M2 Max", "mlx": "0.33.0", "pairs": 40, "reverse": false, "reference": "pr28", "exact_ids": true, "median_ns": {"pr28": 372979.0, "packed": 352270.5}, "peak_extra_bytes": {"pr28": 409608, "packed": 278540}, "trials_ns": {"pr28": [698167, 705667, 712875, 695042, 722708, 725083, 716459, 703875, 701167, 374667, 387792, 399209, 384875, 365041, 468000, 363333, 368750, 364208, 349416, 371291, 368959, 378375, 377916, 350083, 350041, 354542, 358333, 370042, 388500, 365458, 365875, 381416, 370125, 367709, 365875, 366791, 366834, 361666, 374875, 383375], "packed": [664750, 653542, 650125, 641041, 917583, 649708, 664750, 657292, 724875, 352208, 352042, 345917, 385375, 342750, 364834, 347167, 347875, 349542, 356625, 384333, 344584, 358000, 355792, 323166, 352333, 341166, 335667, 384917, 361917, 362208, 339875, 342958, 348625, 336958, 358209, 345958, 344875, 350584, 341291, 340375]}}
{"part": "select", "capture": "m4-layer2-524288.npz", "rows": 9, "keys": 262272, "device": "Apple M2 Max", "mlx": "0.33.0", "pairs": 40, "reverse": false, "reference": "pr45", "exact_ids": true, "median_ns": {"pr45": 463687.0, "packed": 374312.5}, "peak_extra_bytes": {"pr45": 528966, "packed": 180236}, "trials_ns": {"pr45": [561083, 449917, 469666, 871667, 609083, 450292, 517834, 451292, 512458, 454958, 486750, 440000, 458250, 439167, 491916, 463916, 479083, 449875, 450667, 438041, 456583, 443334, 473083, 462958, 465917, 439291, 464083, 454625, 463458, 524958, 455292, 466083, 478709, 429417, 466375, 465334, 485916, 431375, 463167, 473500], "packed": [520792, 391458, 374208, 367125, 382459, 411750, 390875, 385208, 374417, 429958, 385208, 373209, 457708, 364625, 387666, 371750, 365416, 377792, 372625, 355958, 372792, 365125, 379958, 384334, 382958, 366000, 374500, 356000, 363041, 351834, 359250, 383791, 365833, 347000, 375209, 374833, 355792, 422625, 360500, 332750]}}
{"part": "select", "capture": "m4-layer2-524288.npz", "rows": 16, "keys": 262272, "device": "Apple M2 Max", "mlx": "0.33.0", "pairs": 40, "reverse": false, "reference": "pr45", "exact_ids": true, "median_ns": {"pr45": 492479.5, "packed": 390812.5}, "peak_extra_bytes": {"pr45": 827490, "packed": 294924}, "trials_ns": {"pr45": [955791, 823625, 779750, 497584, 539125, 870250, 524083, 502875, 519708, 514833, 497875, 483041, 504834, 482625, 490417, 486667, 502959, 503500, 494625, 457208, 485000, 470875, 541292, 488459, 496666, 494042, 490917, 502000, 467625, 462375, 480416, 487166, 482125, 456625, 511250, 449834, 464000, 480916, 475958, 452834], "packed": [846292, 853333, 650667, 538000, 407208, 397583, 399291, 396958, 411542, 418542, 383458, 387083, 396000, 392500, 404125, 384875, 376458, 406083, 376875, 370042, 383209, 371542, 394333, 376375, 389125, 375667, 395084, 372792, 372875, 377375, 449625, 406500, 361958, 429708, 380875, 361125, 520333, 376083, 377917, 370875]}}
~~~

#### File short-old-b.jsonl

~~~jsonl
{"part": "select", "capture": "m4-layer2-262144.npz", "rows": 1, "keys": 131200, "device": "Apple M2 Max", "mlx": "0.33.0", "pairs": 40, "reverse": true, "reference": "pr28", "exact_ids": true, "median_ns": {"packed": 307958.5, "pr28": 293646.0}, "peak_extra_bytes": {"packed": 34828, "pr28": 51212}, "trials_ns": {"packed": [609125, 491792, 809458, 782000, 842458, 478292, 501042, 488375, 790459, 470875, 792959, 461958, 470375, 498875, 477959, 495958, 490209, 262875, 274834, 289583, 285042, 286917, 282708, 273208, 326334, 289083, 277041, 265875, 280625, 267667, 335042, 284083, 278834, 265584, 270875, 286917, 273125, 380583, 282208, 281000], "pr28": [512250, 510500, 869875, 495083, 844667, 832292, 491542, 488083, 891333, 871917, 836084, 502959, 504125, 500584, 508792, 498958, 329250, 275083, 272041, 296583, 293625, 281167, 288333, 279958, 276750, 275334, 274167, 287584, 287667, 266417, 270167, 290666, 279083, 276042, 293667, 286042, 274916, 287916, 291875, 298834]}}
{"part": "select", "capture": "m4-layer2-262144.npz", "rows": 2, "keys": 131200, "device": "Apple M2 Max", "mlx": "0.33.0", "pairs": 40, "reverse": true, "reference": "pr28", "exact_ids": true, "median_ns": {"packed": 290312.5, "pr28": 296000.0}, "peak_extra_bytes": {"packed": 69644, "pr28": 102408}, "trials_ns": {"packed": [540000, 493250, 488417, 488583, 461375, 480541, 488584, 473459, 476750, 472125, 465833, 466959, 491500, 486750, 477584, 477917, 482292, 288292, 292333, 257333, 272750, 263292, 265292, 280709, 272459, 314416, 281333, 284708, 283125, 256500, 331417, 272042, 288292, 271000, 282833, 272959, 264542, 263333, 284833, 264208], "pr28": [486458, 495917, 513000, 510125, 534958, 499583, 523208, 496167, 500375, 503125, 499458, 501750, 511792, 514958, 513000, 510458, 317750, 274334, 295000, 279084, 272166, 271750, 298708, 253709, 279917, 276042, 293709, 278375, 278666, 291542, 278542, 281500, 283417, 269125, 277792, 297000, 327458, 281083, 262792, 272209]}}
{"part": "select", "capture": "m4-layer2-262144.npz", "rows": 4, "keys": 131200, "device": "Apple M2 Max", "mlx": "0.33.0", "pairs": 40, "reverse": true, "reference": "pr28", "exact_ids": true, "median_ns": {"packed": 281854.0, "pr28": 286333.5}, "peak_extra_bytes": {"packed": 139276, "pr28": 204808}, "trials_ns": {"packed": [485833, 467917, 487458, 489708, 476000, 471708, 477834, 472625, 482459, 497833, 292875, 284500, 282917, 277083, 264541, 265250, 265625, 284250, 296833, 277417, 284833, 278458, 286166, 274833, 271583, 281500, 273916, 270292, 271292, 257583, 272709, 283000, 272500, 286458, 281333, 282208, 278250, 280834, 260917, 272292], "pr28": [503500, 498375, 512834, 511417, 495708, 485625, 517209, 508416, 506542, 515125, 267417, 277000, 283708, 286167, 277166, 261750, 276041, 338709, 283875, 287333, 288167, 294417, 294917, 337042, 286500, 279083, 285792, 288959, 285333, 267166, 285500, 289125, 282875, 285875, 285917, 290167, 275875, 278875, 274167, 283250]}}
{"part": "select", "capture": "m4-layer2-262144.npz", "rows": 8, "keys": 131200, "device": "Apple M2 Max", "mlx": "0.33.0", "pairs": 40, "reverse": true, "reference": "pr28", "exact_ids": true, "median_ns": {"packed": 287146.0, "pr28": 296041.5}, "peak_extra_bytes": {"packed": 278540, "pr28": 409608}, "trials_ns": {"packed": [415709, 450292, 535208, 497875, 500750, 485458, 466791, 415000, 408792, 417709, 413584, 277667, 282458, 280625, 287000, 273042, 287125, 281000, 278792, 289416, 266833, 286292, 291166, 341709, 301917, 295625, 267542, 304333, 287167, 273416, 280542, 384125, 280583, 299541, 286292, 283750, 266917, 269750, 279125, 286958], "pr28": [435708, 431000, 527708, 527541, 528167, 550291, 525084, 526583, 441542, 448958, 417625, 281583, 297791, 295542, 297583, 292542, 279541, 279792, 281166, 293417, 307417, 305666, 285917, 302667, 283291, 276209, 296541, 292292, 287458, 300375, 295250, 272792, 281792, 282792, 290708, 300667, 273750, 325667, 292667, 293209]}}
{"part": "select", "capture": "m4-layer2-262144.npz", "rows": 9, "keys": 131200, "device": "Apple M2 Max", "mlx": "0.33.0", "pairs": 40, "reverse": true, "reference": "pr45", "exact_ids": true, "median_ns": {"packed": 293708.5, "pr45": 339041.5}, "peak_extra_bytes": {"packed": 180236, "pr45": 545382}, "trials_ns": {"packed": [864625, 550292, 532125, 536583, 539125, 299083, 297500, 300542, 298209, 287209, 286292, 278792, 289042, 299041, 275750, 297833, 279333, 291917, 290375, 306709, 297167, 294209, 290375, 291375, 288583, 285250, 298250, 302792, 276083, 293208, 307583, 271459, 268125, 291541, 308292, 248500, 285750, 278167, 296292, 295708], "pr45": [601083, 608167, 610458, 609625, 473000, 339500, 349458, 353833, 343875, 334916, 334291, 329959, 332291, 341083, 335167, 354416, 336791, 330708, 338583, 326709, 331417, 347208, 365334, 333667, 344834, 346583, 345541, 327791, 320625, 327375, 345750, 336083, 311000, 345000, 328750, 314334, 347875, 325084, 353250, 330500]}}
{"part": "select", "capture": "m4-layer2-262144.npz", "rows": 16, "keys": 131200, "device": "Apple M2 Max", "mlx": "0.33.0", "pairs": 40, "reverse": true, "reference": "pr45", "exact_ids": true, "median_ns": {"packed": 299333.0, "pr45": 341458.5}, "peak_extra_bytes": {"packed": 294924, "pr45": 827494}, "trials_ns": {"packed": [348750, 344541, 327041, 372083, 341708, 341167, 333708, 405500, 347083, 361125, 355750, 354958, 342834, 292250, 284250, 291208, 287000, 300500, 293958, 353917, 294792, 310333, 310000, 297584, 278417, 298166, 292583, 297791, 290209, 297500, 296792, 301666, 286625, 275833, 284042, 411792, 353375, 272666, 262000, 269292], "pr45": [417916, 413875, 532333, 426083, 385792, 390542, 398542, 378375, 388625, 397917, 383541, 419958, 444166, 333042, 341167, 338834, 339791, 341750, 337000, 336167, 340291, 348542, 344666, 338667, 342625, 333917, 326500, 337125, 344958, 329042, 455042, 329875, 322875, 322541, 321875, 414333, 323500, 323625, 310250, 305958]}}
{"part": "select", "capture": "m4-layer2-393216-coherent16.npz", "rows": 1, "keys": 196693, "device": "Apple M2 Max", "mlx": "0.33.0", "pairs": 40, "reverse": true, "reference": "pr28", "exact_ids": true, "median_ns": {"packed": 288791.5, "pr28": 295188.0}, "peak_extra_bytes": {"packed": 34828, "pr28": 51212}, "trials_ns": {"packed": [361875, 935000, 865750, 425791, 421292, 408542, 405625, 361833, 377625, 445458, 278833, 275500, 288083, 310459, 306250, 272500, 271625, 296167, 289500, 269292, 291916, 281291, 282666, 277208, 285750, 295083, 278500, 280541, 263959, 302125, 265916, 306291, 278875, 296833, 284083, 267166, 283000, 277917, 294042, 268666], "pr28": [500250, 373000, 876417, 884917, 412875, 462334, 362209, 398667, 380958, 366375, 281250, 282166, 312750, 292167, 291250, 290250, 294584, 307000, 306625, 280209, 302125, 298833, 296625, 291375, 291333, 303667, 276792, 279875, 284625, 282708, 285667, 291875, 282833, 295792, 291166, 297292, 324541, 280166, 288166, 289333]}}
{"part": "select", "capture": "m4-layer2-393216-coherent16.npz", "rows": 2, "keys": 196693, "device": "Apple M2 Max", "mlx": "0.33.0", "pairs": 40, "reverse": true, "reference": "pr28", "exact_ids": true, "median_ns": {"packed": 283354.0, "pr28": 295208.5}, "peak_extra_bytes": {"packed": 69644, "pr28": 102408}, "trials_ns": {"packed": [849084, 527875, 526833, 496500, 519917, 501958, 500833, 573042, 536583, 522709, 520958, 524042, 502042, 281750, 270333, 270750, 278292, 271334, 290292, 269750, 268750, 280459, 299250, 278375, 284167, 282541, 351458, 276958, 282083, 281250, 271333, 279834, 276708, 301333, 377583, 290917, 274167, 274250, 275291, 281792], "pr28": [546125, 542625, 529000, 541042, 538542, 529667, 526166, 537833, 535750, 553000, 550292, 542041, 569083, 354834, 273000, 277750, 282458, 275708, 354208, 279583, 288042, 289667, 274292, 279083, 306166, 294917, 289958, 278583, 278791, 281458, 284042, 287542, 295500, 286459, 299250, 298666, 286958, 285125, 294917, 308667]}}
{"part": "select", "capture": "m4-layer2-393216-coherent16.npz", "rows": 4, "keys": 196693, "device": "Apple M2 Max", "mlx": "0.33.0", "pairs": 40, "reverse": true, "reference": "pr28", "exact_ids": true, "median_ns": {"packed": 346770.5, "pr28": 494584.0}, "peak_extra_bytes": {"packed": 139276, "pr28": 204808}, "trials_ns": {"packed": [526209, 534250, 540500, 543000, 519000, 518375, 539666, 512833, 522208, 522584, 518791, 524166, 584834, 513375, 522458, 519958, 639459, 526666, 577667, 332833, 272625, 272917, 274000, 275875, 269084, 266333, 280917, 255542, 261416, 275708, 293042, 281834, 277084, 279709, 275625, 271042, 268750, 267125, 279750, 360708], "pr28": [549291, 672875, 572041, 542834, 556959, 560208, 549917, 549458, 553125, 565542, 569916, 568417, 553375, 546875, 556917, 545875, 549333, 552250, 543375, 554167, 278375, 265917, 234750, 283334, 279625, 269500, 273125, 276584, 278750, 446334, 300959, 310750, 348791, 282709, 285125, 273292, 271292, 274250, 291125, 271583]}}
{"part": "select", "capture": "m4-layer2-393216-coherent16.npz", "rows": 8, "keys": 196693, "device": "Apple M2 Max", "mlx": "0.33.0", "pairs": 40, "reverse": true, "reference": "pr28", "exact_ids": true, "median_ns": {"packed": 336792.0, "pr28": 331020.5}, "peak_extra_bytes": {"packed": 278540, "pr28": 409608}, "trials_ns": {"packed": [354084, 343250, 414291, 341459, 365292, 348209, 353542, 355334, 423500, 332125, 371917, 385166, 391375, 405792, 364041, 362458, 360500, 361500, 545542, 306958, 324500, 298667, 331750, 298083, 315416, 275458, 316958, 293542, 302708, 307083, 391375, 300875, 303125, 305917, 311500, 302292, 301084, 343583, 330333, 300875], "pr28": [354250, 381417, 339625, 374125, 350834, 365750, 356708, 364875, 396333, 503875, 349375, 380291, 368542, 375333, 363291, 380000, 361750, 381292, 307083, 319833, 308125, 325083, 303250, 332000, 320083, 350709, 323416, 322125, 316125, 322250, 318917, 330041, 305083, 326292, 300167, 322417, 326834, 319959, 289667, 325625]}}
{"part": "select", "capture": "m4-layer2-393216-coherent16.npz", "rows": 9, "keys": 196693, "device": "Apple M2 Max", "mlx": "0.33.0", "pairs": 40, "reverse": true, "reference": "pr45", "exact_ids": true, "median_ns": {"packed": 344604.0, "pr45": 432563.0}, "peak_extra_bytes": {"packed": 180236, "pr45": 545350}, "trials_ns": {"packed": [460709, 944833, 541875, 426833, 450042, 458375, 434083, 452833, 402292, 499625, 483375, 538917, 410125, 432166, 425708, 436167, 417500, 442584, 338417, 342583, 316500, 317333, 332916, 319209, 334209, 319083, 335333, 305375, 343958, 315167, 331708, 334416, 354625, 338167, 328458, 338458, 331875, 334375, 320375, 345250], "pr45": [894750, 865250, 511875, 534792, 491375, 497500, 502791, 486459, 574166, 556125, 578167, 540041, 465834, 461084, 496625, 465250, 500917, 476417, 392125, 375667, 365083, 396667, 375791, 400083, 370666, 415709, 378708, 396417, 433459, 431667, 377541, 392833, 372667, 360833, 382791, 345458, 399417, 363500, 386333, 440375]}}
{"part": "select", "capture": "m4-layer2-393216-coherent16.npz", "rows": 16, "keys": 196693, "device": "Apple M2 Max", "mlx": "0.33.0", "pairs": 40, "reverse": true, "reference": "pr45", "exact_ids": true, "median_ns": {"packed": 349708.0, "pr45": 403646.0}, "peak_extra_bytes": {"packed": 294924, "pr45": 843874}, "trials_ns": {"packed": [370583, 867750, 356708, 373833, 371458, 335500, 350791, 323000, 631708, 322625, 319833, 352084, 361166, 316958, 347250, 336834, 342792, 399125, 354875, 343250, 352459, 327958, 394000, 341750, 343458, 340833, 351000, 389750, 357833, 331708, 360250, 339042, 352292, 336417, 360375, 321416, 341959, 346333, 398500, 348625], "pr45": [397916, 882666, 378291, 413292, 373875, 408250, 386292, 412333, 396291, 393500, 981667, 433833, 351916, 355291, 372459, 404208, 392167, 414250, 366958, 399750, 405125, 419209, 395458, 419041, 377792, 415583, 408791, 437208, 381541, 419709, 379042, 409875, 380041, 465083, 416292, 456542, 428333, 388875, 403084, 396750]}}
{"part": "select", "capture": "m4-layer2-393216.npz", "rows": 1, "keys": 196736, "device": "Apple M2 Max", "mlx": "0.33.0", "pairs": 40, "reverse": true, "reference": "pr28", "exact_ids": true, "median_ns": {"packed": 294771.0, "pr28": 297520.5}, "peak_extra_bytes": {"packed": 34828, "pr28": 51212}, "trials_ns": {"packed": [516959, 508417, 513042, 858833, 515792, 571208, 527583, 534959, 524375, 310208, 287125, 294417, 285792, 275166, 297667, 297500, 290666, 282458, 288041, 285750, 297125, 327000, 281125, 294167, 296625, 290541, 277916, 295125, 295125, 366583, 293584, 308625, 277750, 294084, 300250, 288458, 275875, 294166, 284333, 293750], "pr28": [539084, 544416, 535125, 876416, 558208, 539167, 549583, 548458, 436709, 309292, 300625, 292834, 282042, 293584, 304583, 296709, 296667, 309875, 299792, 313416, 303875, 311375, 279708, 290291, 289250, 285750, 288917, 297958, 303000, 289333, 297083, 287042, 288750, 295500, 280958, 287708, 301375, 296125, 281417, 283125]}}
{"part": "select", "capture": "m4-layer2-393216.npz", "rows": 2, "keys": 196736, "device": "Apple M2 Max", "mlx": "0.33.0", "pairs": 40, "reverse": true, "reference": "pr28", "exact_ids": true, "median_ns": {"packed": 301000.5, "pr28": 307792.0}, "peak_extra_bytes": {"packed": 69644, "pr28": 102408}, "trials_ns": {"packed": [528500, 542917, 850542, 540958, 578458, 509500, 513209, 511208, 521250, 518666, 504041, 524125, 512125, 521917, 527667, 297292, 311416, 284625, 273625, 294166, 301417, 298208, 278917, 275083, 296500, 316042, 292084, 295083, 279875, 293333, 292542, 291666, 288584, 274750, 288084, 280334, 313292, 299542, 308125, 300584], "pr28": [893875, 545166, 912875, 536167, 549084, 543791, 595166, 531042, 532250, 523417, 534000, 536500, 543500, 553541, 545875, 515333, 308292, 295208, 294083, 282708, 303041, 306875, 287084, 286292, 289833, 300875, 304375, 307292, 295042, 295167, 297459, 300500, 299042, 295750, 304500, 289625, 309791, 310791, 308333, 307041]}}
{"part": "select", "capture": "m4-layer2-393216.npz", "rows": 4, "keys": 196736, "device": "Apple M2 Max", "mlx": "0.33.0", "pairs": 40, "reverse": true, "reference": "pr28", "exact_ids": true, "median_ns": {"packed": 296125.0, "pr28": 306437.0}, "peak_extra_bytes": {"packed": 139276, "pr28": 204808}, "trials_ns": {"packed": [531917, 859833, 533500, 527334, 528625, 528500, 531584, 534500, 545792, 296833, 290208, 297792, 290750, 277583, 286959, 301958, 303375, 288083, 286208, 303542, 294542, 283250, 334417, 295417, 297208, 283917, 277750, 284958, 311709, 298417, 289417, 290583, 282667, 292500, 278250, 312875, 290417, 275334, 291917, 297042], "pr28": [559167, 563792, 571541, 562125, 566792, 568291, 563125, 568875, 555459, 411500, 308667, 316958, 295000, 288625, 289167, 347916, 303375, 296083, 307416, 296000, 305458, 303250, 296292, 290833, 299083, 296542, 298916, 289542, 287542, 309750, 322708, 304375, 291500, 316709, 295959, 312833, 288291, 289334, 308833, 307667]}}
{"part": "select", "capture": "m4-layer2-393216.npz", "rows": 8, "keys": 196736, "device": "Apple M2 Max", "mlx": "0.33.0", "pairs": 40, "reverse": true, "reference": "pr28", "exact_ids": true, "median_ns": {"packed": 302063.0, "pr28": 319562.5}, "peak_extra_bytes": {"packed": 278540, "pr28": 409608}, "trials_ns": {"packed": [554000, 464750, 497041, 294500, 283459, 306041, 282250, 301292, 295084, 299583, 264208, 311875, 309958, 352000, 297291, 307208, 291042, 309625, 290959, 302583, 290625, 317875, 288500, 301959, 319167, 332000, 311875, 325916, 294625, 303875, 291167, 302167, 303750, 269708, 298125, 319041, 301042, 308042, 285291, 297875], "pr28": [498792, 481709, 433625, 327583, 318875, 298708, 324583, 301458, 293500, 341500, 331875, 312250, 310167, 326833, 337292, 309917, 305333, 300917, 319333, 313875, 320583, 457541, 336209, 290875, 332958, 301000, 319792, 296125, 321917, 298917, 320625, 316042, 306125, 322833, 304542, 322250, 331667, 328583, 313292, 296166]}}
{"part": "select", "capture": "m4-layer2-393216.npz", "rows": 9, "keys": 196736, "device": "Apple M2 Max", "mlx": "0.33.0", "pairs": 40, "reverse": true, "reference": "pr45", "exact_ids": true, "median_ns": {"packed": 330271.0, "pr45": 387729.0}, "peak_extra_bytes": {"packed": 180236, "pr45": 545350}, "trials_ns": {"packed": [419000, 392417, 407375, 388666, 384042, 342292, 319250, 339750, 308417, 345708, 309917, 350291, 350292, 343583, 318667, 330875, 313417, 329667, 320792, 323125, 326750, 333458, 313333, 336709, 328083, 327333, 314792, 324250, 324458, 334125, 352500, 326375, 353750, 349042, 347333, 329042, 326000, 315542, 331792, 328583], "pr45": [467833, 454459, 470750, 427959, 400000, 358667, 391458, 374042, 419750, 382458, 386375, 367333, 418291, 376625, 391625, 374500, 377125, 370166, 377750, 417542, 392250, 359125, 395792, 361625, 601958, 346834, 367708, 368334, 412833, 389083, 434167, 378792, 369584, 403250, 382042, 411458, 404750, 389458, 371375, 359917]}}
{"part": "select", "capture": "m4-layer2-393216.npz", "rows": 16, "keys": 196736, "device": "Apple M2 Max", "mlx": "0.33.0", "pairs": 40, "reverse": true, "reference": "pr45", "exact_ids": true, "median_ns": {"packed": 336625.5, "pr45": 397416.5}, "peak_extra_bytes": {"packed": 294924, "pr45": 843874}, "trials_ns": {"packed": [415375, 411958, 418917, 392834, 406083, 398792, 412375, 400416, 447000, 404291, 383625, 322917, 324459, 311250, 328583, 311750, 386333, 323708, 347125, 369500, 349250, 331875, 323750, 336709, 329916, 417166, 309042, 341417, 336542, 330542, 332750, 326500, 319875, 341959, 331458, 327167, 355459, 298209, 327459, 300833], "pr45": [469292, 470417, 456875, 490042, 454833, 484458, 445709, 536375, 446084, 489458, 422625, 404458, 383167, 401958, 371833, 380084, 382291, 423041, 388833, 376416, 391416, 379375, 409000, 382291, 406000, 373042, 408666, 362167, 386666, 390708, 399166, 367250, 365042, 410917, 376417, 402875, 364875, 393250, 384708, 395667]}}
{"part": "select", "capture": "m4-layer2-524288.npz", "rows": 1, "keys": 262272, "device": "Apple M2 Max", "mlx": "0.33.0", "pairs": 40, "reverse": true, "reference": "pr28", "exact_ids": true, "median_ns": {"packed": 328812.5, "pr28": 330000.0}, "peak_extra_bytes": {"packed": 34828, "pr28": 51212}, "trials_ns": {"packed": [830167, 918333, 502208, 470000, 481625, 496833, 459291, 843208, 835208, 308417, 336375, 307375, 327292, 398000, 339500, 339375, 317125, 314083, 334834, 329750, 353625, 310292, 319375, 305958, 338625, 300458, 323334, 327875, 287542, 340834, 302875, 311958, 276459, 317000, 313084, 331208, 309750, 311458, 296834, 344583], "pr28": [873709, 972250, 509500, 509000, 502375, 489583, 504125, 471375, 313209, 365625, 328333, 349458, 323709, 331125, 337709, 315542, 328750, 347667, 328875, 340125, 327542, 333541, 320750, 337375, 322000, 326959, 322667, 317125, 292000, 423041, 354125, 355666, 324625, 311417, 328875, 321209, 332375, 310500, 328583, 322625]}}
{"part": "select", "capture": "m4-layer2-524288.npz", "rows": 2, "keys": 262272, "device": "Apple M2 Max", "mlx": "0.33.0", "pairs": 40, "reverse": true, "reference": "pr28", "exact_ids": true, "median_ns": {"packed": 305104.5, "pr28": 311479.5}, "peak_extra_bytes": {"packed": 69644, "pr28": 102408}, "trials_ns": {"packed": [889416, 573417, 597875, 556375, 808333, 867458, 282500, 289208, 323709, 289041, 283709, 296166, 330417, 282250, 289625, 288833, 290666, 290208, 327917, 309541, 313959, 315208, 298958, 305500, 311875, 312750, 309292, 299958, 304166, 290250, 304709, 296625, 300166, 311000, 295125, 304375, 307250, 306250, 322041, 293708], "pr28": [607958, 601167, 594541, 654625, 315541, 917375, 284042, 290709, 295458, 383500, 311334, 293167, 299625, 296083, 340000, 295000, 301042, 290667, 314334, 313458, 390917, 319833, 301958, 326584, 300750, 319667, 301541, 313167, 303667, 304834, 308875, 308042, 307500, 303125, 311625, 343958, 324666, 319542, 307125, 317209]}}
{"part": "select", "capture": "m4-layer2-524288.npz", "rows": 4, "keys": 262272, "device": "Apple M2 Max", "mlx": "0.33.0", "pairs": 40, "reverse": true, "reference": "pr28", "exact_ids": true, "median_ns": {"packed": 331354.0, "pr28": 332229.0}, "peak_extra_bytes": {"packed": 139276, "pr28": 204808}, "trials_ns": {"packed": [611333, 921834, 897084, 583625, 934875, 569708, 625666, 564875, 607459, 295209, 300667, 318000, 318375, 316584, 294375, 333959, 294709, 325208, 416417, 330042, 295667, 340958, 311459, 331083, 300000, 299250, 390458, 318292, 331625, 345375, 316792, 350125, 347542, 335083, 329959, 303542, 333250, 346708, 321250, 319375], "pr28": [617000, 655333, 949333, 623167, 622833, 658833, 608708, 623125, 546083, 383292, 296125, 335084, 323417, 328958, 319833, 332541, 320875, 310833, 329541, 328125, 327000, 331083, 361208, 346208, 323167, 312583, 344875, 316709, 331917, 349417, 343250, 315709, 313166, 333458, 327333, 329209, 328500, 335125, 317875, 353167]}}
{"part": "select", "capture": "m4-layer2-524288.npz", "rows": 8, "keys": 262272, "device": "Apple M2 Max", "mlx": "0.33.0", "pairs": 40, "reverse": true, "reference": "pr28", "exact_ids": true, "median_ns": {"packed": 320542.0, "pr28": 328500.0}, "peak_extra_bytes": {"packed": 278540, "pr28": 409608}, "trials_ns": {"packed": [609250, 621583, 438500, 852666, 830375, 325959, 322834, 319875, 324500, 338084, 320584, 347834, 297542, 306875, 296791, 304958, 321625, 284917, 337125, 310875, 319084, 315166, 324041, 368875, 307458, 311125, 318167, 299417, 310334, 321834, 326792, 335625, 341542, 313417, 315292, 379041, 306209, 305958, 306792, 320500], "pr28": [651084, 645042, 345625, 341750, 858750, 379334, 323666, 308791, 323291, 333125, 334084, 316417, 315083, 324625, 333875, 328500, 320625, 309000, 328500, 329291, 353042, 337750, 337042, 332000, 334167, 331083, 319375, 320166, 326500, 386917, 317041, 319875, 345916, 318708, 310167, 328416, 313084, 322959, 325500, 336625]}}
{"part": "select", "capture": "m4-layer2-524288.npz", "rows": 9, "keys": 262272, "device": "Apple M2 Max", "mlx": "0.33.0", "pairs": 40, "reverse": true, "reference": "pr45", "exact_ids": true, "median_ns": {"packed": 372437.5, "pr45": 427750.0}, "peak_extra_bytes": {"packed": 180236, "pr45": 545350}, "trials_ns": {"packed": [431166, 435250, 428542, 441292, 425459, 449958, 438917, 381167, 389375, 373875, 353459, 371000, 347416, 406250, 349833, 374667, 354708, 390584, 362250, 373917, 364750, 367250, 351000, 419208, 362500, 353084, 378208, 351917, 352208, 389792, 349792, 379375, 394542, 360541, 368875, 379875, 348458, 348000, 366208, 360375], "pr45": [920583, 477292, 516666, 479625, 513250, 479625, 565667, 392375, 453208, 399459, 425875, 420458, 449083, 401417, 432375, 423125, 457417, 430542, 434250, 412833, 427791, 415625, 416875, 411583, 447500, 414959, 469291, 455708, 423167, 424042, 427709, 411125, 436334, 408791, 451250, 403250, 397625, 428833, 414292, 427292]}}
{"part": "select", "capture": "m4-layer2-524288.npz", "rows": 16, "keys": 262272, "device": "Apple M2 Max", "mlx": "0.33.0", "pairs": 40, "reverse": true, "reference": "pr45", "exact_ids": true, "median_ns": {"packed": 632208.0, "pr45": 755229.5}, "peak_extra_bytes": {"packed": 294924, "pr45": 827490}, "trials_ns": {"packed": [626833, 465208, 405750, 390916, 376042, 389625, 377417, 380083, 370375, 381000, 387041, 378792, 370916, 389958, 375333, 406250, 393000, 807167, 825625, 676667, 625334, 635083, 770792, 795083, 757792, 629333, 623417, 783000, 758584, 795833, 776875, 665084, 813958, 767375, 763625, 780541, 761375, 757250, 765208, 775125], "pr45": [752792, 553292, 524041, 870333, 477792, 497125, 463583, 478042, 558542, 502208, 471584, 518667, 471958, 531500, 498875, 542667, 699500, 1082625, 824292, 931416, 748208, 756834, 939083, 900750, 859709, 753625, 721042, 1021708, 880375, 1015875, 867500, 719333, 865916, 890167, 877125, 901834, 1120833, 960083, 873125, 931916]}}
~~~

</details>

<details>
<summary>Earlier cross-chip replay</summary>

#### File m2-cross-a.jsonl

~~~jsonl
{"capture": "m4-layer2-262144.npz", "rows": 1, "keys": 131200, "part": "select", "device": "Apple M2 Max", "mlx": "0.33.0", "pairs": 20, "reverse": false, "exact_ids": true, "median_ns": {"stock": 606958.0, "split": 458958.5}, "peak_extra_bytes": {"stock": 483020, "split": 34828}, "trials_ns": {"stock": [598292, 612708, 867417, 883917, 892583, 604291, 609625, 599250, 594250, 900667, 881792, 593250, 686334, 598083, 590125, 594709, 596208, 714667, 602167, 706333], "split": [485750, 475417, 579250, 797958, 790541, 890583, 450833, 447000, 830708, 807000, 453875, 449000, 463708, 452375, 453333, 457708, 451083, 447041, 447541, 460209]}}
{"capture": "m4-layer2-262144.npz", "rows": 1, "keys": 131200, "part": "indexer", "device": "Apple M2 Max", "mlx": "0.33.0", "pairs": 20, "reverse": false, "exact_ids": true, "median_ns": {"stock": 1415562.5, "split": 1272396.0}, "peak_extra_bytes": {"stock": 843480, "split": 395288}, "trials_ns": {"stock": [1435250, 1392541, 1419292, 1407667, 1452542, 1404250, 1406875, 1419000, 1478125, 1557333, 1146000, 1413292, 1410250, 1393083, 1521709, 1420459, 1082541, 1489083, 1417833, 1108875], "split": [1269750, 1284541, 1341416, 1288959, 1273250, 1269125, 1273750, 1369958, 1420709, 1279459, 1271542, 1308917, 1242708, 969084, 1269375, 1291916, 1145292, 1267709, 985667, 995500]}}
{"capture": "m4-layer2-262144.npz", "rows": 2, "keys": 131200, "part": "select", "device": "Apple M2 Max", "mlx": "0.33.0", "pairs": 20, "reverse": false, "exact_ids": true, "median_ns": {"stock": 610583.5, "split": 456833.5}, "peak_extra_bytes": {"stock": 931096, "split": 69644}, "trials_ns": {"stock": [610584, 675500, 811208, 626417, 622083, 615917, 610583, 609750, 623667, 661041, 606708, 600042, 598541, 599542, 598875, 713292, 619042, 607083, 600000, 602458], "split": [502209, 458375, 480042, 466500, 460166, 458125, 455291, 453375, 460791, 463959, 455500, 451917, 454000, 455542, 451166, 534791, 570917, 450209, 452083, 452667]}}
{"capture": "m4-layer2-262144.npz", "rows": 2, "keys": 131200, "exact_scores": true, "part": "indexer", "device": "Apple M2 Max", "mlx": "0.33.0", "pairs": 20, "reverse": false, "exact_ids": true, "median_ns": {"stock": 1599666.5, "split": 1389813.0, "short31": 1511583.0, "combined": 1349708.0, "short_q": 1448979.0, "short_q_split": 1202562.5}, "peak_extra_bytes": {"stock": 18855708, "split": 18027032, "short31": 2078508, "combined": 1233444, "short_q": 2177068, "short_q_split": 1299236}, "trials_ns": {"stock": [1832583, 1794833, 1781166, 1779417, 1748083, 1511583, 1687750, 1842667, 1888209, 1885875, 1830125, 1498208, 1491709, 1472750, 1266167, 1218584, 1233459, 1016833, 960417, 973917], "split": [1603916, 1591250, 1661000, 1611500, 1408459, 1633875, 1661375, 1335125, 1677292, 1671625, 1334625, 1771125, 1319458, 1371167, 1172500, 1026667, 1091125, 966542, 850125, 860959], "short31": [1708541, 1634375, 1690541, 1682583, 1710792, 1675792, 1725458, 1590500, 1416250, 1502875, 1520291, 1756166, 1350333, 1378792, 1135875, 1000250, 1086250, 962375, 870750, 882875], "combined": [1531833, 1503333, 1511667, 1506208, 1529000, 1531208, 1552959, 1552125, 1215292, 1227250, 1576875, 1441208, 1258208, 1168083, 1041875, 896416, 964708, 851708, 927083, 815542], "short_q": [1584334, 1563958, 1624667, 1589208, 1600667, 1577458, 1307209, 1638250, 1756292, 1601125, 1656792, 1312125, 1334000, 1108541, 1078083, 1087667, 974291, 940750, 926333, 917792], "short_q_split": [1553292, 1428958, 1441042, 1451333, 1447917, 1199375, 1254375, 1578542, 1474334, 1481917, 1205750, 1141958, 1060333, 950042, 945500, 943916, 821292, 820959, 815333, 831917]}}
{"capture": "m4-layer2-262144.npz", "rows": 4, "keys": 131200, "part": "select", "device": "Apple M2 Max", "mlx": "0.33.0", "pairs": 20, "reverse": false, "exact_ids": true, "median_ns": {"stock": 620375.0, "split": 460291.5}, "peak_extra_bytes": {"stock": 1715872, "split": 139276}, "trials_ns": {"stock": [634500, 619042, 902333, 565916, 667625, 612750, 625083, 621708, 618875, 615916, 612625, 617334, 625625, 626584, 623542, 626167, 617167, 725542, 589417, 358292], "split": [463250, 470500, 465625, 475542, 533958, 460166, 458375, 460417, 454125, 451375, 459542, 636333, 469791, 480125, 464875, 454458, 455000, 457833, 270417, 238667]}}
{"capture": "m4-layer2-262144.npz", "rows": 4, "keys": 131200, "exact_scores": true, "part": "indexer", "device": "Apple M2 Max", "mlx": "0.33.0", "pairs": 20, "reverse": false, "exact_ids": true, "median_ns": {"stock": 1094999.5, "split": 996417.0, "short31": 1028271.0, "combined": 936229.0, "short_q": 966688.0, "short_q_split": 872688.0}, "peak_extra_bytes": {"stock": 37548468, "split": 35988512, "short31": 4010440, "combined": 2434100, "short_q": 4142024, "short_q_split": 2565684}, "trials_ns": {"stock": [1114291, 1105583, 1143084, 1090292, 1094333, 1096333, 1092834, 1129375, 1111917, 1090125, 1096875, 1084250, 1094084, 1105750, 1103917, 1088333, 1095666, 1093167, 1073584, 1091167], "split": [997709, 998875, 994125, 990208, 995917, 998542, 996917, 1009500, 1017208, 992959, 994042, 980042, 991875, 1024625, 1043958, 995750, 1004750, 994625, 999916, 980917], "short31": [1026083, 1019875, 1032333, 1024459, 1029667, 1029042, 1009083, 1059416, 1031541, 1033166, 1024208, 1016834, 1019916, 1037250, 1043875, 1022750, 1027500, 1038334, 1018541, 1032791], "combined": [941833, 946959, 936125, 936333, 934000, 935375, 938583, 935584, 930875, 976167, 921125, 928541, 937583, 934708, 940958, 940000, 941583, 935709, 942625, 935125], "short_q": [971292, 961875, 967709, 964959, 962500, 969208, 968292, 951417, 970375, 976041, 965667, 956125, 969792, 1014708, 987708, 953958, 969667, 959041, 959625, 963458], "short_q_split": [875667, 972250, 865542, 873167, 867667, 879250, 873708, 868042, 863125, 870250, 870208, 867667, 872209, 866291, 885625, 874958, 873542, 865208, 890375, 874792]}}
{"capture": "m4-layer2-262144.npz", "rows": 8, "keys": 131200, "part": "select", "device": "Apple M2 Max", "mlx": "0.33.0", "pairs": 20, "reverse": false, "exact_ids": true, "median_ns": {"stock": 365417.0, "split": 276875.5}, "peak_extra_bytes": {"stock": 1102522, "split": 278540}, "trials_ns": {"stock": [637166, 666084, 629875, 643708, 642250, 632417, 646917, 634625, 643542, 363041, 345416, 354584, 347875, 342458, 366875, 356959, 361458, 353708, 363959, 351084], "split": [813541, 553917, 479417, 474500, 480000, 464834, 474292, 473834, 286917, 348458, 250375, 263541, 254292, 256042, 254917, 248209, 258708, 266292, 251084, 266834]}}
{"capture": "m4-layer2-262144.npz", "rows": 8, "keys": 131200, "exact_scores": true, "part": "indexer", "device": "Apple M2 Max", "mlx": "0.33.0", "pairs": 20, "reverse": false, "exact_ids": true, "median_ns": {"stock": 1685000.0, "split": 1599812.5, "short31": 1657791.5, "combined": 1586583.5, "short_q": 1533000.0, "short_q_split": 1452146.0}, "peak_extra_bytes": {"stock": 72489666, "split": 71665712, "short31": 5380838, "combined": 4556884, "short_q": 5644006, "short_q_split": 4820052}, "trials_ns": {"stock": [1662458, 1773917, 1782583, 1688583, 1662250, 1662333, 1765750, 1680084, 1657958, 1737292, 1662833, 1710958, 1661833, 1687417, 1736375, 1682583, 1678458, 1676500, 1719958, 1783917], "split": [1591334, 1757167, 1584916, 1689041, 1606333, 1577625, 1649583, 1574000, 1593292, 1675500, 1620208, 1613083, 1693458, 1565833, 1592416, 1672667, 1590875, 1583166, 1690125, 1589916], "short31": [1702291, 1642958, 1656625, 1647541, 1664542, 1665833, 1663416, 1654583, 1646875, 1661541, 1671000, 1651459, 1640750, 1652041, 1655709, 1658958, 1654250, 1687583, 1677875, 1677917], "combined": [1589625, 1582667, 1670167, 1583542, 1613458, 1614125, 1559666, 1570666, 1611416, 1575625, 1611167, 1611958, 1557875, 1561500, 1578167, 1608875, 1613709, 1622542, 1564833, 1568542], "short_q": [1538833, 1597916, 1512042, 1521209, 1544250, 1559125, 1512500, 1532792, 1533208, 1506042, 1516917, 1550708, 1529709, 1536250, 1547750, 1526417, 1515959, 1574459, 1497542, 1538875], "short_q_split": [1504417, 1420583, 1518708, 1462125, 1434958, 1428792, 1458041, 1506750, 1512292, 1441750, 1452000, 1482875, 1452292, 1476417, 1440000, 1446417, 1431125, 1437917, 1447125, 1529250]}}
{"capture": "m4-layer2-262144.npz", "rows": 9, "keys": 131200, "part": "select", "device": "Apple M2 Max", "mlx": "0.33.0", "pairs": 20, "reverse": false, "exact_ids": true, "median_ns": {"stock": 768125.5, "split": 268187.5}, "peak_extra_bytes": {"stock": 32772, "split": 180236}, "trials_ns": {"stock": [776792, 771042, 772541, 769250, 772792, 768042, 769042, 763000, 765500, 757000, 768209, 771042, 764333, 763375, 771708, 770667, 766583, 766917, 764042, 768000], "split": [242875, 267042, 268709, 264125, 268875, 270334, 280167, 264542, 267666, 263875, 274875, 277125, 344125, 232208, 327500, 267584, 275084, 266375, 268958, 267500]}}
{"capture": "m4-layer2-262144.npz", "rows": 9, "keys": 131200, "part": "indexer", "device": "Apple M2 Max", "mlx": "0.33.0", "pairs": 20, "reverse": false, "exact_ids": true, "median_ns": {"stock": 2372417.0, "split": 1890500.5}, "peak_extra_bytes": {"stock": 80349444, "split": 80496908}, "trials_ns": {"stock": [2363792, 2394750, 2491792, 2349916, 2370042, 2502291, 2391417, 2380250, 2376417, 2392041, 2372000, 2372709, 2369208, 2367916, 2509667, 2367542, 2370875, 2387708, 2369083, 2372125], "split": [1883625, 1889584, 1895541, 1891417, 2029333, 1991333, 1885459, 1986875, 1884875, 1892667, 1853959, 1866167, 1885750, 1900792, 1983375, 1882125, 1965417, 1884291, 1979250, 1887250]}}
{"capture": "m4-layer2-262144.npz", "rows": 16, "keys": 131200, "part": "select", "device": "Apple M2 Max", "mlx": "0.33.0", "pairs": 20, "reverse": false, "exact_ids": true, "median_ns": {"stock": 764541.5, "split": 278354.0}, "peak_extra_bytes": {"stock": 32772, "split": 294924}, "trials_ns": {"stock": [757250, 855792, 788292, 765084, 767375, 764416, 768666, 763500, 758833, 763208, 762708, 768334, 770041, 764667, 755375, 756083, 757167, 767791, 868334, 758000], "split": [276625, 272458, 298250, 267958, 273875, 282709, 275500, 275667, 292083, 272875, 300833, 270292, 276791, 279917, 280750, 286833, 283208, 287375, 289208, 273083]}}
{"capture": "m4-layer2-262144.npz", "rows": 16, "keys": 131200, "exact_scores": true, "part": "indexer", "device": "Apple M2 Max", "mlx": "0.33.0", "pairs": 20, "reverse": false, "exact_ids": true, "median_ns": {"stock": 3696729.5, "split": 3203062.0, "q54": 3152270.5, "q54_split": 2669541.5}, "peak_extra_bytes": {"stock": 137498624, "split": 143052812, "q54": 4769796, "q54_split": 5031948}, "trials_ns": {"stock": [3704084, 3776833, 3684333, 3695917, 3885458, 3674125, 3749750, 3694750, 3667833, 3707291, 3677375, 3684750, 3683916, 3681625, 3753333, 3711375, 3671875, 3697542, 3903541, 3767458], "split": [3278125, 3195875, 3201166, 3259292, 3291209, 3217375, 3181625, 3207667, 3181291, 3394875, 3206167, 3192083, 3196916, 3204958, 3211541, 3176834, 3184583, 3186542, 3272792, 3182916], "q54": [3163500, 3142042, 3164208, 3122708, 3151333, 3144291, 3155208, 3138333, 3158250, 3152833, 3151708, 3169416, 3164000, 3138334, 3268542, 3148458, 3160500, 3142209, 3148000, 3160292], "q54_split": [2664792, 2656541, 2669500, 2666125, 2656625, 2669959, 2726000, 2656042, 2667708, 2676334, 2666417, 2653833, 2664417, 2670334, 2669583, 2799291, 2681375, 2670458, 2677750, 2717000]}}
{"capture": "m4-layer2-393216.npz", "rows": 1, "keys": 196736, "part": "select", "device": "Apple M2 Max", "mlx": "0.33.0", "pairs": 20, "reverse": false, "exact_ids": true, "median_ns": {"stock": 449583.0, "split": 292021.0}, "peak_extra_bytes": {"stock": 671500, "split": 34828}, "trials_ns": {"stock": [470042, 497833, 466041, 452458, 457667, 844916, 846875, 452333, 446625, 581167, 442208, 430250, 442541, 440500, 446583, 429375, 457625, 433000, 446833, 432042], "split": [301042, 298750, 305000, 299416, 298958, 828750, 818417, 297208, 296000, 285041, 283750, 282334, 289875, 287167, 294167, 280459, 289208, 288542, 280667, 285416]}}
{"capture": "m4-layer2-393216.npz", "rows": 1, "keys": 196736, "part": "indexer", "device": "Apple M2 Max", "mlx": "0.33.0", "pairs": 20, "reverse": false, "exact_ids": true, "median_ns": {"stock": 844396.0, "split": 719208.5}, "peak_extra_bytes": {"stock": 1195800, "split": 557080}, "trials_ns": {"stock": [843167, 842958, 876333, 836292, 867959, 840250, 1022333, 841167, 841916, 844417, 857750, 853042, 869042, 842125, 857042, 853500, 859750, 833334, 844375, 830542], "split": [821792, 798709, 721542, 705750, 732833, 708875, 720167, 709458, 719125, 717625, 725709, 704125, 719417, 701958, 717958, 736500, 789125, 709750, 719292, 709292]}}
{"capture": "m4-layer2-393216.npz", "rows": 2, "keys": 196736, "part": "select", "device": "Apple M2 Max", "mlx": "0.33.0", "pairs": 20, "reverse": false, "exact_ids": true, "median_ns": {"stock": 557271.5, "split": 351666.5}, "peak_extra_bytes": {"stock": 1291640, "split": 69644}, "trials_ns": {"stock": [586709, 553209, 885458, 561334, 581500, 527583, 563875, 607833, 848667, 536291, 571791, 547083, 579542, 550125, 658583, 503458, 507750, 483625, 511000, 471166], "split": [341083, 364042, 768333, 794667, 350583, 358541, 380792, 398709, 353542, 353042, 367292, 352750, 350000, 348250, 301625, 311417, 296500, 291542, 289292, 304833]}}
{"capture": "m4-layer2-393216.npz", "rows": 2, "keys": 196736, "exact_scores": true, "part": "indexer", "device": "Apple M2 Max", "mlx": "0.33.0", "pairs": 20, "reverse": false, "exact_ids": true, "median_ns": {"stock": 1932854.0, "split": 1815520.5, "short31": 1078250.0, "combined": 917021.0, "short_q": 1038813.0, "short_q_split": 875667.0}, "peak_extra_bytes": {"stock": 25969176, "split": 24747198, "short31": 2963336, "combined": 499194, "short_q": 3029128, "short_q_split": 1807140}, "trials_ns": {"stock": [1937209, 1906542, 1894916, 1934125, 1922625, 1997292, 1938667, 2029500, 1973959, 1891583, 2018125, 1902375, 1909291, 1921917, 1941166, 2018292, 1916750, 1958125, 1908000, 1931583], "split": [1815625, 1759917, 1776667, 1816875, 1822583, 1797166, 1815416, 1776833, 1853375, 1743834, 1783083, 1865708, 1813333, 1808750, 1891250, 1819541, 1820417, 1850709, 1819583, 1779833], "short31": [1095292, 1055500, 1066292, 1068625, 1073375, 1059292, 1080333, 1059708, 1083541, 1141208, 1076167, 1066625, 1105000, 1107666, 1129750, 1063667, 1094000, 1095167, 1096291, 1058625], "combined": [916917, 912500, 924875, 902750, 938709, 908500, 910541, 937000, 910125, 1013500, 916500, 955000, 938792, 905167, 919041, 913708, 923583, 916834, 999334, 917125], "short_q": [1044250, 1026916, 1040375, 1034584, 1073791, 1042375, 1063666, 1061083, 1033209, 1031875, 1016791, 1035833, 1038334, 1039292, 1047667, 1041416, 1028083, 1032208, 1053833, 1017833], "short_q_split": [854209, 875250, 871500, 873084, 872333, 877750, 903167, 890292, 899375, 882500, 888750, 858666, 872875, 873583, 1003041, 876084, 868708, 873000, 891625, 877291]}}
{"capture": "m4-layer2-393216.npz", "rows": 4, "keys": 196736, "part": "select", "device": "Apple M2 Max", "mlx": "0.33.0", "pairs": 20, "reverse": false, "exact_ids": true, "median_ns": {"stock": 539520.5, "split": 329500.0}, "peak_extra_bytes": {"stock": 2501200, "split": 139276}, "trials_ns": {"stock": [1059750, 833125, 846042, 842125, 865375, 1009875, 860541, 546084, 533834, 514834, 541625, 508750, 510375, 507083, 530250, 499208, 608500, 519042, 537416, 510542], "split": [850875, 889834, 534792, 706709, 546959, 879708, 534291, 427083, 276291, 374208, 292375, 285542, 288542, 295416, 296000, 288625, 301500, 295250, 279958, 357500]}}
{"capture": "m4-layer2-393216.npz", "rows": 4, "keys": 196736, "exact_scores": true, "part": "indexer", "device": "Apple M2 Max", "mlx": "0.33.0", "pairs": 20, "reverse": false, "exact_ids": true, "median_ns": {"stock": 2976645.5, "split": 2838271.0, "short31": 1628646.0, "combined": 1413833.5, "short_q": 1516583.5, "short_q_split": 1321395.5}, "peak_extra_bytes": {"stock": 56141388, "split": 51379182, "short31": 5688936, "combined": 0, "short_q": 5959784, "short_q_split": 3327512}, "trials_ns": {"stock": [3213000, 3206625, 2987708, 2995250, 3016334, 3013708, 2980583, 2984209, 2957959, 2957625, 2943125, 2954458, 3007000, 2949792, 2940750, 2972708, 2990083, 2952292, 2960083, 2943833], "split": [2852791, 2891875, 2852708, 2862750, 2865167, 2855875, 2846167, 2811625, 2807125, 2803584, 2833583, 2843625, 2818875, 2802958, 2850000, 2795709, 2842959, 2781625, 2795417, 2803250], "short31": [1677250, 1638292, 1705458, 1627792, 1664333, 1627958, 1632333, 1604250, 1642209, 1597166, 2152792, 1596291, 1630375, 1596708, 1629334, 1582500, 1611916, 1593291, 1639625, 1594083], "combined": [1416042, 1424375, 1413625, 1448750, 1417584, 1433292, 1420792, 1395625, 1399458, 1403584, 1402042, 1414042, 1415833, 1404750, 1397542, 1405041, 1414208, 1401708, 1424916, 1410667], "short_q": [1515375, 1636250, 1516042, 1569083, 1517125, 1542333, 1503791, 1512542, 1508792, 1523666, 1518625, 1515750, 1563834, 1506750, 1520166, 1524750, 1500875, 1502000, 1502375, 1581333], "short_q_split": [1332875, 1311833, 1345500, 1527625, 1349292, 1360833, 1305708, 1327000, 1319459, 1320042, 1324792, 1315000, 1322666, 1310625, 1416584, 1325209, 1320125, 1306000, 1314208, 1316875]}}
{"capture": "m4-layer2-393216.npz", "rows": 8, "keys": 196736, "part": "select", "device": "Apple M2 Max", "mlx": "0.33.0", "pairs": 20, "reverse": false, "exact_ids": true, "median_ns": {"stock": 484250.0, "split": 310375.0}, "peak_extra_bytes": {"stock": 1102522, "split": 278540}, "trials_ns": {"stock": [832708, 832000, 844250, 476792, 495666, 467875, 486375, 481250, 479584, 483000, 500959, 479375, 485500, 463375, 491500, 475917, 505542, 471709, 485958, 462208], "split": [580792, 549000, 572791, 648375, 306708, 305041, 318416, 310875, 373958, 310459, 315458, 304541, 313084, 310250, 301041, 307083, 310291, 307125, 307417, 304583]}}
{"capture": "m4-layer2-393216.npz", "rows": 8, "keys": 196736, "exact_scores": true, "part": "indexer", "device": "Apple M2 Max", "mlx": "0.33.0", "pairs": 20, "reverse": false, "exact_ids": true, "median_ns": {"stock": 4996958.5, "split": 4911021.0, "short31": 2610000.0, "combined": 2423395.5, "short_q": 2399083.5, "short_q_split": 2241750.0}, "peak_extra_bytes": {"stock": 103877240, "split": 107317296, "short31": 7477986, "combined": 6141982, "short_q": 7741154, "short_q_split": 6917204}, "trials_ns": {"stock": [4977292, 4972833, 5040792, 4989083, 4949833, 4951917, 4996792, 4997125, 5047708, 5040833, 5024375, 4979458, 6056125, 5074792, 5163459, 4990750, 4995125, 5043083, 5109209, 4977625], "split": [4910167, 4871875, 5038500, 4836458, 4873916, 4863916, 5013750, 4899958, 5919083, 4911875, 4914125, 4942375, 4921875, 4875708, 4944500, 5007584, 4874500, 4905375, 4924833, 4897292], "short31": [2629041, 2575917, 2614833, 2572667, 2605792, 2585958, 2603083, 2612833, 2607167, 2581625, 2662958, 2567833, 2635542, 2577417, 2622333, 2626625, 2615083, 2565875, 2655208, 2622583], "combined": [2431500, 2423625, 2419000, 2410250, 2401500, 2421584, 2403875, 2422375, 2410334, 2420792, 2435584, 2424250, 2486625, 2430708, 2423166, 2444208, 2452125, 2479458, 2412375, 2432250], "short_q": [2375834, 2388792, 2646500, 2395166, 2602667, 2370792, 2401750, 2403250, 2392750, 2396417, 2394875, 2453417, 2410208, 2475667, 2464625, 2386042, 2473625, 2391875, 2413125, 2384208], "short_q_split": [2254750, 2244250, 2216500, 2212667, 2274750, 2198375, 2219208, 2216500, 2249708, 2245792, 2228375, 2219292, 2248500, 2246041, 2355916, 2239250, 2305167, 2204458, 2213000, 2255833]}}
{"capture": "m4-layer2-393216.npz", "rows": 9, "keys": 196736, "part": "select", "device": "Apple M2 Max", "mlx": "0.33.0", "pairs": 20, "reverse": false, "exact_ids": true, "median_ns": {"stock": 1092521.0, "split": 330875.0}, "peak_extra_bytes": {"stock": 32772, "split": 180236}, "trials_ns": {"stock": [1594875, 1478750, 1474666, 1487667, 1431875, 1093708, 1086917, 1081250, 1092041, 1082208, 1085541, 1076209, 1095500, 1086875, 1092292, 1107500, 1102917, 1092750, 1081292, 1063041], "split": [453084, 407667, 389833, 491542, 337333, 328167, 325500, 336209, 319250, 323042, 330917, 333250, 323625, 323042, 320000, 330833, 320667, 418792, 318041, 340417]}}
{"capture": "m4-layer2-393216.npz", "rows": 9, "keys": 196736, "part": "indexer", "device": "Apple M2 Max", "mlx": "0.33.0", "pairs": 20, "reverse": false, "exact_ids": true, "median_ns": {"stock": 6110354.0, "split": 5358229.5}, "peak_extra_bytes": {"stock": 120457476, "split": 120604940}, "trials_ns": {"stock": [6093750, 6067458, 6054125, 6069333, 6047875, 6126750, 6069334, 6093958, 6041417, 6062875, 6127209, 6364625, 6410416, 7555708, 7717125, 7225959, 7323083, 6538834, 6283834, 6089375], "split": [5364167, 5319167, 5287000, 5707667, 5352292, 5321084, 5298666, 5381334, 5309042, 5326875, 5304334, 5310334, 6732917, 6693958, 6635708, 6248417, 5980958, 5822292, 5310709, 5392084]}}
{"capture": "m4-layer2-393216.npz", "rows": 16, "keys": 196736, "part": "select", "device": "Apple M2 Max", "mlx": "0.33.0", "pairs": 20, "reverse": false, "exact_ids": true, "median_ns": {"stock": 1076875.0, "split": 336104.0}, "peak_extra_bytes": {"stock": 32772, "split": 294924}, "trials_ns": {"stock": [1739167, 1347750, 1393542, 1174834, 1570916, 1116000, 1071875, 1067584, 1070208, 1076708, 1070459, 1149417, 1077208, 1149292, 1076541, 1077042, 1069417, 1073875, 1068708, 1073459], "split": [366208, 376708, 367750, 375542, 805916, 340292, 335166, 326958, 334750, 330666, 337250, 336333, 324750, 345333, 334708, 335875, 357125, 330959, 326875, 329083]}}
{"capture": "m4-layer2-393216.npz", "rows": 16, "keys": 196736, "exact_scores": true, "part": "indexer", "device": "Apple M2 Max", "mlx": "0.33.0", "pairs": 20, "reverse": false, "exact_ids": true, "median_ns": {"stock": 6169000.0, "split": 5263812.5, "q54": 4675333.5, "q54_split": 3902500.0}, "peak_extra_bytes": {"stock": 214093828, "split": 214355980, "q54": 6866948, "q54_split": 7129100}, "trials_ns": {"stock": [5662167, 5703959, 6258458, 6029459, 6458458, 6125500, 6174500, 6325208, 5933458, 6387292, 6470334, 6127209, 6192417, 6138167, 6094500, 6279416, 6163500, 6382208, 6401583, 6125000], "split": [5165583, 4961834, 5906125, 5202667, 5802834, 5436834, 5268708, 5306708, 5102334, 5091208, 4949041, 5191709, 5219208, 5300250, 5397375, 5395417, 5376959, 4951625, 5258917, 5585125], "q54": [4642208, 4556750, 4657583, 4814125, 4806917, 4622208, 4715333, 4601166, 4690542, 4685292, 4805667, 4784417, 4689041, 4637709, 4697084, 4633333, 4644542, 4578709, 4696542, 4665375], "q54_split": [3829750, 3865333, 3848750, 3912167, 3929333, 3902458, 3846083, 3851500, 3945834, 3848083, 3902542, 3965167, 3987459, 3872083, 3918416, 3917083, 3859084, 3954958, 3889833, 3911083]}}
{"capture": "m4-layer2-524288.npz", "rows": 1, "keys": 262272, "part": "select", "device": "Apple M2 Max", "mlx": "0.33.0", "pairs": 20, "reverse": false, "exact_ids": true, "median_ns": {"stock": 452729.0, "split": 304312.5}, "peak_extra_bytes": {"stock": 269122, "split": 34828}, "trials_ns": {"stock": [453167, 435541, 443750, 484834, 443417, 453416, 457000, 981458, 474084, 456667, 452458, 441333, 450750, 431834, 441792, 426792, 453000, 529250, 455958, 451458], "split": [315958, 304125, 305833, 303625, 306334, 300875, 305667, 296208, 318333, 323416, 299708, 303791, 361959, 304834, 296000, 297542, 299500, 304500, 315125, 303666]}}
{"capture": "m4-layer2-524288.npz", "rows": 1, "keys": 262272, "part": "indexer", "device": "Apple M2 Max", "mlx": "0.33.0", "pairs": 20, "reverse": false, "exact_ids": true, "median_ns": {"stock": 1034729.0, "split": 878375.0}, "peak_extra_bytes": {"stock": 955214, "split": 722968}, "trials_ns": {"stock": [1051250, 1054334, 1031167, 1069250, 1083459, 1038291, 1063875, 1079375, 1065708, 1041541, 1057708, 981042, 1000792, 954000, 972791, 969875, 970209, 956875, 972625, 968708], "split": [930542, 927792, 927417, 877875, 926125, 928792, 878875, 884208, 921417, 922667, 892000, 872834, 854209, 825958, 861084, 842750, 851042, 838375, 867916, 851292]}}
{"capture": "m4-layer2-524288.npz", "rows": 2, "keys": 262272, "part": "select", "device": "Apple M2 Max", "mlx": "0.33.0", "pairs": 20, "reverse": false, "exact_ids": true, "median_ns": {"stock": 665979.5, "split": 477374.5}, "peak_extra_bytes": {"stock": 538058, "split": 69644}, "trials_ns": {"stock": [902542, 988167, 992875, 666792, 684708, 612875, 1100166, 807750, 687208, 714000, 682541, 665167, 595292, 451875, 465250, 459333, 491291, 469042, 463167, 460500], "split": [921250, 875583, 486375, 477333, 477459, 482584, 890958, 601875, 480334, 470917, 481583, 477416, 333458, 311917, 321750, 317834, 317167, 314125, 310500, 306625]}}
{"capture": "m4-layer2-524288.npz", "rows": 2, "keys": 262272, "exact_scores": true, "part": "indexer", "device": "Apple M2 Max", "mlx": "0.33.0", "pairs": 20, "reverse": false, "exact_ids": true, "median_ns": {"stock": 2274459.0, "split": 2196666.5, "short31": 1226187.5, "combined": 1103604.0, "short_q": 1165812.0, "short_q_split": 1046854.0}, "peak_extra_bytes": {"stock": 36288462, "split": 35577334, "short31": 2734042, "combined": 892418, "short_q": 2799834, "short_q_split": 2261796}, "trials_ns": {"stock": [2282209, 2309167, 2447125, 2283375, 2284084, 2316333, 2298792, 2267292, 2280209, 2355917, 2263167, 2268709, 2282125, 2244167, 2248000, 2245541, 2252542, 2254542, 2228375, 2252583], "split": [2280084, 2157959, 2348959, 2191625, 2213292, 2199875, 2225625, 2187458, 2213083, 2211917, 2201708, 2168541, 2211500, 2173333, 2185833, 2156666, 2193458, 2156292, 2279458, 2156792], "short31": [1245125, 1222625, 1286416, 1206416, 1231708, 1215417, 1229709, 1217625, 1229417, 1274375, 1240042, 1211000, 1224000, 1218000, 1235667, 1198417, 1228375, 1208417, 1254042, 1209167], "combined": [1099333, 1186834, 1155583, 1104792, 1130959, 1104708, 1124625, 1097250, 1118291, 1093208, 1121083, 1100667, 1120875, 1085000, 1102500, 1082333, 1100625, 1090708, 1113334, 1089041], "short_q": [1167250, 1163708, 1179541, 1186583, 1157084, 1175667, 1164958, 1157166, 1170417, 1165333, 1235250, 1164708, 1164542, 1174375, 1228708, 1153500, 1163708, 1166291, 1162375, 1199292], "short_q_split": [1055917, 1029084, 1070000, 1041209, 1076875, 1069250, 1049417, 1031542, 1054042, 1027417, 1063000, 1037542, 1047375, 1038667, 1051667, 1040458, 1049750, 1046333, 1045750, 1028625]}}
{"capture": "m4-layer2-524288.npz", "rows": 4, "keys": 262272, "part": "select", "device": "Apple M2 Max", "mlx": "0.33.0", "pairs": 20, "reverse": false, "exact_ids": true, "median_ns": {"stock": 486604.5, "split": 310396.0}, "peak_extra_bytes": {"stock": 1075930, "split": 139276}, "trials_ns": {"stock": [1089917, 864417, 856042, 481042, 479250, 877500, 498833, 530750, 486917, 482250, 475208, 474917, 490375, 486625, 482958, 483000, 486584, 475833, 510667, 476708], "split": [603500, 583291, 583208, 591250, 826458, 828625, 303334, 312250, 294500, 308542, 301000, 373083, 302250, 305708, 304875, 301125, 319500, 288375, 317625, 302917]}}
{"capture": "m4-layer2-524288.npz", "rows": 4, "keys": 262272, "exact_scores": true, "part": "indexer", "device": "Apple M2 Max", "mlx": "0.33.0", "pairs": 20, "reverse": false, "exact_ids": true, "median_ns": {"stock": 3678146.0, "split": 3590750.0, "short31": 1939041.0, "combined": 1777333.5, "short_q": 1798062.5, "short_q_split": 1632271.0}, "peak_extra_bytes": {"stock": 72140482, "split": 71138294, "short31": 5451506, "combined": 1522694, "short_q": 5583090, "short_q_split": 4376088}, "trials_ns": {"stock": [3669375, 3666167, 3663709, 3793000, 3695292, 4031667, 3723417, 3677209, 3679083, 3659334, 4115250, 3708042, 3657125, 3643083, 3675709, 3693375, 3698000, 3625875, 3672542, 3692167], "split": [3720417, 3558625, 3588708, 3593209, 3688709, 3593042, 3645583, 3582208, 3701000, 3575125, 4016041, 3566208, 3596416, 3599833, 3592792, 3555125, 3572375, 3557375, 3585041, 3582000], "short31": [1932250, 1921625, 1944833, 1907250, 1959833, 1950667, 1955708, 1910791, 2005625, 1920958, 1936666, 1909625, 1941042, 1914834, 1943042, 1920334, 1938541, 1990750, 1939541, 1962667], "combined": [1762625, 1757750, 1791041, 1757625, 1857666, 1755833, 1783917, 1834708, 1871875, 1758417, 1872916, 1770750, 1762417, 1754500, 1801000, 1784542, 1753916, 1826792, 1796834, 1763500], "short_q": [1803292, 1787917, 1785208, 1788584, 1815584, 1782875, 1840375, 1844209, 1794792, 1790250, 1803834, 1935166, 1800958, 1843459, 1771666, 1795167, 1808917, 1779291, 1792292, 1831334], "short_q_split": [1718041, 1618041, 1632000, 1617458, 1644458, 1645375, 1631958, 1623917, 1664042, 1633042, 1674584, 1640959, 1688958, 1632542, 1629416, 1608875, 1696000, 1618584, 1623583, 1610625]}}
{"capture": "m4-layer2-524288.npz", "rows": 8, "keys": 262272, "part": "select", "device": "Apple M2 Max", "mlx": "0.33.0", "pairs": 20, "reverse": false, "exact_ids": true, "median_ns": {"stock": 518292.0, "split": 335916.5}, "peak_extra_bytes": {"stock": 1102522, "split": 278540}, "trials_ns": {"stock": [1102000, 931125, 937000, 935458, 847208, 730708, 522791, 497250, 522750, 512542, 515875, 510583, 525833, 492834, 513875, 497500, 520709, 501458, 513250, 503166], "split": [725541, 643375, 635250, 636667, 505084, 514375, 328250, 335375, 336458, 331167, 344917, 337625, 323917, 315375, 341083, 326250, 323709, 329125, 327208, 318209]}}
{"capture": "m4-layer2-524288.npz", "rows": 8, "keys": 262272, "exact_scores": true, "part": "indexer", "device": "Apple M2 Max", "mlx": "0.33.0", "pairs": 20, "reverse": false, "exact_ids": true, "median_ns": {"stock": 5615874.5, "split": 5498208.5, "short31": 3280104.0, "combined": 3113750.5, "short_q": 3007729.0, "short_q_split": 2856771.0}, "peak_extra_bytes": {"stock": 138779282, "split": 137983986, "short31": 9575138, "combined": 3700754, "short_q": 9838306, "short_q_split": 9014356}, "trials_ns": {"stock": [5649667, 5600250, 5634208, 5636292, 5599167, 5934541, 5793791, 5535959, 5553917, 5656417, 5630209, 5627291, 5548208, 5538875, 5602667, 6022000, 5555208, 5915459, 5604458, 5554750], "split": [5830083, 5532250, 5481208, 5498292, 5500500, 5476500, 5452792, 5509833, 5527583, 5466334, 5464667, 5498125, 5453084, 5517042, 5519041, 5456667, 5475167, 5485292, 5897291, 5548750], "short31": [3312875, 3277125, 3295208, 3280375, 3319166, 3272958, 3289959, 3268459, 3404875, 3263291, 3273750, 3254417, 3281916, 3302000, 3299209, 3262875, 3324875, 3270875, 3279833, 3261958], "combined": [3109875, 3176500, 3105583, 3113459, 3127750, 3114042, 3098125, 3177417, 3151375, 3118375, 3121667, 3104416, 3117583, 3096291, 3075875, 3097833, 3116500, 3110500, 3097333, 3135833], "short_q": [3007917, 3021917, 3145292, 3000084, 2998917, 3012875, 3015792, 2994917, 3016250, 3036791, 3015208, 2985416, 2990125, 3005209, 3007500, 2977458, 3007541, 3061042, 3014291, 2991500], "short_q_split": [2856167, 2823000, 2879292, 2857375, 2861792, 2841209, 2916875, 2866959, 2864417, 2854041, 2872458, 2886542, 2855916, 2820167, 2822833, 2851625, 2867709, 2848792, 2838875, 2862875]}}
{"capture": "m4-layer2-524288.npz", "rows": 9, "keys": 262272, "part": "select", "device": "Apple M2 Max", "mlx": "0.33.0", "pairs": 20, "reverse": false, "exact_ids": true, "median_ns": {"stock": 1391979.5, "split": 354291.5}, "peak_extra_bytes": {"stock": 32772, "split": 180236}, "trials_ns": {"stock": [2276750, 1379334, 1384791, 1473417, 1383084, 1384375, 1390625, 1394667, 1442750, 1393334, 1438708, 1384584, 1385375, 1506125, 1388500, 1381000, 1386875, 1395167, 1393542, 1399708], "split": [483667, 497750, 348208, 364708, 352708, 350000, 350166, 352333, 362125, 358208, 353417, 352208, 354542, 354375, 358625, 345375, 349292, 390875, 354208, 358459]}}
{"capture": "m4-layer2-524288.npz", "rows": 9, "keys": 262272, "part": "indexer", "device": "Apple M2 Max", "mlx": "0.33.0", "pairs": 20, "reverse": false, "exact_ids": true, "median_ns": {"stock": 10332021.0, "split": 8521625.0}, "peak_extra_bytes": {"stock": 160565508, "split": 160712972}, "trials_ns": {"stock": [7346375, 7256708, 7709291, 7203083, 7703875, 11516166, 11213000, 10854333, 10797625, 9611291, 9973666, 10339042, 10246375, 10029208, 10325000, 10823625, 10968708, 10696500, 10687625, 10767000], "split": [6223084, 6114000, 6889667, 6289167, 6950333, 7910458, 9274334, 9247916, 8652292, 8055375, 8782625, 8576375, 8662291, 8229417, 8466875, 8215458, 8777709, 9867833, 8689334, 8908666]}}
{"capture": "m4-layer2-524288.npz", "rows": 16, "keys": 262272, "part": "select", "device": "Apple M2 Max", "mlx": "0.33.0", "pairs": 20, "reverse": false, "exact_ids": true, "median_ns": {"stock": 1447229.0, "split": 375791.5}, "peak_extra_bytes": {"stock": 32772, "split": 294924}, "trials_ns": {"stock": [1672583, 1627083, 1677042, 1675208, 1654708, 1537917, 1507541, 1449458, 1411000, 1445000, 1542000, 1434833, 1493209, 1430333, 1405583, 1379916, 1393292, 1386292, 1439834, 1380791], "split": [410958, 409791, 407916, 406375, 410500, 398333, 372917, 384041, 369666, 470667, 377417, 374166, 368042, 365875, 364458, 367500, 399209, 369625, 361083, 367292]}}
{"capture": "m4-layer2-524288.npz", "rows": 16, "keys": 262272, "exact_scores": true, "part": "indexer", "device": "Apple M2 Max", "mlx": "0.33.0", "pairs": 20, "reverse": false, "exact_ids": true, "median_ns": {"stock": 9078583.0, "split": 7596167.0, "q54": 6210250.0, "q54_split": 5084333.0}, "peak_extra_bytes": {"stock": 285396996, "split": 285659148, "q54": 8964100, "q54_split": 9226252}, "trials_ns": {"stock": [9054000, 8554917, 9099709, 8712875, 8709750, 9072333, 8953000, 8656333, 11007833, 8271333, 9084833, 8614375, 8669875, 9608500, 9587542, 9384542, 9383166, 9298750, 9559583, 9095375], "split": [7473000, 7137375, 7573792, 7618542, 7451292, 7558417, 7488292, 7459792, 7822333, 7556334, 6921792, 7739250, 7120167, 8940584, 8509125, 8517292, 8431834, 8376500, 8884416, 8358458], "q54": [6086125, 6150667, 6352208, 6116209, 6123375, 6214750, 6140750, 6130875, 6196750, 6072625, 6150958, 6303625, 6245125, 6268667, 6259208, 6205750, 6402959, 6298292, 6315417, 6242917], "q54_split": [4988209, 5003500, 5062292, 5087416, 4989417, 4980417, 5081250, 5040125, 5115333, 5014208, 5119042, 5047041, 4995709, 5168875, 5173250, 5141125, 5227000, 5172791, 5133542, 5088917]}}
{"capture": "m4-layer2-393216-coherent16.npz", "rows": 16, "keys": 196693, "part": "select", "device": "Apple M2 Max", "mlx": "0.33.0", "pairs": 20, "reverse": false, "exact_ids": true, "median_ns": {"stock": 1105541.5, "split": 349708.0}, "peak_extra_bytes": {"stock": 32772, "split": 294924}, "trials_ns": {"stock": [1616375, 1075000, 1084041, 1108041, 1098708, 1640250, 1119459, 1114792, 1094125, 1105959, 1111292, 1101208, 1104666, 1103541, 1104083, 1118500, 1105958, 1105125, 1148667, 1095333], "split": [831750, 345292, 345708, 338375, 357375, 823625, 351583, 418625, 344542, 351125, 350250, 813417, 354209, 342708, 354333, 349166, 344750, 347792, 344417, 334875]}}
{"capture": "m4-layer2-393216-coherent16.npz", "rows": 16, "keys": 196693, "exact_scores": true, "part": "indexer", "device": "Apple M2 Max", "mlx": "0.33.0", "pairs": 20, "reverse": false, "exact_ids": true, "median_ns": {"stock": 6212208.5, "split": 5371958.5, "q54": 4941145.5, "q54_split": 4147667.0}, "peak_extra_bytes": {"stock": 214059684, "split": 214321836, "q54": 13259428, "q54_split": 13521580}, "trials_ns": {"stock": [6478666, 6253333, 6587500, 5867500, 6209625, 5802417, 5746875, 5744333, 5802709, 6470834, 6461459, 5826208, 5768666, 6214792, 6449542, 6686500, 6534375, 6411167, 5732791, 5788042], "split": [6000667, 5524083, 5515291, 5381208, 5371250, 4915584, 5326667, 4957625, 5372667, 5659875, 5313583, 4971625, 5395208, 4981667, 5495000, 5908125, 5642541, 5211167, 4938875, 4928167], "q54": [5420667, 5011250, 5024417, 4960750, 4899167, 4974083, 4911291, 4860125, 4877750, 5081167, 4898917, 4891542, 4871500, 4921541, 4977708, 5067417, 5197000, 5114250, 4904334, 4846792], "q54_split": [4330792, 4198375, 4151042, 4174833, 4118750, 4076417, 4151083, 4119750, 4116500, 4222375, 4144292, 4139375, 4080750, 4115333, 4265041, 4241750, 4234583, 4255167, 4124833, 4105417]}}
{"capture": "m4-layer2-262144.npz", "rows": 1, "keys": 131200, "drop": 0, "part": "gather", "exact_scores": true, "device": "Apple M2 Max", "mlx": "0.33.0", "pairs": 20, "reverse": false, "exact_ids": true, "median_ns": {"stock": 505937.5, "gather44": 589229.0}, "peak_extra_bytes": {"stock": 36876, "gather44": 36876}, "trials_ns": {"stock": [506042, 425875, 525917, 948083, 933750, 522042, 497833, 434917, 432916, 438750, 986083, 539583, 514500, 505833, 515208, 510083, 502750, 340750, 342000, 364125], "gather44": [536833, 532209, 549125, 537500, 684750, 640209, 627708, 642917, 541833, 543292, 696167, 670750, 683208, 676916, 642042, 632208, 542917, 418666, 425709, 550750]}}
{"capture": "m4-layer2-262144.npz", "rows": 4, "keys": 131200, "drop": 0, "part": "gather", "exact_scores": true, "device": "Apple M2 Max", "mlx": "0.33.0", "pairs": 20, "reverse": false, "exact_ids": true, "median_ns": {"stock": 416583.0, "gather44": 729625.0}, "peak_extra_bytes": {"stock": 147480, "gather44": 147480}, "trials_ns": {"stock": [414458, 496958, 428583, 410750, 419375, 406459, 386875, 417375, 432750, 420666, 414167, 429667, 415333, 415791, 413708, 430708, 415167, 408875, 493459, 467500], "gather44": [737625, 702666, 739375, 709917, 717083, 717792, 718625, 733916, 732875, 744250, 729750, 729500, 809416, 741125, 761458, 720458, 716250, 715375, 726083, 733750]}}
{"capture": "m4-layer2-262144.npz", "rows": 8, "keys": 131200, "drop": 0, "part": "gather", "exact_scores": true, "device": "Apple M2 Max", "mlx": "0.33.0", "pairs": 20, "reverse": false, "exact_ids": true, "median_ns": {"stock": 560437.0, "gather44": 1125666.5}, "peak_extra_bytes": {"stock": 294952, "gather44": 294952}, "trials_ns": {"stock": [1001167, 646875, 551917, 551708, 549042, 572042, 575583, 574292, 557333, 623708, 555750, 563541, 545458, 550583, 566375, 628375, 553708, 554333, 616792, 553125], "gather44": [1499458, 1141750, 1137416, 1125125, 1115584, 1123500, 1151083, 1120459, 1100250, 1116792, 1141792, 1124167, 1143542, 1120542, 1141083, 1113833, 1132167, 1083458, 1175250, 1126208]}}
{"capture": "m4-layer2-262144.npz", "rows": 1, "keys": 131199, "drop": 1, "part": "gather", "exact_scores": true, "device": "Apple M2 Max", "mlx": "0.33.0", "pairs": 20, "reverse": false, "exact_ids": true, "median_ns": {"stock": 346375.0, "gather44": 408000.0}, "peak_extra_bytes": {"stock": 36876, "gather44": 36876}, "trials_ns": {"stock": [525458, 523083, 530208, 535584, 483458, 439875, 509209, 344084, 343791, 338125, 344166, 333458, 352083, 339375, 348042, 344708, 360500, 336417, 340792, 343458], "gather44": [644916, 642875, 623667, 649209, 585458, 529375, 437542, 429625, 395750, 400750, 404375, 409000, 377208, 393708, 394958, 400917, 418541, 397125, 407000, 405917]}}
{"capture": "m4-layer2-262144.npz", "rows": 4, "keys": 131199, "drop": 1, "part": "gather", "exact_scores": true, "device": "Apple M2 Max", "mlx": "0.33.0", "pairs": 20, "reverse": false, "exact_ids": true, "median_ns": {"stock": 492145.5, "gather44": 731541.5}, "peak_extra_bytes": {"stock": 147480, "gather44": 147480}, "trials_ns": {"stock": [1033334, 491000, 491458, 491416, 612750, 485334, 996250, 493208, 492833, 480125, 488458, 480834, 538708, 494250, 497209, 485209, 473292, 491000, 493333, 503125], "gather44": [823584, 741583, 738375, 721208, 841292, 734500, 815208, 748750, 734375, 712042, 735458, 714542, 715667, 783125, 715875, 715833, 725792, 717584, 718167, 728708]}}
{"capture": "m4-layer2-262144.npz", "rows": 8, "keys": 131199, "drop": 1, "part": "gather", "exact_scores": true, "device": "Apple M2 Max", "mlx": "0.33.0", "pairs": 20, "reverse": false, "exact_ids": true, "median_ns": {"stock": 680250.0, "gather44": 1138042.0}, "peak_extra_bytes": {"stock": 294952, "gather44": 294952}, "trials_ns": {"stock": [939708, 692042, 675166, 677875, 673209, 679250, 672917, 681625, 689417, 683875, 680500, 674917, 680000, 708875, 671500, 670917, 680541, 679125, 683500, 694292], "gather44": [1276541, 1547584, 1131292, 1126875, 1233167, 1117292, 1204417, 1155125, 1217208, 1110458, 1122334, 1129417, 1191041, 1124958, 1193250, 1133209, 1120833, 1142875, 1195667, 1097875]}}
{"capture": "m4-layer2-262144.npz", "rows": 1, "keys": 131193, "drop": 7, "part": "gather", "exact_scores": true, "device": "Apple M2 Max", "mlx": "0.33.0", "pairs": 20, "reverse": false, "exact_ids": true, "median_ns": {"stock": 339979.0, "gather44": 405917.0}, "peak_extra_bytes": {"stock": 36876, "gather44": 36876}, "trials_ns": {"stock": [394000, 407708, 402792, 348042, 340333, 326250, 333250, 342750, 337416, 381125, 366125, 333833, 336625, 348958, 335958, 338459, 337250, 331875, 339625, 345875], "gather44": [519958, 475125, 472375, 899625, 420500, 410416, 407250, 398166, 404250, 403208, 405250, 399375, 479292, 410375, 404167, 397166, 398083, 406584, 403958, 394209]}}
{"capture": "m4-layer2-262144.npz", "rows": 4, "keys": 131193, "drop": 7, "part": "gather", "exact_scores": true, "device": "Apple M2 Max", "mlx": "0.33.0", "pairs": 20, "reverse": false, "exact_ids": true, "median_ns": {"stock": 487854.0, "gather44": 728583.5}, "peak_extra_bytes": {"stock": 147480, "gather44": 147480}, "trials_ns": {"stock": [725917, 702875, 492000, 483542, 485334, 493083, 465917, 483000, 491709, 487708, 490667, 500583, 481708, 499333, 482833, 499125, 485917, 488000, 486792, 482667], "gather44": [1149833, 1071333, 754458, 728041, 716500, 724959, 706833, 708750, 770875, 723875, 713625, 740834, 766750, 707000, 728833, 748000, 708292, 731792, 728334, 736583]}}
{"capture": "m4-layer2-262144.npz", "rows": 8, "keys": 131193, "drop": 7, "part": "gather", "exact_scores": true, "device": "Apple M2 Max", "mlx": "0.33.0", "pairs": 20, "reverse": false, "exact_ids": true, "median_ns": {"stock": 679625.0, "gather44": 1149708.0}, "peak_extra_bytes": {"stock": 294952, "gather44": 294952}, "trials_ns": {"stock": [669958, 707458, 656458, 685000, 649791, 674292, 705167, 694834, 658208, 679041, 671750, 676583, 720625, 681250, 680209, 676750, 668750, 680291, 683958, 700292], "gather44": [1200417, 1121750, 1207916, 1182375, 1149458, 1118458, 1184750, 1128500, 1206708, 1136125, 1194208, 1112041, 1204542, 1128500, 1216542, 1126458, 1120084, 1131709, 1218167, 1149958]}}
~~~

#### File m2-cross-b.jsonl

~~~jsonl
{"capture": "m4-layer2-262144.npz", "rows": 1, "keys": 131200, "part": "select", "device": "Apple M2 Max", "mlx": "0.33.0", "pairs": 20, "reverse": true, "exact_ids": true, "median_ns": {"split": 455729.0, "stock": 600958.5}, "peak_extra_bytes": {"split": 34828, "stock": 483020}, "trials_ns": {"split": [483250, 802084, 834958, 455708, 454625, 455750, 447792, 823000, 802917, 459292, 422417, 448542, 470250, 450958, 466542, 811458, 247375, 248458, 291041, 250417], "stock": [656791, 651458, 845583, 760417, 600625, 607833, 592417, 674042, 605875, 614125, 593875, 595958, 601292, 585291, 600625, 608875, 353958, 350208, 350041, 363000]}}
{"capture": "m4-layer2-262144.npz", "rows": 1, "keys": 131200, "part": "indexer", "device": "Apple M2 Max", "mlx": "0.33.0", "pairs": 20, "reverse": true, "exact_ids": true, "median_ns": {"split": 535729.0, "stock": 616291.5}, "peak_extra_bytes": {"split": 395288, "stock": 843480}, "trials_ns": {"split": [533250, 537250, 525750, 536584, 523209, 522875, 543833, 550791, 531750, 527916, 534875, 577083, 532875, 532625, 584958, 589125, 546125, 615333, 536583, 527667], "stock": [620583, 616333, 630084, 601333, 634084, 617542, 611709, 610792, 722458, 627750, 619875, 604791, 603166, 619541, 616250, 612333, 617500, 594292, 607375, 590584]}}
{"capture": "m4-layer2-262144.npz", "rows": 2, "keys": 131200, "part": "select", "device": "Apple M2 Max", "mlx": "0.33.0", "pairs": 20, "reverse": true, "exact_ids": true, "median_ns": {"split": 453771.0, "stock": 611062.5}, "peak_extra_bytes": {"split": 69644, "stock": 931096}, "trials_ns": {"split": [454541, 584084, 456625, 456000, 455625, 465916, 460209, 448875, 441334, 458250, 454125, 453417, 524375, 452167, 451208, 449834, 447458, 450583, 440625, 273834], "stock": [601209, 581750, 609042, 609791, 612417, 617291, 660041, 604792, 598833, 700500, 608000, 612000, 612792, 608375, 610125, 614042, 660042, 609042, 668000, 616458]}}
{"capture": "m4-layer2-262144.npz", "rows": 2, "keys": 131200, "exact_scores": true, "part": "indexer", "device": "Apple M2 Max", "mlx": "0.33.0", "pairs": 20, "reverse": true, "exact_ids": true, "median_ns": {"short_q_split": 598000.0, "short_q": 686353.5, "combined": 622604.0, "short31": 709500.0, "split": 697104.0, "stock": 795562.5}, "peak_extra_bytes": {"short_q_split": 1299236, "short_q": 2177068, "combined": 1233444, "short31": 2078508, "split": 18027032, "stock": 18855708}, "trials_ns": {"short_q_split": [597542, 596416, 594458, 597500, 598625, 592417, 595375, 600875, 598458, 591792, 646958, 599000, 634208, 590209, 683250, 588833, 673208, 599000, 592208, 602042], "short_q": [670458, 703458, 688625, 680292, 669708, 701750, 678375, 686666, 685333, 681334, 684833, 691625, 700375, 686041, 696875, 687625, 667250, 696542, 691041, 684750], "combined": [626750, 620791, 626333, 627333, 655792, 620209, 648542, 630458, 625208, 616959, 614625, 618417, 627042, 617083, 624000, 616042, 617166, 621208, 610833, 625417], "short31": [705000, 702834, 702708, 717500, 711542, 701750, 718125, 707459, 719833, 715416, 717833, 714500, 698500, 714250, 707958, 699125, 702833, 711042, 718708, 704167], "split": [714750, 703041, 755042, 697125, 692958, 697500, 715500, 696167, 693041, 699250, 685208, 701542, 758458, 692416, 778334, 697083, 689041, 693166, 695958, 693666], "stock": [780166, 868125, 796500, 795000, 790709, 798000, 778959, 799709, 864083, 803541, 799958, 794542, 815500, 781333, 804167, 796125, 773667, 788834, 783917, 791334]}}
{"capture": "m4-layer2-262144.npz", "rows": 4, "keys": 131200, "part": "select", "device": "Apple M2 Max", "mlx": "0.33.0", "pairs": 20, "reverse": true, "exact_ids": true, "median_ns": {"split": 454791.5, "stock": 619708.5}, "peak_extra_bytes": {"split": 139276, "stock": 1715872}, "trials_ns": {"split": [458042, 454958, 458875, 460458, 506542, 455875, 455667, 453000, 454084, 449125, 454625, 462167, 461083, 464834, 410084, 254500, 249167, 247041, 245500, 249416], "stock": [622834, 627917, 615792, 618791, 620333, 619750, 619667, 627583, 623500, 633583, 695708, 598417, 621750, 624084, 357833, 357542, 357750, 355458, 351958, 366500]}}
{"capture": "m4-layer2-262144.npz", "rows": 4, "keys": 131200, "exact_scores": true, "part": "indexer", "device": "Apple M2 Max", "mlx": "0.33.0", "pairs": 20, "reverse": true, "exact_ids": true, "median_ns": {"short_q_split": 869395.5, "short_q": 960917.0, "combined": 935271.0, "short31": 1024854.5, "split": 994395.5, "stock": 1088083.0}, "peak_extra_bytes": {"short_q_split": 2565684, "short_q": 4142024, "combined": 2434100, "short31": 4010440, "split": 35988512, "stock": 37548468}, "trials_ns": {"short_q_split": [878917, 884041, 874625, 866833, 892875, 862333, 859875, 865208, 870834, 863333, 863292, 866250, 861125, 873416, 869291, 869500, 869708, 882958, 864750, 874417], "short_q": [959125, 951958, 947042, 964250, 964916, 955584, 959000, 962709, 1010917, 972959, 956000, 966417, 945583, 950834, 946875, 974375, 957083, 965875, 971833, 1027334], "combined": [933375, 942250, 934958, 949083, 928500, 918584, 931875, 942083, 935584, 943083, 936917, 934042, 940667, 937667, 930875, 972708, 932375, 931084, 929125, 939167], "short31": [1026208, 999542, 1020541, 1022666, 1019459, 1025209, 1026208, 1021042, 1014708, 1018917, 1020042, 1024500, 1026583, 1027666, 1044375, 1018750, 1051458, 1030375, 1026542, 1074458], "split": [1005292, 982541, 999959, 994958, 1015584, 992042, 987708, 992875, 997500, 993833, 998083, 999625, 1031583, 997791, 990167, 964209, 988791, 993792, 1015791, 985583], "stock": [1093291, 1087000, 1093667, 1082167, 1086666, 1086917, 1076041, 1094209, 1088458, 1087708, 1085833, 1146167, 1082875, 1087375, 1096375, 1088708, 1165917, 1107916, 1095959, 1081375]}}
{"capture": "m4-layer2-262144.npz", "rows": 8, "keys": 131200, "part": "select", "device": "Apple M2 Max", "mlx": "0.33.0", "pairs": 20, "reverse": true, "exact_ids": true, "median_ns": {"split": 255208.5, "stock": 358521.0}, "peak_extra_bytes": {"split": 278540, "stock": 1102526}, "trials_ns": {"split": [775541, 263208, 264667, 244917, 245417, 263250, 253166, 252083, 242416, 258917, 247083, 261042, 254084, 256333, 266750, 283834, 223292, 253250, 261417, 249417], "stock": [873583, 855291, 364708, 354667, 367084, 353750, 356166, 367375, 366708, 419125, 357666, 359125, 359792, 347125, 368167, 338000, 351041, 355292, 357917, 349208]}}
{"capture": "m4-layer2-262144.npz", "rows": 8, "keys": 131200, "exact_scores": true, "part": "indexer", "device": "Apple M2 Max", "mlx": "0.33.0", "pairs": 20, "reverse": true, "exact_ids": true, "median_ns": {"short_q_split": 1450187.5, "short_q": 1529479.5, "combined": 1569000.0, "short31": 1654958.5, "split": 1584375.0, "stock": 1671979.0}, "peak_extra_bytes": {"short_q_split": 4820052, "short_q": 5660390, "combined": 4556884, "short31": 5397222, "split": 71665712, "stock": 72506050}, "trials_ns": {"short_q_split": [1430541, 1433417, 1513208, 1434292, 1482917, 1433208, 1460709, 1484792, 1430416, 1436167, 1450500, 1452375, 1436459, 1437500, 1469417, 1534250, 1452750, 1442667, 1472291, 1449875], "short_q": [1529042, 1633208, 1510125, 1514125, 1544792, 1529209, 1504333, 1574458, 1520708, 1550208, 1507833, 1543375, 1545583, 1532709, 1554042, 1503791, 1551458, 1529750, 1507958, 1505625], "combined": [1567667, 1644375, 1561208, 1575834, 1570333, 1640791, 1559709, 1623625, 1565541, 1574000, 1573167, 1559000, 1555125, 1566959, 1545250, 1566042, 1573917, 1566417, 1574750, 1618792], "short31": [1647709, 1627125, 1656167, 1658084, 1646542, 1660791, 1647125, 1668959, 1652958, 1665375, 1643583, 1645583, 1653750, 1647791, 1659083, 1666917, 1657083, 1658541, 1647583, 1956416], "split": [1585583, 1580750, 1592125, 1580959, 1561708, 1584291, 1571792, 1579542, 1576333, 1584459, 1576792, 1610250, 1750375, 1583625, 1599625, 1667417, 1631083, 1590833, 1563708, 1626250], "stock": [1679833, 1677709, 1670875, 1681875, 1651542, 1688917, 1733542, 1662834, 1669833, 1662833, 1655500, 1683958, 1664542, 1675500, 1674208, 1673083, 1666167, 1646083, 1664667, 1673250]}}
{"capture": "m4-layer2-262144.npz", "rows": 9, "keys": 131200, "part": "select", "device": "Apple M2 Max", "mlx": "0.33.0", "pairs": 20, "reverse": true, "exact_ids": true, "median_ns": {"split": 272271.0, "stock": 835396.0}, "peak_extra_bytes": {"split": 180236, "stock": 32772}, "trials_ns": {"split": [284541, 289750, 286333, 334708, 291083, 283833, 278583, 266500, 264041, 282000, 270792, 262667, 266166, 277834, 263458, 267042, 273750, 260875, 259292, 265000], "stock": [843334, 871083, 844500, 839583, 864708, 842708, 846750, 831209, 846667, 842166, 907959, 763625, 764917, 765791, 791625, 782750, 766542, 763334, 774542, 765667]}}
{"capture": "m4-layer2-262144.npz", "rows": 9, "keys": 131200, "part": "indexer", "device": "Apple M2 Max", "mlx": "0.33.0", "pairs": 20, "reverse": true, "exact_ids": true, "median_ns": {"split": 1973271.0, "stock": 2385125.0}, "peak_extra_bytes": {"split": 80496908, "stock": 80349444}, "trials_ns": {"split": [1865208, 1887459, 1975292, 1917417, 1885417, 1964500, 1881792, 1971250, 1945709, 2049750, 1880084, 1875208, 1997458, 1996959, 2072500, 2046834, 1988625, 2030958, 1988500, 2038250], "stock": [2383542, 2380750, 2378333, 2376792, 2515541, 2373708, 2373250, 2377458, 2368625, 2384084, 2386166, 2528458, 2555500, 2453875, 2399875, 2411500, 2378917, 2474041, 2433209, 2532167]}}
{"capture": "m4-layer2-262144.npz", "rows": 16, "keys": 131200, "part": "select", "device": "Apple M2 Max", "mlx": "0.33.0", "pairs": 20, "reverse": true, "exact_ids": true, "median_ns": {"split": 271521.0, "stock": 764062.5}, "peak_extra_bytes": {"split": 294924, "stock": 32772}, "trials_ns": {"split": [257333, 282292, 262125, 278083, 272708, 288500, 322959, 298333, 257750, 269375, 268875, 353708, 243875, 271875, 266125, 342750, 273500, 269084, 264750, 271167], "stock": [752792, 767041, 751666, 804542, 755875, 756250, 765958, 763375, 766833, 755917, 824333, 766000, 758416, 764750, 774041, 784834, 757584, 759166, 780958, 758125]}}
{"capture": "m4-layer2-262144.npz", "rows": 16, "keys": 131200, "exact_scores": true, "part": "indexer", "device": "Apple M2 Max", "mlx": "0.33.0", "pairs": 20, "reverse": true, "exact_ids": true, "median_ns": {"q54_split": 2729000.0, "q54": 3216208.0, "split": 3345271.0, "stock": 3875083.5}, "peak_extra_bytes": {"q54_split": 5031948, "q54": 4769796, "split": 143052812, "stock": 142790660}, "trials_ns": {"q54_split": [2794750, 2782250, 2771917, 2746167, 2730542, 2884625, 2876958, 2722541, 2727458, 2757916, 2711041, 2694417, 2704417, 2747625, 2707625, 2693334, 2717625, 2703875, 2684666, 2757250], "q54": [3297584, 3253625, 3216708, 3327583, 3245625, 3250166, 3215125, 3217083, 3198375, 3409458, 3209916, 3201916, 3215708, 3207083, 3193000, 3202250, 3205625, 3232042, 3164291, 3250542], "split": [3447041, 3400125, 3299833, 3468500, 3408875, 3353375, 3329000, 3504667, 3460458, 3338958, 3373792, 3344750, 3345792, 3309667, 3323250, 3674083, 3248500, 3330083, 3212375, 3301083], "stock": [3869708, 4033875, 3909375, 4124917, 3848625, 3880459, 3968583, 3863917, 3973625, 3976209, 3865083, 4115708, 4700625, 3778334, 3902167, 3816500, 3751583, 3736250, 3776583, 3746625]}}
{"capture": "m4-layer2-393216.npz", "rows": 1, "keys": 196736, "part": "select", "device": "Apple M2 Max", "mlx": "0.33.0", "pairs": 20, "reverse": true, "exact_ids": true, "median_ns": {"split": 309000.0, "stock": 463208.5}, "peak_extra_bytes": {"split": 34828, "stock": 671500}, "trials_ns": {"split": [297375, 303708, 300334, 334291, 318417, 788375, 782125, 301417, 335583, 303708, 294417, 295458, 362958, 312875, 314875, 310208, 307792, 305667, 299833, 310958], "stock": [457084, 453000, 454042, 458084, 469458, 861792, 468500, 515167, 455959, 460250, 441625, 453291, 474791, 478417, 459709, 487000, 453250, 466167, 469416, 469541]}}
{"capture": "m4-layer2-393216.npz", "rows": 1, "keys": 196736, "part": "indexer", "device": "Apple M2 Max", "mlx": "0.33.0", "pairs": 20, "reverse": true, "exact_ids": true, "median_ns": {"split": 838291.5, "stock": 999167.0}, "peak_extra_bytes": {"split": 559128, "stock": 1193752}, "trials_ns": {"split": [825708, 928750, 915292, 836292, 824750, 930209, 880208, 861625, 877750, 877750, 995459, 843334, 812833, 840291, 823708, 784292, 761292, 731000, 730167, 783958], "stock": [955625, 1000250, 1063416, 1044458, 1034666, 998084, 1014167, 1030709, 1013125, 1002500, 1011792, 1001041, 964959, 979625, 922250, 929459, 910583, 889083, 879458, 929125]}}
{"capture": "m4-layer2-393216.npz", "rows": 2, "keys": 196736, "part": "select", "device": "Apple M2 Max", "mlx": "0.33.0", "pairs": 20, "reverse": true, "exact_ids": true, "median_ns": {"split": 302854.5, "stock": 492896.0}, "peak_extra_bytes": {"split": 69644, "stock": 1291640}, "trials_ns": {"split": [574083, 881000, 842375, 541917, 505875, 446500, 443500, 313583, 300958, 288334, 303292, 317667, 275542, 299041, 291042, 285917, 291583, 301750, 293000, 302417], "stock": [679500, 970125, 1004916, 1010583, 671958, 689583, 666250, 709417, 490709, 495083, 469333, 489500, 481125, 497042, 460792, 485959, 468458, 484750, 471500, 488958]}}
{"capture": "m4-layer2-393216.npz", "rows": 2, "keys": 196736, "exact_scores": true, "part": "indexer", "device": "Apple M2 Max", "mlx": "0.33.0", "pairs": 20, "reverse": true, "exact_ids": true, "median_ns": {"short_q_split": 883312.5, "short_q": 1037229.0, "combined": 917312.5, "short31": 1080791.5, "split": 1801354.5, "stock": 1917229.5}, "peak_extra_bytes": {"short_q_split": 1807140, "short_q": 3029128, "combined": 384502, "short31": 2963336, "split": 25697778, "stock": 28001140}, "trials_ns": {"short_q_split": [874291, 905125, 889084, 891708, 888125, 865791, 869583, 876417, 868792, 883750, 875417, 890500, 877500, 1000208, 882875, 869208, 902084, 891000, 874792, 897375], "short_q": [1040500, 1036583, 1029125, 1041125, 1025959, 1031250, 1032916, 1037541, 1017250, 1036917, 1028875, 1042250, 1048875, 1063500, 1010791, 1053500, 1067833, 1060042, 1034750, 1086458], "combined": [926250, 907083, 909250, 948542, 917875, 938250, 907791, 914500, 917709, 915625, 902166, 914125, 903958, 962500, 921833, 1018084, 936334, 1012417, 916916, 905292], "short31": [1052042, 1079542, 1068292, 1084166, 1056584, 1082333, 1060291, 1092292, 1051000, 1066833, 1063167, 1082041, 1125375, 1134125, 1102167, 1100625, 1065375, 1067667, 1118000, 1102125], "split": [1767875, 1851000, 1770750, 1810084, 1797333, 1819125, 1740041, 1798917, 1744542, 1804208, 1766958, 1873458, 1919000, 1829250, 1771750, 1822750, 1781917, 1786875, 1803792, 1825375], "stock": [1932667, 1944833, 1914209, 1911084, 1901500, 1916125, 1894125, 1899041, 2050958, 1878375, 1911750, 1907500, 1958667, 1926958, 1932750, 1938791, 1917084, 1917375, 1946291, 2020083]}}
{"capture": "m4-layer2-393216.npz", "rows": 4, "keys": 196736, "part": "select", "device": "Apple M2 Max", "mlx": "0.33.0", "pairs": 20, "reverse": true, "exact_ids": true, "median_ns": {"split": 294562.5, "stock": 542417.0}, "peak_extra_bytes": {"split": 139276, "stock": 2501200}, "trials_ns": {"split": [542458, 539083, 527834, 553583, 529500, 300791, 286875, 321958, 294000, 272333, 295125, 277208, 278250, 285625, 285125, 292333, 288583, 296708, 313167, 286500], "stock": [1026209, 1105959, 836041, 870375, 844333, 916833, 510750, 542084, 557125, 528666, 499791, 531000, 510833, 535916, 574916, 542750, 514583, 522334, 513625, 612875]}}
{"capture": "m4-layer2-393216.npz", "rows": 4, "keys": 196736, "exact_scores": true, "part": "indexer", "device": "Apple M2 Max", "mlx": "0.33.0", "pairs": 20, "reverse": true, "exact_ids": true, "median_ns": {"short_q_split": 1348958.0, "short_q": 1527312.5, "combined": 1430708.0, "short31": 1625104.0, "split": 2857145.5, "stock": 2991145.5}, "peak_extra_bytes": {"short_q_split": 3458612, "short_q": 5959784, "combined": 834558, "short31": 5697128, "split": 49576438, "stock": 50364444}, "trials_ns": {"short_q_split": [1368292, 1388750, 1454083, 1395250, 1321417, 1455500, 1350959, 1351250, 1348666, 1395208, 1326500, 1369583, 1343333, 1329916, 1349250, 1341875, 1333792, 1330875, 1307542, 1334916], "short_q": [1527500, 1531125, 1558083, 1537500, 1562542, 1562166, 1593292, 1519750, 1517458, 1521375, 1542833, 1527125, 1512292, 1523084, 1534042, 1534334, 1512959, 1508958, 1514417, 1508709], "combined": [1434750, 1448625, 1421250, 1424833, 1426666, 1447833, 1456417, 1481792, 1418666, 1526084, 1474250, 1441959, 1400375, 1440708, 1420792, 1422625, 1416209, 1484458, 1402834, 1405375], "short31": [1670625, 1661542, 1605625, 1675750, 1622000, 1682750, 1686292, 1708708, 1626500, 1623417, 1672000, 1649750, 1623708, 1614542, 1605291, 1729458, 1596291, 1619959, 1597042, 1614666], "split": [2900042, 2854500, 2824875, 3044834, 2868208, 2877625, 3028209, 3018166, 2824583, 2844125, 2859791, 2912291, 2866084, 2792625, 2807750, 2993583, 2813417, 2837542, 2785875, 2796334], "stock": [3126625, 2981708, 3108041, 3067417, 3092000, 3114917, 3105166, 3746208, 3000583, 2977583, 3023125, 3016167, 2934791, 2909584, 2951292, 2936500, 2959125, 2974041, 2953292, 2940500]}}
{"capture": "m4-layer2-393216.npz", "rows": 8, "keys": 196736, "part": "select", "device": "Apple M2 Max", "mlx": "0.33.0", "pairs": 20, "reverse": true, "exact_ids": true, "median_ns": {"split": 308541.5, "stock": 481104.5}, "peak_extra_bytes": {"split": 278540, "stock": 1102522}, "trials_ns": {"split": [787792, 315750, 314709, 308084, 296333, 293708, 308458, 311459, 309625, 294541, 308875, 305875, 299042, 313542, 302750, 307625, 306708, 308625, 312750, 320916], "stock": [853291, 479583, 473625, 484042, 458375, 884708, 467916, 522375, 835542, 482125, 466917, 482250, 463500, 491500, 467750, 480542, 481667, 489583, 460542, 461166]}}
{"capture": "m4-layer2-393216.npz", "rows": 8, "keys": 196736, "exact_scores": true, "part": "indexer", "device": "Apple M2 Max", "mlx": "0.33.0", "pairs": 20, "reverse": true, "exact_ids": true, "median_ns": {"short_q_split": 2241333.5, "short_q": 2380895.5, "combined": 2421604.0, "short31": 2609042.0, "split": 4897792.0, "stock": 5002500.0}, "peak_extra_bytes": {"short_q_split": 6917204, "short_q": 7741154, "combined": 6141978, "short31": 7477986, "split": 107317296, "stock": 58785840}, "trials_ns": {"short_q_split": [2235666, 2290250, 2241459, 2248042, 2258542, 2234375, 2225083, 2245084, 2227792, 2209542, 2277417, 2241208, 2214416, 2223875, 2239459, 2235625, 2249875, 2256250, 2263500, 2277333], "short_q": [2396125, 2386500, 2379375, 2372459, 2395791, 2422292, 2365542, 2369084, 2408625, 2391125, 2354459, 2372875, 2393791, 2380291, 2368125, 2381500, 2490833, 2391375, 2374917, 2365375], "combined": [2517375, 2423125, 2422833, 2410291, 2429709, 2417625, 2425583, 2454917, 2424250, 2412416, 2399792, 2417334, 2436000, 2405792, 2408500, 2406333, 2420375, 2461583, 2512750, 2417792], "short31": [2580334, 2616583, 2625375, 2607667, 2563500, 2614542, 2570875, 2603500, 2570292, 2617750, 2559708, 2615500, 2595000, 3634666, 2561292, 2610417, 2583042, 2618584, 2681958, 2611334], "split": [4969458, 4896667, 4876958, 4888916, 4875125, 5022333, 4875625, 4911959, 4853167, 5017542, 4868292, 4877042, 4900333, 4912334, 4894916, 4898917, 4876459, 5881375, 4928292, 5017334], "stock": [4983292, 5015958, 4967291, 4975167, 5027292, 5023625, 5066500, 4963833, 4996208, 5002625, 4955875, 4998834, 5361250, 5060125, 5018958, 4980500, 4974833, 5002375, 5086250, 5082791]}}
{"capture": "m4-layer2-393216.npz", "rows": 9, "keys": 196736, "part": "select", "device": "Apple M2 Max", "mlx": "0.33.0", "pairs": 20, "reverse": true, "exact_ids": true, "median_ns": {"split": 337458.5, "stock": 1101625.0}, "peak_extra_bytes": {"split": 180236, "stock": 32772}, "trials_ns": {"split": [413958, 383500, 392125, 320333, 316917, 329916, 320917, 356625, 357333, 337458, 328667, 340459, 337459, 322959, 329917, 323459, 301208, 379083, 383917, 382666], "stock": [1480459, 1480917, 1475916, 1412166, 1131375, 1097666, 1093958, 1102833, 1100417, 1115625, 1116459, 1096667, 1096459, 1089041, 1136125, 1119125, 1091542, 1096083, 1086708, 1094750]}}
{"capture": "m4-layer2-393216.npz", "rows": 9, "keys": 196736, "part": "indexer", "device": "Apple M2 Max", "mlx": "0.33.0", "pairs": 20, "reverse": true, "exact_ids": true, "median_ns": {"split": 5349000.0, "stock": 6135854.0}, "peak_extra_bytes": {"split": 120604940, "stock": 120457476}, "trials_ns": {"split": [5358375, 5554750, 5377958, 5403667, 5390667, 5300125, 5328792, 5896209, 5486709, 5436084, 5408333, 5307583, 5315792, 5300250, 5339625, 5318250, 5435250, 5316917, 5311917, 5311000], "stock": [6890416, 6236000, 6119917, 6183542, 6138542, 6111333, 6303250, 6077291, 6209916, 6107541, 6183584, 6122583, 6099667, 6136833, 6072834, 6134875, 6141959, 6316125, 6132500, 6067875]}}
{"capture": "m4-layer2-393216.npz", "rows": 16, "keys": 196736, "part": "select", "device": "Apple M2 Max", "mlx": "0.33.0", "pairs": 20, "reverse": true, "exact_ids": true, "median_ns": {"split": 330562.5, "stock": 1075166.5}, "peak_extra_bytes": {"split": 294924, "stock": 32772}, "trials_ns": {"split": [333667, 329958, 359833, 322667, 939417, 324291, 347542, 329583, 327166, 339667, 337958, 331167, 339417, 324000, 333834, 329667, 329583, 335125, 327458, 328833], "stock": [1141291, 1084167, 1089583, 1068250, 1082292, 1071042, 1099959, 1070708, 1076083, 1061125, 1074250, 1170833, 1073042, 1061958, 1068459, 1059583, 1068625, 1108708, 1076292, 1114500]}}
{"capture": "m4-layer2-393216.npz", "rows": 16, "keys": 196736, "exact_scores": true, "part": "indexer", "device": "Apple M2 Max", "mlx": "0.33.0", "pairs": 20, "reverse": true, "exact_ids": true, "median_ns": {"q54_split": 3907625.0, "q54": 4701375.0, "split": 5545854.0, "stock": 6273729.5}, "peak_extra_bytes": {"q54_split": 7129100, "q54": 6866948, "split": 214355980, "stock": 214093828}, "trials_ns": {"q54_split": [4077167, 5199125, 4722917, 4008292, 3894750, 3910500, 3898833, 3935792, 3936208, 3928500, 3912500, 3904750, 3820292, 3813208, 3824667, 3902250, 3927500, 3821083, 3785875, 3896166], "q54": [5243208, 6549458, 5580459, 4818042, 4630500, 4737584, 4672875, 4781583, 4699958, 4702792, 4641166, 4777625, 4550209, 4716792, 4560458, 5275833, 4658833, 4640167, 4586416, 4644208], "split": [5414084, 6082500, 5390500, 5458125, 4912000, 5465917, 5555041, 5812292, 5536667, 5601083, 5693792, 5522542, 4841542, 5727250, 4866833, 5351042, 5614833, 5625709, 5598000, 5768750], "stock": [7492834, 7177833, 6077875, 6259084, 5911584, 6248834, 6235291, 6380209, 6472750, 6288375, 6243875, 6305208, 5654750, 6077917, 5716416, 5707958, 6465125, 7826333, 6395542, 6615125]}}
{"capture": "m4-layer2-524288.npz", "rows": 1, "keys": 262272, "part": "select", "device": "Apple M2 Max", "mlx": "0.33.0", "pairs": 20, "reverse": true, "exact_ids": true, "median_ns": {"split": 302895.5, "stock": 443125.0}, "peak_extra_bytes": {"split": 34828, "stock": 269122}, "trials_ns": {"split": [820916, 895792, 319041, 333208, 320250, 310709, 398500, 291167, 298417, 311625, 296250, 299000, 290583, 282417, 311375, 278292, 299667, 301250, 304541, 295750], "stock": [885500, 852459, 443167, 446541, 441542, 432500, 443083, 456208, 439417, 1012333, 440209, 443750, 428041, 484083, 440875, 440834, 439500, 454959, 424709, 451708]}}
{"capture": "m4-layer2-524288.npz", "rows": 1, "keys": 262272, "part": "indexer", "device": "Apple M2 Max", "mlx": "0.33.0", "pairs": 20, "reverse": true, "exact_ids": true, "median_ns": {"split": 848145.5, "stock": 966479.5}, "peak_extra_bytes": {"split": 722968, "stock": 957262}, "trials_ns": {"split": [885583, 838542, 845541, 848833, 837000, 841792, 841333, 862375, 857125, 835875, 840834, 847458, 860625, 857167, 915125, 843959, 850166, 862084, 841583, 852083], "stock": [965959, 971750, 962875, 991084, 955833, 961375, 967541, 1077083, 959625, 975458, 941875, 974875, 957000, 963292, 1007292, 963625, 967000, 977458, 965250, 1045250]}}
{"capture": "m4-layer2-524288.npz", "rows": 2, "keys": 262272, "part": "select", "device": "Apple M2 Max", "mlx": "0.33.0", "pairs": 20, "reverse": true, "exact_ids": true, "median_ns": {"split": 415812.5, "stock": 580875.0}, "peak_extra_bytes": {"split": 69644, "stock": 538058}, "trials_ns": {"split": [415083, 404250, 375625, 802625, 369208, 380792, 492625, 409042, 406000, 829458, 407750, 429041, 446000, 466916, 478375, 419583, 405500, 416542, 405292, 417417], "stock": [569416, 605250, 856167, 877166, 525583, 528750, 569417, 597416, 577459, 589875, 579667, 571875, 634042, 567792, 639958, 586667, 580333, 593208, 573584, 581417]}}
{"capture": "m4-layer2-524288.npz", "rows": 2, "keys": 262272, "exact_scores": true, "part": "indexer", "device": "Apple M2 Max", "mlx": "0.33.0", "pairs": 20, "reverse": true, "exact_ids": true, "median_ns": {"short_q_split": 1043229.0, "short_q": 1161750.0, "combined": 1095479.0, "short31": 1220812.0, "split": 2175083.0, "stock": 2248791.5}, "peak_extra_bytes": {"short_q_split": 2331428, "short_q": 2799834, "combined": 728570, "short31": 2734042, "split": 35820056, "stock": 36288462}, "trials_ns": {"short_q_split": [1030500, 1046208, 1036125, 1113417, 1095834, 1048959, 1045834, 1043750, 1030250, 1047291, 1031125, 1119416, 1058333, 1030875, 1048000, 1042708, 1031209, 1035375, 1029417, 1039416], "short_q": [1152709, 1156208, 1220833, 1223000, 1161375, 1162125, 1169458, 1212250, 1158958, 1171208, 1160709, 1152625, 1295209, 1157417, 1152084, 1234917, 1157333, 1169000, 1163666, 1158542], "combined": [1078208, 1092459, 1099667, 1096208, 1088250, 1089792, 1086667, 1164625, 1094750, 1101958, 1108291, 1110333, 1090041, 1097334, 1089708, 1104791, 1079208, 1115792, 1082417, 1099083], "short31": [1215791, 1234959, 1227875, 1437250, 1219250, 1230375, 1197291, 1335709, 1222208, 1559917, 1212708, 1218291, 1219541, 1248584, 1222083, 1213791, 1210458, 1217541, 1196750, 1482666], "split": [2145334, 2266333, 2144917, 2205250, 2173416, 2186042, 2132917, 2212375, 2167542, 2185791, 2156458, 2197291, 2136834, 2208958, 2125125, 2176750, 2152292, 2196292, 2160833, 2324208], "stock": [2243041, 2243666, 2253000, 2258666, 2240416, 2275166, 2349167, 2267000, 2254833, 2231125, 2256709, 2369833, 2237291, 2243042, 2304583, 2257375, 2244583, 2226875, 2232833, 2237500]}}
{"capture": "m4-layer2-524288.npz", "rows": 4, "keys": 262272, "part": "select", "device": "Apple M2 Max", "mlx": "0.33.0", "pairs": 20, "reverse": true, "exact_ids": true, "median_ns": {"split": 310625.0, "stock": 491937.5}, "peak_extra_bytes": {"split": 139276, "stock": 1075930}, "trials_ns": {"split": [907792, 883417, 571083, 581541, 590167, 581958, 571625, 589709, 613375, 305375, 302042, 313875, 301375, 302208, 302667, 307375, 302250, 294916, 297375, 305750], "stock": [1059875, 1068875, 848584, 861417, 1054167, 1057250, 840459, 860917, 514542, 477459, 466041, 490459, 468625, 470458, 474500, 483125, 473250, 473000, 481167, 493416]}}
{"capture": "m4-layer2-524288.npz", "rows": 4, "keys": 262272, "exact_scores": true, "part": "indexer", "device": "Apple M2 Max", "mlx": "0.33.0", "pairs": 20, "reverse": true, "exact_ids": true, "median_ns": {"short_q_split": 1633687.5, "short_q": 1782354.5, "combined": 1762979.0, "short31": 1934083.5, "split": 3581937.5, "stock": 3642520.5}, "peak_extra_bytes": {"short_q_split": 4646452, "short_q": 5583090, "combined": 1457154, "short31": 5451506, "split": 71613472, "stock": 69127874}, "trials_ns": {"short_q_split": [1626917, 1634000, 1663500, 1633708, 1619667, 1616625, 1641541, 1621250, 1620209, 1633667, 1637334, 1635791, 1661709, 1620125, 1623083, 1659542, 1627250, 1656542, 1638625, 1632292], "short_q": [1786083, 1768375, 1785583, 1792667, 1764917, 1775709, 1771750, 1778583, 1777541, 1785458, 1782250, 1782459, 1779625, 1775250, 1783042, 1810583, 1780333, 1794459, 1849209, 1786084], "combined": [1818708, 1762000, 1738250, 1779500, 1770542, 1759958, 1753000, 1771542, 1746375, 1789166, 1747708, 1763958, 1756292, 1782375, 1747750, 1786583, 1857541, 1756208, 1758583, 1770041], "short31": [1911625, 1941541, 1894875, 1921583, 1916083, 1929917, 1898291, 1951583, 1904625, 1956000, 1916500, 1945083, 1971500, 1945708, 1906500, 1949500, 1894916, 1951250, 1948792, 1938250], "split": [3560083, 3617875, 3621917, 3606542, 3536500, 3563417, 3574250, 3592042, 3532125, 3568417, 3544792, 3589625, 3563917, 3616542, 3570167, 3675833, 3605834, 4171875, 3565042, 3697500], "stock": [3698334, 3641791, 3643250, 3623416, 3641291, 3671167, 3625292, 3695708, 3630667, 3628459, 3641375, 3637292, 3639375, 3640625, 3645041, 3816083, 3657833, 3767166, 4110000, 3688958]}}
{"capture": "m4-layer2-524288.npz", "rows": 8, "keys": 262272, "part": "select", "device": "Apple M2 Max", "mlx": "0.33.0", "pairs": 20, "reverse": true, "exact_ids": true, "median_ns": {"split": 330624.5, "stock": 519541.5}, "peak_extra_bytes": {"split": 278540, "stock": 1102522}, "trials_ns": {"split": [379958, 820000, 812833, 325334, 317166, 322000, 320375, 321833, 324000, 335917, 330292, 342334, 321792, 378541, 316292, 330875, 330708, 336875, 330541, 330708], "stock": [572917, 655834, 506000, 524417, 501250, 527792, 507375, 518833, 496875, 513334, 511208, 544083, 513208, 554666, 511084, 522000, 520250, 537375, 507292, 520625]}}
{"capture": "m4-layer2-524288.npz", "rows": 8, "keys": 262272, "exact_scores": true, "part": "indexer", "device": "Apple M2 Max", "mlx": "0.33.0", "pairs": 20, "reverse": true, "exact_ids": true, "median_ns": {"short_q_split": 2841000.0, "short_q": 3011020.5, "combined": 3109021.0, "short31": 3277562.5, "split": 5475125.5, "stock": 5625312.5}, "peak_extra_bytes": {"short_q_split": 9014356, "short_q": 9838306, "combined": 4028442, "short31": 9575138, "split": 137983990, "stock": 139041426}, "trials_ns": {"short_q_split": [2832667, 2861000, 2910125, 2827666, 2814584, 2853542, 2852583, 2864625, 2825000, 2889125, 2846583, 2836958, 2889875, 2829542, 2841333, 2814250, 2840667, 2842750, 2840125, 2832667], "short_q": [2987625, 2985916, 2992375, 3065958, 3060584, 3062708, 2999542, 3023083, 2996625, 3048541, 3006541, 3050791, 2974333, 3097791, 3018250, 2990042, 2997917, 2989083, 3015500, 3022417], "combined": [3135708, 3120667, 3144542, 3102542, 3158083, 3196541, 3095458, 3094500, 3100666, 3097834, 3111459, 3109042, 3098584, 3117084, 3133292, 3086792, 3083125, 3109000, 3106625, 3115042], "short31": [3247125, 3339084, 3347958, 3294000, 3255667, 3771916, 3265875, 3282917, 3258208, 3882042, 3252041, 4239417, 3266208, 4101917, 3256125, 3254541, 3263084, 4370291, 3285417, 3272208], "split": [5552083, 5564042, 5427917, 5483458, 5449250, 5927416, 5522583, 5477417, 5431458, 5454375, 5439625, 5471208, 5438500, 5812666, 5472834, 5499333, 5410958, 5437542, 5581667, 5502375], "stock": [5843667, 5682875, 6254875, 5682291, 5621166, 5586959, 5564417, 5675458, 5599459, 5629459, 5643250, 5562791, 5545250, 5617958, 5606167, 5605583, 5610042, 6154458, 5664667, 5648291]}}
{"capture": "m4-layer2-524288.npz", "rows": 9, "keys": 262272, "part": "select", "device": "Apple M2 Max", "mlx": "0.33.0", "pairs": 20, "reverse": true, "exact_ids": true, "median_ns": {"split": 356416.5, "stock": 1399562.5}, "peak_extra_bytes": {"split": 180236, "stock": 32772}, "trials_ns": {"split": [388708, 867875, 358375, 827000, 373083, 855917, 359916, 357208, 358958, 346583, 357375, 345125, 342291, 355000, 341000, 344917, 355292, 355625, 353542, 338125], "stock": [1604000, 1394458, 1391375, 1401000, 1398542, 1404042, 1399250, 1383417, 1389875, 1400667, 1456208, 1401250, 1969458, 1399875, 1428209, 1384375, 1383250, 1389125, 1380000, 1420166]}}
{"capture": "m4-layer2-524288.npz", "rows": 9, "keys": 262272, "part": "indexer", "device": "Apple M2 Max", "mlx": "0.33.0", "pairs": 20, "reverse": true, "exact_ids": true, "median_ns": {"split": 6804625.5, "stock": 8033166.5}, "peak_extra_bytes": {"split": 160712972, "stock": 160565508}, "trials_ns": {"split": [6176833, 6631791, 6149958, 6135125, 6169583, 6801209, 6156375, 6199292, 6157917, 7242042, 6707500, 7683292, 8655708, 8843208, 8735208, 8265167, 8499500, 7649041, 7692416, 6808042], "stock": [7253375, 7213959, 7678833, 7817666, 7266375, 7663667, 7863416, 7890875, 7223959, 8175458, 8937166, 8342125, 9610458, 9941708, 10294708, 10830875, 10812500, 10117125, 8194625, 7458166]}}
{"capture": "m4-layer2-524288.npz", "rows": 16, "keys": 262272, "part": "select", "device": "Apple M2 Max", "mlx": "0.33.0", "pairs": 20, "reverse": true, "exact_ids": true, "median_ns": {"split": 368021.0, "stock": 1381000.0}, "peak_extra_bytes": {"split": 294924, "stock": 32772}, "trials_ns": {"split": [372333, 371458, 405625, 366334, 358417, 416959, 370750, 363250, 371708, 368292, 359750, 372083, 367750, 354958, 356000, 364166, 373917, 364167, 372875, 367333], "stock": [1378833, 1392625, 1381416, 1373291, 1397000, 1364667, 1380584, 1393167, 1374292, 1370375, 1472375, 1442875, 1375542, 1377708, 1432708, 1383708, 1378459, 1382834, 1373417, 1515209]}}
{"capture": "m4-layer2-524288.npz", "rows": 16, "keys": 262272, "exact_scores": true, "part": "indexer", "device": "Apple M2 Max", "mlx": "0.33.0", "pairs": 20, "reverse": true, "exact_ids": true, "median_ns": {"q54_split": 5038875.0, "q54": 6170146.5, "split": 7430229.5, "stock": 8595562.5}, "peak_extra_bytes": {"q54_split": 9226252, "q54": 8964100, "split": 285659148, "stock": 285396996}, "trials_ns": {"q54_split": [5019041, 5038417, 5002417, 5029375, 5025541, 5347583, 5426042, 5013958, 5030875, 5018292, 5039333, 5038167, 5055125, 5079709, 5113209, 5147833, 5175625, 5043959, 5030709, 5057667], "q54": [6211917, 6184375, 6061792, 6266250, 6071584, 6368542, 6247541, 6157209, 6064041, 6146625, 6089917, 6183084, 6097375, 6135834, 6128958, 6152250, 6411083, 6281000, 6187084, 6238458], "split": [7326334, 7361166, 7299417, 7397875, 7297375, 7462584, 7385459, 7078250, 7304959, 8125417, 7353000, 7909792, 7476000, 7747459, 7605666, 7510000, 7276208, 8013584, 7589375, 8351750], "stock": [9460750, 8322417, 8361791, 8420917, 8392750, 8304708, 8307875, 9195375, 8354791, 9539125, 8425541, 9400667, 9371375, 9301250, 8572875, 8618250, 8741833, 9795708, 8120375, 8633416]}}
{"capture": "m4-layer2-393216-coherent16.npz", "rows": 16, "keys": 196693, "part": "select", "device": "Apple M2 Max", "mlx": "0.33.0", "pairs": 20, "reverse": true, "exact_ids": true, "median_ns": {"split": 346770.5, "stock": 1112708.5}, "peak_extra_bytes": {"split": 294924, "stock": 32772}, "trials_ns": {"split": [855167, 339084, 346875, 358250, 334875, 346791, 345000, 359291, 450208, 329583, 344208, 335000, 352416, 326208, 316167, 351459, 368958, 346750, 409583, 345833], "stock": [1095458, 1097500, 1153666, 1135916, 1108167, 1107875, 1096875, 1124042, 1141958, 1114709, 1103334, 1096375, 1117875, 1147417, 1110708, 1094542, 1120125, 1095459, 1134083, 1117583]}}
{"capture": "m4-layer2-393216-coherent16.npz", "rows": 16, "keys": 196693, "exact_scores": true, "part": "indexer", "device": "Apple M2 Max", "mlx": "0.33.0", "pairs": 20, "reverse": true, "exact_ids": true, "median_ns": {"q54_split": 4173417.0, "q54": 4930062.5, "split": 4984687.5, "stock": 5791916.5}, "peak_extra_bytes": {"q54_split": 13521580, "q54": 13259428, "split": 214321836, "stock": 214059684}, "trials_ns": {"q54_split": [4189125, 4143875, 4125833, 4204375, 4174542, 4172292, 4143209, 4221375, 4182958, 4114958, 4140042, 4248792, 4242667, 4099792, 4127834, 4259083, 4321083, 4111750, 4085917, 4280625], "q54": [4950417, 5627875, 4917500, 4944000, 5063458, 4924084, 4875334, 4933125, 4921708, 4997875, 4900167, 5285792, 4984458, 4905208, 4887958, 5062291, 4910417, 4927000, 4897250, 5059542], "split": [4977833, 4981875, 4954583, 5108125, 5274875, 5498375, 4919875, 4986750, 5637208, 5155458, 4898584, 5348375, 4916458, 4965875, 4982042, 5619666, 4982625, 4995625, 4926458, 5318250], "stock": [5814167, 5793875, 5789958, 5852584, 6093083, 6349625, 5765042, 5707500, 6281875, 6159125, 5784334, 5733375, 5740375, 5739292, 5736833, 5937166, 5928458, 5697667, 5735667, 6378125]}}
{"capture": "m4-layer2-262144.npz", "rows": 1, "keys": 131200, "drop": 0, "part": "gather", "exact_scores": true, "device": "Apple M2 Max", "mlx": "0.33.0", "pairs": 20, "reverse": true, "exact_ids": true, "median_ns": {"gather44": 434521.0, "stock": 364625.5}, "peak_extra_bytes": {"gather44": 36876, "stock": 36876}, "trials_ns": {"gather44": [426500, 455875, 949583, 457458, 434500, 444334, 426875, 420041, 444959, 436041, 432166, 434542, 435417, 441459, 430959, 428500, 430042, 431125, 429166, 441417], "stock": [352750, 931834, 845250, 830541, 442959, 363709, 346041, 354583, 350583, 374625, 361375, 365542, 359416, 363208, 375917, 368458, 356250, 358000, 376708, 380250]}}
{"capture": "m4-layer2-262144.npz", "rows": 4, "keys": 131200, "drop": 0, "part": "gather", "exact_scores": true, "device": "Apple M2 Max", "mlx": "0.33.0", "pairs": 20, "reverse": true, "exact_ids": true, "median_ns": {"gather44": 732395.5, "stock": 421458.0}, "peak_extra_bytes": {"gather44": 147480, "stock": 147480}, "trials_ns": {"gather44": [987875, 1249875, 1249208, 1036292, 987833, 984375, 724750, 738792, 729208, 723917, 716125, 725083, 726709, 715583, 713958, 735583, 707459, 717709, 750292, 746708], "stock": [589375, 645375, 580750, 570750, 585416, 574375, 432833, 420458, 411042, 411333, 442292, 445666, 418209, 417417, 422458, 416208, 415625, 405542, 409667, 414083]}}
{"capture": "m4-layer2-262144.npz", "rows": 8, "keys": 131200, "drop": 0, "part": "gather", "exact_scores": true, "device": "Apple M2 Max", "mlx": "0.33.0", "pairs": 20, "reverse": true, "exact_ids": true, "median_ns": {"gather44": 1131020.5, "stock": 555166.5}, "peak_extra_bytes": {"gather44": 294952, "stock": 294952}, "trials_ns": {"gather44": [1120583, 1252250, 1127667, 1126458, 1186958, 1127833, 1117792, 1172541, 1134208, 1136750, 1105167, 1140416, 1164542, 1224958, 1122833, 1135250, 1193459, 1118834, 1102584, 1122333], "stock": [544833, 568792, 561125, 547708, 562459, 553541, 543958, 582916, 547500, 555708, 550834, 563167, 563292, 560708, 590625, 566416, 541250, 543875, 550459, 554625]}}
{"capture": "m4-layer2-262144.npz", "rows": 1, "keys": 131199, "drop": 1, "part": "gather", "exact_scores": true, "device": "Apple M2 Max", "mlx": "0.33.0", "pairs": 20, "reverse": true, "exact_ids": true, "median_ns": {"gather44": 405895.5, "stock": 351896.0}, "peak_extra_bytes": {"gather44": 36876, "stock": 36876}, "trials_ns": {"gather44": [570708, 481584, 469875, 473209, 471209, 397875, 397875, 424875, 401292, 401959, 399250, 501500, 408458, 401792, 440375, 399041, 405833, 405958, 397125, 396958], "stock": [412500, 413167, 408875, 411625, 356625, 362416, 445458, 365042, 336625, 336916, 335292, 338375, 335334, 335334, 347167, 337958, 364208, 344792, 341250, 360834]}}
{"capture": "m4-layer2-262144.npz", "rows": 4, "keys": 131199, "drop": 1, "part": "gather", "exact_scores": true, "device": "Apple M2 Max", "mlx": "0.33.0", "pairs": 20, "reverse": true, "exact_ids": true, "median_ns": {"gather44": 767604.5, "stock": 519125.0}, "peak_extra_bytes": {"gather44": 147480, "stock": 147480}, "trials_ns": {"gather44": [1008750, 1090000, 1010083, 1229167, 1181250, 1035834, 987792, 759042, 724792, 710708, 822875, 725792, 719458, 732667, 776167, 709708, 725416, 720459, 748875, 793166], "stock": [707292, 791208, 871459, 874792, 706875, 791917, 610292, 504792, 513959, 492833, 504000, 492208, 482042, 503292, 524291, 494583, 567875, 583125, 499917, 500459]}}
{"capture": "m4-layer2-262144.npz", "rows": 8, "keys": 131199, "drop": 1, "part": "gather", "exact_scores": true, "device": "Apple M2 Max", "mlx": "0.33.0", "pairs": 20, "reverse": true, "exact_ids": true, "median_ns": {"gather44": 1128875.0, "stock": 682104.0}, "peak_extra_bytes": {"gather44": 294952, "stock": 294952}, "trials_ns": {"gather44": [1110583, 1216959, 1121333, 1130917, 1100041, 1274041, 1103750, 1190833, 1131042, 1250750, 1116250, 1176000, 1120208, 1161250, 1156125, 1126417, 1105583, 1204250, 1116875, 1126833], "stock": [1128334, 701166, 681083, 670041, 1161459, 694916, 698000, 683458, 1190708, 689250, 682875, 675250, 681208, 695084, 681333, 670959, 676917, 677208, 659667, 674291]}}
{"capture": "m4-layer2-262144.npz", "rows": 1, "keys": 131193, "drop": 7, "part": "gather", "exact_scores": true, "device": "Apple M2 Max", "mlx": "0.33.0", "pairs": 20, "reverse": true, "exact_ids": true, "median_ns": {"gather44": 415833.0, "stock": 405604.0}, "peak_extra_bytes": {"gather44": 36876, "stock": 36876}, "trials_ns": {"gather44": [696916, 648208, 646125, 851292, 811250, 819958, 824583, 641583, 641708, 416833, 407792, 409750, 399792, 406666, 399167, 407291, 414833, 403666, 398334, 398250], "stock": [529125, 531709, 530125, 721542, 665334, 663167, 624291, 531458, 549834, 345417, 352041, 336250, 337667, 340625, 339208, 404000, 334208, 341041, 339625, 407208]}}
{"capture": "m4-layer2-262144.npz", "rows": 4, "keys": 131193, "drop": 7, "part": "gather", "exact_scores": true, "device": "Apple M2 Max", "mlx": "0.33.0", "pairs": 20, "reverse": true, "exact_ids": true, "median_ns": {"gather44": 725604.0, "stock": 491208.5}, "peak_extra_bytes": {"gather44": 147480, "stock": 147480}, "trials_ns": {"gather44": [719916, 729625, 732208, 698333, 727167, 721250, 728084, 710792, 734042, 697042, 735667, 809459, 730625, 712917, 730667, 714209, 722250, 738375, 724041, 716708], "stock": [486041, 489458, 491333, 495000, 483458, 496875, 494625, 491750, 490208, 516917, 486459, 479666, 491084, 486708, 495000, 493875, 480791, 472125, 497708, 499375]}}
{"capture": "m4-layer2-262144.npz", "rows": 8, "keys": 131193, "drop": 7, "part": "gather", "exact_scores": true, "device": "Apple M2 Max", "mlx": "0.33.0", "pairs": 20, "reverse": true, "exact_ids": true, "median_ns": {"gather44": 1128479.5, "stock": 677708.5}, "peak_extra_bytes": {"gather44": 294952, "stock": 294952}, "trials_ns": {"gather44": [1124458, 1192833, 1108500, 1156875, 1117125, 1130459, 1120875, 1215042, 1135083, 1126500, 1117750, 1199167, 1121083, 1140041, 1113500, 1232708, 1120375, 1179500, 1103709, 1135917], "stock": [729083, 678292, 677000, 678875, 678500, 678208, 670583, 674041, 681834, 667042, 674750, 668833, 686500, 669709, 695375, 677209, 683417, 714417, 668167, 675916]}}
~~~

</details>

<details>
<summary>Cancellation probes</summary>

#### File short_edge.txt

~~~text
1 65536 65535 0 0 65535 65535
1 65537 65535 0 0 65535 65535
1 65537 65536 1 1 65536 511
1 65539 65535 0 0 65535 65535
1 65539 65538 1 1 65538 511
1 65567 65535 0 0 65535 65535
1 65567 65566 1 1 65566 511
1 65568 65535 0 0 65535 65535
1 65568 65567 1 1 65567 511
1 65664 65535 0 0 65535 65535
1 65664 65663 1 1 65663 511
1 81919 65535 0 0 65535 65535
1 81919 81918 0 0 81918 81918
1 131072 65535 0 0 65535 65535
1 131072 131071 0 0 131071 131071
1 131073 65535 0 0 65535 65535
1 131073 131072 1 1 131072 511
1 131103 65535 0 0 65535 65535
1 131103 131102 1 1 131102 511
1 131104 65535 0 0 65535 65535
1 131104 131103 1 1 131103 511
1 131200 65535 0 0 65535 65535
1 131200 131199 1 1 131199 511
1 196693 65535 0 0 65535 65535
1 196693 196692 1 1 196692 511
1 262272 65535 0 0 65535 65535
1 262272 262271 1 1 262271 511
2 65536 65535 0 0 65535 65535
2 65537 65535 0 0 65535 65535
2 65537 65536 0 0 511 511
2 65539 65535 0 0 65535 65535
2 65539 65538 0 0 511 511
2 65567 65535 0 0 65535 65535
2 65567 65566 0 0 511 511
2 65568 65535 0 0 65535 65535
2 65568 65567 0 0 511 511
2 65664 65535 0 0 65535 65535
2 65664 65663 0 0 511 511
2 81919 65535 0 0 65535 65535
2 81919 81918 0 0 81918 81918
2 131072 65535 0 0 65535 65535
2 131072 131071 0 0 131071 131071
2 131073 65535 0 0 65535 65535
2 131073 131072 0 0 511 511
2 131103 65535 0 0 65535 65535
2 131103 131102 0 0 511 511
2 131104 65535 0 0 65535 65535
2 131104 131103 0 0 511 511
2 131200 65535 0 0 65535 65535
2 131200 131199 0 0 511 511
2 196693 65535 0 0 65535 65535
2 196693 196692 0 0 511 511
2 262272 65535 0 0 65535 65535
2 262272 262271 0 0 511 511
3 65536 65535 0 0 65535 65535
3 65537 65535 0 0 65535 65535
3 65537 65536 0 0 511 511
3 65539 65535 0 0 65535 65535
3 65539 65538 0 0 511 511
3 65567 65535 0 0 65535 65535
3 65567 65566 0 0 511 511
3 65568 65535 0 0 65535 65535
3 65568 65567 0 0 511 511
3 65664 65535 0 0 65535 65535
3 65664 65663 0 0 511 511
3 81919 65535 0 0 65535 65535
3 81919 81918 0 0 81918 81918
3 131072 65535 0 0 65535 65535
3 131072 131071 0 0 131071 131071
3 131073 65535 0 0 65535 65535
3 131073 131072 0 0 511 511
3 131103 65535 0 0 65535 65535
3 131103 131102 0 0 511 511
3 131104 65535 0 0 65535 65535
3 131104 131103 0 0 511 511
3 131200 65535 0 0 65535 65535
3 131200 131199 0 0 511 511
3 196693 65535 0 0 65535 65535
3 196693 196692 0 0 511 511
3 262272 65535 0 0 65535 65535
3 262272 262271 0 0 511 511
4 65536 65535 0 0 65535 65535
4 65537 65535 0 0 65535 65535
4 65537 65536 0 0 511 511
4 65539 65535 0 0 65535 65535
4 65539 65538 0 0 511 511
4 65567 65535 0 0 65535 65535
4 65567 65566 0 0 511 511
4 65568 65535 0 0 65535 65535
4 65568 65567 0 0 511 511
4 65664 65535 0 0 65535 65535
4 65664 65663 0 0 511 511
4 81919 65535 0 0 65535 65535
4 81919 81918 0 0 81918 81918
4 131072 65535 0 0 65535 65535
4 131072 131071 0 0 131071 131071
4 131073 65535 0 0 65535 65535
4 131073 131072 0 0 511 511
4 131103 65535 0 0 65535 65535
4 131103 131102 0 0 511 511
4 131104 65535 0 0 65535 65535
4 131104 131103 0 0 511 511
4 131200 65535 0 0 65535 65535
4 131200 131199 0 0 511 511
4 196693 65535 0 0 65535 65535
4 196693 196692 0 0 511 511
4 262272 65535 0 0 65535 65535
4 262272 262271 0 0 511 511
5 65536 65535 0 0 65535 65535
5 65537 65535 0 0 65535 65535
5 65537 65536 0 0 511 511
5 65539 65535 0 0 65535 65535
5 65539 65538 0 0 65538 65538
5 65567 65535 0 0 65535 65535
5 65567 65566 0 0 65566 65566
5 65568 65535 0 0 65535 65535
5 65568 65567 0 0 65567 65567
5 65664 65535 0 0 65535 65535
5 65664 65663 0 0 65663 65663
5 81919 65535 0 0 65535 65535
5 81919 81918 0 0 81918 81918
5 131072 65535 0 0 65535 65535
5 131072 131071 0 0 131071 131071
5 131073 65535 0 0 65535 65535
5 131073 131072 0 0 511 511
5 131103 65535 0 0 65535 65535
5 131103 131102 0 0 131102 131102
5 131104 65535 0 0 65535 65535
5 131104 131103 0 0 131103 131103
5 131200 65535 0 0 65535 65535
5 131200 131199 0 0 131199 131199
5 196693 65535 0 0 65535 65535
5 196693 196692 0 0 196692 196692
5 262272 65535 0 0 65535 65535
5 262272 262271 0 0 262271 262271
6 65536 65535 0 0 65535 65535
6 65537 65535 0 0 65535 65535
6 65537 65536 0 0 511 511
6 65539 65535 0 0 65535 65535
6 65539 65538 0 0 65538 65538
6 65567 65535 0 0 65535 65535
6 65567 65566 0 0 65566 65566
6 65568 65535 0 0 65535 65535
6 65568 65567 0 0 65567 65567
6 65664 65535 0 0 65535 65535
6 65664 65663 0 0 65663 65663
6 81919 65535 0 0 65535 65535
6 81919 81918 0 0 81918 81918
6 131072 65535 0 0 65535 65535
6 131072 131071 0 0 131071 131071
6 131073 65535 0 0 65535 65535
6 131073 131072 0 0 511 511
6 131103 65535 0 0 65535 65535
6 131103 131102 0 0 131102 131102
6 131104 65535 0 0 65535 65535
6 131104 131103 0 0 131103 131103
6 131200 65535 0 0 65535 65535
6 131200 131199 0 0 131199 131199
6 196693 65535 0 0 65535 65535
6 196693 196692 0 0 196692 196692
6 262272 65535 0 0 65535 65535
6 262272 262271 0 0 262271 262271
7 65536 65535 0 0 65535 65535
7 65537 65535 0 0 65535 65535
7 65537 65536 0 0 511 511
7 65539 65535 0 0 65535 65535
7 65539 65538 0 0 65538 65538
7 65567 65535 0 0 65535 65535
7 65567 65566 0 0 65566 65566
7 65568 65535 0 0 65535 65535
7 65568 65567 0 0 65567 65567
7 65664 65535 0 0 65535 65535
7 65664 65663 0 0 65663 65663
7 81919 65535 0 0 65535 65535
7 81919 81918 0 0 81918 81918
7 131072 65535 0 0 65535 65535
7 131072 131071 0 0 131071 131071
7 131073 65535 0 0 65535 65535
7 131073 131072 0 0 511 511
7 131103 65535 0 0 65535 65535
7 131103 131102 0 0 131102 131102
7 131104 65535 0 0 65535 65535
7 131104 131103 0 0 131103 131103
7 131200 65535 0 0 65535 65535
7 131200 131199 0 0 131199 131199
7 196693 65535 0 0 65535 65535
7 196693 196692 0 0 196692 196692
7 262272 65535 0 0 65535 65535
7 262272 262271 0 0 262271 262271
8 65536 65535 0 0 65535 65535
8 65537 65535 0 0 65535 65535
8 65537 65536 0 0 511 511
8 65539 65535 0 0 65535 65535
8 65539 65538 0 0 65538 65538
8 65567 65535 0 0 65535 65535
8 65567 65566 0 0 65566 65566
8 65568 65535 0 0 65535 65535
8 65568 65567 0 0 65567 65567
8 65664 65535 0 0 65535 65535
8 65664 65663 0 0 65663 65663
8 81919 65535 0 0 65535 65535
8 81919 81918 0 0 81918 81918
8 131072 65535 0 0 65535 65535
8 131072 131071 0 0 131071 131071
8 131073 65535 0 0 65535 65535
8 131073 131072 0 0 511 511
8 131103 65535 0 0 65535 65535
8 131103 131102 0 0 131102 131102
8 131104 65535 0 0 65535 65535
8 131104 131103 0 0 131103 131103
8 131200 65535 0 0 65535 65535
8 131200 131199 0 0 131199 131199
8 196693 65535 0 0 65535 65535
8 196693 196692 0 0 196692 196692
8 262272 65535 0 0 65535 65535
8 262272 262271 0 0 262271 262271
9 65536 65535 0 0 65535 65535
9 65537 65535 0 0 65535 65535
9 65537 65536 0 0 511 511
9 65539 65535 0 0 65535 65535
9 65539 65538 0 0 65538 65538
9 65567 65535 0 0 65535 65535
9 65567 65566 0 0 65566 65566
9 65568 65535 0 0 65535 65535
9 65568 65567 0 0 65567 65567
9 65664 65535 0 0 65535 65535
9 65664 65663 0 0 65663 65663
9 81919 65535 0 0 65535 65535
9 81919 81918 0 0 81918 81918
9 131072 65535 0 0 65535 65535
9 131072 131071 0 0 131071 131071
9 131073 65535 0 0 65535 65535
9 131073 131072 0 0 511 511
9 131103 65535 0 0 65535 65535
9 131103 131102 0 0 131102 131102
9 131104 65535 0 0 65535 65535
9 131104 131103 0 0 131103 131103
9 131200 65535 0 0 65535 65535
9 131200 131199 0 0 131199 131199
9 196693 65535 0 0 65535 65535
9 196693 196692 0 0 196692 196692
9 262272 65535 0 0 65535 65535
9 262272 262271 0 0 262271 262271
10 65536 65535 0 0 65535 65535
10 65537 65535 0 0 65535 65535
10 65537 65536 0 0 511 511
10 65539 65535 0 0 65535 65535
10 65539 65538 0 0 65538 65538
10 65567 65535 0 0 65535 65535
10 65567 65566 0 0 65566 65566
10 65568 65535 0 0 65535 65535
10 65568 65567 0 0 65567 65567
10 65664 65535 0 0 65535 65535
10 65664 65663 0 0 65663 65663
10 81919 65535 0 0 65535 65535
10 81919 81918 0 0 81918 81918
10 131072 65535 0 0 65535 65535
10 131072 131071 0 0 131071 131071
10 131073 65535 0 0 65535 65535
10 131073 131072 0 0 511 511
10 131103 65535 0 0 65535 65535
10 131103 131102 0 0 131102 131102
10 131104 65535 0 0 65535 65535
10 131104 131103 0 0 131103 131103
10 131200 65535 0 0 65535 65535
10 131200 131199 0 0 131199 131199
10 196693 65535 0 0 65535 65535
10 196693 196692 0 0 196692 196692
10 262272 65535 0 0 65535 65535
10 262272 262271 0 0 262271 262271
11 65536 65535 0 0 65535 65535
11 65537 65535 0 0 65535 65535
11 65537 65536 0 0 511 511
11 65539 65535 0 0 65535 65535
11 65539 65538 0 0 65538 65538
11 65567 65535 0 0 65535 65535
11 65567 65566 0 0 65566 65566
11 65568 65535 0 0 65535 65535
11 65568 65567 0 0 65567 65567
11 65664 65535 0 0 65535 65535
11 65664 65663 0 0 65663 65663
11 81919 65535 0 0 65535 65535
11 81919 81918 0 0 81918 81918
11 131072 65535 0 0 65535 65535
11 131072 131071 0 0 131071 131071
11 131073 65535 0 0 65535 65535
11 131073 131072 0 0 511 511
11 131103 65535 0 0 65535 65535
11 131103 131102 0 0 131102 131102
11 131104 65535 0 0 65535 65535
11 131104 131103 0 0 131103 131103
11 131200 65535 0 0 65535 65535
11 131200 131199 0 0 131199 131199
11 196693 65535 0 0 65535 65535
11 196693 196692 0 0 196692 196692
11 262272 65535 0 0 65535 65535
11 262272 262271 0 0 262271 262271
12 65536 65535 0 0 65535 65535
12 65537 65535 0 0 65535 65535
12 65537 65536 0 0 511 511
12 65539 65535 0 0 65535 65535
12 65539 65538 0 0 65538 65538
12 65567 65535 0 0 65535 65535
12 65567 65566 0 0 65566 65566
12 65568 65535 0 0 65535 65535
12 65568 65567 0 0 65567 65567
12 65664 65535 0 0 65535 65535
12 65664 65663 0 0 65663 65663
12 81919 65535 0 0 65535 65535
12 81919 81918 0 0 81918 81918
12 131072 65535 0 0 65535 65535
12 131072 131071 0 0 131071 131071
12 131073 65535 0 0 65535 65535
12 131073 131072 0 0 511 511
12 131103 65535 0 0 65535 65535
12 131103 131102 0 0 131102 131102
12 131104 65535 0 0 65535 65535
12 131104 131103 0 0 131103 131103
12 131200 65535 0 0 65535 65535
12 131200 131199 0 0 131199 131199
12 196693 65535 0 0 65535 65535
12 196693 196692 0 0 196692 196692
12 262272 65535 0 0 65535 65535
12 262272 262271 0 0 262271 262271
13 65536 65535 0 0 65535 65535
13 65537 65535 0 0 65535 65535
13 65537 65536 0 0 511 511
13 65539 65535 0 0 65535 65535
13 65539 65538 0 0 65538 65538
13 65567 65535 0 0 65535 65535
13 65567 65566 0 0 65566 65566
13 65568 65535 0 0 65535 65535
13 65568 65567 0 0 65567 65567
13 65664 65535 0 0 65535 65535
13 65664 65663 0 0 65663 65663
13 81919 65535 0 0 65535 65535
13 81919 81918 0 0 81918 81918
13 131072 65535 0 0 65535 65535
13 131072 131071 0 0 131071 131071
13 131073 65535 0 0 65535 65535
13 131073 131072 0 0 511 511
13 131103 65535 0 0 65535 65535
13 131103 131102 0 0 131102 131102
13 131104 65535 0 0 65535 65535
13 131104 131103 0 0 131103 131103
13 131200 65535 0 0 65535 65535
13 131200 131199 0 0 131199 131199
13 196693 65535 0 0 65535 65535
13 196693 196692 0 0 196692 196692
13 262272 65535 0 0 65535 65535
13 262272 262271 0 0 262271 262271
14 65536 65535 0 0 65535 65535
14 65537 65535 0 0 65535 65535
14 65537 65536 0 0 511 511
14 65539 65535 0 0 65535 65535
14 65539 65538 0 0 65538 65538
14 65567 65535 0 0 65535 65535
14 65567 65566 0 0 65566 65566
14 65568 65535 0 0 65535 65535
14 65568 65567 0 0 65567 65567
14 65664 65535 0 0 65535 65535
14 65664 65663 0 0 65663 65663
14 81919 65535 0 0 65535 65535
14 81919 81918 0 0 81918 81918
14 131072 65535 0 0 65535 65535
14 131072 131071 0 0 131071 131071
14 131073 65535 0 0 65535 65535
14 131073 131072 0 0 511 511
14 131103 65535 0 0 65535 65535
14 131103 131102 0 0 131102 131102
14 131104 65535 0 0 65535 65535
14 131104 131103 0 0 131103 131103
14 131200 65535 0 0 65535 65535
14 131200 131199 0 0 131199 131199
14 196693 65535 0 0 65535 65535
14 196693 196692 0 0 196692 196692
14 262272 65535 0 0 65535 65535
14 262272 262271 0 0 262271 262271
15 65536 65535 0 0 65535 65535
15 65537 65535 0 0 65535 65535
15 65537 65536 0 0 511 511
15 65539 65535 0 0 65535 65535
15 65539 65538 0 0 65538 65538
15 65567 65535 0 0 65535 65535
15 65567 65566 0 0 65566 65566
15 65568 65535 0 0 65535 65535
15 65568 65567 0 0 65567 65567
15 65664 65535 0 0 65535 65535
15 65664 65663 0 0 65663 65663
15 81919 65535 0 0 65535 65535
15 81919 81918 0 0 81918 81918
15 131072 65535 0 0 65535 65535
15 131072 131071 0 0 131071 131071
15 131073 65535 0 0 65535 65535
15 131073 131072 0 0 511 511
15 131103 65535 0 0 65535 65535
15 131103 131102 0 0 131102 131102
15 131104 65535 0 0 65535 65535
15 131104 131103 0 0 131103 131103
15 131200 65535 0 0 65535 65535
15 131200 131199 0 0 131199 131199
15 196693 65535 0 0 65535 65535
15 196693 196692 0 0 196692 196692
15 262272 65535 0 0 65535 65535
15 262272 262271 0 0 262271 262271
16 65536 65535 0 0 65535 65535
16 65537 65535 0 0 65535 65535
16 65537 65536 0 0 511 511
16 65539 65535 0 0 65535 65535
16 65539 65538 0 0 65538 65538
16 65567 65535 0 0 65535 65535
16 65567 65566 0 0 65566 65566
16 65568 65535 0 0 65535 65535
16 65568 65567 0 0 65567 65567
16 65664 65535 0 0 65535 65535
16 65664 65663 0 0 65663 65663
16 81919 65535 0 0 65535 65535
16 81919 81918 0 0 81918 81918
16 131072 65535 0 0 65535 65535
16 131072 131071 0 0 131071 131071
16 131073 65535 0 0 65535 65535
16 131073 131072 0 0 511 511
16 131103 65535 0 0 65535 65535
16 131103 131102 0 0 131102 131102
16 131104 65535 0 0 65535 65535
16 131104 131103 0 0 131103 131103
16 131200 65535 0 0 65535 65535
16 131200 131199 0 0 131199 131199
16 196693 65535 0 0 65535 65535
16 196693 196692 0 0 196692 196692
16 262272 65535 0 0 65535 65535
16 262272 262271 0 0 262271 262271
~~~

#### File short_edge_fixed.txt

~~~text
1 65536 65535 0 0 65535 65535
1 65537 65535 0 0 65535 65535
1 65537 65536 0 0 65536 65536
1 65539 65535 0 0 65535 65535
1 65539 65538 0 0 65538 65538
1 65567 65535 0 0 65535 65535
1 65567 65566 0 0 65566 65566
1 65568 65535 0 0 65535 65535
1 65568 65567 0 0 65567 65567
1 65664 65535 0 0 65535 65535
1 65664 65663 0 0 65663 65663
1 81919 65535 0 0 65535 65535
1 81919 81918 0 0 81918 81918
1 131072 65535 0 0 65535 65535
1 131072 131071 0 0 131071 131071
1 131073 65535 0 0 65535 65535
1 131073 131072 0 0 131072 131072
1 131103 65535 0 0 65535 65535
1 131103 131102 0 0 131102 131102
1 131104 65535 0 0 65535 65535
1 131104 131103 0 0 131103 131103
1 131200 65535 0 0 65535 65535
1 131200 131199 0 0 131199 131199
1 196693 65535 0 0 65535 65535
1 196693 196692 0 0 196692 196692
1 262272 65535 0 0 65535 65535
1 262272 262271 0 0 262271 262271
2 65536 65535 0 0 65535 65535
2 65537 65535 0 0 65535 65535
2 65537 65536 0 0 511 511
2 65539 65535 0 0 65535 65535
2 65539 65538 0 0 511 511
2 65567 65535 0 0 65535 65535
2 65567 65566 0 0 511 511
2 65568 65535 0 0 65535 65535
2 65568 65567 0 0 511 511
2 65664 65535 0 0 65535 65535
2 65664 65663 0 0 511 511
2 81919 65535 0 0 65535 65535
2 81919 81918 0 0 81918 81918
2 131072 65535 0 0 65535 65535
2 131072 131071 0 0 131071 131071
2 131073 65535 0 0 65535 65535
2 131073 131072 0 0 511 511
2 131103 65535 0 0 65535 65535
2 131103 131102 0 0 511 511
2 131104 65535 0 0 65535 65535
2 131104 131103 0 0 511 511
2 131200 65535 0 0 65535 65535
2 131200 131199 0 0 511 511
2 196693 65535 0 0 65535 65535
2 196693 196692 0 0 511 511
2 262272 65535 0 0 65535 65535
2 262272 262271 0 0 511 511
3 65536 65535 0 0 65535 65535
3 65537 65535 0 0 65535 65535
3 65537 65536 0 0 511 511
3 65539 65535 0 0 65535 65535
3 65539 65538 0 0 511 511
3 65567 65535 0 0 65535 65535
3 65567 65566 0 0 511 511
3 65568 65535 0 0 65535 65535
3 65568 65567 0 0 511 511
3 65664 65535 0 0 65535 65535
3 65664 65663 0 0 511 511
3 81919 65535 0 0 65535 65535
3 81919 81918 0 0 81918 81918
3 131072 65535 0 0 65535 65535
3 131072 131071 0 0 131071 131071
3 131073 65535 0 0 65535 65535
3 131073 131072 0 0 511 511
3 131103 65535 0 0 65535 65535
3 131103 131102 0 0 511 511
3 131104 65535 0 0 65535 65535
3 131104 131103 0 0 511 511
3 131200 65535 0 0 65535 65535
3 131200 131199 0 0 511 511
3 196693 65535 0 0 65535 65535
3 196693 196692 0 0 511 511
3 262272 65535 0 0 65535 65535
3 262272 262271 0 0 511 511
4 65536 65535 0 0 65535 65535
4 65537 65535 0 0 65535 65535
4 65537 65536 0 0 511 511
4 65539 65535 0 0 65535 65535
4 65539 65538 0 0 511 511
4 65567 65535 0 0 65535 65535
4 65567 65566 0 0 511 511
4 65568 65535 0 0 65535 65535
4 65568 65567 0 0 511 511
4 65664 65535 0 0 65535 65535
4 65664 65663 0 0 511 511
4 81919 65535 0 0 65535 65535
4 81919 81918 0 0 81918 81918
4 131072 65535 0 0 65535 65535
4 131072 131071 0 0 131071 131071
4 131073 65535 0 0 65535 65535
4 131073 131072 0 0 511 511
4 131103 65535 0 0 65535 65535
4 131103 131102 0 0 511 511
4 131104 65535 0 0 65535 65535
4 131104 131103 0 0 511 511
4 131200 65535 0 0 65535 65535
4 131200 131199 0 0 511 511
4 196693 65535 0 0 65535 65535
4 196693 196692 0 0 511 511
4 262272 65535 0 0 65535 65535
4 262272 262271 0 0 511 511
5 65536 65535 0 0 65535 65535
5 65537 65535 0 0 65535 65535
5 65537 65536 0 0 511 511
5 65539 65535 0 0 65535 65535
5 65539 65538 0 0 65538 65538
5 65567 65535 0 0 65535 65535
5 65567 65566 0 0 65566 65566
5 65568 65535 0 0 65535 65535
5 65568 65567 0 0 65567 65567
5 65664 65535 0 0 65535 65535
5 65664 65663 0 0 65663 65663
5 81919 65535 0 0 65535 65535
5 81919 81918 0 0 81918 81918
5 131072 65535 0 0 65535 65535
5 131072 131071 0 0 131071 131071
5 131073 65535 0 0 65535 65535
5 131073 131072 0 0 511 511
5 131103 65535 0 0 65535 65535
5 131103 131102 0 0 131102 131102
5 131104 65535 0 0 65535 65535
5 131104 131103 0 0 131103 131103
5 131200 65535 0 0 65535 65535
5 131200 131199 0 0 131199 131199
5 196693 65535 0 0 65535 65535
5 196693 196692 0 0 196692 196692
5 262272 65535 0 0 65535 65535
5 262272 262271 0 0 262271 262271
6 65536 65535 0 0 65535 65535
6 65537 65535 0 0 65535 65535
6 65537 65536 0 0 511 511
6 65539 65535 0 0 65535 65535
6 65539 65538 0 0 65538 65538
6 65567 65535 0 0 65535 65535
6 65567 65566 0 0 65566 65566
6 65568 65535 0 0 65535 65535
6 65568 65567 0 0 65567 65567
6 65664 65535 0 0 65535 65535
6 65664 65663 0 0 65663 65663
6 81919 65535 0 0 65535 65535
6 81919 81918 0 0 81918 81918
6 131072 65535 0 0 65535 65535
6 131072 131071 0 0 131071 131071
6 131073 65535 0 0 65535 65535
6 131073 131072 0 0 511 511
6 131103 65535 0 0 65535 65535
6 131103 131102 0 0 131102 131102
6 131104 65535 0 0 65535 65535
6 131104 131103 0 0 131103 131103
6 131200 65535 0 0 65535 65535
6 131200 131199 0 0 131199 131199
6 196693 65535 0 0 65535 65535
6 196693 196692 0 0 196692 196692
6 262272 65535 0 0 65535 65535
6 262272 262271 0 0 262271 262271
7 65536 65535 0 0 65535 65535
7 65537 65535 0 0 65535 65535
7 65537 65536 0 0 511 511
7 65539 65535 0 0 65535 65535
7 65539 65538 0 0 65538 65538
7 65567 65535 0 0 65535 65535
7 65567 65566 0 0 65566 65566
7 65568 65535 0 0 65535 65535
7 65568 65567 0 0 65567 65567
7 65664 65535 0 0 65535 65535
7 65664 65663 0 0 65663 65663
7 81919 65535 0 0 65535 65535
7 81919 81918 0 0 81918 81918
7 131072 65535 0 0 65535 65535
7 131072 131071 0 0 131071 131071
7 131073 65535 0 0 65535 65535
7 131073 131072 0 0 511 511
7 131103 65535 0 0 65535 65535
7 131103 131102 0 0 131102 131102
7 131104 65535 0 0 65535 65535
7 131104 131103 0 0 131103 131103
7 131200 65535 0 0 65535 65535
7 131200 131199 0 0 131199 131199
7 196693 65535 0 0 65535 65535
7 196693 196692 0 0 196692 196692
7 262272 65535 0 0 65535 65535
7 262272 262271 0 0 262271 262271
8 65536 65535 0 0 65535 65535
8 65537 65535 0 0 65535 65535
8 65537 65536 0 0 511 511
8 65539 65535 0 0 65535 65535
8 65539 65538 0 0 65538 65538
8 65567 65535 0 0 65535 65535
8 65567 65566 0 0 65566 65566
8 65568 65535 0 0 65535 65535
8 65568 65567 0 0 65567 65567
8 65664 65535 0 0 65535 65535
8 65664 65663 0 0 65663 65663
8 81919 65535 0 0 65535 65535
8 81919 81918 0 0 81918 81918
8 131072 65535 0 0 65535 65535
8 131072 131071 0 0 131071 131071
8 131073 65535 0 0 65535 65535
8 131073 131072 0 0 511 511
8 131103 65535 0 0 65535 65535
8 131103 131102 0 0 131102 131102
8 131104 65535 0 0 65535 65535
8 131104 131103 0 0 131103 131103
8 131200 65535 0 0 65535 65535
8 131200 131199 0 0 131199 131199
8 196693 65535 0 0 65535 65535
8 196693 196692 0 0 196692 196692
8 262272 65535 0 0 65535 65535
8 262272 262271 0 0 262271 262271
9 65536 65535 0 0 65535 65535
9 65537 65535 0 0 65535 65535
9 65537 65536 0 0 511 511
9 65539 65535 0 0 65535 65535
9 65539 65538 0 0 65538 65538
9 65567 65535 0 0 65535 65535
9 65567 65566 0 0 65566 65566
9 65568 65535 0 0 65535 65535
9 65568 65567 0 0 65567 65567
9 65664 65535 0 0 65535 65535
9 65664 65663 0 0 65663 65663
9 81919 65535 0 0 65535 65535
9 81919 81918 0 0 81918 81918
9 131072 65535 0 0 65535 65535
9 131072 131071 0 0 131071 131071
9 131073 65535 0 0 65535 65535
9 131073 131072 0 0 511 511
9 131103 65535 0 0 65535 65535
9 131103 131102 0 0 131102 131102
9 131104 65535 0 0 65535 65535
9 131104 131103 0 0 131103 131103
9 131200 65535 0 0 65535 65535
9 131200 131199 0 0 131199 131199
9 196693 65535 0 0 65535 65535
9 196693 196692 0 0 196692 196692
9 262272 65535 0 0 65535 65535
9 262272 262271 0 0 262271 262271
10 65536 65535 0 0 65535 65535
10 65537 65535 0 0 65535 65535
10 65537 65536 0 0 511 511
10 65539 65535 0 0 65535 65535
10 65539 65538 0 0 65538 65538
10 65567 65535 0 0 65535 65535
10 65567 65566 0 0 65566 65566
10 65568 65535 0 0 65535 65535
10 65568 65567 0 0 65567 65567
10 65664 65535 0 0 65535 65535
10 65664 65663 0 0 65663 65663
10 81919 65535 0 0 65535 65535
10 81919 81918 0 0 81918 81918
10 131072 65535 0 0 65535 65535
10 131072 131071 0 0 131071 131071
10 131073 65535 0 0 65535 65535
10 131073 131072 0 0 511 511
10 131103 65535 0 0 65535 65535
10 131103 131102 0 0 131102 131102
10 131104 65535 0 0 65535 65535
10 131104 131103 0 0 131103 131103
10 131200 65535 0 0 65535 65535
10 131200 131199 0 0 131199 131199
10 196693 65535 0 0 65535 65535
10 196693 196692 0 0 196692 196692
10 262272 65535 0 0 65535 65535
10 262272 262271 0 0 262271 262271
11 65536 65535 0 0 65535 65535
11 65537 65535 0 0 65535 65535
11 65537 65536 0 0 511 511
11 65539 65535 0 0 65535 65535
11 65539 65538 0 0 65538 65538
11 65567 65535 0 0 65535 65535
11 65567 65566 0 0 65566 65566
11 65568 65535 0 0 65535 65535
11 65568 65567 0 0 65567 65567
11 65664 65535 0 0 65535 65535
11 65664 65663 0 0 65663 65663
11 81919 65535 0 0 65535 65535
11 81919 81918 0 0 81918 81918
11 131072 65535 0 0 65535 65535
11 131072 131071 0 0 131071 131071
11 131073 65535 0 0 65535 65535
11 131073 131072 0 0 511 511
11 131103 65535 0 0 65535 65535
11 131103 131102 0 0 131102 131102
11 131104 65535 0 0 65535 65535
11 131104 131103 0 0 131103 131103
11 131200 65535 0 0 65535 65535
11 131200 131199 0 0 131199 131199
11 196693 65535 0 0 65535 65535
11 196693 196692 0 0 196692 196692
11 262272 65535 0 0 65535 65535
11 262272 262271 0 0 262271 262271
12 65536 65535 0 0 65535 65535
12 65537 65535 0 0 65535 65535
12 65537 65536 0 0 511 511
12 65539 65535 0 0 65535 65535
12 65539 65538 0 0 65538 65538
12 65567 65535 0 0 65535 65535
12 65567 65566 0 0 65566 65566
12 65568 65535 0 0 65535 65535
12 65568 65567 0 0 65567 65567
12 65664 65535 0 0 65535 65535
12 65664 65663 0 0 65663 65663
12 81919 65535 0 0 65535 65535
12 81919 81918 0 0 81918 81918
12 131072 65535 0 0 65535 65535
12 131072 131071 0 0 131071 131071
12 131073 65535 0 0 65535 65535
12 131073 131072 0 0 511 511
12 131103 65535 0 0 65535 65535
12 131103 131102 0 0 131102 131102
12 131104 65535 0 0 65535 65535
12 131104 131103 0 0 131103 131103
12 131200 65535 0 0 65535 65535
12 131200 131199 0 0 131199 131199
12 196693 65535 0 0 65535 65535
12 196693 196692 0 0 196692 196692
12 262272 65535 0 0 65535 65535
12 262272 262271 0 0 262271 262271
13 65536 65535 0 0 65535 65535
13 65537 65535 0 0 65535 65535
13 65537 65536 0 0 511 511
13 65539 65535 0 0 65535 65535
13 65539 65538 0 0 65538 65538
13 65567 65535 0 0 65535 65535
13 65567 65566 0 0 65566 65566
13 65568 65535 0 0 65535 65535
13 65568 65567 0 0 65567 65567
13 65664 65535 0 0 65535 65535
13 65664 65663 0 0 65663 65663
13 81919 65535 0 0 65535 65535
13 81919 81918 0 0 81918 81918
13 131072 65535 0 0 65535 65535
13 131072 131071 0 0 131071 131071
13 131073 65535 0 0 65535 65535
13 131073 131072 0 0 511 511
13 131103 65535 0 0 65535 65535
13 131103 131102 0 0 131102 131102
13 131104 65535 0 0 65535 65535
13 131104 131103 0 0 131103 131103
13 131200 65535 0 0 65535 65535
13 131200 131199 0 0 131199 131199
13 196693 65535 0 0 65535 65535
13 196693 196692 0 0 196692 196692
13 262272 65535 0 0 65535 65535
13 262272 262271 0 0 262271 262271
14 65536 65535 0 0 65535 65535
14 65537 65535 0 0 65535 65535
14 65537 65536 0 0 511 511
14 65539 65535 0 0 65535 65535
14 65539 65538 0 0 65538 65538
14 65567 65535 0 0 65535 65535
14 65567 65566 0 0 65566 65566
14 65568 65535 0 0 65535 65535
14 65568 65567 0 0 65567 65567
14 65664 65535 0 0 65535 65535
14 65664 65663 0 0 65663 65663
14 81919 65535 0 0 65535 65535
14 81919 81918 0 0 81918 81918
14 131072 65535 0 0 65535 65535
14 131072 131071 0 0 131071 131071
14 131073 65535 0 0 65535 65535
14 131073 131072 0 0 511 511
14 131103 65535 0 0 65535 65535
14 131103 131102 0 0 131102 131102
14 131104 65535 0 0 65535 65535
14 131104 131103 0 0 131103 131103
14 131200 65535 0 0 65535 65535
14 131200 131199 0 0 131199 131199
14 196693 65535 0 0 65535 65535
14 196693 196692 0 0 196692 196692
14 262272 65535 0 0 65535 65535
14 262272 262271 0 0 262271 262271
15 65536 65535 0 0 65535 65535
15 65537 65535 0 0 65535 65535
15 65537 65536 0 0 511 511
15 65539 65535 0 0 65535 65535
15 65539 65538 0 0 65538 65538
15 65567 65535 0 0 65535 65535
15 65567 65566 0 0 65566 65566
15 65568 65535 0 0 65535 65535
15 65568 65567 0 0 65567 65567
15 65664 65535 0 0 65535 65535
15 65664 65663 0 0 65663 65663
15 81919 65535 0 0 65535 65535
15 81919 81918 0 0 81918 81918
15 131072 65535 0 0 65535 65535
15 131072 131071 0 0 131071 131071
15 131073 65535 0 0 65535 65535
15 131073 131072 0 0 511 511
15 131103 65535 0 0 65535 65535
15 131103 131102 0 0 131102 131102
15 131104 65535 0 0 65535 65535
15 131104 131103 0 0 131103 131103
15 131200 65535 0 0 65535 65535
15 131200 131199 0 0 131199 131199
15 196693 65535 0 0 65535 65535
15 196693 196692 0 0 196692 196692
15 262272 65535 0 0 65535 65535
15 262272 262271 0 0 262271 262271
16 65536 65535 0 0 65535 65535
16 65537 65535 0 0 65535 65535
16 65537 65536 0 0 511 511
16 65539 65535 0 0 65535 65535
16 65539 65538 0 0 65538 65538
16 65567 65535 0 0 65535 65535
16 65567 65566 0 0 65566 65566
16 65568 65535 0 0 65535 65535
16 65568 65567 0 0 65567 65567
16 65664 65535 0 0 65535 65535
16 65664 65663 0 0 65663 65663
16 81919 65535 0 0 65535 65535
16 81919 81918 0 0 81918 81918
16 131072 65535 0 0 65535 65535
16 131072 131071 0 0 131071 131071
16 131073 65535 0 0 65535 65535
16 131073 131072 0 0 511 511
16 131103 65535 0 0 65535 65535
16 131103 131102 0 0 131102 131102
16 131104 65535 0 0 65535 65535
16 131104 131103 0 0 131103 131103
16 131200 65535 0 0 65535 65535
16 131200 131199 0 0 131199 131199
16 196693 65535 0 0 65535 65535
16 196693 196692 0 0 196692 196692
16 262272 65535 0 0 65535 65535
16 262272 262271 0 0 262271 262271
~~~

</details>
