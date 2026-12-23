# SPDX-License-Identifier: Apache-2.0
"""Run from repository root with MLX_ENABLE_TF32=0 python -m sparkstreamer.mlx.benchmark WEIGHTS.npz"""
import json
import os
import statistics
import sys
import time
from types import SimpleNamespace
from unittest.mock import patch

import mlx.core as mx
import numpy as np
import torch
from ..serving import rola
from .rola import RoLA

def verify(weights, model):
    rng = np.random.default_rng(319)
    cfg = rola.SparkARServingRoLaConfig(provider='torch', enabled=True)
    layer = rola.SparkARServingRoLa(128,56,cfg)
    layer.load_state_dict({k:torch.tensor(v) for k,v in weights.items()})
    def unexpected(*args,**kwargs):
        raise AssertionError('unexpected Triton call')
    stub = SimpleNamespace(can_fuse=unexpected,fused_gate=unexpected,fused_rope_prope=unexpected)
    errors=[]
    for n,m,p in [(79,295,11),(256,2048,64),(17,35,18),(64,192,64)]:
        a=[rng.standard_normal((1,3,t,128),dtype=np.float32) for t in (n,m,m)]
        with torch.no_grad(), patch.dict(sys.modules,{'sparkstreamer.serving.attention':stub}):
            q,k,v=map(torch.tensor,a)
            params=dict(prefix_rows=p,current_key_start=m-n)
            ref=layer(q,k,v,**params)
            route=rola.build_rola_block_map(q,k,config=cfg,**params)[0]
        q,k,v=map(mx.array,a)
        past=model.append(k[:,:,:m-n],v[:,:,:m-n])
        kv=model.append(k[:,:,m-n:],v[:,:,m-n:],past)
        out,mask=model(q,kv,p)
        np.testing.assert_array_equal(np.array(mask),route.numpy())
        np.testing.assert_allclose(np.array(out),ref.numpy(),atol=3e-5,rtol=3e-5)
        errors.append(float(np.max(abs(np.array(out)-ref.numpy()))))
    return errors


def measure(model, n):
    mx.random.seed(314)
    q,k,v=[mx.random.normal((1,56,t,128)) for t in (n,3*n+64,3*n+64)]
    past=model.append(k[:,:,:-n],v[:,:,:-n])
    ck,cv=k[:,:,-n:],v[:,:,-n:]
    mx.eval(q,k,v,past.key,past.value,past.summary,ck,cv)
    cases={'full':lambda:model(q,model.append(k,v),64)[0],
           'cached':lambda:model(q,model.append(ck,cv,past),64)[0],
           'dense':lambda:mx.fast.scaled_dot_product_attention(q,k,v,scale=128**-.5)}
    baseline=cases['full']()
    err=mx.max(mx.abs(baseline-cases['cached']())).item()
    if not err < 3e-5:
        raise ValueError(f"cache mismatch: {err}")
    times={key:[] for key in cases}
    for i in range(8):
        for key in list(cases)[::1 if i%2 else -1]:
            start=time.perf_counter()
            result=cases[key]()
            mx.eval(result)
            elapsed=(time.perf_counter()-start)*1000
            if i: times[key].append(round(elapsed,3))
            if not mx.isfinite(result).all().item():
                raise ValueError("nonfinite output")
    return dict(heads=56,rows=n,cache_error=err,ms=times,median={k:statistics.median(t) for k,t in times.items()})


if __name__=='__main__':
    if os.environ.get('MLX_ENABLE_TF32')!='0' or not mx.metal.is_available():
        sys.exit("Set MLX_ENABLE_TF32=0 and use a Metal GPU")
    mx.set_default_device(mx.gpu)
    weights=dict(np.load(sys.argv[1],allow_pickle=False))
    model=RoLA({k:mx.array(v) for k,v in weights.items()})
    print(json.dumps(dict(device=mx.device_info()['device_name'],mlx=mx.__version__,
                          errors=verify(weights,model),runs=[measure(model,n) for n in (512,2048,4096)]),indent=2))
