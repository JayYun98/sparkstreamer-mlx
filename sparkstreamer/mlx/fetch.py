"""Read block 0 only from the separately licensed H3 release."""
import json, subprocess, struct, sys
from pathlib import Path
import numpy as np

URL = 'https://huggingface.co/alibabagroup/SparkStreamer-H3-33B-158F-4Step-FP8/resolve/main/merged/transformer/diffusion_pytorch_model-00001-of-00010.safetensors'


def fetch(a, b):
    data = subprocess.check_output(['curl','-fsSL','--max-time','40','--max-filesize',str(max(8192,b-a)),'-r',f'{a}-{b-1}', URL+f'?start={a}'])
    assert len(data)==b-a
    return data


if __name__ == '__main__':
    if len(sys.argv)!=2:
        sys.exit("Pass a destination .npz path outside the checkout")
    dest=Path(sys.argv[1]).resolve()
    if dest.is_relative_to(Path(__file__).resolve().parents[2]) or dest.suffix!='.npz':
        sys.exit("Choose an external .npz file")
    raw = fetch(0, 262144)
    offset = 8 + struct.unpack('<Q',raw[:8])[0]
    header = json.loads(raw[8:offset])
    weights = {}
    for name, spec in header.items():
        if not name.startswith('blocks.0.attn.rola.'):
            continue
        print(name, spec, flush=True)
        a,b = spec['data_offsets']
        assert b-a < 1000000
        dtype = {'BF16':'<u2','F32':'<f4','F16':'<f2'}[spec['dtype']]
        arr = np.frombuffer(fetch(offset+a,offset+b), dtype).reshape(spec['shape'])
        if spec['dtype']=='BF16':
            arr = (arr.astype('<u4') << 16).view('<f4')
        weights[name.split('rola.')[1]] = arr.astype('f')
    assert len(weights)==4
    with dest.open('xb') as f:
        np.savez(f, **weights)
