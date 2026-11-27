#!/usr/bin/env python3
"""Compile independent FP4 decode schedules for only the EP8 MiMo L1."""
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

args=sys.argv[1:]
source=None
receipt=None
for arg in args:
    if not arg.endswith('/kernel.cu'):continue
    p=Path(arg);code=p.read_text()
    if 'sm89_fp8_fp4_mega_moe_l1<Builder>' not in code:continue
    match=re.search(r'using Builder = deep_gemm::MegaMoEFp8Fp4Gemm1Kernel<([^;]+)>;',code)
    assert match
    params=[x.strip() for x in match.group(1).split(',')]
    if params[2]!='2048' or params[9]!='384' or params[11]!='8' or params[15]!='10240':continue
    source=p
    trial=os.environ.get('DG_MIMO_W4A8_TUNING','base-new')
    group=4 if 'decode4' in trial else 2 if 'decode2' in trial or 'interleave2' in trial else 1
    interleave=int('interleave' in trial)
    maximum=16 if 'm16' in trial else 32
    args+=['--resource-usage',f'-DDG_MIMO_DECODE_GROUP={group}',
           f'-DDG_MIMO_DECODE_INTERLEAVE={interleave}',f'-DDG_MIMO_DECODE_MAX_M={maximum}']
    receipt={'trial':trial,'decode_group':group,'interleave':bool(interleave),'maximum_warp_m':maximum,
             'builder':params,'generated_source_sha256':hashlib.sha256(code.encode()).hexdigest(),
             'kernel_arithmetic_changed':False,'k_accumulation_order_changed':False}
    break
if source is None:
    os.execv('/usr/local/PPU_SDK/bin/hgcc',['/usr/local/PPU_SDK/bin/hgcc',*args])
else:
    result=subprocess.run(['/usr/local/PPU_SDK/bin/hgcc',*args],stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
    source.with_suffix('.resource.log').write_bytes(result.stdout)
    source.with_suffix('.trial.json').write_text(json.dumps(receipt,indent=2)+'\n')
    sys.stdout.buffer.write(result.stdout)
    sys.exit(result.returncode)
