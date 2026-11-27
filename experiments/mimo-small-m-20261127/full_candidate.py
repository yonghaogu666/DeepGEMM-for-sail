"""Run the complete model with an explicitly selected private DeepGEMM build."""
from pathlib import Path


def worker(server_args,port_args,rank,config,out):
    import hashlib
    import json
    import os
    import sys
    import torch
    torch.cuda.set_device(rank)
    root=Path('/mimo/validation-022')
    trial=os.environ['DG_MIMO_W4A8_TUNING']
    cache=Path('/tmp/gyh-mimo022-full')/trial/f'rank{rank}'
    target=cache/'cache';target.mkdir(parents=True,exist_ok=True)
    common=Path('/mimo/sglang-adapt-moe/.work/deepgemm-cache/cache')
    for entry in common.iterdir():
        link=target/entry.name
        if entry.is_dir() and 'w4a8_mega_moe_dispatch_gemm1' not in entry.name and (entry/'kernel.hgbin').is_file() and not link.exists():
            link.symlink_to(entry,target_is_directory=True)
    os.environ['DG_JIT_CACHE_DIR']=str(cache)
    os.environ['SGLANG_DG_CACHE_DIR']=str(cache)
    os.environ['DG_JIT_HGCC_COMPILER']=str(root/'hgcc_opt.py')
    import deep_gemm as dg
    assert '/validation-022/package/' in dg.__file__,dg.__file__
    receipt={'rank':rank,'trial':trial,'deepgemm_import':dg.__file__,
             'deepgemm_extension':dg._C.__file__,
             'extension_sha256':hashlib.sha256(Path(dg._C.__file__).read_bytes()).hexdigest(),
             'compiler_wrapper':os.environ['DG_JIT_HGCC_COMPILER'],
             'cache':str(cache),'algorithm_changes':False}
    Path(out,f'candidate-import-rank{rank}.json').write_text(json.dumps(receipt,indent=2)+'\n')
    sys.path.insert(0,'/mimo/validation-019')
    import bench_fixed
    bench_fixed.worker(server_args,port_args,rank,config,out)


if __name__=='__main__':
    from tools.model_runner_bench import runner
    from tools.model_runner_bench.__main__ import main
    runner.worker=worker
    raise SystemExit(main())
