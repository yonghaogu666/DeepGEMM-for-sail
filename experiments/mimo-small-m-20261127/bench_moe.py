"""Validate and measure one native layer before testing the complete model."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import sys

import torch
import torch.distributed as dist

ROOT=Path('/mimo/validation-022')


def digest(x):return hashlib.sha256(x.contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()


def main(args):
    rank=int(os.environ['RANK']);world=int(os.environ['WORLD_SIZE'])
    assert world==8
    torch.cuda.set_device(int(os.environ['LOCAL_RANK']))
    os.environ['DG_MIMO_W4A8_TUNING']=args.trial
    cache=Path('/tmp/gyh-mimo022-jit')/args.trial/f'rank{rank}'
    os.environ['DG_JIT_CACHE_DIR']=str(cache)
    os.environ['SGLANG_DG_CACHE_DIR']=str(cache)
    if args.trial!='base':os.environ['DG_JIT_HGCC_COMPILER']=str(ROOT/'hgcc_opt.py')
    import deep_gemm as dg
    assert ('/package/' in dg.__file__)==(args.trial!='base'),dg.__file__
    from safetensors import safe_open
    sys.path.insert(0,'/mimo/validation-019/dg-tests')
    from test_mega_moe import _process_group,_all_gather,MegaMoECase
    from test_mega_moe_precisions import reference
    from sglang.srt.layers.quantization.mxfp4_ekk_moe import dequantize_mxfp4_to_fp8
    micro=ROOT/'micro'
    if os.environ.get('MIMO_MICRO_GROUP'):micro/=os.environ['MIMO_MICRO_GROUP']
    out=micro/args.trial/args.routing;out.mkdir(parents=True,exist_ok=True)
    with _process_group() as group,torch.inference_mode():
        model=Path('/mimo/MiMo-V3')
        index=json.loads((model/'model.safetensors.index.json').read_text())['weight_map']
        def load(name):
            key='model.layers.1.ffn.experts.'+name
            with safe_open(model/index[key],framework='pt',device='cpu') as f:
                return f.get_slice(key)[rank*48:(rank+1)*48].contiguous().cuda()
        raw=[(load('w13_weight'),load('w13_weight_scale_inv')),
             (load('w2_weight'),load('w2_weight_scale_inv'))]
        packed=dg.transform_weights_for_w4a8_mega_moe(*raw)
        fp8=[dequantize_mxfp4_to_fp8(*pair) for pair in raw]
        refs=[q.float()*sf.repeat_interleave(128,1).repeat_interleave(128,2) for q,sf in fp8]
        del raw,fp8
        workspace=dg.get_symm_buffer_for_mega_moe(group,384,128,8,2048,5120,
                     mma_type='fp8xfp4',quantization='blockwise',activation='situ')
        case=MegaMoECase('mimo_small_m',2048,5120,384,8,128,activation='situ',
                         precision='w4a8',activation_group_size=128,worlds=(8,))
        for tokens in args.tokens:
            total=tokens*8
            gen=torch.Generator().manual_seed(20261127+total)
            global_x=(torch.randn((total,2048),generator=gen)*.1).bfloat16()
            if args.routing=='model':
                t=torch.arange(total)[:,None]%tokens;j=torch.arange(8)[None,:]
                global_ids=(j*48+(t+j)%48).to(torch.int32)
                global_w=torch.full((total,8),.125)
            else:
                global_ids=torch.rand((total,384),generator=gen).topk(8,dim=-1).indices.to(torch.int32)
                global_w=torch.randn((total,8),generator=gen).softmax(-1)
            sl=slice(rank*tokens,(rank+1)*tokens)
            x=global_x[sl].contiguous().cuda();ids=global_ids[sl].contiguous().cuda()
            weights=global_w[sl].contiguous().cuda();y=torch.empty_like(x)
            expected=reference(case,_all_gather(x[:8]),_all_gather(ids[:8]),_all_gather(weights[:8]),*refs,rank,8)
            def forward():
                dg.mega_moe_pre_dispatch(x,ids,weights,workspace.x,workspace.x_sf,
                    workspace.topk_idx,workspace.topk_weights,num_tokens=tokens,mma_type='fp8xfp4')
                dg.fp8_fp4_mega_moe(y,*packed,workspace,activation='situ',situ_beta=4.,situ_linear_beta=25.,fast_math=True)
            for _ in range(3):forward()
            torch.cuda.synchronize()
            from deep_gemm.testing import calc_diff
            error=float(calc_diff(y[:8],expected));assert error<.0015,error
            eager=y.clone()
            graph=torch.cuda.CUDAGraph()
            dist.barrier()
            with torch.cuda.graph(graph):
                for _ in range(16):forward()
            for _ in range(5):graph.replay()
            torch.cuda.synchronize();assert torch.equal(y,eager)
            golden=micro/'base'/args.routing/f'y-t{tokens}-rank{rank}.pt'
            if args.trial=='base':torch.save(y.cpu(),golden)
            else:
                target=torch.load(golden,weights_only=True);actual=y.cpu()
                if not torch.equal(actual,target):
                    delta=actual.float()-target.float()
                    failure={'trial':args.trial,'tokens':tokens,'rank':rank,'max_abs':float(delta.abs().max()),
                             'relative_l2':float(delta.norm()/target.float().norm()),
                             'different_elements':int((actual!=target).sum()),'reference_error':error}
                    (out/f'failed-t{tokens}-rank{rank}.json').write_text(json.dumps(failure,indent=2)+'\n')
                    raise AssertionError(f'Candidate differs from native baseline: {failure}')
            times=[]
            for _ in range(30):
                dist.barrier();torch.cuda.synchronize()
                begin,end=(torch.cuda.Event(enable_timing=True) for _ in range(2))
                begin.record();graph.replay();end.record();end.synchronize()
                times.append(begin.elapsed_time(end)*1000/16)
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                    torch.profiler.ProfilerActivity.CUDA]) as prof:
                graph.replay();torch.cuda.synchronize()
                graph.replay();torch.cuda.synchronize()
            prof.export_chrome_trace(str(out/f't{tokens}-rank{rank}.trace.json.gz'))
            record={'rank':rank,'trial':args.trial,'routing':args.routing,'tokens_per_rank':tokens,
                    'graph':True,'graph_bit_identical_to_eager':True,'bit_identical_to_base':True,
                    'reference_normalized_squared_error':error,'pipeline_us_per_forward':times,
                    'global_hashes':{'x':digest(global_x),'ids':digest(global_ids),'weights':digest(global_w)},
                    'deepgemm_import':dg.__file__,'cuda_graph_forwards':16}
            (out/f't{tokens}-rank{rank}.json').write_text(json.dumps(record,indent=2)+'\n')
            if rank==0:print('COMPLETED',args.trial,args.routing,tokens,statistics.median(times),flush=True)
            del graph
            dist.barrier()
        workspace.destroy()


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--trial',required=True)
    p.add_argument('--routing',choices=['model','random'],default='model')
    p.add_argument('--tokens',type=int,nargs='+',default=[32,128])
    main(p.parse_args())
