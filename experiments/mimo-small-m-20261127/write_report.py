"""Render measured results without changing or rounding the underlying JSON."""
import json
from pathlib import Path

root = Path(__file__).resolve().parent
full = json.loads((root / 'full-summary.json').read_text())
micro = json.loads((root / 'micro-summary.json').read_text())
rows = full['repeatability']
lines = [
    'MiMo-V3 W4A8 小 M 与 FP4 解包/MMA 流水实验，2026-11-27',
    '',
    '结论：组合候选正确性通过，完整模型吞吐较原版约增加 0.7%～0.9%。',
    '相对已有 RollingK32，新增小 M 改动在 batch/rank=8 多约 0.36%；batch/rank=32 无可辨认增量。',
    '候选保留为显式实验开关，未把未获益的参数设为默认。',
    '',
    '测量范围',
    '8×ZW-M890P，TP8/EP8/attention-DP8，W4A8 group128，shared expert overlap 开启。',
    'CUDA Graph 开启；完整 target 模型的全部 attention、46 个 MoE 层、shared expert、LM head 均计时。',
    'KV 长度16384，Verify4；每 rank batch 为8/32，全局请求数为64/256，实际 verify query rows 为256/1024。',
    '权重是此前确认的 seed42 随机测试 checkpoint /mimo/MiMo-V3，KV 为固定种子合成数据。',
    '吞吐按每请求接受3.25 token折算：全局batch×3.25/step秒。没有实际 draft model 或接受率测量。',
    '这里是完整目标模型 forward 的端到端计时，不含 HTTP 排队、调度、draft生成及真实文本生成过程。',
    '原版与组合候选各独立启动2次，每次每个batch 30次测量；表中先平均step耗时，再折算吞吐。',
    '单用 RollingK32 和仅小 M 候选各启动1次，增量较小时应考虑跨运行波动。',
    '',
    '完整模型结果',
    '配置\tbatch/rank\tstep(ms)\t全局token/s\t每卡token/s\t相对原版吞吐变化\t独立运行数',
]
labels = {'base':'原版', 'rolling':'仅RollingK32', 'small-m':'仅小M+decode2', 'combined':'小M+decode2/大M RollingK32'}
for name in ('base', 'rolling', 'small-m', 'combined'):
    for batch in ('8', '32'):
        p = rows[name][batch]
        lines.append(f"{labels[name]}\t{batch}\t{p['mean_step_ms']:.5f}\t{p['global_tokens_per_second']:.2f}\t{p['per_card_tokens_per_second']:.2f}\t{p['gain_percent_vs_base']:+.3f}%\t{p['independent_runs']}")
lines += [
    '', '正确性与 Graph',
    '组合候选2次完整模型运行，2个batch×8rank的logits每次都与原W4A8参考逐位一致，max_abs_error=0。',
    '输入token哈希与采样KV指纹相同；全部46个MoE层的专家权重均为uint8打包FP4。',
    '单层模型路由、随机路由两种输入，在32/128 token/rank下各8rank，输出与原版逐位一致。',
    'Graph输出也与eager逐位一致；原有w4a8_group128_decode[mimo_v3]回归在8rank全部通过。',
    '该回归覆盖16/32/64/128/0 token、空rank、无效专家ID、复制专家、不同K128量化尺度，',
    '以及Graph replay时原地修改路由、清零路由权重、清零输入。fast_math=False回归也保持原设置。',
    '上述检查证明本次实现相对W4A8基线的一致性；随机checkpoint不用于评估文本质量。',
    '', 'timeline 核查',
    '基线、RollingK32、小M、组合候选均有profile。每个rank目标区间内只有1次Graph launch，',
    '没有capture API，没有非目标GPU事件重叠，且恰好46个L1和46个L2，覆盖完整forward。',
]
for batch in ('8', '32'):
    base = full['runs']['full-base-repeat1']['points'][batch]['profile']
    candidate = full['runs']['full-combined']['points'][batch]['profile']
    a, b = base['mean_rank_l1_sum_ms'], candidate['mean_rank_l1_sum_ms']
    lines.append(f'batch/rank={batch}: 每rank 46层L1累计耗时的rank均值 {a:.4f} → {b:.4f} ms，减少{100*(1-b/a):.2f}%。')
lines += [
    'L1累计耗时会与shared expert重叠，不能作为独占关键路径占比，也不能直接等量折算总延时。',
    '', '实际改动',
    'DeepGEMM主机侧：仅对EP8、E384、H2048、I5120、capacity128、decode≤128的MiMo路径生效。',
    'M16把warp负责的N从64减到32，主机侧同步推导threads、SMEM与协作驻留数量。',
    'FP4主循环：把独立N片段分组，先发出2个FP4 identity MMA，再转换为FP8；尝试过交错消费。',
    'M32沿用原有RollingK32片段策略；没有修改K累加顺序、FP4解码数值、E5M2舍入、BF16舍入、SiTU或路由算法。',
    '代码基于交付upstream DeepGEMM 99a82d1；实测内核源提交56654944e66e222ef99301ed59874b6802f74d7d。',
    'SGLang维持1b9e599397f54a6ca4d645d7179fd8cbd8edc4fe。本次内核优化未改SGLang。',
    '', '单层筛选结果（不是完整模型性能）',
    '配置\ttoken/rank\t完整MoE pipeline(us)\tL1均值(us)\t相对同机原版pipeline减少',
]
selected = ['base', 'base-new', 'decode2', 'decode4', 'interleave2', 'warp32', 'warp32-decode2-m16', 'rolling', 'warp32-decode2-m16-rolling-large']
for name in selected:
    for tokens in (32, 128):
        p = micro['groups']['main'][name][f'model-{tokens}']
        lines.append(f"{name}\t{tokens}\t{p['pipeline_max_rank_median_us']:.3f}\t{p['l1_mean_us']:.3f}\t{p.get('pipeline_reduction_percent',0):+.3f}%")
lines += [
    '仅FP4解包分组、交错或cache scale的独立收益小；某些参数反而回退。',
    '把窄warp同时用于M32时，实际驻留grid由156降到78，单层MoE约慢10%～11%，已排除。',
    'N512、减少stage等候选也没有胜出；全部候选原始数据见micro-summary.json。',
    '', '复现与文件',
    '本地源码：/root/ppu/mimo/DeepGEMM-small-m-20261127，分支gyh/mimo-small-m-20261127。',
    '本地结果：/root/ppu/mimo/validation-022；源码实验目录保留全部脚本、配置与汇总结果。',
    '运行节点172.16.1.80，容器gyh_mimo_overlap_019，工作目录在容器内/mimo。',
    '镜像ID sha256:943316a46fb8fdeecb932c0cf66f44966472910a81827b04deb338b4748d8e7b。',
    '私有构建package/v3对应内核提交5665494，完整二进制SHA256与导入凭据见provenance.json和各运行candidate-import-rank*.json。',
    '容器内执行：bash /mimo/validation-022/run_full.sh baseline <新输出目录>',
    '容器内执行：bash /mimo/validation-022/run_full.sh combined <新输出目录>',
    '脚本会确认8卡空闲，保留Graph，固定相同输入，检查参考logits，并导出profile。',
    '设备宏通过hgcc_opt.py注入；宏不在原生JIT cache key中，必须每种trial使用独立缓存。',
    '不要在已运行进程内切换DG_MIMO_W4A8_TUNING，也不要在进程使用时覆盖私有_C.so。',
    '仅复制测试文件不能替代依赖构建：先同步源码及固定子模块，使用build_deepgemm.py构建和解包私有wheel。',
    'full-summary.json保留逐次计时与Graph检查；micro-summary.json保留所有候选的准确资源和性能。',
    'full-jit-receipts-rank0.json保留生成源码SHA与编译器资源记录。',
    'timeline（8rank合并，完整GPU时段）：',
]
for batch in (8, 32):
    lines.append(str(root / f'full-combined/profile/points/decode_b{batch}_kv16384_verify4/merged.trace.json.gz'))
lines.append('raw trace仍在远端同名目录；本地归档保留裁剪后的trace、合并trace、边界证据和计时结果。')
(root / 'RESULTS.txt').write_text('\n'.join(lines) + '\n')
print(root / 'RESULTS.txt')
