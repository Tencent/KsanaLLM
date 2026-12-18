# QSA 参考实现语义（sglang PR #36497, HEAD 9b2aee2283）— C3 实施用

来源：`/data1/xingjinglu/sglang` branch `36497_qwen3.8_next_flash`。以下为逐条核对过的公式与形状，供 `qsa_attention.cpp` 对拍使用。`qsa/dsa_indexer.py` 是**另一个**变体（tokenwise / Qwen3Next-DSA），Qwen4-Exp 不用。

## 1. QSAIndexer 构造与权重

`qsa/qsa_indexer.py:42-118`。字段：`index_n_heads`（4）、`index_kv_heads`（**必须 1**）、`index_head_dim`（128）、`token_topk = indexer_budget`（2048）、`compress_ratio`（4，**必须 >= 2**）、`block_topk = token_topk // compress_ratio`（**必须恰为 512 或 2048**，**512**）。`rotary_emb` 必传，且就是**主注意力层自己的 rope 实例**（`models/qwen4_exp.py:1502`），约束 `0 < rotary_dim <= index_head_dim`。

| 权重 | 形状 | dtype | 说明 |
|---|---|---|---|
| `index_qk_proj.weight` | `[(index_n_heads + 1) * index_head_dim, hidden_size]` | model dtype | **replicated**，无 bias，行主序 `[out, hidden]` |
| `q_layernorm.weight` | `[index_head_dim]` | model dtype | Gemma（kernel 内做 `1 + w`） |
| `k_layernorm.weight` | `[index_head_dim]` | model dtype | 同上 |

Gemma norm：`out = x * rsqrt(mean(x^2) + eps) * (1 + w)`，fp32 归约，存储 dtype 只舍入一次。

## 2. 前向链（indexer）

入口 `models/qwen4_exp.py:1529-1534`。`hidden_states` `[T, hidden]`；`positions` 文本为 `[T]` int64，VL 为 `[3, T]`。

**2.0 行数归一与逻辑位置**（`qsa_indexer.py:538-596`）
- paged（decode / target_verify / draft_extend）：`logical_positions = decode_logical_positions`，否则 `get_seqlens_expanded() - 1`。
- extend：`logical_positions = forward_batch.positions.flatten()`。
- `num_valid_tokens = token_to_batch_idx.numel()` 为准；三者截断到该长度（丢弃 DP 填充行）。
- `state_slots` = `pending_ring_slots`，int64 `[num_valid_tokens]`。
- decode 侧 `q_heads_padded = ((index_n_heads + 7) // 8) * 8`；extend 侧 None。

**2.1 index Q/K 投影 + Gemma norm + RoPE + raw-K ring 落盘**（`project_qk`，`:159-209`；kernel `kernels/jit/csrc/attention/qsa_indexer.cuh:227-275`）

融合路径条件（`:120-132`）：CUDA、bf16/fp16、`index_head_dim ∈ {64,128,256}`、`rotary_dim` 偶数、非 `mrope_interleaved_glm`、`len(mrope_section) ∈ {0,3}`、`cos_sin_cache` 为 fp32。

`launch_qsa_index_q_prep` 参数顺序：`qk [T,(n+1)*D]`、`positions[1,T]|[3,T]` int64、`cos_sin_cache [cap, rotary_dim]` **fp32**、`axis_map [rotary_dim/2]` int32、`q_layernorm.weight`（**传 w，不传 1+w**）、`cache_loc [T]` int64、`key_state_buffer [ring_slots,D]`（写）、`rope_position_buffer [ring_slots,3]` int64（写）、`num_q_heads / rotary_dim / eps / is_neox / q_heads_padded`。

内核逐步：
1. `ax = a < num_axes ? a : 0` —— 单轴输入把 axis 0 复制到三轴。
2. Gemma norm（flashinfer partial 布局：vec 8，线程 t 求和 `[8t, 8t+8)`，xor butterfly warp reduce），与 eager `gemma_rmsnorm` 逐位一致。
3. MRoPE：NeoX 配对 `(d, d+half)`，`half = rotary_dim/2`，`axis_map[pair]` 选轴；`d >= rotary_dim` 原样透传。
4. **raw** K 行 `qk[t, n*D:(n+1)*D]` 直写 `key_state_buffer[cache_loc[t]]` —— **不 norm、不 rope**。
5. `rope_position_buffer[loc*3 + a] = pos[a]`，a ∈ 0..2。

返回 `q_out [T, q_heads_padded, D]`，`q_heads_padded` 之外的 head 在 kernel 内补零（对 head-sum 贡献 `relu(0)=0`）。

eager 路径（`:204-209`）：`q = q_layernorm(q_raw.reshape(-1,D)).reshape(-1,n,D)` 再 `apply_rope`；`apply_rope`（`:406-438`）= `cos_sin` 取前 `rotary_dim/2`，`apply_rotary_emb` 标准 `o1=x1*cos-x2*sin, o2=x2*cos+x1*sin`，再 `cat([rotated, x[..., rotary_dim:]], -1)`。

`_rope_axis_map`（`:134-157`）：
- 无 `mrope_section` → 全 0
- `mrope_interleaved`：`axis_map[(pair%3==1) & (pair < s1*3)] = 1`；`axis_map[(pair%3==2) & (pair < s2*3)] = 2`
- 分段：`axis_map[s0:s0+s1] = 1`，`axis_map[s0+s1:] = 2`

`cos_sin_cache` 布局 = `cat([cos, sin], -1)`，宽 `rotary_dim`，CUDA 上 fp32；`rotary_dim = head_dim * partial_rotary_factor`（factor < 1 时）；Qwen4-Exp `is_neox_style=True`。

**2.2 压缩 K 构造**（`update_key_state_and_compress`，`:287-366`）

extend 分支（chunk 按 group 对齐，组成员全在本 forward 内）：
```
member_rows = metadata.compress_member_rows        # [G] token 行号
group_locs  = member_rows[:, None] + arange(ratio) # [G, ratio]
source_keys = token_k ; source_rope = extend_rope_matrix  # [T,3] int64
```
paged/eager 分支（行最多完成一个 group，成员 = 待决 ring 窗口）：
```
group_locs  = metadata.compress_group_ring_locs    # [G, ratio] ring slot
source_keys = key_state_buffer(layer)              # [ring_slots,1,D]
source_rope = rope_position_buffer                 # [ring_slots,3]
```
`launch_qsa_index_k_compress` 参数：`key_state_buffer [N,D]`、`group_locs [G,ratio]` **int32**、`rope_position_buffer [N,3]` int64、`cos_sin_cache` fp32、`axis_map` int32、`weight [D]`、`write_locs [G]` **int32**、`compressed_k_buffer [compressed_slots,D]`（就地写）、`compress_ratio / rotary_dim / eps / is_neox`。一 warp 一个 group。

内核数学（`qsa_indexer.cuh:313-370`）：
1. `loc0 = group_locs[g][0]`
2. fp32 顺序累加 ratio 个成员，乘 `1/ratio`，**舍入到存储 dtype**（等价 `float().mean(1).to(dtype)`）
3. 对已舍入的均值做 Gemma RMSNorm
4. MRoPE 用 `rope_position_buffer[loc0*3 + a]` —— 即**组内第一个成员**的坐标
5. 写 `compressed_k_buffer[write_locs[g]]`

eager 等价（`:360-366`）：`pooled = key_groups.float().mean(dim=1).to(dtype)`；`k_layernorm(pooled)`；rope 位置取 `source_rope[group_locs[:,0]]`。

CUDA-graph 压缩（`:368-397`）：成员取 `graph_ring_group_locs [rows,ratio]`，目标 `graph_write_locs [rows]`；**非边界行写 compressed slot 0**（保留的 inert dump）。

**2.3 decode 选择**（`select_decode_tokens`，`:496-536`）
- `compressed_cache` `[pages, 16, 1, 128]` bf16（`compressed_page_size = page_size/ratio = 64/4 = 16`）
- `compressed_page_table` `[rows, max_pages]` int32，元素是**完整 KV page id**
- `compressed_lengths` `[rows]` = `seq_len // ratio`
- `max_model_len = page_table.shape[1] * compressed_page_size`

MQA decode（tilelang `qsa/mqa.py:206-279`）：`q` 转 bf16 并 pad 到 `max(8, ceil(H/8)*8)`，形 `[batch,1,kernel_heads,D]`；要求 `page_size >= 8 && 64 % page_size == 0`，`GROUP=64`、`sub_pages = 64 // page_size = 4`；每 64-token 组 gather 4 个 sub-page，`k_shared @ q_shared^T` → `[64, heads]` fp32 → `relu` → head 维求和 → `Logits[bx, group*64+token] = reduced[token] / Scale`（`position < context_len` 之外保持预填的 `-inf`）。
`Scale = sqrt(index_head_dim)`，**不是** `1/sqrt(D)`。torch 断言式：`logits[b,n] = sum_h relu(q[b,h,:]·k[b,n,:]) / sqrt(D)`。

top-k：CUDA 且 `block_topk == 512` 时直接调 JIT `fast_topk(logits, compressed_lengths.to(int32), topk=512, row_starts=None)`；否则 `qsa_fast_topk(logits, zeros, compressed_lengths, topk=block_topk)`。语义：行 b 在 `score[b, row_starts[b] : row_starts[b]+lengths[b]]` 内取 top-512，返回**行内相对** int32 索引，超出长度补 `-1`，**行内顺序未定义但有效项必在 `-1` 之前**。

展开：`expand_qsa_block_indices(block_indices, logical_positions, seqlens_int32, ratio, token_topk)` → `[rows, token_topk + ratio - 1]` int32。

**2.4 prefill 选择**（`select_prefill_tokens`，`:440-494`）

行分块 `row_chunk_size`（`:32-39`）：`block_q = max(1, 128//heads)`；`bytes_per_row = keys*4`；`max_padded_rows = max(block_q, 134217728 // bytes_per_row)`，再向下取 block_q 整数倍；返回 `min(rows, max_padded_rows)`。目的：把 fp32 `[rows, keys]` logits 工作区限制在 128 MiB。top-k 逐行独立，分块不改变结果。

MQA prefill（tilelang `mqa.py:122-177`，launcher `:282-329`）：`block_q = max(1,128//heads)`、`block_n=64`、`num_stages=3`、`threads=512`；`padding = (-rows) % block_q`；`q` 补零、`starts/ends` **复制末元素**补齐。内核算 `start_min = min_qi min(Starts, keys)`、`end_max = max_qi min(Ends, keys)`，`ni` 循环 `ceil((end_max-start_min)/block_n)`，`k_shared @ q_shared^T` → `[block_n, block_q*heads]` fp32 → `max(·,0)` → head 求和 → 写 `Logits[row_base+qi, start_min+ni*block_n+n]`。出核后 `logits.div_(sqrt(head_dim))`，再跑 mask kernel（`mqa.py:180-198`，`threads=512`、`block_k=4096`）：`column < Starts[bx] || column >= Ends[bx]` → `Logits[bx,column] = -inf`。

> **移植注意（agent 未能证实 TileLang 是否自动加谓词）**：mask kernel 源码无 `column < keys` 保护，`keys % 4096 != 0` 时会越界写下一行行首；prefill GEMM 也按 `block_n` 对齐访问 `[start_min, ...)` 而无显式 `keys` 截断。**C++/CUDA 移植必须显式 clamp 两处**。

**2.5 展开到 token 索引**（triton `qsa/kernel.py:150-221`，`OUTPUT_BLOCK_SIZE = next_pow2(final_topk)`，`num_warps=8`）
```
source_block_cols = cols // ratio ; offsets = cols % ratio
blocks   = block_indices[row, source_block_cols]        # mask: cols < token_topk && col < block_topk, other=-1
expanded = blocks * ratio + offsets
expanded_valid = (cols < token_topk) & (blocks >= 0) & (expanded >= 0) & (expanded < sequence_length)
valid_block_count = sum(block_indices[row, :block_topk] >= 0)
valid_token_count = min(valid_block_count * ratio, token_topk)
visible_tokens = query_position + 1
tail_start  = (visible_tokens // ratio) * ratio
tail_offset = cols - valid_token_count
tail_count  = visible_tokens - tail_start
tail        = tail_start + tail_offset
tail_valid  = (tail_offset >= 0) & (tail_offset < ratio-1) & (tail_offset < tail_count) & (tail < sequence_length)
result = where(expanded_valid & (cols < valid_token_count), expanded, where(tail_valid, tail, -1))
store output[row, cols] for cols < final_topk
```
语义：行可见 = 选中完整块的成员 token `block*ratio + [0, ratio)` ∪ 当前待决尾组 `[tail_start, query_position]`（`visible_tokens % ratio` 个）。输出是**序列内逻辑位置**（非 slot）。torch 参考实现额外做 stable-argsort 把有效项压到前面（FA2 打包依赖此不变量）。

## 3. 元数据构建

行布局契约（`qsa/metadata.py:48-59`）：extend 模式 `sequence_lengths` / `token_slot_table` 每**序列**一行；paged 模式每**查询 token** 一行。`token_to_batch_idx` 把 indexer 查询行映射到 `sequence_lengths` 行；DP 填充行在映射之外。paged 模式映射 = `arange(num_query_rows)`。

**写计划** `_qsa_build_write_plan`（`qwen_sparse_attn_backend.py:547-596`）
```
lengths = sequence_lengths.long() ; end_blocks = lengths // ratio
# decode/target_verify/draft_extend:
start_blocks = end_blocks - (lengths % ratio == 0).long()   # 仅当 length%ratio==0 时有 1 个 group
capacity     = lengths.numel()
# extend:
extend_lens  = extend_seq_lens[:rows]
prefix_lens  = (lengths - extend_lens).clamp_min(0)
assert prefix_lens % ratio == 0                              # page 粒度前缀共享
capacity     = input_ids.numel() // ratio + lengths.numel()
row_token_starts = cumsum(extend_lens) - extend_lens
start_blocks = prefix_lens // ratio ; end_blocks = lengths // ratio
```
`_qsa_write_plan`（`:489-545`，纯 device 无同步）
```
assert (end_blocks * ratio <= token_slot_table.shape[1]).all()
counts = (end_blocks - start_blocks).clamp_min(0)
ends = cumsum(counts) ; starts = ends - counts
entries = arange(capacity)
rows  = searchsorted(ends, entries, right=True) ; valid = entries < ends[-1]
rows  = where(valid, rows.clamp_max(max(counts.numel()-1,0)), 0)
blocks = where(valid, start_blocks[rows] + entries - starts[rows], 0)
write_locs = where(valid, token_slot_table[rows, blocks*ratio].long() // ratio, 0).to(int32)
group_end_positions = blocks * ratio + (ratio - 1)
member_rows = where(valid, row_token_starts[rows] + blocks*ratio - prefix_lens[rows], 0)   # extend only
```
尾部（`entries >= ends[-1]`）写 row 0 / block 0 → compressed slot 0（inert）。

**ring slot** `build_pending_ring_slots`（`metadata.py:237-263`）
```
rows     = token_to_batch_idx[:logical_positions.numel()]
requests = req_pool_indices[rows]
slots    = requests * ratio + positions % ratio
# extend: 仅待决尾组保留，其余 dump 到 ring 行 [0, ratio)（request slot 0 从不分配）
lengths  = sequence_lengths[rows]
pending  = positions >= (lengths // ratio) * ratio
slots    = where(pending, slots, positions % ratio)
```
int64。

`build_group_ring_slots`（`:266-283`）按组、从旧到新：
```
requests = req_pool_indices[sequence_ids]
offsets  = arange(ratio-1, -1, -1)
positions = (group_end_positions[:, None] - offsets[None, :]).clamp_min(0)
return requests[:, None] * ratio + positions % ratio       # [G, ratio]
```
**第 0 列是组内第一个成员** —— 压缩 K 的 RoPE 坐标取自该列。

`build_rope_position_matrix`（`:286-295`）：1-D 输入 → `positions[:n].long().unsqueeze(1).expand(-1,3).contiguous()`；2-D `[3,T]` → `positions[:, :n].long().transpose(0,1).contiguous()`。

**prefill MQA 输入** `get_prefill_mqa_inputs`（`metadata.py:124-177`）：对每个序列 i，`complete_blocks = seq_len_i // ratio`（0 则跳过），`compressed_locs = token_slot_table[i, :complete_blocks*ratio:ratio].long() // ratio`，`index_select` 后 cat 成 `compressed_keys [Σ(len_i//ratio), 1, D]`。行范围：
```
compressed_lengths    = sequence_lengths // ratio                    # [num_seqs] int32
compressed_cu_seqlens = pad(compressed_lengths.cumsum(0), (1,0))     # [num_seqs+1]
row_starts      = compressed_cu_seqlens[query_sequence_ids]
visible_blocks  = (query_positions + 1) // ratio
max_blocks      = compressed_lengths[query_sequence_ids]
row_ends        = row_starts + minimum(visible_blocks, max_blocks)
```
（断言用例：lengths `[10,7]`、positions `[8,9,4,6]`、ids `[0,0,1,1]`、ratio 4 → cu `[0,2,3]`、starts `[0,0,2,2]`、ends `[2,2,3,3]`。）

**decode MQA 输入** `compressed_decode_view`（`metadata.py:298-324`）
```
full_page = compressed_page_size * ratio              # = 64
compressed_lengths    = sequence_lengths // ratio
compressed_page_table = (token_slot_table[:, ::full_page].long() // full_page).clamp_min(0).int32
max_model_len = page_table.shape[1] * compressed_page_size
```
表项是**完整 KV page id**，打分 kernel 隐式换算 `page_id * compressed_page_size + block_in_page`。

**CUDA-graph 行元数据**（`qsa/graph_metadata.py:111-170`，逐行）
```
compressed  = seq_len // RATIO
current     = max(seq_len-1, 0)
boundary    = (seq_len > 0) & (seq_len % RATIO == 0)
write_loc   = boundary ? req_to_token[req, current] // RATIO : 0
logical_position = current
state_slot  = req*RATIO + current % RATIO
ring_locs[k] = req*RATIO + (max(current-(RATIO-1-k),0)) % RATIO    for k in [0,RATIO)
page_table[p] = max(req_to_token[req, p*FULL_PAGE] // FULL_PAGE, 0)  for p < min(max_pages, row_stride//FULL_PAGE)
```

## 4. 主注意力侧

**q 融合 gate 半区**（`models/qwen3_5.py:960-972`）：`qkv_proj` 输出行数 = `total_num_heads * (1 + attn_output_gate)`（Q 行翻倍）。拆分（native 路径 `:1128-1136`）：`q_gate.view(*orig, num_heads, -1)` 后 `chunk(2, dim=-1)` → **每 head 前半 q、后半 gate**。`scaling = head_dim ** -0.5`。

融合算子 `fused_qk_gemma_rmsnorm_rope_gate(q_gate, k, q_norm.weight, k_norm.weight, cos_sin_cache, positions, eps, num_heads, num_kv_heads, head_dim, rotary_dim, has_gate)`，返回 `(q_out, k_out, gate_out)`。Gate 应用（`models/qwen4_exp.py:1586-1594`）：`attn_output = attn_output * sigmoid(gate)`，再 `o_proj`。

**KV cache 落盘**：`forward_extend:1392-1395` / `forward_decode:1630-1633` 开头均 `token_to_kv_pool.set_kv_buffer(layer, out_cache_loc, k, v)`。

**prefill 无前缀**（`:1426-1446`）
```
topk_indices = topk_indices.to(int32).contiguous()                  # [rows, 2051]
cu_seqlens_q = F.pad(extend_seq_lens.int32().cumsum(0), (1,0))      # [bs+1]
sparse_gqa_fwd_interface_triton(q, k[:num_valid_rows], v[:num_valid_rows],
                                max(sequence_lens, default=1), topk_indices, cu_seqlens_q, scaling)
```
kernel `_sparse_gqa_prefill`（`qsa/sparse_attn.py:29-164`）：grid `(max_seqlen_k, (cu_seqlens.numel()-1) * num_kv_heads)`；`program_id(0)` = 序列内 query 相对下标，`program_id(1)` = `batch*num_kv_heads + group`。同一 `cu_seqlens` 同时索引 q 和 k（K/V 就是本 chunk）。`row_topk = min(topk, query_relative+1)`；索引是**序列内逻辑 token 位置**，直接作 `k_base + token*sk_n`，`k_base = k + seq_start*sk_n + group*sk_h`。`q_values *= scale * 1.4426950408`（log2 e），softmax 用 `exp2`；`token < 0` 屏蔽。`GROUP_SIZE = num_q_heads // num_kv_heads`、`BLOCK_M = max(16, next_pow2(GROUP_SIZE))`。

**chunked prefill 带前缀**（`:1448-1481`）：本 chunk K/V 已入 cache，故按请求 host 循环 re-gather 全上下文 K/V（`k_buffer.index_select(0, req_to_token[req_i, :sequence_lens[i]])`），`cu_seqlens_k = pad(sequence_lens.cumsum(0), (1,0))`。kernel `_sparse_gqa_chunk_prefill`（`:167-309`）：grid `(max_q, (cu_q.numel()-1)*num_kv_heads)`；可见性 `visible = query_relative + kv_len - (q_end - q_start) + 1`（= position+1），`row_topk = min(topk, visible)`；此处 `topk_indices` 是**全上下文逻辑位置**。

**decode / 投机 paged**（`:1617-1729`）。路线 (b) 打包 varlen（本实现采用）：
```
qwen_sparse_fa2_cu_seqlens_triton(sequence_lens, topk_indices, valid_counts, cu_seqlens_k, batch, topk)
qwen_sparse_kv_extraction_compact_triton(k_buffer, v_buffer, req_to_token,
        row_req_pool_indices, topk_indices, sequence_lens, cu_seqlens_k, packed_k, packed_v, batch, topk)
output = flash_attn_varlen_func(q=q, k=packed_k, v=packed_v,
        cu_seqlens_q=arange(batch+1), cu_seqlens_k=cu_seqlens_k,
        max_seqlen_q=1, max_seqlen_k=topk, softmax_scale=layer.scaling, causal=True)
```
- `_fa2_valid_counts`（`sparse_attn.py:313-330`）：每请求一个 program，`BLOCK_TOPK = next_pow2(topk)`，count = `(pos >= 0) & (pos < seq_len)`。
- `_fa2_prefix_sum`（`:333-339`）：单 program，`cu_k[0]=0`，`cu_k[1:batch+1] = cumsum(counts)`。
- `_compact_kv`（`:369-406`）：grid `(batch, heads, ceil(topk/16))`，`BLOCK_TOPK=16`；
  ```
  pack_start = cu_k[batch] ; valid_count = cu_k[batch+1] - pack_start
  positions = indices[batch, cols]
  valid = (cols < valid_count) & (positions >= 0) & (positions < seq_len)
  slots = req_to_token[req*req_stride + positions]
  out_k[(pack_start+cols)*H*D + head*D + d] = k[slots*H*D + head*D + d]
  ```
  `cols < valid_count` 要求有效项连续前置（展开保证）。
- `cu_seqlens_q = arange(batch+1)`、`max_seqlen_q = 1`、`causal=True` → 单 query 落在末位，可见全部 `valid_count` 个 key。
- 路线 (a) FlashInfer trtllm（仅 SM100 / SM120 精确版）用 page 对齐 stride = `ceil(topk/64)*64`，`valid_counts` 直接当 seq_lens，无需前缀和。**H20（sm_90）不走这条**。

**MTP index 共享**（`QSAMTPSharedSparseIndices`，`:121-195`）：draft decode 步复用 draft-extend 的选择，不跑 indexer；`indices` 缓冲 `[num_layers, num_requests+1, token_topk + tail_width]`，`captured_len` 初始化 1；`lookup` 用 `[captured_len, captured_len+1, …]` 覆盖尾部 `tail_width` 列并 clip 到 `current_position`，其余 `-1`。行 `num_requests` 是垃圾行。target-verify 要求 `speculative_eagle_topk == 1` 且 `draft_token_num <= compress_ratio`。

## 5. 常量与 page size 关系

| 量 | 值 / 公式 | 出处 |
|---|---|---|
| `compress_ratio` | 4（>= 2） | `qsa_indexer.py:100-106` |
| `token_topk` | 2048 | `:59` |
| `block_topk` | 512（仅允许 512 / 2048） | `:113-118` |
| 索引宽度 | `token_topk + ratio - 1` = **2051** | `kernel.py:102-103` |
| `index_n_heads` / `index_kv_heads` / `index_head_dim` | 4 / 1 / 128 | `:56-58,107-108` |
| decode Q-head padding | `((n+7)//8)*8`；kernel 再 pad 到 `max(8, ceil(H/8)*8)` | `:606`, `mqa.py:360-371` |
| indexer 打分除数 | `sqrt(index_head_dim)` | `mqa.py:327,380` |
| 主注意力 `head_dim` / heads / `scaling` | 256 / 24Q·2KV(TP1)、12Q·1KV(TP2) / `head_dim**-0.5` | SM121 contract、`qwen3_5.py:929-932` |
| 完整 KV `page_size` | 钉 64 | `arg_groups/overrides.py:1384-1397` |
| `qsa_compressed_page_size` | `page_size // ratio` = **16** | `qsa_kv_pool.py:130` |
| tilelang decode page 约束 | `page_size >= 8 && 64 % page_size == 0`；`GROUP=64`、`sub_pages=4` | `mqa.py:345-350,217-221` |
| compressed slot 寻址 | `full_slot // ratio` | `qsa_kv_pool.py:24-35` |
| compressed 容量 | `ceil((size + page_size) / ratio)` slot | `qsa_kv_pool.py:127,131` |
| pending ring 容量 | `num_request_slots * ratio` 行 | `qsa_kv_pool.py:141-154` |
| 保留槽 | full slot 0 = padding ⇒ compressed slot 0 inert；request slot 0 从不分配 ⇒ ring 行 `[0, ratio)` 是 inert dump | `qsa_kv_pool.py:33-35,136-140` |
| prefill logits 预算 | 128 MiB | `qsa_indexer.py:29` |
| prefill `block_q` / `block_n` / threads | `max(1,128//heads)` / 64 / 512 | `mqa.py:122,302` |
| mask kernel | `threads=512`，`block_k=4096` | `mqa.py:180` |
| indexer dtype | `index_state_dtype = torch.bfloat16` | `qsa_kv_pool.py:36` |

池缓冲（`qsa_kv_pool.py`）
| 缓冲 | 形状 | dtype |
|---|---|---|
| `qsa_key_state_buffer_pool[l]` | `[num_request_slots*ratio, 1, index_head_dim]` | bf16 |
| `qsa_rope_position_buffer`（层无关） | `[num_request_slots*ratio, 3]` | int64 |
| `qsa_compressed_k_buffer_pool[l]` | `[cap, 1, D]`，`cap = ceil((size+page_size)/ratio)` | bf16 |

QSA per-token 显存只计压缩 K：`kv_heads*head_dim*2 // ratio * num_layers` 字节；pending ring 按请求计费。

## 6. 文件未证实、禁止臆测的点

- 本仓库**没有 vendored `config.json`**，checkpoint 的 `indexer_n_heads` / `index_head_dim` / `hidden_size` / `partial_rotary_factor` / `rms_norm_eps` / `mrope_section` 真值不在此树内（测试/bench 用 4 / 128 / 2560 / 1e-6 / `[24,20,20]`）。仅 `compress_ratio=4`、`budget=2048`（⇒ 2051）、主 `head_dim=256`、24Q·2KV 由 SM121 kernel 契约与 README 独立佐证。
- TileLang 是否对 mask kernel 的 `Logits[bx,column]` 越界写与 prefill 的 `block_n` 对齐尾访问自动加谓词**未证实** —— 移植时显式加 clamp。
- `fused_qk_gemma_rmsnorm_rope_gate`、`fused_sigmoid_mul`、`trtllm_batch_decode_with_kv_cache`、`flash_attn_varlen_func`、SM121 KDA kernel 主体不在上述文件内，只报告了调用签名。
