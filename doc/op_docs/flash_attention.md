# tecoopsFlashAttention 设计文档

## 计算原理

Flash Attention 通过分块（tiling）和在线 softmax（online softmax）技术，在不牺牲精度的情况下减少 HBM 访问量。计算过程为：

```
O = Softmax(Q @ K^T * scale) @ V
```

**分块策略：**

- Q 分块大小 `BM = 128`，K/V 分块大小 `BN = 32`
- 对于每个 Q block，依次加载所有的 KV block 进行分块计算
- 每个 KV block 的中间结果通过 **online softmax** 累积到 float 累加器中

**Online Softmax 原理：**

```
对于每个 Q block:
  初始化 o_accum = 0, l = 0, m = -inf
  
  对于每个 KV block:
    1. S = Q_block @ K_block^T * scale              ← gemm 计算分数
    2. 对每行 i:
         m_new[i] = max(m[i], max(S[i]), 0)
         scale[i] = exp(m[i] - m_new[i])            ← 旧累积的重缩放因子
         o_accum[i] *= scale[i]                     ← 重缩放旧累积
         S[i] = exp(S[i] - m_new[i])                ← 未归一化概率
         l_new[i] = l[i] * scale[i] + sum(S[i])     ← 新累积和
         m[i] = m_new[i], l[i] = l_new[i]
    3. o_accum += S @ V_block                       ← 累加当前块贡献
  
  输出: obuf = o_accum / l                           ← 归一化
```

**GQA (Grouped Query Attention) 支持：**

- 每个 KV head 服务 `num_heads / num_kv_heads` 个 query head
- `kv_group = tid * num_kv_heads / num_heads`

## 功能实现

### 接口设计

```c++
tecoopsStatus_t tecoopsFlashAttention(
    tecoopsHandle_t handle,
    int max_seqlen_q,
    int max_seqlen_k,
    int max_block_num,
    const int *q_seq_lens,           // [batch_size]
    const int *kv_seq_lens,          // [batch_size]
    const tecoopsTensorDescriptor_t blockTableDesc,
    const void *blockTable,          // [batch_size, block_table_dim] int32
    const tecoopsTensorDescriptor_t qDataDesc,
    const void *qData,               // [total_q, num_heads, head_size] half
    const tecoopsTensorDescriptor_t kCacheDesc,
    const void *kCache,              // [max_block, num_kv_heads, block_size, head_size] half
    const tecoopsTensorDescriptor_t vCacheDesc,
    const void *vCache,              // [max_block, num_kv_heads, block_size, head_size] half
    const tecoopsTensorDescriptor_t oDataDesc,
    void *oData,                     // [total_q, num_heads, head_size] half
    void *workspace);
```

Python API：

```python
tecoops.flash_attn_varlen_func(
    q,              # [total_q, num_heads, head_size]
    k,              # [num_blocks, num_kv_heads, block_size, head_size]
    v,              # [num_blocks, num_kv_heads, block_size, head_size]
    max_seqlen_q,
    cu_seqlens_q,   # [batch_size + 1] 累积和
    max_seqlen_k,
    cu_seqlens_k=None,
    seqused_k=None, # [batch_size] 每 batch 实际 KV 数
    softmax_scale=None,
    causal=False,
    window_size=None,
    block_table=None, # [batch_size, block_table_dim]
    return_softmax_lse=False,
    out=None,
)
```

### 显式 scale 与兼容性

`tecoopsFlashAttentionWithScale` 在原 C 接口 `max_block_num` 后新增 `float softmax_scale`，其余参数和布局一致。
原 `tecoopsFlashAttention` 符号及默认 `1/sqrt(head_size)` 语义保持不变。
默认路径使用 FP32 平方根和 FP32 除法。旧路径也使用单精度平方根，但在双精度下
做除法再转回 FP32。公式相同，调用方不应依赖不同实现或编译选项下的逐位一致性。
Python `flash_attn_varlen_func` 的已有 `softmax_scale` 参数现在传到 kernel，有限零值和负值也按公式计算；非有限值拒绝执行。
`softmax_scale=0` 会使所有有效 QK 分数变为 0，因此 softmax 在当前 query 可见的 KV 项上得到均匀 attention 权重；
`softmax_scale=1` 则使用未缩放的 QK 内积作为分数。
Python pybind 的完整位置参数 ABI 不变，调用方仍应显式提供 scale。
该修复不改变 causal/window 支持或 kernel 数学实现。Gemma 的 scale=1 需要这项修复；D512 容量支持另见 PR41，本 PR 未做模型接入或性能声明。

### 两个 C 入口对照

| 入口 | `softmax_scale` 来源 | 非法值行为 |
| --- | --- | --- |
| `tecoopsFlashAttention` | 固定默认 `1/sqrt(head_size)`（由 `qDataDesc->dimA[2]` 推出），调用方不可指定 | 无 scale 参数可校验 |
| `tecoopsFlashAttentionWithScale` | 调用方显式传入 `float softmax_scale` | 非有限值（NaN/±inf、以及不可表示为 float32 的量级）先在 Python 绑定层拒绝并抛异常；interface 层再做一次 `isfinite` 复核，返回 `TECOOPS_STATUS_BAD_PARAM`，不写输出 |

两个入口除 scale 一个标量外，其余参数、布局、dtype 限制和 kernel 分支完全一致。已有调用方
（含 plugin）继续用原符号即可；需要非默认 scale 的调用方（如 Gemma 的 `scale=1`）应改调
`tecoopsFlashAttentionWithScale`，Python 侧走 `flash_attn_varlen_func(..., softmax_scale=...)`
即可，位置参数 ABI 不变。

**plugin 层已接通可选 scale（fail-closed）**：`teco/plugin/pluginFlashAttention/`
`plugin_flash_attention.cc` 的 attrs 新增 `has_softmax_scale`（int64，默认 0）与
`softmax_scale`（double）。`has_softmax_scale=0` 保持既有行为（调用
`tecoopsFlashAttention`，默认 `1/sqrt(head_size)`）；`=1` 时先校验有限且可表示为 float32，
再调用 `tecoopsFlashAttentionWithScale`，非法值在 Enqueue 阶段直接抛出，**不会**静默回落到
默认 scale。旧模型（不带该 attr）行为不变，因此不存在"调用方以为设了 scale、实际用了默认值"
的情形；C ABI 返回码也在插件侧检查，派发失败不再表现为未写入的输出。

`plugin_test/test_plugin_flash_attention.py` 的 `test_explicit_scale` 用 scale=0 与默认路径
对拍（同一组张量运行两次必须得到不同输出），并断言两次输出都有限，构成 explicit-scale 通路
真的生效的数值门禁。

**plugin 属性与 ONNX 构造契约**：TVM 插件机制（`tvm/plugin/plugin_register.py` 中的 `get_relay_func`）
在解析 ONNX 节点时，会遍历插件注册的全部属性名并在 ONNX 节点属性字典中取值（`attrs[key]`），
不会回落到 C++ 注册的默认值。因此 ONNX 构造侧必须保证所有已注册属性（`max_seqlen_q`、`max_seqlen_k`、
`max_block_num`、`has_softmax_scale`、`softmax_scale`）均出现在 ONNX 节点的属性中。
测试中的 `create_plugin_onnx_model` 统一提供 `has_softmax_scale=0`（int）与 `softmax_scale=0.0`（float）默认值，
既有调用点无需逐一改动即可构造合法 ONNX 节点，调用方显式指定时以传入值为准。

### 参数信息

tecoopsFlashAttention参数信息

| 参数           | 输入/输出 | 主机端/设备端 | 说明                                                               |
| -------------- | --------- | ------------- | ------------------------------------------------------------------ |
| handle         | 输入      | 主机端        | Teco-Ops 句柄，管理设备上下文                                      |
| max_seqlen_q   | 输入      | 主机端        | 最大 query 序列长度                                                |
| max_seqlen_k   | 输入      | 主机端        | 最大 KV 序列长度                                                   |
| max_block_num  | 输入      | 主机端        | KV cache 中最大 block 数量                                         |
| q_seq_lens     | 输入      | 主机端        | 每 batch 的 query 长度，`[batch_size]`                           |
| kv_seq_lens    | 输入      | 主机端        | 每 batch 的 KV 长度，`[batch_size]`                              |
| blockTableDesc | 输入      | 主机端        | block table 描述符                                                 |
| blockTable     | 输入      | 设备端        | block id 映射表，`[batch_size, block_table_dim]` int32           |
| qDataDesc      | 输入      | 主机端        | Q 数据描述符                                                       |
| qData          | 输入      | 设备端        | Q 矩阵，`[total_q, num_heads, head_size]` half                   |
| kCacheDesc     | 输入      | 主机端        | K cache 描述符                                                     |
| kCache         | 输入      | 设备端        | K cache，`[max_block, num_kv_heads, block_size, head_size]` half |
| vCacheDesc     | 输入      | 主机端        | V cache 描述符                                                     |
| vCache         | 输入      | 设备端        | V cache，`[max_block, num_kv_heads, block_size, head_size]` half |
| oDataDesc      | 输入      | 主机端        | 输出描述符                                                         |
| oData          | 输出      | 设备端        | 输出矩阵，`[total_q, num_heads, head_size]` half                 |
| workspace      | 输入      | 设备端        | 工作空间（当前未使用）                                             |

### 类型限制

| 参数          | 数据类型 | 维度信息                                             | 存储格式 |
| ------------- | -------- | ---------------------------------------------------- | -------- |
| max_seqlen_q  | int32    | 标量                                                 | -        |
| max_seqlen_k  | int32    | 标量                                                 | -        |
| max_block_num | int32    | 标量                                                 | -        |
| softmax_scale | float    | 标量                                                 | -        |
| qData         | float16  | `[total_q, num_heads, head_size]`                  | Array    |
| kCache        | float16  | `[max_block, num_kv_heads, block_size, head_size]` | Array    |
| vCache        | float16  | `[max_block, num_kv_heads, block_size, head_size]` | Array    |
| blockTable    | int32    | `[batch_size, block_table_dim]`                    | Array    |
| q_seq_lens    | int32    | `[batch_size]`                                     | Array    |
| kv_seq_lens   | int32    | `[batch_size]`                                     | Array    |
| oData         | float16  | `[total_q, num_heads, head_size]`                  | Array    |
| workspace     | void*    | 标量                                                 | -        |

## 性能优化

### 当前实现的计算分支

支持以下场景：

| 场景            | q_seq_len    | kv_seq_len  | causal | 说明          |
| --------------- | ------------ | ----------- | ------ | ------------- |
| prefill         | = kv_seq_len | = q_seq_len | 是     | 首轮全量计算  |
| decode          | 1            | 任意        | 是     | 逐 token 推理 |
| chunked prefill | < kv_seq_len | > q_seq_len | 是     | 分块预填充    |

### 优化设计

**1. 数据分块 (Tiling)**

- Q 按 `BM=128` 分块，K/V 按 `BN=32` 分块
- 每块独立加载到 SPM，减少 HBM 访问
- 每个 Q block 遍历所有 KV block 后一次性写出结果

**2. Online Softmax 分块累积**

- 使用 float32 累加器（`o_accum`）跨 KV block 累积
- 每步记录 `m`（row max）和 `l`（row sum），更新时重缩放旧累积
- 所有 KV block 处理完后归一化：`obuf = o_accum / l` → half

**3. SIMD 向量化**

- 计算 `exp(S - m_new)`、`l_block`、float→half 转换均使用 `floatv16` / `halfv16` 向量化
- 每批次处理 16 个元素，64 字节对齐

**4. GQA (Grouped Query Attention)**

每个 query head 映射到对应的 KV head：`kv_group = tid * num_kv_heads / num_heads`

### 性能数据

| 测试环境    | 测例                 | 硬件时间 (us) |
| ----------- | -------------------- | ------------- |
| CI 测试环境 | test_case_0.prototxt | 待补充        |

## 分支派发

| 算法取值           | 计算分支                            | 含义说明                            |
| ------------------ | ----------------------------------- | ----------------------------------- |
| `TECOOPS_ALGO_0` | `teco_slave_flash_attention_half` | 基础实现，half 精度，单 SPE 单 head |

## 文件结构

```
teco/
├── interface/
│   ├── include/tecoops.h                    # userAPI 声明
│   └── ops/flash_attention.cpp              # 接口实现
├── ual/
│   ├── args/flash_attention_args.h         # 参数结构体
│   ├── ops/flash_attention/
│   │   ├── flash_attention.hpp             # Op 类定义
│   │   ├── find_flash_attention.cpp        # 分支选择
│   │   └── find_flash_attention.h
│   └── kernel/flash_attention/
│       ├── flash_attention.h              # kernel 声明
│       └── flash_attention.scpp            # kernel 实现
├── plugin/
│   └── pluginFlashAttention/               # teco-inference 插件
│       └── plugin_flash_attention.cc
test/
├── zoo/teco/flash_attention/
│   ├── flash_attention.cpp                 # 测试 executor
│   ├── flash_attention.h
│   ├── flash_attention.py                  # Python reference
│   └── test_case/
│       ├── 0.prototxt ~ 6.prototxt         # 测试用例
api/
├── torch_ext.cpp                           # PyTorch 扩展绑定
└── tecoops/
    └── __init__.py                         # Python API
```

## 使用示例

```python
import torch
import torch_sdaa
import tecoops

# 构造输入 (prefill: L=S=256)
batch_size, num_heads, num_kv_heads, head_size, block_size = 1, 32, 8, 128, 32
total_q, total_kv = 256, 256
block_table_dim = (total_kv + block_size - 1) // block_size

q = torch.randn(total_q, num_heads, head_size, dtype=torch.float16, device='sdaa')
k_cache = torch.randn(block_table_dim, num_kv_heads, block_size, head_size, dtype=torch.float16, device='sdaa')
v_cache = torch.randn(block_table_dim, num_kv_heads, block_size, head_size, dtype=torch.float16, device='sdaa')
block_table = torch.zeros(batch_size, block_table_dim, dtype=torch.int32, device='sdaa')
cu_seqlens_q = torch.tensor([0, total_q], dtype=torch.int32, device='sdaa')
seqused_k = torch.tensor([total_kv], dtype=torch.int32, device='sdaa')
out = torch.empty_like(q)

tecoops.flash_attn_varlen_func(
    q, k_cache, v_cache, total_q, cu_seqlens_q, total_kv,
    seqused_k=seqused_k, causal=True, block_table=block_table, out=out,
)
```

## `softmax_scale` 语义

- 入口：Python 侧 `tecoops.flash_attn_varlen_func(..., softmax_scale=...)` 走
  `tecoopsFlashAttentionWithScale`。**不传**时保持原有 ABI 语义：C API 用
  `1 / sqrt(head_dim)`（`qDataDesc->dimA[2]`）。
- 校验：`softmax_scale` 必须是**有限值**且可表示为 float32。
  绑定层（`api/torch_ext.cpp`）拒绝 NaN/±inf 与超出 float32 范围的输入并抛 Python 异常；
  interface（`teco/interface/ops/flash_attention.cpp`）再做一次 `isfinite` 复核，返回
  `TECOOPS_STATUS_BAD_PARAM`。失败不会返回未写入的输出。
- 取值含义：`scale > 0` 为常规缩放（`QK^T * scale`，越大分布越尖锐）；`scale = 0` 得到
  **均匀注意力**（所有参与 tile 权重相同，等价于对可见 KV 求平均）；负值在数值上等价于
  logits 取反后再 softmax，代码不做额外拒绝，但不建议依赖该用法。
- `scale` 只影响 softmax 前的 logits 缩放，不改变 causal mask、分页寻址或输出 dtype/形状。
