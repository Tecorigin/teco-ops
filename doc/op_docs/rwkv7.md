# tecoops RWKV7 算子设计文档

RWKV7 的 10 个 SDAA 接口覆盖多 token 预填充（Prefill）和单步生成（Decode）。
同一序列在两个阶段之间传递 FP32 递推矩阵和 FP16 移位向量。接口按计算阶段分别导出，便于单独验证，也便于模型按输入形状选择融合范围。

## 计算原理

### 矩阵状态递推

每个头维护一个 64 × 64 的状态矩阵 S。对每个时间步，按以下顺序更新。
`@` 表示矩阵乘向量，`*` 表示逐元素乘法，`outer` 表示外积。

```text
correction = -(S_old @ kk)
S_new = S_old * decay[None, :] + outer(correction, kk * a) + outer(v, k)
output = S_new @ r
```

r 为读出向量，decay 为已取指数的衰减系数，k、v 为调整后的键和值，kk 为归一化键，a 为学习系数。
修正项使用更新前的状态，读出使用更新后的状态。新序列由调用方清零状态，续写时沿用同一序列的末状态。

### 时间混合与通道混合

首个位置的 prev 来自 previous，后续位置取 current 的前一行。
每个分支计算 `current + weights * (prev - current)`。Time Mix 使用六组权重，输出顺序与权重行顺序一致，模型约定为 r、k、v、w、a、g。Channel Mix 只计算一路。
Prefill 不修改 previous，调用方须保存最后一行 current 供下一块使用。单步模式可通过 next_shift 写回当前输入。

### 门控、键值调整与输出

以下公式按逻辑计算顺序给出。归一化和求和沿每头最后 64 个元素执行。

```text
decay  = exp(-0.6065306597126334 * sigmoid(w + w0))
alpha  = sigmoid(a + a0)
gate   = sigmoid(v + v0)
out_kk = normalize(k * kk_weight)
out_k  = k * (1 + (a - 1) * ka)
out_v  = v + (first - v) * gate
output = (GroupNorm(wkv, weight, bias, eps) + sum(r * k * rk) * v) * gain
```

门控接口的 v 是门控投影，键值接口的 v 是当前层值向量，first 是首层值向量。
prepare_kv 用调整前的 k 计算 out_kk，要求加权键的 FP16 范数非零，当前实现直接除以范数。
time_mix_output 使用调整后的 k、v。FFN 的激活模式计算 `max(input, 0) ** 2`。

## 功能实现

### 接口设计

Python 通过 `tecoops` 调用下列接口。所有输出由调用方预分配，函数返回 None。
C API 在首位接收 `tecoopsHandle_t handle`，返回 `tecoopsStatus_t`。
两个 Prefill 混合接口的 C API 在 dest 后另接收 steps、channels，Python 绑定从 current 推导这两个值。
完整声明见 [tecoops.h](../../teco/interface/include/tecoops.h)。

```text
rwkv7_forward(input, initial, output, final, steps, heads)
rwkv7_decode(r, decay, k, v, kk, a, cache, output, heads)
rwkv7_mix(current, previous, weights, dest, channels, next_shift)
rwkv7_prefill_mix(current, previous, weights, dest)
rwkv7_prefill_channel_mix(current, previous, weights, dest)
rwkv7_adjust_kv(k, v, a, ka, first, gate, out_k, out_v, channels)
rwkv7_prepare_kv(k, v, a, ka, first, gate, kk_weight, out_k, out_v, out_kk, heads)
rwkv7_time_mix_output(wkv, r, k, v, rk, gain, weight, bias, output, eps, heads)
rwkv7_ffn_pointwise(input, old, coeff, output, channels, mix, next_shift)
rwkv7_gate_outputs(w, a, v, w0, a0, v0, decay, alpha, gate, channels)
```

### 参数信息

T = steps，H = heads，C = channels，均为正整数。下表给出连续存储的逻辑布局。
张量位于同一 SDAA 设备，整数参数和 eps 为主机标量。除标明的状态回写外，输出应使用独立缓冲区。

| Python 接口 | C API（前缀 tecoopsRwkv7） | 输入布局 | 输出与写回 |
|---|---|---|---|
| rwkv7_forward | Forward | input [T,H,6,64]，按 r、decay、k、v、kk、a 打包，initial [H,64,64] | output [T,H,64]，final [H,64,64] |
| rwkv7_decode | Decode | 六个 [H,64] 向量组，cache [H,64,64] | output [H,64]，原地更新 cache |
| rwkv7_mix | DecodeMix | current、previous [C]，weights [6,C] | dest [6,C]，next_shift 可为 None 或 previous |
| rwkv7_prefill_mix | PrefillMix | current [T,C]，previous 含 C 个元素，weights [6,C] | dest [6,T,C] |
| rwkv7_prefill_channel_mix | PrefillChannelMix | current [T,C]，previous、weights [C] | dest [T,C] |
| rwkv7_adjust_kv | AdjustKv | 六个长度为 C 的向量 | out_k、out_v 各 [C] |
| rwkv7_prepare_kv | PrepareKv | 七个 [H,64] 张量 | out_k、out_v、out_kk 各 [H,64] |
| rwkv7_time_mix_output | TimeMixOutput | 八个 [H,64] 张量，eps 为归一化稳定项 | output [H,64] |
| rwkv7_ffn_pointwise | FfnPointwise | input [C]，混合模式另需 old、coeff 各 [C] | output [C]，混合模式 next_shift 可为 None 或 old |
| rwkv7_gate_outputs | GateOutputs | 三路投影和对应偏置各 [C] | decay、alpha、gate 各 [C] |

### 类型限制

- forward 全部张量为 FP32，要求 T × H × 384 不超过 INT_MAX。forward 和 decode 的 H × 4096 不超过 INT_MAX。decode 仅 cache 为 FP32。其余张量均为 FP16。
- mix 和 ffn_pointwise 的 C 必须是 64 的倍数。mix 还要求 6 × C 不超过 INT_MAX。prepare_kv 和 time_mix_output 要求 H × 64 不超过 INT_MAX。adjust_kv 和 gate_outputs 的 C 必须是 16 的倍数。
- 两个 Prefill 混合接口要求 C 为 64 的倍数且不超过 4096，分支数 × T × C 不超过 INT_MAX。每次传入一条连续序列，避免跨请求移位。
- ffn_pointwise 的 mix=1 表示混合并可写回历史输入。mix=0 表示平方激活，此时 old、coeff、next_shift 均传 None。

## 性能优化

- 多步递推沿时间轴保留顺序依赖，按头和状态行并行。8 头优化路径每块处理 8 个 token，双缓冲交替预取下一块，末块按剩余长度处理。
- 单步递推直接读取 FP16 向量并原地更新 FP32 状态，避免每步重打包和完整状态复制。
- 六路混合共享输入差值，保留 FP16 中间舍入。输出融合将按头归一化、补偿项和门控放在同一次调用内。

### 单算子自测

SDAA Runtime 3.3.0，单设备，预热 3 次、计时 50 次。表中为 tecotest 的 Average Hardware Time，单位从 ms 换算为 μs，未包含 Python 调用和模型调度。
[输入文件](../../test/zoo/teco/rwkv7/test_case/)按 case 编号索引。以下测例使用 H=8、D=64、C=512，多步输入 T=9。

| 测例 | 接口或模式 | 硬件平均耗时（μs） |
|---|---|---:|
| case_0 | forward | 19.256 |
| case_1 | decode | 20.042 |
| case_2 | mix | 3.123 |
| case_3 | prefill_mix | 14.496 |
| case_4 | prefill_channel_mix | 5.882 |
| case_5 | adjust_kv | 12.861 |
| case_6 | prepare_kv | 7.357 |
| case_7 | time_mix_output | 7.189 |
| case_8 | ffn_pointwise，输入混合 | 4.137 |
| case_9 | ffn_pointwise，平方激活 | 2.615 |
| case_10 | gate_outputs | 17.227 |

六路 Prefill 混合的片上数组包含 40 KiB 输入、32 KiB 差值、32 KiB 输出、48 KiB 权重，合计 152 KiB。该估算只计显式数组，未包含编译器临时空间。

## 分支派发

Python 绑定使用 PrivateUse1 调度，设置当前设备和执行流。C 接口校验参数并构造 UAL 参数结构体，通过 RUN_OP 调用 BaseOp 的 find 和 run。
findImpl 根据形状和模式选择内核，run 在 handle 绑定的流上执行。两个 Prefill 接口共享分发器，按分支数 1 或 6 选择模板。
本算子族用于 PyTorch eager 与 SDAAGraph 路径。调用方显式管理状态和输出缓冲区，当前没有提供独立的推理插件接口。

| 接口 | 选择条件 | 执行方式 |
|---|---|---|
| forward | H=8 且 T>1 | 分块预取，其余使用通用递推 |
| decode | H<8、8≤H≤16、H>16 | 每个任务分别处理 8、16、64 行 |
| mix | C 为 128 的倍数 | 向量化，否则按 64 通道处理 |
| time_mix_output | H≥256 且 H 为 8 的倍数 | 分块处理，其余逐头处理 |

## 文件结构

- [Python 导出](../../api/tecoops/__init__.py) 和 [PyTorch 注册与参数校验](../../api/rwkv7.cpp)
- [C 接口实现](../../teco/interface/ops/rwkv7.cpp) 和 [设备内核](../../teco/ual/kernel/rwkv7/rwkv7.scpp)
- [UAL 参数结构体](../../teco/ual/args/rwkv7_args.h) 和 [分支派发](../../teco/ual/ops/rwkv7/rwkv7.hpp)
- [Zoo 参数定义](../../test/test_proto/tecokernel/rwkv7.proto) 和 [C++ CPU 参考计算](../../test/zoo/teco/rwkv7/rwkv7.cpp)
- [Python 单元测试](../../python_api_test/test_rwkv7.py)

## 使用示例

以下示例在同一设备上先处理三个 token，再用末状态续写一步。

```python
import torch
import torch_sdaa  # 注册 SDAA 后端
import tecoops

T, H = 3, 8
x = torch.full((T, H, 6, 64), 0.01, dtype=torch.float32, device="sdaa:0")
x[:, :, 1] = 0.75
initial = x.new_zeros((H, 64, 64))
cache = torch.empty_like(initial)
out = x.new_empty((T, H, 64))
tecoops.rwkv7_forward(x, initial, out, cache, T, H)

# 复用最后一组向量作为下一步的示例输入。
args = [v.contiguous().half() for v in x[-1].unbind(1)]
y = torch.empty_like(args[0])
tecoops.rwkv7_decode(*args, cache, y, H)
assert torch.isfinite(y).all() and torch.isfinite(cache).all()
```

### Python 3.11 单测

使用与解释器匹配的 PyTorch、Torch-SDAA 和 tecoops 扩展。CPython 3.11 需要 `cp311` 的 wheel，不能复用 `cp312` 的二进制扩展。在仓库根目录使用已安装的 wheel 或已完成原地构建的扩展，任选以下命令执行同一组测试。

```bash
python3.11 python_api_test/test_rwkv7.py
python3.11 -m unittest -v python_api_test.test_rwkv7
python3.11 -m unittest discover -s python_api_test -p test_rwkv7.py -v
```

测试入口仅使用标准库 `unittest` 组织用例，无需导入 `pytest`。13 个用例覆盖多步递推、连续 8 次图回放、移位状态读写、FP16 舍入、分块尾部和门控输出。

### C++ Zoo 与 CI

在构建好 SDAA 库和测试程序后，从仓库根目录运行以下命令。11 组测例覆盖 10 个接口，其中 FFN 分两种模式。Decode 的第二个输出与输入缓存共享存储，逐项对照 CPU 计算得到的读出和末状态。参考计算在 FP16 中间舍入时模拟次正规数归零。

```bash
cd test
source env.sh
./build/demo --gid=0 --gtest_filter='teco_rwkv7/*' --warm_repeat=3 --perf_repeat=50
```

在具备完整 CI 依赖的镜像中，从仓库根目录执行 `(cd tools && AFFECT_OPS=rwkv7 bash ci_test.sh)` 可定向复测。检查日志中是否包含 11 个 RWKV7 Zoo 用例、`Running test for operator: rwkv7` 以及 unittest 输出的 `Ran 13 tests` 和 `OK`。

Python 和插件测试共用算子清单，只运行具有 `teco/interface/ops/<op>.cpp` 接口的对应脚本。默认使用 Git 识别的变更算子，也可以通过 `AFFECT_OPS` 指定。源码包没有 Git 信息且未指定算子时，C++ Zoo 仍执行全量测试，API 阶段仅检查有独立同名绑定 `api/<op>.cpp` 的算子，当前为 RWKV7。显式设置 `AFFECT_OPS=all` 才会遍历全部原生接口。AXPY 为独立 JIT 示例，需在支持 `load_inline` 的环境中单独运行。RWKV7 当前没有独立插件测试。
