# Tesla T4（sm_75）源码交付

目标为 Linux x86_64、CUDA 13.0、CMake 3.31.10、g++ 13.3，模型为 qwen4exp 与 qwen35，研究探针开启。工作站执行了源码、寄存器映射、边界、分派和归档检查。T4 编译、设备数值、寄存器用量、实际占用率和速度均待 Colab 验收。

## 运算路径和资源

| 路径 | T4 实现和预算 |
|---|---|
| INT8 MMQ、Q8、量化 head | K16 按上下 8 行拆成两条 m8n8k16。K32 在同一累加器上再处理后半 K，共四条。混合 u8×s8 保留两侧符号。维持原生 ldmatrix.x2/x4。MMQ 的预热和 launch 使用同一实卡 opt-in 上限，按每个 kernel、每张卡设置一次。 |
| I8 和 Q8 prefill | I8 64×128 tile 的同步单缓冲为 24,576 B，原双缓冲为 49,152 B。外置非对齐行 scale 安全读取。Q8 plane 在 1–15 token 用 dp4a，每 32 项按原顺序缩放并累加，16 token 起用 INT8 Tensor Core。 |
| 单步 decode 和专家 | Q4_K、IQ4_XS 等量化点积保留现有 dp4a 路径。Q8 planes 多列 decode 在 1–3 列用 dp4a，4–8 列和更宽窗口分别用 32×8、32×16 INT8 tile，动态共享内存 12,672 / 15,104 B，各另有 256 B 静态量。IQ 专家绕开仅支持较新架构的 stream 实例。NVFP4 decode 用 64 行×8 项、128 线程、两级 13,568 B 的非 TMA 专家 tile。 |
| FP16、BF16、TF32 | m16n8k16 拆为两条 m16n8k8，分别覆盖 FP32、FP16 累加器。BF16 整个 warp 的操作数都适合无损转成正规 FP16 或零时用 Tensor Core，超范围片段用 shuffle 和 FP32 FMA。TF32 布局走 FP32 FMA，显式 TF32 转换保留原舍入。小 M 的 BF16 行积复用原生 FP32 GEMV。 |
| FP4、FP8 和窗口矩阵 | 稠密与分组 MoE 在建 tensor map 前分派。E2M1 码表、偶数舍入、E4M3 和子块 scale 在设备解码，保留各 API 的 gather、双项量化、SwiGLU、残差和输出类型。FP4 的 704 列双项末段已修正缓冲长度。窗口 BF16/Q8/NVFP4 在 T4 使用两级缓冲。常规 FP8 thin/compat 分别用 20,480 / 24,576 B。 |
| GDN、GQA | GDN prompt 用整个 CTA 同步装载，BF16/FP32 暂存各 11,392 / 12,416 B。17–32 行宽 GDN 窗口用 split32 和 norm，动态 59,648 B。GQA FP16/K8V5 每 tile 48 个 query 行，59,136 B。INT8 GQA 单级 50,176 B，维持 64-cell 概率量化范围。 |
| Qwen4Exp 专用路径 | QSA FP16 chunk 从全局流式读取 V，8/12 query heads 分别用 38,912 / 40,960 B。长上下文按 256 个局部结果合并。Q8 head 的两个宽度用 37,376 / 46,592 B。dense_sk 改为两级，IQ3_S 在请求大块 opt-in 前检查架构。HC FP8 down 分段使用 8–32 KiB。纯 T4 的 thin GEMM 用 24 KiB，HC up-mix 用 32 KiB。长 router 和 fused GR 按预算分块。 |
| 分派和模型准备 | Qwen4Exp 的 BF16 product 和预热避开 T4 上的 BF16 cuBLAS 调用，FP16 的合适形状沿用 cuBLAS。T4 的预热暂存合计 73 MiB。NVFP4 专家走 MMQ 时按 MMQ 计算工作区。warp 整数 add/or/max 用全 warp shuffle。EXL3 保留完整 128×128 tile，以 65,536 B 动态 opt-in 运行。大词表采样用有界位图，碰撞时查询真实历史计数。 |

同步 copy 支持 4/8/16 字节、16 字节向量搬运、源前缀和零填充。跨线程发布在原 warp 或 CTA 的同步点完成。GDN 生产与消费在 T4 使用统一迭代，避免在分支内放置块级屏障。较新架构保留原生 MMA、完整向量三操作数 cp.async、零填充四操作数 cp.async，以及相应 TMA 入口。指定双模型的公共头、模板实例和按形状多次包含的 .inc 均在静态扫描范围内。[CUDA 13.0 PTX ISA 的 warp matrix fragment 与指令定义](https://docs.nvidia.com/cuda/archive/13.0.0/parallel-thread-execution/index.html#warp-level-matrix-instructions-mma)

原快照没有 src/vision。构建会明确启用文本推理和外部 embeddings，内置图像／视频编码入口会报告缺件。将补丁叠加到带同版视觉源码的完整树时，CMake 会链接真实视觉目标。该完整树分支仍需单独编译验证。

## 数值和速度的验收口径

- 主机索引参考逐项通过 384 个 INT8 输出和 256 个 TF32/BF16 输出。枚举 65,536 个 BF16 位模式，验证进入快速分支的值都可精确转成 FP16。8 个 E2M1 幅值与 127 个有效 UE4M3 scale 的 1,016 个乘积全部可用 FP16 精确表示。
- 设备探针使用非零 C、混合符号、范围相差 100 个二进制指数的 BF16 操作数，以及 0–16 字节的源前缀。10 组预期均为 0 个 mismatch。FP16 两次 K8 的中间舍入、浮点规约顺序以及概率量化会影响一般输入，整模型比较使用相同权重、输入、KV 设置与采样种子。
- 项目测试保留原阈值。例如 Q8 产品参考相对误差上限 2e-5，FP8 产品 1e-5，MXFP8 专家中间／最终输出分别 2e-3、2e-5。Q8 测试含 15/16/17 个 token、尾行和输出哨兵。I8 测试覆盖负数及重排行号、偏移 scale、Add 和输出步长。退出码 77 是跳过。
- 按题给的 320 GB/s 和块结构计算，单次只读权重时 Q4_K（144 B/256 权重）、IQ4_XS（136 B/256）、Q8_0（34 B/32）的带宽上界分别为 569、602、301 G 权重/秒。一次解码理想下界为每 token 实际必读的字节数除以 320 GB/s。KV、scale 之外的附加 I/O、PCIe、专家路由和小 kernel 的调度另计。较宽 prefill 用 Tensor Core 复用同一权重。少量极值触发 FP32 或单级同步搬运时，实测速率会随输入变化。
- 仅按共享内存计算，24 KiB tile 每 SM 至多放两个 CTA，50,176–65,536 B tile 至多一个。最终可驻留 warp 数还受线程数与 ptxas 寄存器分配限制。Colab 上记录 ptxas 资源、实际时钟、峰值显存、prefill 和 decode 分项吞吐。

## Colab 验收

从源码根目录执行。默认发布配置关闭 BUILD_TESTING，单独的探针无需模型权重。

```bash
set -eu
opts=(-DBASALT_MODELS='qwen4exp;qwen35' -DCMAKE_CUDA_ARCHITECTURES=75 -DBASALT_RESEARCH_PROBES=ON)
cmake -S . -B build-t4 "${opts[@]}" -DBUILD_TESTING=OFF -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
cmake --build build-t4 -j2
nvcc -std=c++20 -arch=sm_75 -Xptxas=-v tests/cuda/sm75_compat_probe.cu -o build-t4/sm75-probe
build-t4/sm75-probe
compute-sanitizer --error-exitcode 1 --tool memcheck build-t4/sm75-probe
```

同一份源代码另建 parity 目录。记录每个测试的输出并核对实际执行的用例。

```bash
cmake -S . -B build-t4-tests "${opts[@]}" -DBUILD_TESTING=ON
checks=(q8_gemm_test i8_gemm_epilogue_test prefill_mmq_tiles_test fp8_gemm_test fp4_dense_tma_test moe_mxfp8_test gqa_attn_parity gdn_seg_split_parity)
cmake --build build-t4-tests -j2 --target "${checks[@]}"
pattern=$(IFS='|'; echo "${checks[*]}")
ctest --test-dir build-t4-tests -R "^($pattern)$" --output-on-failure
```

有匹配的模型文件和 fixtures 时设定 MODEL 与 FIXTURES。两种模型分别跑同一套参数，保留首轮冷启动与后续稳态结果，和同一块 T4、同一输入的基线比较。

```bash
build-t4/bin/basalt-bench --model "$MODEL" --fixtures "$FIXTURES" -p 16384 -t conv -r 3 --seed 1 --logs build-t4/bench-logs
```

## 文件清单

下表目录与文件名拼接后即为相对源码根目录的完整路径。清单包括交付说明本身。

| 目录 | 文件 |
|---|---|
| `.` | `CMakeLists.txt`, `t4_sm75_optimization_notes.md` |
| `cmake` | `engine_flags.cmake`, `target_arch.cmake` |
| `include/basalt/kernels` | `narrow_bf16.cuh` |
| `include/basalt/kernels/fp8_tma` | `common.cuh` |
| `src/dense` | `internal.hpp`, `model.cpp`, `session.cpp` |
| `src/kernels/cuda` | `dense_ops.cu`, `exl3_kernels.cu`, `expert_tile.cuh`, `gdn_prompt.cu`, `gdn_window.cu`, `gqa_attn.cu`, `head_topk.cu`, `iq_kernels.cu`, `moe_tile.cu`, `native_mmvq.cu`, `q80_screen.cu`, `q8_mma.cu`, `sampler.cu`, `sm75_compat.cuh`, `window_gemm.cuh`, `window_gemm_f8.cu`, `window_gemm_nvfp4.cu`, `window_gemm_sliced.cuh` |
| `src/models/qwen4exp` | `qwen4exp.cmake` |
| `src/models/qwen4exp/kernels` | `dense_sk.cu`, `dense_tc.cu`, `fused_gr.cu`, `fused_gr_body.inc`, `hc_fp8_mix.cu`, `hc_fused.cu`, `q5k_head.cu`, `q6k_head.cu`, `q80_vhead.cu`, `qsa.cu`, `qsa_dec_attn.cu`, `qsa_dec_attn_body.inc`, `qsa_prompt_attn.cu`, `qsa_prompt_attn_body.inc`, `qsa_prompt_union.cu`, `qsa_select.cu`, `qsa_topk_part.cu`, `router_top10.cu` |
| `src/models/qwen4exp/load` | `context.hpp`, `dispatch.cpp`, `vision.cpp` |
| `src/models/qwen4exp/prefill` | `gemm.cu`, `kernels.cu`, `kernels_body.inc`, `layout.cpp` |
| `src/models/qwen4exp/serve` | `qfn_engine.hpp`, `qfn_runtime.hpp`, `qfn_session.hpp`, `qfn_vision.cpp` |
| `src/prefill` | `fp4_dense.cu`, `fp8_gemm.cu`, `i8_gemm.cu`, `moe_fp4.cu`, `moe_mxfp8.cu`, `packed_fp4_fallback.cuh`, `q8_gemm.cu` |
| `src/prefill/mmq` | `mma.cuh`, `mmq_common.cuh`, `mmq_host.cu` |
| `src/program/cli` | `arguments.cpp`, `help.cpp` |
| `src/program/generate` | `adapter.cpp` |
| `src/program/serve` | `session_engine.cpp` |
| `tests/cuda` | `sm75_compat_probe.cu` |
| `tests/kernels` | `i8_gemm_epilogue_test.cpp`, `q8_gemm_test.cpp` |

## 交付与回滚

`basalt_t4_sm75_source.zip` 可直接解压到空目录。`t4_sm75_overlay.zip` 用于覆盖同一版本的原树。两个包都从本次工作区生成，完整源码包排除了遗留的 .bak 文件。仓库原始字节保存在单独的 `t4_sm75_rollback.pyz`。把回滚包放在源码根目录执行以下命令。校验模式只读，回滚模式先核对每个文件，发现后续编辑就停下。

```bash
python t4_sm75_rollback.pyz --check
python t4_sm75_rollback.pyz --restore
```
