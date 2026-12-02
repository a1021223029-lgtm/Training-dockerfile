# 补丁来源与封装适配明细

**本文列出的 23 个文件是镜像最终校验的运行源码范围，不是本次封装新写或重新实现的 23 个文件。** MORI、量化、offload、FP4 重载、YaRN 和 targeted gather 等功能逻辑，来自 Liz 仓库已有的 diff、补丁脚本和辅助代码。

来源分为两部分：

- **Liz 原有功能补丁**：第一部分逐文件列出原补丁会带来的功能变化，便于审阅其相对基础镜像的影响。这里的“新增模块/分支”均指 Liz 的原有代码相对基础镜像的新增，不表示本次重新开发。
- **本次封装适配**：第二部分单独列出构建期安装、路径与导入适配、环境配置和 verify。其中 `dsv41_quant.py` 的函数代码来自 Liz，本次将它从外部辅助目录安装到 Miles 包内；quantizer 的导入和 JSON 路径也做了适配。

23 个校验对象为 Miles 15 个、SGLang 7 个、aiter 1 个；它们反映应用原补丁并完成封装适配后的最终状态。Dockerfile、安装器、verify 和来源清单等封装文件不计入这 23 个文件。

原始补丁来自 [lizamd/AgenticRL_disagg@5044434bacc837022db9fbd452478e7833d7e74c](https://github.com/lizamd/AgenticRL_disagg/tree/5044434bacc837022db9fbd452478e7833d7e74c/miles/dsv41)。仓库中的原文件及 SHA256 记录见 [patches/UPSTREAM.json](patches/UPSTREAM.json)。安装入口为 [scripts/apply_patches.py](scripts/apply_patches.py)。

## 一、Liz 原有功能补丁

本部分说明 Liz 已有代码的功能，不是本次封装新增功能的清单。各项的原文件来源列在对应小节末尾；本次额外适配统一见第二部分。

### Miles：MORI 传输与参数支持

以下路径均相对镜像内 `/root/miles/`。

- **`miles/backends/training_utils/weight_update/protocols/transports/mori.py`（Liz 补丁提供的新模块）**：实现 `MoriTransport`，使用 MoRI-IO 注册传输缓冲区、连接远端 engine、向远端已注册权重内存执行 RDMA write，并处理完成状态、超时和资源释放。支持 GPU/CPU source buffer；GPU buffer 路径拒绝不受支持的 expandable-segment 配置。
- **`miles/backends/training_utils/weight_update/protocols/p2p.py`**：按 `p2p_transport` 创建 MORI/NIXL/Mooncake transport；MORI 获得超时和 buffer 类型配置。另增加 `MILES_P2P_REPLICA_MODEL_PATH`，允许 replica 使用 engine 的量化 checkpoint，而不是 trainer 的 BF16 checkpoint。
- **`miles/backends/training_utils/weight_update/checksum_utils.py`**：checksum 输入由仅允许 CPU tensor，放宽为允许 CPU 或当前平台 GPU tensor，以支持 MORI GPU source buffer。
- **`miles/utils/args/configs/rollout.py`**：`p2p_transport` 增加 `mori`；新增 `p2p_mori_transfer_buffer` 参数，允许 `gpu`/`cpu`。
- **`miles/utils/arguments.py`**：MORI p2p 默认使用 GPU buffer；禁止在其他传输模式下误用该 buffer 参数。

来源：`patches/liz/upstream/miles_pr4607_mori_p2p_transport.diff`；replica 路径部分来自 `replica_path_patch.py`。

### Miles：DSV4.1 量化

- **`miles/backends/megatron_utils/megatron_to_hf/processors/quantizer_dsv41.py`（Liz 提供的 quantizer，本次另有导入/路径适配）**：在 Megatron→HF 权重转换后，根据 quant map 选择 FP8 dense 参数，根据 expert 名称选择 FP4 expert 参数；输出量化权重和对应 scale，其他参数保持原样。
- **`miles/backends/megatron_utils/megatron_to_hf/processors/dsv41_quant.py`（Liz 已有辅助代码，本次复制到 Miles 包内）**：提供 BF16→FP8 block quantization 和 BF16→packed FP4。dense 使用默认 32×32 block，expert 使用沿 K 方向的 1×32 block，scale 为 UE8M0；packed FP4 以 int8 容器承载。函数代码不是本次新增的算法实现。
- **`miles/backends/megatron_utils/megatron_to_hf/processors/__init__.py`**：给 `quantize_params` 增加 `quant_method == "dsv41"` 分支，调用上述 quantizer。
- **`miles/backends/megatron_utils/actor.py`**：当 HF 配置未提供量化配置且 `MILES_DSV41_QUANT=1` 时，启用 DSV4.1 quantization 配置。

来源：`dsv41q_patch.py`、`quantizer_dsv41.py`、`dsv41_quant.py`。镜像内的 helper 导入和 quant map 路径另有封装适配，见下文。

### Miles：expert gather 与 replica 布局

- **`miles/backends/megatron_utils/update_weight/expert_gather.py`**：追加 `TargetedExpertGather`，通过不均匀 all-to-all 将 expert 数据只发送到实际负责向 engine 写入的 trainer rank，减少所有 rank 都收集完整 expert batch 的通信。
- **`miles/backends/megatron_utils/update_weight/hf_weight_iterator_direct.py`**：加入 gather factory 和选择逻辑，通过 `MILES_P2P_TARGETED_GATHER` 等配置选择 targeted gather；利用 engine GPU/EP 配置确定 expert 的接收方。
- **`miles/backends/training_utils/weight_update/protocols/utils/model_replica.py`**：记录 reload layout 时，如果后处理后的 tensor 形状与构造时不同，但连续且元素数相同，使用构造时的 shape/stride 描述加载布局。

来源：`expert_scatter_patch.py`、`expert_scatter_class.py`、`expert_scatter_helper.txt`、`replica_shape_patch.py`。

### Miles：启动 offload 与 launcher

- **`miles/ray/rollout/server_cell.py`**：将启动 offload 放入独立异步任务；开始后避免重复生成式健康探测。首次 probe 超时改为 900 秒，释放内存前取消排队请求并等待 10 秒；启动时只释放/恢复指定的权重和 KV cache 内存，不释放 CUDA Graph pool。
- **`miles/ray/rollout/inference_controller.py`**：cell tick 超时由 120 秒改为 3600 秒；KV cache 的 offload/onload 不再连带释放/恢复 CUDA Graph pool。保留 graph pool 是原补丁针对 ROCm memory-saver 行为的处理，其问题解释在原注释中包含假设，不应当作本次已独立验证的根因。
- **`scripts/run_deepseek_v4_1.py`**：将 engine 的 `SGLANG_DSV4_FP4_EXPERTS` 从 `0` 改为 `1`，并增加以下三个值为 `0` 的配置，避免原生 FP8/FP4 路径遇到不兼容的 MXFP8 activation fusion：`SGLANG_HIP_FFN_NORM_MXFP8`、`SGLANG_HIP_WO_A_MXFP8`、`SGLANG_HIP_SHARED_ACT_MXFP8`。

来源：`patch_cell.py`、`patch_cell2.py`、`patch_cell3.py`、`launcher_env_patch.py`，以及原 `apply_all.sh` 中对 launcher 的修改。

### SGLang：MORI seed 与权重发布

以下路径相对镜像内 `/sgl-workspace/sglang/`。

- **`python/sglang/srt/arg_groups/fields/model.py`**：新增 `remote_instance_weight_loader_start_seed_via_mori` 配置项。
- **`python/sglang/srt/arg_groups/field_order.py`**：注册上述配置项的字段顺序。此文件采用独立插入方式，保留基础版本的其他字段，而不是直接套用不匹配的 diff hunk。
- **`python/sglang/srt/arg_groups/model_path_hook.py`**：增加 MORI seed 配置检查；拒绝同时启用多个 seed transport、冲突的 remote loader backend 或会释放已注册权重的 memory-saver 配置，并检查 `mori` 包存在。
- **`python/sglang/srt/model_executor/model_runner_components/remote_instance_weight_transporter.py`**：创建 MORI engine，注册本 rank 的 GPU 权重内存，并发布 engine descriptor、权重地址和 memory descriptor，供 trainer 连接和写入。
- **`python/sglang/srt/model_loader/remote_instance_weight_loader_utils.py`**：新增 `register_memory_region_mori`；注册前检查 expandable-segment 配置。另外从发布的权重中排除派生的 `weight_scale_inv_mx`，由 engine 后处理重新生成。
- **`python/sglang/srt/server_args.py`**：MORI seed 模式参与 engine-info bootstrap 和并行配置注册条件。

来源：`patches/liz/upstream/sglang_pr47890_remote_weight_loader_mori.diff`；派生 scale 过滤来自 `engine_mx_patch.py`。

### SGLang：FP4 后处理和重复加载

- **`python/sglang/srt/layers/quantization/fp8.py`**：这是多个补丁共同修改的一个文件。
  - `a16w4_inplace_patch.py`：增加 `_assign_keep_storage`，并将 a16w4 权重/scale shuffle 的赋值替换为该 helper；在连续性、字节数、设备等条件满足时复用原存储，减少已发布给 p2p 的地址因重新绑定而变化。条件不满足时 helper 仍保留重新绑定的 fallback。
  - `a16w4_copyrebind_patch.py`：`_copy_or_rebind` 的 fallback 改为使用 `_assign_keep_storage`。
  - `aiter_fp4_inplace_patch.py`：另一条 aiter FP4 weight/scale shuffle 路径也使用该 helper。
  - `a16w4_restore_patch.py`：重载前将后处理展平的 expert scale 恢复为三维视图。
  - `a16w4_restore_dtype_patch.py`：重载前将 packed FP4 权重视图恢复为 checkpoint loader 使用的 int8 视图。

这些修改服务于重复权重同步，不是更换推理 kernel 实现或升级 aiter。

### aiter：YaRN 设备上下文

以下路径相对镜像内 `/sgl-workspace/aiter/`。

- **`aiter/rotary_embedding.py`**：将 YaRN ramp-mask 调用包装在显式 `torch.device('cuda')` 上下文中，避免 p2p replica 在 meta 设备构造模型时继承错误的设备上下文。

来源：原 `apply_all.sh` 内嵌的 rotary 修正。

## 二、本次镜像封装新增的适配

本次的额外工作如下；没有重新实现第一部分的 MORI transport、量化算法或 targeted gather：

1. **构建期安装入口**：新增 `scripts/apply_patches.py`，把原先分散在启动脚本和 `apply_all.sh` 中的步骤放到 Docker build。上游 diff 先 `git apply --check`；完整已应用可接受，部分应用/不匹配会失败。子脚本失败也会使构建失败。
2. **补丁输入路径**：只在镜像内将 `dsv41q_patch.py`、`expert_scatter_patch.py` 的 `/shared_nfs/USER/dsv41/tools` 输入适配为 `/opt/dsv41/patches/liz`。仓库中保存的 Liz 文件保持原样。
3. **量化 helper 安装**：将 `dsv41_quant.py` 一起复制到 Miles processors 包，将 quantizer 的 NFS `sys.path`/绝对导入改为包内相对导入。量化算法本身未因此更改。
4. **quant map 位置**：将写死的 NFS JSON 路径改为读取环境变量 `DSV41_QUANT_MAP`，默认 `/data/dsv41/v41_quant_map.json`。JSON 本身需要针对 checkpoint 准备和挂载，不在构建时生成。
5. **字段注册兼容**：跳过 SGLang 原 diff 的 `field_order.py` hunk，沿用原 `apply_all.sh` 的独立注册思路补入 MORI 字段，保留基础版本其余字段。
6. **内存分配环境**：Dockerfile 显式设置 `PYTORCH_ALLOC_CONF=expandable_segments:False` 和 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False`，对应 MORI 补丁对该模式的限制。
7. **构建期 verify**：新增 `scripts/verify.py`，检查依赖模块位置、23 个最终源码的 SHA256/语法，以及 ionic、mlx5 两套用户态 provider 的动态加载。它不执行 GPU 运算或 RDMA 数据传输。

## 三、未包含的改动

- 应用上游 diff 时排除了 `tests/*`、`test/*`、`docs/*`、`examples/*`，因此没有同步那些测试/文档/示例的配套修改；核心运行源码的修改按上述清单应用。
- 没有升级或重新安装基础镜像的 torch、ROCm、aiter、MoRI 等软件栈。
- 没有替换 `libionic` 为 Liz 原流程额外使用的 `libionic.so.1.1.2410`；两套 RDMA provider 均来自基础镜像。
- 没有改训练超参数或自动生成模型、数据和 Ray 配置，也没有新增训练启动封装。

上述清单说明源码和封装的变更范围，不等于模型/多节点训练已完成验证。实际验证范围见 [VALIDATION.md](VALIDATION.md)。
