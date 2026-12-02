# 本次做了哪些修改

这次主要把 Liz 已有的补丁整理成可以直接构建的镜像。原始文件保存在 `patches/liz/`，来源和版本见 [patches/UPSTREAM.json](patches/UPSTREAM.json)。下面只列本次整理时增加的修改。

## Dockerfile：构建时自动打补丁

- 使用 Liz 的基础镜像，并固定镜像版本和 digest。
- 把补丁和脚本复制进镜像，在构建时依次执行 `apply_patches.py` 和 `verify.py`，启动容器后不用再手动打补丁。
- 设置 `PYTORCH_ALLOC_CONF` 和 `PYTORCH_CUDA_ALLOC_CONF` 为 `expandable_segments:False`，满足 MORI 对 GPU 内存分配方式的要求。

## apply_patches.py：串起原有步骤，并修改路径

这个脚本是本次新增的，具体做了以下处理：

- **统一执行补丁**：按顺序执行 Liz 原有的 diff 和补丁脚本，也包含原 `apply_all.sh` 中的 YaRN 修正和 FP4 启用设置。补丁不匹配或子脚本报错时，立即终止构建。
- **修改补丁文件的读取位置**：将 `dsv41q_patch.py`、`expert_scatter_patch.py` 中写死的 `/shared_nfs/USER/dsv41/tools` 改成镜像内的 `/opt/dsv41/patches/liz`。这些替换只发生在构建中的镜像里，仓库保存的 Liz 原文件不变。
- **修改量化代码的导入方式**：将 Liz 的 `dsv41_quant.py` 复制到 Miles 的 `processors` 目录；`quantizer_dsv41.py` 原来通过 NFS 路径导入它，现在改成从同一个 Python 包导入：`from . import dsv41_quant as _Q`。
- **允许指定 quant map 路径**：`quantizer_dsv41.py` 原来读取固定的 NFS JSON 路径，现在读取环境变量 `DSV41_QUANT_MAP`，默认位置是 `/data/dsv41/v41_quant_map.json`。运行时需要准备并挂载这个文件。
- **适配 SGLang 的字段列表**：基础镜像中的 `field_order.py` 与原 diff 对不上，因此单独插入 `remote_instance_weight_loader_start_seed_via_mori`，保留文件中的其他字段。这沿用了 Liz 原安装脚本的处理思路。

上面涉及 Miles 的量化文件位于 `miles/backends/megatron_utils/megatron_to_hf/processors/`，SGLang 字段列表位于 `python/sglang/srt/arg_groups/field_order.py`。

## verify.py：构建结束前检查结果

这个脚本也是本次新增的，用来检查：

- 必要的 Python 模块能否找到。
- 打完补丁后的 23 个源码文件是否与预期一致，以及 Python 语法是否正确。**23 是检查的文件数，不是本次新改了 23 个文件。**
- `libibverbs`、`libionic`、`libmlx5` 和 ionic、mlx5 的 RDMA 库能否加载。

这些是构建检查；GPU 运算和实际 RDMA 传输需要另外测试，已做的测试见 [VALIDATION.md](VALIDATION.md)。
