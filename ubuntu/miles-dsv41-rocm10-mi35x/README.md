# Miles / DeepSeek-V4.1 ROCm 镜像

基于 `rocm/sgl-dev:miles-rocm10-mi35x-20261117`，在构建阶段应用 DeepSeek-V4.1 的 MORI 权重同步、量化和权重重载补丁，并检查构建结果。启动容器后无需再次打补丁。

## 构建

需要 Linux amd64 Docker / BuildKit，以及基础镜像的 registry 访问能力。构建不需要 GPU、模型文件或 NFS。补丁已包含在仓库中，不需要在构建时下载源码。

```bash
git clone --single-branch --branch chunhui/dsv41-clean-docker \
  https://github.com/a1021223029-lgtm/Training-dockerfile.git
cd Training-dockerfile

set -o pipefail
docker build --network host --progress=plain -t dsv41-mori:local \
  ubuntu/miles-dsv41-rocm10-mi35x \
  2>&1 | tee dsv41-build.log
```

最后一个目录参数是构建上下文，必须包含 `Dockerfile`、`patches/`、`scripts/` 和 `tests/liz/`。也可以进入该目录后执行 `docker build --network host -t dsv41-mori:local .`。`--network host` 仅作用于构建过程，可按构建机网络配置省略。

## 基础镜像与补丁来源

- 基础镜像的 tag 和 digest 固定在 `Dockerfile` 中。
- 原始补丁来自 [lizamd/AgenticRL_disagg](https://github.com/lizamd/AgenticRL_disagg/tree/5044434bacc837022db9fbd452478e7833d7e74c/miles/dsv41)，commit 为 `5044434bacc837022db9fbd452478e7833d7e74c`。
- `patches/liz/` 保存 20 个原始补丁/辅助文件，`tests/liz/imp_test.py` 保存原始导入检查，均未修改。文件路径和 SHA256 见 [patches/UPSTREAM.json](patches/UPSTREAM.json)。
- `scripts/apply_patches.py` 和 `scripts/verify.py` 是镜像封装新增的脚本，不属于原始补丁。

补丁覆盖 MORI transport/weight publishing、cell/offload、DSV4.1 FP8/FP4 量化、replica 路径和布局、FP4 原地后处理、YaRN，以及 targeted expert gather。安装入口处理补丁执行顺序、镜像内路径和原 `apply_all.sh` 中的独立修改；量化 helper 安装到 Miles 包内，不依赖原来的个人 NFS 路径。

Python/GPU/RDMA 软件栈沿用基础镜像，不额外升级 torch、ROCm、aiter 或 MoRI。

### 为什么关闭 expandable_segments

Dockerfile 将 `PYTORCH_ALLOC_CONF` 和 `PYTORCH_CUDA_ALLOC_CONF` 都设为 `expandable_segments:False`，避免 MORI 在注册 GPU 内存用于 RDMA 传输时报错。

**这两行环境变量是本次封装增加的默认设置，不是从 Liz 原脚本照搬的；“不能开启”的要求来自 Liz 仓库收录的原补丁。** 依据如下，链接均固定到本次使用的 Liz commit：

- [Miles 原补丁，第 299–309 行](https://github.com/lizamd/AgenticRL_disagg/blob/5044434bacc837022db9fbd452478e7833d7e74c/miles/dsv41/patches/upstream/miles_pr4607_mori_p2p_transport.diff#L299-L309)：`_assert_no_expandable_segments()` 检查内存配置；发现 `expandable_segments:True` 就抛出 `ValueError`，提示 MORI 无法注册这种 GPU 内存，需要关闭该配置，或让 trainer 使用 CPU 传输缓冲区。
- [SGLang 原补丁，第 170–187 行](https://github.com/lizamd/AgenticRL_disagg/blob/5044434bacc837022db9fbd452478e7833d7e74c/miles/dsv41/patches/upstream/sglang_pr47890_remote_weight_loader_mori.diff#L170-L187)：`register_memory_region_mori()` 在注册模型权重前做相同检查，发现 `True` 就抛出 `RuntimeError`。

因此，这里显式设为 `False`，是把原补丁的限制落实为镜像默认配置。未设置也不等于开启；本设置的目的是明确关闭。

本次增加的构建步骤、代码路径和导入修改，以及验证脚本的作用，见 [PATCH_DETAILS.md](PATCH_DETAILS.md)。verify 中的“23 个文件”是检查范围，不是本次新改的文件数。

## 构建期验证

`scripts/verify.py` 在构建时自动执行，失败会终止构建：

- 检查必要 Python 模块能否被定位。
- 检查 23 个补丁后源码文件的 SHA256 和 Python 语法。
- 加载 `libibverbs`、`libionic`、`libmlx5` 及两套 verbs provider，检查镜像内动态链接。

这些检查不需要物理 GPU 或网卡，不执行模型推理、GPU 运算或 RDMA 传输。更换基础镜像导致源码 hash 不匹配时，需要重新核对补丁结果。

## 运行检查与网卡支持

构建完成后，可在 AMD GPU 主机执行原始导入检查：

```bash
docker run --rm --network host --device /dev/kfd --device /dev/dri \
  dsv41-mori:local python3 /opt/dsv41/tests/liz/imp_test.py
```

该脚本只做模块导入并打印信息，不是完整训练或网络验收。

网卡部分请在目标环境完成：

- 映射 `/dev/infiniband`，设置实际的 `MORI_RDMA_DEVICES` 和 GID。
- 检查网卡端口为 ACTIVE，并验证跨节点 MORI 权重传输。
- 如果使用 ionic 网卡，确认镜像内 `libionic` 与宿主机兼容；如需替换，提供已验证的软件包来源和版本。

模型、数据、quant map、Ray 和训练配置不属于镜像构建输入，由部署方准备。量化代码默认读取 `/data/dsv41/v41_quant_map.json`，可通过 `DSV41_QUANT_MAP` 覆盖；镜像不会自动生成该文件，也不会自动启动训练。

## 验证状态

已完成一次镜像构建、补丁源码校验、模块导入，以及单机 8 卡 MI350X 小矩阵计算和基础 FP8/FP4 量化检查。新增的双 provider 加载检查已在该构建镜像中单独执行通过。

尚未验证真实模型加载、跨节点 MORI 权重传输、ionic 实机和完整四节点训练。详细范围和证据见 [VALIDATION.md](VALIDATION.md)。
