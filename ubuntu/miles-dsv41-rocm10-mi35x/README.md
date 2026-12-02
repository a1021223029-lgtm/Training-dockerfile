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

镜像同时包含两套可加载的用户态 provider：

- ionic：`libionic1 54.0-149.g3304be71`。
- mlx5：`ibverbs-providers 50.0-2ubuntu0.2` 中的 mlx5 provider。

运行 RDMA 任务时需映射 `/dev/infiniband`，按目标机器设置 `MORI_RDMA_DEVICES`（例如 `ionic_0` 或 `mlx5_0`）及正确的 GID。设备名、宿主机内核驱动和固件由部署环境提供。

两套 provider 在镜像内共存和加载通过，不代表与所有宿主机驱动/固件兼容。ionic 实机尚未验证；原运行流程额外使用的 `libionic.so.1.1.2410` 未包含在此镜像中。目标 ionic 集群若依赖该库，需先确认来源和兼容版本，再进行适配。

模型、数据、quant map、Ray 和训练配置不属于镜像构建输入，由部署方准备。量化代码默认读取 `/data/dsv41/v41_quant_map.json`，可通过 `DSV41_QUANT_MAP` 覆盖；镜像不会自动生成该文件，也不会自动启动训练。

## 验证状态

已完成一次镜像构建、补丁源码校验、模块导入，以及单机 8 卡 MI350X 小矩阵计算和基础 FP8/FP4 量化检查。新增的双 provider 加载检查已在该构建镜像中单独执行通过。

尚未验证真实模型加载、跨节点 MORI 权重传输、ionic 实机和完整四节点训练。详细范围和证据见 [VALIDATION.md](VALIDATION.md)。
