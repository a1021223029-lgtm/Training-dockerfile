# Miles / DSV4.1：Liz 补丁本地保存版

Dockerfile 只展示基础镜像、COPY 补丁、执行安装和 verify。Liz 的文件保存在仓库里，不再把 Python 代码塞进 Dockerfile，也不在构建时 git clone。

**交付单位是整个目录**，不能再只发一个 Dockerfile。接收方 clone 此仓库或下载本目录即可。

## 文件分工

- `Dockerfile`：负责镜像组装，保持简短可读。
- `patches/liz/`：Liz 原来的 20 个功能补丁/辅助文件，原样保存。
- `patches/UPSTREAM.json`：记录来源仓库、固定 commit、每个原始文件的路径和 SHA256。
- `scripts/apply_patches.py`：本次封装的安装入口，处理路径、补丁顺序及原脚本中的独立修改。
- `scripts/verify.py`：本次封装的构建期检查，检查必要 Python 模块位置、23 个最终源码的 hash/语法，以及 ionic、mlx5 两套用户态 provider 的动态库加载。
- `tests/liz/imp_test.py`：Liz 原有的 import probe，原样保存。

原始文件来自 `lizamd/AgenticRL_disagg@5044434bacc837022db9fbd452478e7833d7e74c`。没有把本次封装的安装器或 verify 冒充为 Liz 的原文件。

## 构建

在仓库根目录执行，最后一个参数必须是本目录作为构建上下文：

```bash
set -o pipefail
docker build --network host --progress=plain -t dsv41-mori:chunhui \
  ubuntu/miles-dsv41-rocm10-mi35x \
  2>&1 | tee "$HOME/dsv41-build.log"
```

或者进入本目录执行 `docker build --network host -t dsv41-mori:chunhui .`。不要再用上一版的 `docker build - < Dockerfile`，那样没有 COPY 所需的上下文。这里的 `--network host` 用于绕过当前准备机缺失 docker0 的问题，不会固定镜像以后启动时的网络模式。

镜像仍基于 Liz 使用的 `rocm/sgl-dev:miles-rocm10-mi35x-20261117`，固定 digest。构建只需要能拉取基础镜像，不需要模型、GPU、个人 NFS 或在构建时访问 Liz 仓库。源码/Python/GPU/RDMA 软件栈沿用基础镜像。

## 补丁处理

应用 MORI 上游 diff、cell/offload、DSV4.1 量化、replica、FP4 原地后处理、YaRN 和 targeted gather 等原有修改。安装器的执行顺序保持上版不变，只改成本地补丁目录。

原文件中的个人 NFS 路径在构建时适配到镜像内目录；量化 helper 装到 Miles 包内，quant map 路径通过 `DSV41_QUANT_MAP` 指定。SGLang field_order 保留原 apply_all.sh 的独立字段注册处理。所有软件修改都在构建时完成，启动后不再打补丁。

没有新增模型准备、Ray/训练启动或 GPU 冒烟封装。运行参数和模型数据准备仍按 Liz 的原流程处理。

## verify 与运行检查

构建时自动执行 `scripts/verify.py`。它检查源码、依赖位置和两套 RDMA provider 的库加载；不执行 GPU 运算、枚举目标网卡或发起 RDMA 传输。最终源码 hash 已在用户提供的成功构建日志中通过；若换基础镜像导致不匹配，应核对源码，不要删除检查绕过。

构建成功后，可以单独运行 Liz 原有的 import probe：

```bash
docker run --rm --device /dev/kfd --device /dev/dri \
  dsv41-mori:chunhui python3 /opt/dsv41/tests/liz/imp_test.py
```

这个 probe 只做导入并打印信息，不是完整 GPU/MORI 测试。

## 同一个镜像用于 ionic 和 mlx5

基础镜像已同时安装两套用户态库；在已构建镜像中实测均可加载：

- ionic：`libionic.so.1.0.54.0-149.g3304be71`，包版本 `54.0-149.g3304be71`。
- mlx5：`libmlx5.so.1.24.50.0`，来自 `ibverbs-providers 50.0-2ubuntu0.2`。
- 两套 verbs provider 均为镜像内的 `rdmav34` 插件，均能被动态加载。

不需要按网卡类型反复修改 Dockerfile或删除另一套库。运行时挂载 `/dev/infiniband`，按实际设备设置任务环境，例如 `MORI_RDMA_DEVICES=mlx5_0` 或 `MORI_RDMA_DEVICES=ionic_0`，并配置该 fabric 的正确 GID。当前封装没有写死某个厂商设备名。

**双 provider 加载通过不等于所有 ionic/mlx5 宿主机都兼容。** 容器里的库仍需与宿主机驱动/固件适配。当前有 mlx5 准备机，没有 ionic 实机验证。Liz 额外替换的 `libionic.so.1.1.2410` 不在本镜像中；如果 maintainer 的集群确实依赖那份库，仍需确认准确来源，再构建适合该集群的版本。不要为了“同时支持”而无依据升级整套 RDMA 软件。

用户已反馈构建、Liz import probe 和单机 8 卡计算/基础量化通过；当前新增的是双 provider 构建期加载检查。模型加载、跨节点 MORI 和 ionic 实机仍未验证。见 [VALIDATION.md](VALIDATION.md)。
