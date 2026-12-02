# Miles / DeepSeek-V4.1：单文件构建

基于 Liz 使用的 `rocm/sgl-dev:miles-rocm10-mi35x-20261117`，在构建阶段整合现有补丁、缺失的命令行工具和可选的 NIC 用户态库。只需发送本目录的 **Dockerfile**，不需要一起发送本地源码、patch、脚本或模型文件。

基础镜像 digest 固定为 `sha256:643fcb97378ab456e6a06a34e02d850dccbfdc22ef2aa72d3c8098c53aa8afb1`；Liz 的改动固定为 `lizamd/AgenticRL_disagg@5044434bacc837022db9fbd452478e7833d7e74c`。不追随 main，不在运行时改源码。模型和数据在运行时挂载。

## 先构建，暂不跑完整训练

宿主机可以是 CentOS；容器用户态继承 Ubuntu 基础镜像。需要 Linux amd64 Docker / BuildKit，以及 Docker Hub、GitHub 网络；缺工具时还会访问基础镜像的 apt 源。基础镜像压缩层约 18 GiB，解压和构建还需要额外空间。

在仓库根目录执行：

```bash
set -o pipefail
docker build --progress=plain -t dsv41-mori:chunhui \
  - < ubuntu/miles-dsv41-rocm10-mi35x/Dockerfile \
  2>&1 | tee "$HOME/dsv41-build.log"
```

也可以只下载一个 Dockerfile，在空目录里运行 `docker build --progress=plain -t dsv41-mori:chunhui .`。以上标准输入方式完全不发送本地构建上下文。构建不需要 GPU，不会下载模型。

若失败，先保留 `dsv41-build.log` 中第一处错误，尤其是 patch anchor、最终文件 hash 或包依赖错误；不要删除检查继续构建。现阶段尚未完成实际 Docker build，见 [VALIDATION.md](VALIDATION.md)。

## 构建完成后先检查源码安装

这一步不需要映射 GPU：

```bash
docker run --rm dsv41-mori:chunhui \
  python3 /opt/dsv41/scripts/check_install.py
```

它检查必要 Python 模块能否被定位，以及全部 23 个最终源文件的 SHA256 和 Python 语法。此时还没有验证模块的 GPU 动态库/API、模型加载或网络通信。

## 再做单机 GPU / RDMA 冒烟

当前准备机只读检查到：8 张 MI350X（gfx950）、4 个 ACTIVE 的 `mlx5_*` RDMA 设备。下面使用已观察到的 `mlx5_0`；换机器时改成该机器真实设备名。

```bash
set -o pipefail
docker run --rm --network host --ipc host \
  --device /dev/kfd --device /dev/dri --device /dev/infiniband \
  --cap-add IPC_LOCK --ulimit memlock=-1:-1 \
  -e EXPECTED_GPU_COUNT=8 -e MORI_RDMA_DEVICES=mlx5_0 \
  dsv41-mori:chunhui \
  bash /opt/dsv41/scripts/smoke_test.sh \
  2>&1 | tee "$HOME/dsv41-smoke.log"
```

如果先单独查 GPU，把 `-e MORI_RDMA_DEVICES=mlx5_0` 换成 `-e CHECK_RDMA=0`。日志会明确显示 RDMA 被跳过；不能据此宣称网络已验证。

这份冒烟脚本执行：源码检查、Liz 原始 import probe、关键模块/MoRI API import、ROCm/dtype 检查、8 张 GPU 各自一次小张量运算，以及指定 RDMA 设备查询与 ACTIVE 状态检查。它不会启动 Ray、下载模型或运行训练。

**通过不代表**双机 MORI 写入、权重数值一致性、模型推理、性能或完整训练已验证。Liz 的原方案是 3 个训练节点 + 1 个 rollout 节点，共 32 GPU；当前单台 8 GPU 机器不能直接验证该拓扑。

## 冒烟测试是谁写的

- `/opt/dsv41/scripts/smoke_test.sh`：本次封装新增，作者为本次协作助手。不是 Liz 已验证过的完整训练测试。
- `/opt/dsv41/scripts/check_install.py`：本次封装新增的源码/依赖检查。
- `/opt/dsv41/src/miles/dsv41/tests/imp_test.py`：Liz 仓库原有脚本；冒烟会原样调用它。它检查 SGLang import，并打印 MORI 相关信息。
- Liz 还提供 `quant_rt_test.py`、`quant_miles_test.py`、`mori_bench.py` 等。这些保留在克隆的原仓库里；部分依赖原模型路径或 NFS，未改造成当前冒烟，也没有在这里执行。

## 补丁与依赖

构建阶段整合：Miles/SGLang MORI 上游 diff；3 个 cell/offload 修正；DSV4.1 FP8/FP4 量化；launcher 环境；replica 路径/布局；派生 scale 过滤；FP4 原地后处理与重载 dtype；aiter YaRN；targeted expert gather。

复用基础镜像的 torch/ROCm、Miles、SGLang、aiter、MoRI、Ray、safetensors、transformers、triton，不另行升级 GPU/Python 栈。必要命令 `git`、`curl`、`ip`、`ibv_devinfo` 若缺失，会在构建时用 apt 安装。包依赖、Python 模块、补丁不匹配会使构建/检查失败，不会在启动后偷偷修复。

### libionic 怎么处理

`mlx5_*` 使用 Mellanox provider。默认保留基础镜像的 RDMA 库，不把 Liz 的 ionic 配置硬套到这台机器。仍需冒烟确认容器 provider 与宿主机兼容；目前没有测试实际 RDMA 数据传输。

如果给 `ionic_*` 集群构建，而且确实需要 Liz 的 `libionic.so.1.1.2410`，在构建时提供可信的 HTTPS 下载地址和 SHA256：

```bash
docker build --progress=plain -t dsv41-mori:ionic \
  --build-arg LIBIONIC_URL='https://your-artifact-server/path/to/library-or-package' \
  --build-arg LIBIONIC_SHA256='<实际下载文件的64位SHA256>' \
  - < ubuntu/miles-dsv41-rocm10-mi35x/Dockerfile
```

下载物可以是原始 x86_64 `.so`，或包含唯一 `libionic.so.1.1.2410` 实体文件的 `.deb`。构建先验证下载 SHA256、ELF 架构，再重现原脚本的库覆盖/链接，执行 `ldconfig` 和依赖符号检查，并写入 `/opt/dsv41/libionic-override.json`。这是有记录的库覆盖，不是将 `.deb` 全包装入 dpkg；不改宿主机、不装内核驱动、不从 NFS 读取，也不保留启动后安装库的脚本。

**尚缺**原来那份 2410 库的准确下载地址和 SHA256。已核对 AMD 官方公开仓库的 17 个发布目录、30 个 Ubuntu `libionic1` 包，未找到同名文件；文件也可能被原流程重命名，不能从文件名推断包版本。没有拿别的版本冒充。此缺口影响需要该库覆盖的 ionic 集群；当前 Mellanox 准备机默认不请求覆盖。

## 模型和完整训练：冒烟之后再准备

需要另外准备原始 FP8/FP4 checkpoint、trainer 的 BF16 checkpoint、GSM8K parquet，以及足够的模型/offload 空间。在所有容器内统一挂载：

```text
/data/original
/data/bf16
/data/datasets/gsm8k/train.parquet
/work
```

镜像内的 `prepare_models.sh` 生成 quant map 和 engine overlay；`dsv41_cast_bf16.py` 可用于 BF16 转换。这是模型数据准备，不修改镜像代码或动态库。overlay 不覆盖已有 config，重复准备应使用确认过的新目录。

`start_ray.sh` 和 `train.sh` 需要明确设置真实的 `NET_IF`、`MORI_RDMA_DEVICES`、`MORI_IB_GID_INDEX`。不默认 `ens3`/`ionic_0`。GID 索引必须按实际 fabric 确认，单机设备枚举不能验证它。

`train.sh` 保留原上传命令的 4 节点 / PP1 配置，并在运行前检查至少 32 个 Ray GPU。原 README 写 PP2，与脚本不同；原脚本的 `--hardware H200` 是启动器支持的 preset，并非声称硬件是 H200，不能直接换成不在该启动器选项中的 MI350X。脚本要求显式传入 `HARDWARE_PRESET`，完整训练前仍须核对并行配置。

## CPU-only 本地检查

仓库附带的测试直接从单个 Dockerfile 提取内嵌 Python 工具，不需要模型、GPU 或 Docker daemon：

```bash
python3 -m unittest discover \
  -s ubuntu/miles-dsv41-rocm10-mi35x/tests -p 'test_*.py' -v
```

它检查单文件结构/Python 语法、quant map 元数据处理、overlay 输入保护和符号链接行为，不能代替实际 Docker build 或 GPU 冒烟。
