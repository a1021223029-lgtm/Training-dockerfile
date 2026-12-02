# Miles / DSV4.1：Liz 补丁本地保存版

Dockerfile 只展示基础镜像、COPY 补丁、执行安装和 verify。Liz 的文件保存在仓库里，不再把 Python 代码塞进 Dockerfile，也不在构建时 git clone。

**交付单位是整个目录**，不能再只发一个 Dockerfile。接收方 clone 此仓库或下载本目录即可。

## 文件分工

- `Dockerfile`：21 行，负责镜像组装。
- `patches/liz/`：Liz 原来的 20 个功能补丁/辅助文件，原样保存。
- `patches/UPSTREAM.json`：记录来源仓库、固定 commit、每个原始文件的路径和 SHA256。
- `scripts/apply_patches.py`：本次封装的安装入口，处理路径、补丁顺序及原脚本中的独立修改。
- `scripts/verify.py`：本次封装的构建期检查，检查必要 Python 模块位置以及 23 个最终源码的 hash 和语法。
- `tests/liz/imp_test.py`：Liz 原有的 import probe，原样保存。

原始文件来自 `lizamd/AgenticRL_disagg@5044434bacc837022db9fbd452478e7833d7e74c`。没有把本次封装的安装器或 verify 冒充为 Liz 的原文件。

## 构建

在仓库根目录执行，最后一个参数必须是本目录作为构建上下文：

```bash
set -o pipefail
docker build --progress=plain -t dsv41-mori:chunhui \
  ubuntu/miles-dsv41-rocm10-mi35x \
  2>&1 | tee "$HOME/dsv41-build.log"
```

或者进入本目录执行 `docker build -t dsv41-mori:chunhui .`。不要再用上一版的 `docker build - < Dockerfile`，那样没有 COPY 所需的上下文。

镜像仍基于 Liz 使用的 `rocm/sgl-dev:miles-rocm10-mi35x-20261117`，固定 digest。构建只需要能拉取基础镜像，不需要模型、GPU、个人 NFS 或在构建时访问 Liz 仓库。源码/Python/GPU/RDMA 软件栈沿用基础镜像。

## 补丁处理

应用 MORI 上游 diff、cell/offload、DSV4.1 量化、replica、FP4 原地后处理、YaRN 和 targeted gather 等原有修改。安装器的执行顺序保持上版不变，只改成本地补丁目录。

原文件中的个人 NFS 路径在构建时适配到镜像内目录；量化 helper 装到 Miles 包内，quant map 路径通过 `DSV41_QUANT_MAP` 指定。SGLang field_order 保留原 apply_all.sh 的独立字段注册处理。所有软件修改都在构建时完成，启动后不再打补丁。

没有新增模型准备、Ray/训练启动或 GPU 冒烟封装。运行参数和模型数据准备仍按 Liz 的原流程处理。

## verify 与运行检查

构建时自动执行 `scripts/verify.py`。这是源码/依赖位置检查，不执行 GPU 运算，不能证明完整训练或 MORI 数据传输成功。最终 hash 使用此前核对的输出；SGLang/aiter 的输入基线是根据镜像构建时间重建的，实际 Docker build 尚待确认。若 hash 不匹配，应核对基础源码，不要删除检查绕过。

构建成功后，可以单独运行 Liz 原有的 import probe：

```bash
docker run --rm --device /dev/kfd --device /dev/dri \
  dsv41-mori:chunhui python3 /opt/dsv41/tests/liz/imp_test.py
```

这个 probe 只做导入并打印信息，不是完整 GPU/MORI 测试。

`libionic` 沿用基础镜像，不额外替换。当前准备机是 `mlx5_*`；如需在依赖原 2410 override 的 ionic 集群部署，仍需先确认那份库的准确来源。此版本没有擅自装其他版本。

静态检查已完成；没有运行 Docker build、GPU 或完整训练。见 [VALIDATION.md](VALIDATION.md)。
