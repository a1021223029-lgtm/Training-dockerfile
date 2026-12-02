# Miles / DSV4.1：基于 Liz 镜像打补丁

这个版本只做三件事：下载 Liz 的固定版本代码、在构建阶段应用补丁、verify 修改结果。只需要本目录的一个 Dockerfile，不需要一起发送本地文件。

## 构建

在仓库根目录执行：

```bash
set -o pipefail
docker build --progress=plain -t dsv41-mori:chunhui \
  - < ubuntu/miles-dsv41-rocm10-mi35x/Dockerfile \
  2>&1 | tee "$HOME/dsv41-build.log"
```

也可以把 Dockerfile 单独放到空目录里，执行 `docker build -t dsv41-mori:chunhui .`。

构建需要能访问 Docker Hub 和 GitHub；不需要 GPU、模型或 NFS。基础镜像压缩层约 18 GiB，解压和构建还需要更多空间。

## Dockerfile 做了什么

1. 使用 `rocm/sgl-dev:miles-rocm10-mi35x-20261117`，固定 digest。
2. git clone `lizamd/AgenticRL_disagg`，checkout `5044434bacc837022db9fbd452478e7833d7e74c`。
3. 应用 Liz 的两个 MORI 上游 diff、cell/offload、量化、replica、FP4 权重处理、YaRN 和 targeted gather 修改。
4. 把补丁输入路径指向下载的仓库；量化 helper 装到 Miles 包内，quant map 路径改为 `DSV41_QUANT_MAP`，避免运行时代码依赖个人 NFS。
5. verify 必要 Python 模块可被定位，以及 23 个最终源文件的 SHA256 和语法；不匹配就构建失败。

其中 SGLang field_order 的原 diff hunk 与重建基线不匹配，所以沿用原 apply_all.sh 的独立字段注册做法。其余功能补丁来自 Liz 仓库，安装器保持上版已检查的顺序。

不再内置额外的模型转换封装、Ray/训练启动封装、GPU 冒烟脚本、工具包安装和 libionic 下载逻辑。基础镜像已有的软件和 RDMA 库直接沿用。

## verify 的范围

构建时 verify 是本次封装加的，检查源码和模块位置，不执行 GPU 运算，也不能证明模型或多节点训练已跑通。最终 hash 来自此前核对的源码输出；SGLang/aiter 的输入基线按镜像构建时间重建，尚未实际 docker build 确认。遇到 hash 不匹配应核对基础源码，不要删掉检查绕过。

想单独跑 Liz 自带的 import probe，可以在构建成功后手动执行：

```bash
docker run --rm --device /dev/kfd --device /dev/dri \
  dsv41-mori:chunhui \
  python3 /opt/dsv41/src/miles/dsv41/tests/imp_test.py
```

这是 Liz 原有的导入检查；它打印信息，不等于完整 GPU/MORI 测试。模型数据、quant map、网卡配置和完整训练沿用 Liz 的原流程，路径按实际环境设置。

## libionic 与当前状态

此版本不替换 libionic，保留基础镜像中的版本。当前准备机是 Mellanox `mlx5_*`，不套用 Liz 的 `ionic_*` 库替换。如果要去需要 2410 override 的 ionic 集群，原库的来源仍需另外确认；这里没有擅自安装其他版本。

静态检查和安装器/verify 一致性检查已完成；没有运行 Docker build、GPU 测试或完整训练。详细记录见 [VALIDATION.md](VALIDATION.md)。
