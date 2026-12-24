# 单机八卡训练平台

下载本目录的 partedit-8gpu.tar.gz 并解压，选择解压根目录为构建上下文，使用根目录 Dockerfile 构建。也可直接用仓库根目录作上下文，指定 backbone_training/Dockerfile.platform。镜像包含训练代码和依赖，构建需要网络。更新代码后从仓库执行 bash backbone_training/package_platform.sh 重新打包。

申请单机 8 张 4090 24GB，启动 1 个容器，建议内存 256 GiB、共享内存 32 GiB、持久盘 2 TB。挂载可写持久盘至 /resources，或设置 PARTEDIT_ROOT 为挂载盘内的绝对目录。通过平台密钥设置 HF_TOKEN，确保账号有数据集和 FLUX.1-Kontext-dev、FLUX.1-dev 读取权限。首次运行需联网访问 Hugging Face。

平台启动命令

```bash
bash /workspace/partedit/backbone_training/platform.sh
```

镜像默认执行同一命令。不要额外使用 torchrun 或启动八个副本。默认日志在 /resources/partedit/logs/container.log，汇总在 /resources/partedit/all_metrics.csv。中断后保留相同挂载路径和配置重新提交。用 plan 参数只打印队列。
