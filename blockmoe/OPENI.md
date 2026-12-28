# OpenI 启智免费 GPU 预训练接入

平台：`https://openi.pcl.ac.cn/`(启智 AI 开源社区,免费普惠算力 C²NET)。

## 为什么值得
- 当前 GitHub Actions = 4 核 CPU，实测 ~500–1000 BPE tok/s，5h/轮 ≈ 18M tokens
- 我们此前在 Biren BI-V100 32GB 上实测 102M 稀疏模型 ~20k tok/s（**20–40× CPU**）
- 所以每天 3h GPU ≈ **200M+ tokens/天**，比 5h CPU 一轮多一个数量级；
  与 Actions CPU 链并行跑，总吞吐再叠加

## 用法
1. 注册/登录 OpenI，实名后在「算力资源」申请免费 GPU（NVIDIA V100/A100/T4 优先；
   昇腾需 `torch_npu`，设 `DEVICE=npu AMP=""`）
2. 新建训练任务，代码仓库导入 `https://github.com/jeremyclakson/miyu-builder`
3. 工作目录 `blockmoe`，启动命令：`bash openi_run.sh`
4. 免费额度通常按时长限制，`MAX_SEC=10200` 默认跑 2h50m，留余量保存 checkpoint
5. **checkpoint 续训**：`kern_lm_ckpt.pt` 保存为 CPU 张量 + Adam 状态，
   GPU 与 Actions CPU 可以互相接着训；把它放回 `blockmoe/` 即可自动 `--resume`

## 不做什么
- 不下载/不使用任何开源模型权重或 API 老师；只用免费公开语料 + 我们自己的模型
- 不碰任何本地私有代码
