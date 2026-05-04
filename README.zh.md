# curryTrain

一个**方法论优先**的深度学习训练框架，以 Claude Code 插件形式发布。

> **想法是廉价的，能让你快速验证想法的基础设施才是值钱的。**

[English README → README.md](./README.md)

## 它是什么

curryTrain 不是又一个算子库或并行训练后端，而是把训练神经网络的 **真实端到端工作流** 抽象成 6 个阶段，并在每个阶段提供配套的 Skills（人和 Agent 共读的方法论文档）、Agents（自动化助手）和一份精简的 Python 模板。

它的差异化定位：

- 不重写训练循环 —— 把那部分活外包给 Lightning Fabric。
- 不绑死实验跟踪后端 —— `Logger` Protocol，TensorBoard 默认。
- **重点放在"提前验证"上**：在烧大算力之前用便宜的实验判断 idea 是否值得 scale。这是大多数项目浪费算力的环节。

## 六阶段方法论

| Stage | 这一阶段要回答的问题 | 代表性 skills |
|-------|----------------------|--------------|
| 1. **Skeleton（骨架）** | 架构存在吗？数据能流过去吗？ | scaffolder、preflight-asserts、data-pipeline |
| 2. **Sanity（清理）** | 实现层面没有 bug 吗？ | overfit-single-batch、init-loss-check、grad-flow-viz |
| 3. **Pre-validate（预验证）** | **想法在烧大算力前能否被便宜地证明值得继续？** | lr-range-test、small-scale-ablation、multi-seed-variance、mup-coord-check、scaling-fit、surrogate-task、compute-budget、kill-criterion |
| 4. **Scale-up（扩规模）** | 在目标规模能稳定 scale 吗？ | capacity-sweep、optuna-integration、parallel-primitive-intro |
| 5. **Stabilize（稳定）** | 长跑能撑住吗？ | warmup-cosine、loss-spike-rollback、checkpoint-cadence、run-journal |
| 6. **Iterate（迭代）** | 哪一版才是真的更好？ | variance-aware-decision、error-cluster、ablation-matrix、runs-diff |

**Stage 3** 是 curryTrain 价值密度最高的一段——8 个 skill 全部用来回答"这个 idea 在我投入大算力之前，有没有便宜的早期信号支持继续？"。

## 组件清单

| 类别 | 数量 | 说明 |
|---|---|---|
| Skills | 47 | 1 user-invoked（`/curry-train:init`）+ 4 工作流（自然语言激活）+ 24 方法论 + 14 primitive + 4 基础设施 |
| Agents | 4 | scaffolder / hpo-proposer / failure-diagnoser / runs-diff |
| Hooks | 0 | 第一版不加自动 hook，避免误触发 |
| MCP Servers | 0 | 不依赖外部服务 |
| Python 模板 | ~2073 行 | `/curry-train:init` 命令把 `template/curry_train/` 拷到你的工程目录 |

## 安装

### 方式 A —— Claude Code marketplace（推荐）

在 Claude Code 里直接执行：

```
/plugin marketplace add curryfromuestc/curry-train
/plugin install curry-train@curry-train
```

第一行把 GitHub 仓库注册为一个 marketplace；第二行从这个 marketplace 里安装 `curry-train` 插件。安装后，`/curry-train:init` 这个 slash 命令以及所有按描述自动激活的 skill 就可以在会话中使用了。

### 方式 B —— 本地开发安装

如果你想一边改插件一边用：

```bash
git clone https://github.com/curryfromuestc/curry-train.git
mkdir -p ~/.claude/plugins
ln -s "$(pwd)/curry-train" ~/.claude/plugins/curry-train
```

然后在 Claude Code 里 `/reload-plugins`（或重启会话），就能用了。

### 方式 C —— 单次会话指定插件目录

```bash
claude --plugin-dir /path/to/curry-train
```

## 快速上手

显式的 slash 命令只有一个：`/curry-train:init`，剩下都靠自然语言提问触发。

```bash
# 在你当前工程目录里铺出 Python 模板
/curry-train:init my-experiment
```

之后用自然语言描述你想做的事，对应 skill 会自动激活：

- "帮我加一个叫 my-model 的模型 / scaffold 一个新实验"        → `new-experiment`（Stage 1）
- "smoke test 一下 runtime / 测一下一步要多久 / 多少 tokens/sec" → `bench`
- "训练崩了 / loss 变 NaN / OOM 了 / 这次为啥不收敛"            → `diagnose`
- "对比 run A 和 run B / 这次改动真的有用吗"                    → `runs-diff`
- "我的初始 loss 应该是多少？"                                  → `stage2-init-loss-check`
- "怎么找一个合适的学习率？"                                    → `stage3-lr-range-test`
- "这次提升是真的还是噪声？"                                    → `stage3-multi-seed-variance` / `stage6-variance-aware-decision`
- "OOM 了怎么办？"                                              → `primitive-recompute` / `stage4-parallel-primitive-intro`
- "训练 50000 步突然 loss 飙了"                                 → `stage5-loss-spike-rollback`

设计思想：方法论住在 skill 里，**通过你的描述自动触发**——不用记命令表。

## 技术栈选型（V1）

| 类别 | 选择 | 原因 |
|---|---|---|
| 配置 | **Hydra + OmegaConf** | 事实标准；Optuna sweeper 现成 |
| 训练加速 | **Lightning Fabric**（不是 Trainer）| 5 行接入，保留 raw loop，不被 Trainer 形态绑架 |
| 超参搜索 | **Optuna** | 单机最强、framework-agnostic、Hydra 集成成熟 |
| 实验追踪 | **`Logger` protocol + TB 默认** | 不绑死 W&B / MLflow（Neptune.ai 2026 关停就是反例）|
| Launcher | **直接用 `torchrun`** | 不自造启动器 |

## 设计哲学

- **架构借鉴**：NVIDIA Bumblebee 的三层分层（Runtime ↔ Primitive ↔ Model）。
- **工作流借鉴**：Karpathy "A Recipe for Training Neural Networks"。
- **写代码不是重点**：13 个 primitive 在 V1 中以 stub 形式存在（接口定义死、body 抛 `NotImplementedError + 指向对应 skill`），用到再填。GradientAccumulation 和 RMSNorm 已实现。
- **Skill 同时给人和 Agent 看**：所有 SKILL.md 都用第三人称描述触发条件，frontmatter 严格，Agent 路由准确，人类阅读也清楚。
- **支持非典型架构**：CV、SNN、多模态都不会被锁死——Runtime / Primitive 协议保持中性。

## 目录结构

```
curry-train/
├── .claude-plugin/
│   ├── plugin.json              # 插件清单
│   └── marketplace.json         # marketplace 列表
├── README.md / README.zh.md
├── skills/                      # 47 个 SKILL.md
│   ├── init/                    # /curry-train:init —— 唯一 slash 命令，拷贝 Python 模板
│   ├── new-experiment/          # 自然语言激活，scaffold 新模型包
│   ├── runs-diff/               # 自然语言激活，对比两次 run
│   ├── diagnose/                # 自然语言激活，分析失败/卡住的 run
│   ├── bench/                   # 自然语言激活，单步训练 smoke test
│   ├── stage1-* / stage2-* / stage3-* / stage4-* / stage5-* / stage6-*  # 方法论
│   ├── primitive-*              # 14 个底层积木的方法论 + 接口
│   └── infra-*                  # Hydra / Fabric / Optuna / Logger
├── agents/                      # 4 个专用 subagent
└── template/curry_train/        # /init 命令拷贝出去的 Python 骨架
    ├── runtime.py               # TrainingRuntime 协议
    ├── models.py                # ModelSpec + register_model
    ├── benchmark.py / loop.py
    ├── primitives/              # 14 个 primitive (大多 stub，含 grad_accum + rmsnorm 实装)
    ├── runtimes/                # local_torch.py 等具体后端
    ├── infra/                   # tracking / journal / preflight
    ├── prevalidate/             # lr_range / variance / mup_coord / scaling_fit / compute_budget
    ├── validation/              # 白盒数值对比
    └── examples/                # 端到端 smoke run
```

## 怎么验证装好了

进 Claude Code 后，按这个清单挨个试：

- [ ] `/curry-train:init /tmp/test` 应该把 Python 模板拷到 `/tmp/test/curry_train/`
- [ ] `cd /tmp/test && pip install -e .[all] && python -m curry_train.examples.e2e_smoke` 应该输出 `OK`
- [ ] 在会话里问"how do I find a learning rate" → 应自动召唤 `stage3-lr-range-test`
- [ ] 在会话里问"is my model overfitting" / "should I scale this idea up" → 应召唤 `stage3-small-scale-ablation` 或 `stage3-multi-seed-variance`
- [ ] 在会话里问"我的训练崩了，帮我看看" → 应召唤 `diagnose` 并路由到 `failure-diagnoser` agent
- [ ] 在会话里问"对比 runs/A 和 runs/B" → 应召唤 `runs-diff` 并输出方差感知的 markdown 报告

任何 skill 触发不准、内容不到位、Python 实现需要补的地方，都欢迎反馈。

## 开发与版本管理

完整规则见 [RELEASING.md](./RELEASING.md)，要点：

- `main` 是稳定分支，只有打了 tag 的发布才进；`dev` 是集成分支，新功能先合到 dev；具体功能用 `feature/*` 短分支开发，合回 dev。
- 紧急修复用 `hotfix/*` 从 main 拉，修完合回 main + dev。
- 版本号遵循 [SemVer](https://semver.org/lang/zh-CN/) `MAJOR.MINOR.PATCH`。1.0 之前 minor 升级可以含破坏性改动。
- 所有变更记录在 [CHANGELOG.md](./CHANGELOG.md)，每次发布在 GitHub Releases 上发布说明（直接复用 CHANGELOG 当次条目）。

## License

MIT
