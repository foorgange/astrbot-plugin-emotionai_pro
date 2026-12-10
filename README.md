# EmotionAI Pro · v4.3.2

<p align="center">面向 AstrBot 的情感与关系插件，让角色态度随相处自然变化</p>

<p align="center">
  <a href="README.en.md">English</a> | <a href="README.md">简体中文</a>
</p>

<p align="center">
  <a href="https://github.com/foorgange/astrbot-plugin-emotionai_pro/releases">
    <img src="https://img.shields.io/badge/Latest_Version-v4.3.2-blue?style=for-the-badge&color=76bad9" alt="Latest Version: v4.3.2">
  </a>
  <a href="https://github.com/AstrBotDevs/AstrBot">
    <img src="https://img.shields.io/badge/AstrBot-Plugin-ff69b4?style=for-the-badge" alt="AstrBot Plugin">
  </a>
  <a href="https://github.com/foorgange/astrbot-plugin-emotionai_pro">
    <img src="https://img.shields.io/badge/Plugin-EmotionAI_Pro-blueviolet?style=for-the-badge" alt="EmotionAI Pro">
  </a>
  <img src="https://img.shields.io/badge/Python-3.12%2B-3776AB?style=for-the-badge" alt="Python 3.12+">
  <a href="LICENSE">
    <img src="https://img.shields.io/badge/License-MIT-green?style=for-the-badge" alt="License: MIT">
  </a>
</p>

<p align="center">
  <img src="pic/preview.png" width="760" alt="EmotionAI Pro：好感度驱动的记忆、态度与心情系统">
</p>

<p align="center">
  <a href="#quick-start">快速开始</a> ·
  <a href="#commands">使用命令</a> ·
  <a href="#config">配置说明</a> ·
  <a href="#changelog">更新日志</a>
</p>

---

## 简介

**EmotionAI Pro** 是一个面向 [AstrBot](https://github.com/AstrBotDevs/AstrBot) 的情感与关系插件。它在对话前后维护好感度、亲密度、情绪和关系阶段，让角色对同一个人的态度随相处自然变化。

适合群聊互动、私聊陪伴、角色扮演与剧情养成：高好感时更愿意记住细节，好感降低时更冷淡、更有边界感。插件不接管 `system_prompt`，也不改写 AstrBot 会话历史；用户状态、长期记忆和全局心情都保存在插件自己的本地 JSON 文件中。

> [!NOTE]
> 情感状态是「数值 + 提示词」的模拟。辅助 LLM 不可用时会走本地兜底，不阻塞主回复。

## 核心亮点

| 特性 | 说明 |
|---|---|
| **双重情感系统** | 8 维情绪 + 好感/亲密度双核，支持负好感独立路径 |
| **好感驱动记忆** | 好感决定长期记忆的写入门槛、保留数量与召回倾向 |
| **关系阶段** | 初识 → 深化 → 承诺 → 共生，以及冷淡 / 反感 / 敌对 |
| **智能更新** | 关键词、时间阈值、对话计数与主 LLM 标记共同触发评估 |
| **实时心情** | 全 bot 共享心情，随对话变化并随时间平复 |
| **稳定与隐私** | 后台分析、原子写入、损坏修复、本地存储与隐私级别 |

<a id="quick-start"></a>

## 快速开始

### 环境要求

| 项目 | 要求 |
|---|---|
| AstrBot | 4.x（开发验证：4.26.8 / 4.28.0 / 4.30.0） |
| Python | 3.12 及以上 |
| 必需依赖 | `pydantic>=2.0.0`、`aiofiles>=23.0.0` |
| 可选依赖 | `xxhash`（缺失时自动降级） |
| 数据 | 本地 JSON，无需额外数据库 |

### 安装

1. 打开 AstrBot WebUI，进入「插件市场 / 插件商店」。
2. 搜索 **EmotionAI Pro** 或包名 **`astrbot_plugin_emotionai_pro`**。
3. 安装后设置 `bot_name`（你的角色名），按需选择辅助 LLM。
4. 保存配置，重启 AstrBot 或重载插件。
5. 私聊发送 `好感度`，或在群聊中 @ 机器人后发送 `好感度`，确认插件已加载。

> 如果插件市场暂时搜不到，请刷新插件列表，并确认 AstrBot 版本满足要求。

### 首次配置建议

| 配置项 | 建议 |
|---|---|
| `bot_name` | 必填；留空会尝试从 AstrBot persona 自动提取 |
| `enable_secondary_llm` | 建议开启，并选择一个稳定、快速的辅助模型 |
| `secondary_llm_provider` | 留空则走本地兜底，不自动使用主模型 |
| `session_based` | 需要每个群聊 / 私聊独立计算情感时开启 |
| `mood_influence_strength` | 默认 `0.7`，想更明显可调到 `0.85~1.0` |
| `enable_memory_recall` | 关闭后只注入关系统计，不注入具体记忆 |

<a id="commands"></a>

## 使用命令

> 私聊直接发送命令名或 `/命令名`；群聊可发送 `/命令名`，或先 @ 机器人再发送命令名。方括号参数可选，尖括号参数必填。

### 用户命令

| 命令 | 说明 |
|---|---|
| `好感度` | 查看当前情感状态 |
| `状态显示` | 切换对话后的状态信息 |
| `好感排行 [n]` | 查看好感度排行榜 |
| `负好感排行 [n]` | 查看负好感排行榜 |
| `关系阶段` | 查看阶段、权重与进阶建议 |
| `心情` | 查看当前心情与变化原因 |
| `缓存统计` | 查看缓存命中率与内存使用 |

### 管理员命令

| 命令 | 说明 |
|---|---|
| `设置好感 <用户ID> <数值>` | 设置好感度（-100~100） |
| `设置亲密 <用户ID> <数值>` | 设置亲密度（0~100） |
| `设置态度 <用户ID> <文本>` | 自定义态度描述 |
| `设置关系 <用户ID> <文本>` | 自定义关系描述 |
| `重置好感 <用户ID>` | 重置为默认状态 |
| `查看好感 <用户ID>` | 查看完整情感档案 |
| `隐私级别 <0-2>` | 0=保密，1=基础，2=详细 |
| `备份数据` | 创建数据快照 |
| `清理初始用户` | 清理不活跃的初始状态 |
| `修复互动统计` | 修正正负互动统计 |
| `调试事件` / `调试记忆` | 输出排障信息 |

<a id="config"></a>

## 配置说明

常用配置：

| 配置键 | 说明 | 默认值 |
|---|---|---|
| `enable_attitude_system` | 启用态度与关系系统 | `true` |
| `enable_ai_text_generation` | AI 生成态度 / 关系描述 | `true` |
| `enable_secondary_llm` | 启用辅助 LLM 分析 | `true` |
| `secondary_llm_provider` | 辅助 LLM；留空走本地兜底 | 空 |
| `secondary_llm_fallback_providers` | 有序退避模型链 | `[]` |
| `enable_smart_update` | 四维智能更新 | `true` |
| `force_update_interval` | 强制更新间隔（对话次数） | `5` |
| `enable_memory_recall` | 注入具体记忆片段 | `true` |
| `mood_influence_strength` | 心情影响强度（0~1） | `0.7` |
| `global_privacy_level` | 全局隐私级别（0~2） | `1` |
| `session_based` | 按会话隔离情感 | `false` |

<details>
<summary>展开完整配置与动态权重</summary>

| 配置键 | 说明 | 默认值 |
|---|---|---|
| `emotional_significance_threshold` | 长期记忆基础阈值 | `5` |
| `memory_recall_max_items` | 单轮最多召回条数 | `6` |
| `mood_memory_bias` | 心情一致记忆召回 | `true` |

### 动态权重与过渡保护

| 阶段 | 好感权重 | 亲密权重 | 复合分阈值 | 过渡缓冲 | 亲密增益 |
|---|---:|---:|---:|---:|---:|
| 初识期 | 70% | 30% | 25 | 3 分 | ×4.0 |
| 深化期 | 50% | 50% | 55 | 5 分 | ×3.6 |
| 承诺期 | 30% | 70% | 80 | 7 分 | ×3.0 |
| 共生期 | 50% | 50% | 95 | 10 分 | ×1.0 |

上升阈值高于下降阈值，形成防抖动的滞后带；过渡期间保留保护分，并通过亲密度增益让进阶更平滑。

</details>

## 数据与备份

```text
data/plugin_data/astrbot_plugin_emotionai_pro/emotionai_pro/
├── user_emotion_data.json   # 用户状态
├── long_term_memory.json    # 长期记忆
├── global_mood.json         # 全局心情
└── backups/                 # 管理员手动备份
```

- 每次保存会先更新 `.bak` 和校验和，再原子替换主文件。
- 管理员可发送 `备份数据` 创建手动快照；当前没有定时全量备份。
- 使用辅助 LLM 时，对话片段会发送到 AstrBot 配置的对应 provider，请按隐私要求选择模型。

<a id="changelog"></a>

## 更新日志

<details>
<summary>展开完整更新日志</summary>

| 版本 | 主要变化 |
|---|---|
| v4.3.2 | 同步情感分析 provider 改到工作线程执行，避免阻塞事件循环，并保留调用超时 |
| v4.3.1 | 兼容 AstrBot 4.30：适配人格解析与新消息 API；修复请求期历史过滤污染会话记录 |
| v4.3.0 | 阶段 key 持久化与旧档迁移；损坏修复保留有效阶段；缓存监控按周期增量统计；优化注入来源说明 |
| v4.2.9 | 命令输出与状态面板统一使用 markdown 硬换行，兼容会吞换行的渲染器 |
| v4.2.8 | `查看好感` 兼容「命令+QQ号」连写 |
| v4.2.7 | QQ 输出排版加固：移除分隔线、拆短长行、兼容换行渲染 |
| v4.2.6 | 状态面板新增原始数值行，统一过渡期冻结口径 |
| v4.2.5 | 清理未接线模块与依赖，功能行为不变 |
| v4.2.4 | 情感分析严格按首选模型与配置的退避链执行 |
| v4.2.3 | 辅助 LLM 新增有序退避链配置 |
| v4.2.2 | 辅助 LLM 改为从已配置模型下拉选择 |
| v4.2.1 | 每轮清洗历史中的「AI 助手」身份断言，不改写聊天记录 |
| v4.2.0 | 好感度驱动长期记忆、关系基线硬约束与心情一致召回 |
| v4.1.15 | 关系 / 态度描述去同质化，增加五档兜底文案 |
| v4.1.11 ~ v4.1.14 | 情感分析链稳定性：429 快速失败、断路器自愈、流式面板修复 |
| v4.1.4 ~ v4.1.10 | 心情系统、图片格式守卫、性能与专家参数接线 |
| v4.1.0 ~ v4.1.3 | 会话边界保鲜、老用户阶段恢复、负好感锁定亲密度 |
| v4.0.20 ~ v4.0.23 | 亲密度门槛、分阶段配置、阶段名与变化幅度可自定义 |
| v4.0.19 | 修复配置上限、存档损坏、数据修复与过渡状态落盘问题 |
| v4.0.18 | 配置校验改为逐字段回退，避免单个坏字段导致整份配置失效 |
| v4.0.17 | 日志规范统一，移除内置 `logging` 与 `print()` |
| v4.0.15 | 缓存哈希两级兜底；修复 `bot_name` 自动提取漏 `await` |
| v4.0.14 | 情感分析接通有序退避链与 45 秒总预算 |
| v4.0.13 | 修复 `查看好感` 首行用户标识重复 |
| v4.0.12 | 情感分析转入后台，回复收尾钩子降到毫秒级 |
| v4.0.11 | 修复注入内容与「不是 AI」人设冲突 |
| v4.0.10 | 修复 xxhash 编码与情感分析模型选择问题 |
| v4.0.9 | 主导情感判定、心情信号提取与缓存清理优化 |
| v4.0.8 及更早 | 心情实时演进、共同心情、缓存与好感更新修复 |

</details>

## 致谢

- 原作者 **asakiyoshi**：EmotionAI Pro 原始设计与实现。
- [EmotionAI](https://github.com/tengtian3/astrbot-plugin-emotionai) 与 [FavourPro](https://github.com/Catfish872/astrbot_plugin_favourpro)：项目思路来源。
- [AstrBot](https://github.com/AstrBotDevs/AstrBot)：插件运行框架。
- 所有提交 issue、反馈问题和参与验证的社区用户。

## 许可证

[MIT](LICENSE)

<div align="center">

_Companionship and capability should never be at odds. What we aim to create is a robot that can understand emotions, provide genuine companionship, and reliably accomplish tasks._

_私は、高性能ですから!_

<img src="pic/companionship.gif" width="100" alt="Companionship and capability"/>
</div>
