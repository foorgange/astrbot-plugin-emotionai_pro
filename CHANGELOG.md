# EmotionAI Pro 更新日志

## 中文

| 版本 | 主要变化 |
|---|---|
| v4.3.3 | 更新日志迁移至独立 CHANGELOG.md，README 仅保留跳转入口 |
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

## English

| Version | Main changes |
|---|---|
| v4.3.3 | Moved the full changelog to CHANGELOG.md; README now links to it |
| v4.3.2 | Sentiment-analysis provider calls now run on a worker thread to avoid blocking the event loop, with call timeouts preserved |
| v4.3.1 | Compatible with AstrBot 4.30: adapted persona parsing and the new message API; fixed request-time history filtering polluting session records |
| v4.3.0 | Stage key persistence and migration of old profiles; corruption repair preserves valid stages; cache monitoring now counts incrementally per period; improved injection-source descriptions |
| v4.2.9 | Command output and the status panel now use markdown hard line breaks, compatible with renderers that swallow line breaks |
| v4.2.8 | `查看好感` supports the combined "command + QQ number" form |
| v4.2.7 | Hardened QQ output layout: removed separators, split long lines, compatible with line-break rendering |
| v4.2.6 | The status panel adds a raw-values line; unified freeze semantics during transitions |
| v4.2.5 | Removed unwired modules and dependencies; behavior unchanged |
| v4.2.4 | Sentiment analysis strictly follows the preferred model and the configured fallback chain |
| v4.2.3 | Added ordered fallback-chain configuration for the auxiliary LLM |
| v4.2.2 | The auxiliary LLM is now selected from a dropdown of configured models |
| v4.2.1 | Each turn sanitizes "AI assistant" identity assertions from history without rewriting chat logs |
| v4.2.0 | Affection-driven long-term memory, hard relationship-baseline constraints, and mood-congruent recall |
| v4.1.15 | De-duplicated relationship/attitude descriptions; added five tiers of fallback copy |
| v4.1.11 ~ v4.1.14 | Sentiment-analysis chain stability: fast-fail on 429, self-healing circuit breaker, streaming panel fixes |
| v4.1.4 ~ v4.1.10 | Mood system, image-format guard, performance and expert-parameter wiring |
| v4.1.0 ~ v4.1.3 | Session-boundary freshness, stage recovery for existing users, negative affection locking intimacy |
| v4.0.20 ~ v4.0.23 | Intimacy thresholds, per-stage configuration, customizable stage names and change magnitudes |
| v4.0.19 | Fixed configuration upper bounds, corrupted saves, data repair, and transition-state persistence |
| v4.0.18 | Configuration validation now falls back field by field, so one bad field no longer invalidates the whole config |
| v4.0.17 | Unified logging conventions; removed built-in `logging` and `print()` |
| v4.0.15 | Two-level cache-hash fallback; fixed a missing `await` in automatic `bot_name` extraction |
| v4.0.14 | Sentiment analysis connected to the ordered fallback chain with a 45-second total budget |
| v4.0.13 | Fixed the duplicate user identifier on the first line of `查看好感` |
| v4.0.12 | Sentiment analysis moved to the background; the reply finalization hook was reduced to millisecond level |
| v4.0.11 | Fixed conflicts between injected content and the "not an AI" persona |
| v4.0.10 | Fixed xxhash encoding and sentiment-analysis model selection |
| v4.0.9 | Dominant-emotion detection, mood-signal extraction, and cache-cleanup optimizations |
| v4.0.8 and earlier | Real-time mood evolution, shared mood, caching and affection-update fixes |
