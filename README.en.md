# EmotionAI Pro · v4.3.2

<p align="center">An emotion and relationship plugin for AstrBot that lets a character's attitude evolve naturally over time</p>

<p align="center">
  <a href="README.md">简体中文</a> | <a href="README.en.md">English</a>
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
  <img src="pic/preview.png" width="760" alt="EmotionAI Pro: an affection-driven memory, attitude, and mood system">
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="#commands">Commands</a> ·
  <a href="#config">Configuration</a> ·
  <a href="#changelog">Changelog</a>
</p>

---

## Overview

**EmotionAI Pro** is an emotion and relationship plugin for [AstrBot](https://github.com/AstrBotDevs/AstrBot). It maintains affection, intimacy, emotions, and relationship stages before and after each conversation, so a character's attitude toward the same person changes naturally as they spend more time together.

It suits group interactions, private companionship, role-play, and story-driven progression: at high affection the character is more willing to remember details; as affection drops it becomes more distant and sets clearer boundaries. The plugin does not take over `system_prompt` and does not rewrite AstrBot session history; user state, long-term memories, and global mood are stored in the plugin's own local JSON files.

> [!NOTE]
> Emotional state is a simulation built from "values + prompts". When the auxiliary LLM is unavailable, the plugin falls back to local processing and does not block the main reply.

## Highlights

| Feature | Description |
|---|---|
| **Dual emotion system** | 8-dimensional emotions plus affection/intimacy dual cores, with an independent path for negative affection |
| **Affection-driven memory** | Affection determines the write threshold, retention count, and recall tendency of long-term memories |
| **Relationship stages** | Acquaintance → Deepening → Commitment → Symbiosis, plus Cold / Dislike / Hostile |
| **Smart updates** | Keywords, time thresholds, conversation counts, and main-LLM markers jointly trigger evaluation |
| **Real-time mood** | Bot-wide shared mood that shifts with conversation and settles over time |
| **Stability and privacy** | Background analysis, atomic writes, corruption repair, local storage, and privacy levels |

<a id="quick-start"></a>

## Quick start

### Requirements

| Item | Requirement |
|---|---|
| AstrBot | 4.x (validated on 4.26.8 / 4.28.0 / 4.30.0) |
| Python | 3.12 or later |
| Required dependencies | `pydantic>=2.0.0`, `aiofiles>=23.0.0` |
| Optional dependency | `xxhash` (automatically degrades when missing) |
| Data | Local JSON; no extra database required |

### Installation

1. Open the AstrBot WebUI and go to the plugin market / plugin store.
2. Search for **EmotionAI Pro** or the package name **`astrbot_plugin_emotionai_pro`**.
3. After installation, set `bot_name` (your character name) and optionally choose an auxiliary LLM.
4. Save the configuration, then restart AstrBot or reload the plugin.
5. Send `好感度` in a private chat, or @ the bot and send `好感度` in a group, to confirm the plugin is loaded.

> If the plugin market does not show it yet, refresh the plugin list and confirm your AstrBot version meets the requirements.

### Recommended first-time settings

| Setting | Recommendation |
|---|---|
| `bot_name` | Required; if left empty, the plugin tries to extract it from the AstrBot persona |
| `enable_secondary_llm` | Recommended; choose a stable, fast auxiliary model |
| `secondary_llm_provider` | If empty, uses the local fallback instead of the main model |
| `session_based` | Enable when each group/private chat should track emotions independently |
| `mood_influence_strength` | Defaults to `0.7`; raise to `0.85~1.0` for a more noticeable effect |
| `enable_memory_recall` | When disabled, only relationship stats are injected, not specific memories |

<a id="commands"></a>

## Commands

> In private chat, send the command name directly or `/command`; in groups, send `/command`, or @ the bot first and then send the command name. Square-bracket arguments are optional; angle-bracket arguments are required.

### User commands

| Command | Description |
|---|---|
| `好感度` | View the current emotional state |
| `状态显示` | Toggle post-conversation status information |
| `好感排行 [n]` | View the affection leaderboard |
| `负好感排行 [n]` | View the negative-affection leaderboard |
| `关系阶段` | View the stage, weights, and progression suggestions |
| `心情` | View the current mood and why it changed |
| `缓存统计` | View cache hit rate and memory usage |

### Admin commands

| Command | Description |
|---|---|
| `设置好感 <用户ID> <数值>` | Set affection (-100~100) |
| `设置亲密 <用户ID> <数值>` | Set intimacy (0~100) |
| `设置态度 <用户ID> <文本>` | Set a custom attitude description |
| `设置关系 <用户ID> <文本>` | Set a custom relationship description |
| `重置好感 <用户ID>` | Reset to the default state |
| `查看好感 <用户ID>` | View the full emotional profile |
| `隐私级别 <0-2>` | 0 = private, 1 = basic, 2 = detailed |
| `备份数据` | Create a data snapshot |
| `清理初始用户` | Clean up inactive initial states |
| `修复互动统计` | Correct positive/negative interaction stats |
| `调试事件` / `调试记忆` | Output troubleshooting information |

<a id="config"></a>

## Configuration

Common settings:

| Key | Description | Default |
|---|---|---|
| `enable_attitude_system` | Enable the attitude and relationship system | `true` |
| `enable_ai_text_generation` | AI-generated attitude/relationship descriptions | `true` |
| `enable_secondary_llm` | Enable auxiliary LLM analysis | `true` |
| `secondary_llm_provider` | Auxiliary LLM; leave empty for the local fallback | empty |
| `secondary_llm_fallback_providers` | Ordered fallback model chain | `[]` |
| `enable_smart_update` | Four-dimensional smart updates | `true` |
| `force_update_interval` | Forced update interval (conversation count) | `5` |
| `enable_memory_recall` | Inject specific memory snippets | `true` |
| `mood_influence_strength` | Mood influence strength (0~1) | `0.7` |
| `global_privacy_level` | Global privacy level (0~2) | `1` |
| `session_based` | Isolate emotions per session | `false` |

<details>
<summary>Expand the full configuration and dynamic weights</summary>

| Key | Description | Default |
|---|---|---|
| `emotional_significance_threshold` | Base threshold for long-term memory | `5` |
| `memory_recall_max_items` | Maximum items recalled per turn | `6` |
| `mood_memory_bias` | Mood-congruent memory recall | `true` |

### Dynamic weights and transition protection

| Stage | Affection weight | Intimacy weight | Composite threshold | Transition buffer | Intimacy gain |
|---|---:|---:|---:|---:|---:|
| Acquaintance | 70% | 30% | 25 | 3 points | ×4.0 |
| Deepening | 50% | 50% | 55 | 5 points | ×3.6 |
| Commitment | 30% | 70% | 80 | 7 points | ×3.0 |
| Symbiosis | 50% | 50% | 95 | 10 points | ×1.0 |

The rising threshold is higher than the falling threshold, forming a debounce hysteresis band; protection points are retained during transitions, and the intimacy gain makes progression smoother.

</details>

## Data and backups

```text
data/plugin_data/astrbot_plugin_emotionai_pro/emotionai_pro/
├── user_emotion_data.json   # User state
├── long_term_memory.json    # Long-term memory
├── global_mood.json         # Global mood
└── backups/                 # Manual admin backups
```

- Each save first updates the `.bak` file and a checksum, then atomically replaces the main file.
- Admins can send `备份数据` to create a manual snapshot; there is currently no scheduled full backup.
- When the auxiliary LLM is used, conversation snippets are sent to the corresponding provider configured in AstrBot; choose a model according to your privacy requirements.

<a id="changelog"></a>

## Changelog

<details>
<summary>Expand the full changelog</summary>

| Version | Main changes |
|---|---|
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

</details>

## Acknowledgements

- Original author **asakiyoshi**: original design and implementation of EmotionAI Pro.
- [EmotionAI](https://github.com/tengtian3/astrbot-plugin-emotionai) and [FavourPro](https://github.com/Catfish872/astrbot_plugin_favourpro): sources of project ideas.
- [AstrBot](https://github.com/AstrBotDevs/AstrBot): plugin runtime framework.
- All community users who filed issues, gave feedback, and helped with validation.

## License

[MIT](LICENSE)

<div align="center">

_Companionship and capability should never be at odds. What we aim to create is a robot that can understand emotions, provide genuine companionship, and reliably accomplish tasks._

_私は、高性能ですから!_

<img src="pic/companionship.gif" width="100" alt="Companionship and capability"/>
</div>
