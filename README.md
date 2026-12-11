# Parallax

[![CI](https://github.com/rillnn40-del/parallax-mvp/actions/workflows/ci.yml/badge.svg)](https://github.com/rillnn40-del/parallax-mvp/actions/workflows/ci.yml)
![Node.js >= 22.19](https://img.shields.io/badge/node-%3E%3D22.19-339933?logo=node.js&logoColor=white)
![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)

面向**长篇分支叙事与超大世界书**场景的本地优先互动角色扮演（RP）工作台。以“树形分支消息历史 + 知情人认知隔离记忆 + 大世界书分层按需查档”为核心，兼容 SillyTavern 资产，在保住 KV Prefix Caching 命中的前提下兼顾长局叙事连贯性与设定召回精度。

## 设计取向（Why Parallax）

传统 RP 前端在几十轮长对话或上百～上千条世界书场景下常遇到四类瓶颈：关键词撞词漏召回/误触发、把大量动态设定塞进系统前缀导致 KV 缓存失效、角色“读心”看到玩家独处秘密、以及跨分支上下文串味。Parallax 围绕四条底线构建：

- **分支严格隔离**：全部 Prompt 拼装、记忆检索与阶段摘要严格限定在 `root -> active_leaf_id` 单条祖先链，兄弟分支（Swipe / Fork / Loop-Fork）互不泄漏。
- **字节稳定前缀优先**：小体量或低压缩比世界书按会话锁定进静态前缀；大体量世界书只将精简目录/清单写入静态前缀，常规对话轮次保持 `0ms` 额外检索延迟并最大化 KV Prefix Caching 命中。
- **按需查档取代盲目堆料**：常规触发保留确定性关键词规则，复杂多条件查档交由模型在 `Pi 1.8.0` 原生工具循环中调用只读 `search_archive` / `read_entry`，后端由单一检索内核（BM25F + 精确余弦 + 锚定 RSF + 可选 Cross-Encoder 重排）提供高召回候选。
- **Fail-Closed 认知边界与本地安全**：角色视角下 `holders` 过滤硬隔离玩家独处秘密；默认仅监听 `127.0.0.1`，提供 Host 白名单、同源写保护、出站 SSRF 防护、服务端隔离代理与生产单进程严格 CSP。

## 核心能力

- **树形叙事与流式工作台**
  - 支持 Swipe、Fork、Loop-Fork（带跨轮回记忆继承）、编辑、续写、帮写与中断回滚。
  - 原生推理字段与正文 `<think>` 标签自动分流，分别记录可见正文与推理 token。
  - `/app` 主工作台静态直引零加载闪烁；`/` 3D 展示页与记忆 3D 星图完全隔离在惰性分包内。
- **SillyTavern 生态兼容**
  - 无损导入导出 SillyTavern V1/V2/V3 角色卡（PNG / JSON）与世界书 JSON，支持用户人设（Persona）与带版本乐观锁（`412`）的 Prompt 预设块编排。
  - 完整保留 `constant`、主次关键词、正则（`re2js`）、`sticky`、一跳递归与 `at_depth` 插入规则。
- **面向超大世界书的混合检索与按需查档**
  - **统一单核检索引擎**：多字段 Okapi BM25F（`title / aliases / summary / content`，校准正文长度归一化 `b = 0.50`，Node 22 原生 ICU 中文分词 + 单字-多字接缝词面准入 + 联合双字有效 IDF + 拉普拉斯 `1/(U+1)` 查询覆盖度门控 + 英文短语对）+ 零拷贝 `Float32Array` 精确余弦 + 中位数/MAD 稳健极值尾部门控（主/被动双模式自适应）+ 下界锚定连续 RSF 融合 + 完整正文 SHA-256 快照缓存。
  - **上下文正文向量索引与增量刷新**：离线索引将「标题 / 别名 / 摘要 + 正文前 1,200 字」联合编码为语义向量，并基于输入文本指纹增量复用，常规重建时自动刷新过期向量而无需重复消耗摘要模型。
  - **高可控工具契约与缓存治理**：`search_archive` 支持必含词交集过滤 `mustInclude`（自动与相关性求交、空集软回退）与有界几何衰减 IDF-KWIC 片段；`read_entry` 支持短码（`L01..L##`）解析与超长词条 `charOffset` 分段续读；历史工具正文按 4 轮固定块边界批量折叠以保住长对话前缀 KV 缓存。
  - **可选 Cross-Encoder 重排与拒答降噪**：绑定兼容 `/v1/rerank` 的模型槽位后，自动对一阶段 Top-40 候选（及纯向量单条枢纽候选）构造双段上下文文档（上限 `650` 字，前置设定概览 + 去重深层 KWIC 片段）做二次精排，并执行保守底线拒答与强命中相对分差尾噪裁剪；超时或上游异常时整批 Fail-Open 退回混合排序。
  - **短查询按需兜底**：非富化主动查档遇到 `<= 4` 字短查询时，先零网络跑本地 BM25F，词面 0 命中时自动放行一次远程向量检索。
- **分支级认知隔离记忆与图联想**
  - 追加式祖先链记忆，支持 `fact` / `belief` / `lie` 认知类型、`holders` 可见性隔离与分支内 `supersedes` 覆写。
  - 与世界书共享连续 IDF + CJK 子串词法评分（修复 2 字中文实体盲区），并在严格过滤 `holders` 防火墙与 `supersedes` 失效节点后的安全子图上执行 1–2 跳阻尼 `Epistemic PPR` 联想召回；基于祖先链零迁移推导剧情阶段标签（`长期设定 / 早期 / 较早 / 近期`）并按时间序注入提示词。
  - 回合确认后在后台异步抽取持久记忆与阶段剧情摘要（`episode_summary`），仅在历史窗口溢出或存在持久记忆时被动召回，避免干扰常规短对话。
- **本地优先与安全基线**
  - 单机 SQLite WAL（`better-sqlite3` + `sqlite-vec`），所有 HTTP / LLM / 向量请求均在事务外执行，停机通过 `TaskTracker` 排空后台任务并执行 WAL Checkpoint。
  - 密钥全链路脱敏（不进入 DTO、日志与前端），生产构建由服务端单进程内嵌托管前端静态资源并启用 `default-src 'self'` 严格 CSP。

## 系统概览

```mermaid
flowchart LR
    A["消息树分支 (root -> active_leaf)"] --> B["确定性 Prompt 编译 (静态前缀锁 + ST 规则 + 祖先记忆)"]
    B --> C["主模型流式对话 (Pi 1.8.0 原生工具循环)"]
    C -.->|"按需查档"| D["BM25F + 精确余弦 + 锚定 RSF"]
    D -.->|"可选精排"| E["Cross-Encoder /v1/rerank (Fail-Open)"]
    E -.->|"短码目录 / KWIC / charOffset 续读"| C
    C --> F["回合落库 + 后台异步记忆抽取 / 阶段摘要"]
```

### 仓库结构

- `packages/shared`（`@parallax/shared`）：Valibot 契约 Schema、SSE 帧定义与共享 DTO。
- `apps/server`（`@parallax/server`）：Hono 服务端、SQLite WAL 迁移（`0001–0012`）、Prompt 编译、BM25F/RSF 检索、Reranker、记忆系统与 `pi-agent-core` / `pi-ai` 运行时。
- `apps/web`（`@parallax/web`）：React 19 + Vite 8 + TanStack Router / Query + Tailwind CSS v4 暗色工作台，以及隔离惰性加载的 Three.js 3D 视图。

## 技术栈

- **运行时**：Node.js `>= 22.19.0`（见 `.nvmrc`）与 `pnpm@10.34.9`
- **后端**：Hono、SQLite WAL（`better-sqlite3` + `sqlite-vec`）、Valibot、`re2js`、`@earendil-works/pi-agent-core@1.8.0` & `@earendil-works/pi-ai@1.8.0`
- **前端**：React 19、TypeScript、Vite 8、TanStack Router、TanStack Query、Tailwind CSS v4、Three.js（仅限惰性 3D 路由/标签）

## 快速开始

### 1. 下载便携包直接运行（Windows / Linux，免装 Node.js）

从 [GitHub Releases](https://github.com/rillnn40-del/parallax-mvp/releases)（或在 Actions 的 `Release Portable Bundles` 产物中）下载对应平台的便携包，**已内置官方 Node 22 运行时、前后端生产产物与预编译 SQLite 扩展**，解压即用：

- **Windows（`parallax-v*-win-x64.zip`）**：解压后双击 `start-parallax.bat` 启动，就绪后自动打开浏览器进入 `http://127.0.0.1:3001/app`（也支持 PowerShell 传参 `.\start-parallax.ps1 -Port 3101 -NoBrowser`）。
- **Linux（`parallax-v*-linux-x64.tar.gz`）**：解压后在目录内运行 `./start-parallax.sh`，浏览器访问 `http://127.0.0.1:3001/app`。

> 便携版所有数据默认保存在解压目录的 `data/parallax.db`（可复制 `.env.example` 为 `.env` 自定义端口或 `PARALLAX_DATA_DIR`）。后续升级新版本时，**只需保留 `data/` 与 `.env`，替换其余程序文件即可**。

### 2. 从源码本地常驻运行（单进程内嵌生产构建）

构建完成后，服务端会自动托管 `apps/web/dist` 并启用严格 CSP，只需运行单个 Node 进程：

```bash
# 可选：复制配置模板（服务端启动时自动读取根目录 .env，不会覆盖显式环境变量）
cp .env.example .env

# 安装依赖（better-sqlite3 与 sqlite-vec 均直接使用预编译二进制，无需本机 C++ 编译器）
pnpm install

# 构建前端静态资源并校验全仓类型
pnpm build

# 启动单进程服务
pnpm start
```

启动后访问工作台 `http://127.0.0.1:3001/app`（访问 `/` 为 3D 展示页；如需将数据库独立存放在仓库之外，在 `.env` 或环境变量中设置 `PARALLAX_DATA_DIR` 即可）。如需在本地自行打包当前平台的便携版压缩包，可执行 `pnpm build:portable`（输出至 `dist-portable/` 并自动执行洁净室冒烟校验）。

### 3. 开发模式（前后端热重载）

```bash
pnpm install
pnpm dev
```

开发模式下 Vite 运行在 `http://127.0.0.1:5173/app`，自动将 `/api` 与 `/media` 代理至后端（`127.0.0.1:3001`）。

### 环境变量（见 [.env.example](./.env.example)）

服务端启动时按 **显式环境变量 > `apps/server/.env` > 仓库根目录 `.env`** 优先级自动加载：

| 变量 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `PARALLAX_HOST` | `127.0.0.1` | 监听地址（推荐保持回环地址） |
| `PARALLAX_PORT` | `3001` | 监听端口 |
| `PARALLAX_DATA_DIR` | `./data` | SQLite 数据库目录（经 `pnpm start` / `pnpm dev` 启动时位于 `apps/server/data`，已排除出 Git；推荐日常游玩指定独立绝对路径） |
| `PARALLAX_OUTBOUND_PROXY` | 未设置 | 可选服务端专用出站代理 URL（前端仅暴露布尔开关，代理地址不回传客户端） |
| `PARALLAX_WEB_DIST_DIR` | `apps/web/dist` | 可选生产静态资源目录覆盖 |

## 首次配置与检索模式指南

打开 `/app` 后，建议按以下顺序完成初始化：

### 1. 绑定模型槽位（供应商页面）

| 槽位 | UI 名称 | 必需 | 协议支持与用途 |
| :--- | :--- | :---: | :--- |
| `chat` | 主对话 | **必需** | 核心角色扮演生成、工具调用、续写与重掷 |
| `memory` | 记忆整理 | 可选 | 回合后异步记忆抽取与阶段摘要；未绑定时跟随主对话 |
| `director` | 离线索引 | 可选 | 世界书「重建索引」时的摘要与别名提炼；未绑定时自动顺延至 `memory -> chat` |
| `embedding` | 语义向量 | 可选 | OpenAI 兼容 / Google 向量接口；驱动世界书语义检索、记忆召回与 3D 记忆星图 |
| `rerank` | 重排模型 | 可选 | 仅 OpenAI 兼容端点（`/v1/rerank`）；对大世界书查档候选做二次精排，留空则直接使用混合排序 |
| `image` | 场景插画 | 预留 | 预留扩展槽位 |

### 2. 导入世界书与选择检索模式

导入世界书后，若计划启用目录或语义查档，在世界书详情页点击一次 **「重建索引」** 即可离线生成摘要、别名与向量（全部复用增量哈希）。之后可在会话的上下文参数页按世界书体量切换 **设定检索方式**：

| UI 选项 | 适用场景 | 特点 |
| :--- | :--- | :--- |
| **关键词规则**（默认） | 中小世界书、追求零工具开销 | 纯确定性 ST 关键词/正则/粘性触发，`0ms` 延迟、不调用工具 |
| **精简目录直读** | 中型世界书（`<= 150` 条）、已开启 Prefix Caching | 将单行短码目录写入静态前缀，模型通过 `read_entry` 一步精读 |
| **特征重写检索** | 超大世界书（数百～数千条）、无缓存端点或紧凑上下文预算 | 静态前缀仅放极简主题清单，模型通过 `search_archive`（BM25F + 向量 + 可选重排）+ `read_entry` 按需查档 |
| **目录与检索组合** | 跨百条中型～大型世界书且端点支持 Prefix Caching | 静态前缀放前 `150` 条目录，溢出条目自动由 `search_archive` 接管 |

> 小体量或低压缩比（`<= 12,000` 估算 tokens 且原文/目录比 `< 2.5×`）且模式为 `auto` 的世界书会在会话开始时自动锁定为静态前缀，避免无意义的工具往返。

## 验证命令与持续集成（CI）

本地跨平台（Linux / Windows / macOS）完整验证：

```bash
pnpm typecheck
pnpm lint
pnpm test
pnpm build
pnpm check:build
```

其中 `pnpm check:build` 会执行 3D 源码边界与首屏零 Three.js 分包校验，并在临时数据目录启动内嵌生产服务，实测 `/api/healthz` 与 `/app` 严格 CSP 响应。

GitHub Actions 提供两条双平台（`ubuntu-latest` + `windows-latest`）自动化流水线：

- **持续集成**（[.github/workflows/ci.yml](./.github/workflows/ci.yml)）：推送 `main` 或发起 PR 时自动执行全仓类型检查、零警告 Lint、460+ 单元测试、前后端构建、3D 分包隔离校验与内嵌生产服务冒烟检查。
- **双端便携发版**（[.github/workflows/release.yml](./.github/workflows/release.yml)）：推送 `v*` 版本标签或在 Actions 页面手动触发时，在 Linux 与 Windows 并行组装内置 Node 22 的免环境便携包、执行解压后屏蔽系统 PATH 的洁净室启动验证，并在标签推送时自动发布 GitHub Release 与 `SHA256SUMS.txt`。

在 Windows PowerShell 5.1 下也可直接执行一键本地验证脚本：

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File "scripts/verify.ps1"
```

## 文档导航

- [ARCHITECTURE.md](./ARCHITECTURE.md) — 工作区目录、SQLite 单写者表归属、回合流水线、检索与 API/SSE 契约
- [AGENTS.md](./AGENTS.md) — 运行环境要求与工程开发红线

## License

基于 [MIT License](./LICENSE) 开源。
