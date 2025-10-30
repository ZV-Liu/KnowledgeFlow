论文/学习个人知识库（LangChain + PostgreSQL/PGVector）

简介

该工具基于 LangChain + PostgreSQL（PGVector）构建“按主题”的个人学习知识库：
- 支持围绕不同主题（如论文方向、学习模块）建立知识库并管理文档
- 上传 PDF、DOC/DOCX、TXT、MD 等多格式文件
- LLM 基于已有知识检索与综合回答，内置 OpenAI 接口（兼容 OpenAI API 的服务均可）
- 前端可切换 Embedding/对话模型，新增主题知识库并为主题增添文档
- 问答区提供参考资料映射、片段预览、消息复制与会话导出

功能特性

- 主题管理：主题列表持久化到数据库；前端可新建主题（若已存在则不重复创建）
- 文档摄取：自定义 chunk_size/overlap；自定义分隔符优先级（例如 "\\n\\n,\\n,###, ,"）
- 检索问答：Top-K 可调；回答尾部自动内联参考映射 [1][2]…
- 参考资料：可点选召回片段，右侧预览并复制
- 会话管理：左侧历史标题可点选继续对话；首轮自动生成会话标题
- 模型管理：UI 内选择向量模型与对话模型（配置于 config.yaml）

运行方案 A：Docker 一键部署

前置：已安装 Docker，并准备好 PostgreSQL（已启用 pgvector）

1) 构建镜像
```bash
docker build -t postsql-learn:latest .
```

2) 运行容器（示例）
```bash
docker run --rm -it \
  -e POSTGRES_CONN="postgresql+psycopg://USER:PASS@HOST:5432/DB" \
  -e OPENAI_API_KEY="sk-xxxxx" \
  -e OPENAI_BASE_URL="https://api.openai.com/v1" \
  -p 7860:7860 \
  -v $(pwd)/data:/app/data \
  postsql-learn:latest
```

说明：
- 服务默认监听 7860（容器 ENV 已设置 GRADIO_SERVER_NAME=0.0.0.0）
- 你可挂载 `data/` 以持久化知识库内容
- 若你使用兼容 OpenAI 的其他服务，设置相应 base_url 和 api_key 即可

运行方案 B：本地安装（pip / conda / uv）

前置：本机已安装并配置好 PostgreSQL（启用 pgvector），并创建连接串

1) 使用 conda 创建环境 + pip 安装
```bash
conda create -n postsql-learn python=3.11 -y
conda activate postsql-learn
pip install -r requirements.txt
```

2) 或使用 uv（更快的 Python 包管理）
```bash
# 安装 uv（若尚未安装）
curl -LsSf https://astral.sh/uv/install.sh | sh
uv venv --python 3.11
source .venv/bin/activate
uv pip install -r requirements.txt
```

3) 配置环境变量
```bash
export POSTGRES_CONN="postgresql+psycopg://USER:PASS@HOST:5432/DB"
# OpenAI 或兼容服务
export OPENAI_API_KEY=sk-xxxxx
export OPENAI_BASE_URL=https://api.openai.com/v1
```

4) 启动
```bash
python frontend_app.py
```

配置与自定义

- `config.yaml` 支持变量展开：可在其中写 `${ENV_NAME}`，在启动时由环境变量替换
- Embedding/Chat 模型在 `config.yaml` 的 `embeddings`/`chat` 下配置多个选项，UI 可切换 `active`
- UI 的默认 `categories` 仅用作数据库空表时的回退；实际主题列表持久化在数据库

环境变量一览

- `POSTGRES_CONN`：PostgreSQL 连接串（例如 `postgresql+psycopg://user:pass@host:5432/db`）
- `OPENAI_API_KEY`：OpenAI 或兼容服务密钥
- `OPENAI_BASE_URL`：OpenAI 兼容服务的 Base URL（可选）

目录说明

- `frontend_app.py`：Gradio 前端与业务逻辑
- `ingest.py`：文档加载与切分（支持自定义分隔符）
- `sql_store.py`：用户/会话/消息/主题持久化与查询
- `rag_chain.py`：检索与回答链路
- `doc_loader.py`：按文件类型加载文档
- `config.yaml`：模型与 UI 默认配置（支持环境变量展开）

附录：PostgreSQL 安装快速指南（Windows / macOS）

目标

- 默认账号：用户名 `languser`，密码 `langpass`
- 默认数据库：`langchain`
- 连接串示例：
  - `postgresql+psycopg://languser:langpass@localhost:5432/langchain`

Windows（图形安装器 EDB）

1) 下载并安装
   - 前往 [EDB 安装器下载页](https://www.enterprisedb.com/downloads/postgres-postgresql-downloads)，选择最新的 Windows 版本安装。
   - 安装完成后，开始菜单会提供“SQL Shell (psql)”与“Stack Builder”。

2) 创建账号与数据库（在“SQL Shell (psql)”中逐行执行）
```sql
CREATE ROLE languser WITH LOGIN PASSWORD 'langpass';
ALTER ROLE languser CREATEDB;
CREATE DATABASE langchain OWNER languser;
\c langchain
-- 安装 pgvector 扩展（如报错，请先用 Stack Builder 安装 pgvector）
CREATE EXTENSION IF NOT EXISTS vector;
```

3) 如需安装 pgvector 扩展
   - 打开“Stack Builder”，选择刚安装的 PostgreSQL 实例
   - 在扩展列表中勾选 pgvector（或名称为“vector/pgvector”的扩展），下载并安装
   - 安装后回到 psql，重试上面的 `CREATE EXTENSION` 命令

4) 验证
```sql
\dx
```
看到 `vector` 出现在扩展列表中则成功。

Windows（Chocolatey 可选）

```powershell
choco install postgresql -y
# 安装完成参考上面的 psql 步骤创建用户/数据库与扩展
```

macOS（Homebrew）

1) 安装并启动 Postgres
```bash
brew install postgresql@16
brew services start postgresql@16
```

2) 安装 pgvector 扩展
```bash
brew install pgvector
```

3) 创建账号与数据库
```bash
psql postgres
```
在 psql 中执行：
```sql
CREATE ROLE languser WITH LOGIN PASSWORD 'langpass';
ALTER ROLE languser CREATEDB;
CREATE DATABASE langchain OWNER languser;
\c langchain
CREATE EXTENSION IF NOT EXISTS vector;
```

4) 验证
```sql
\dx
```

连接项目

方式一：编辑 `config.yaml`

```yaml
postgres:
  connection: postgresql+psycopg://languser:langpass@localhost:5432/langchain
  use_jsonb: true
```

方式二：使用环境变量（若你移除了 config.yaml 中的 connection 字段）

```bash
export POSTGRES_CONN="postgresql+psycopg://languser:langpass@localhost:5432/langchain"
```

常见问题（FAQ）

- CREATE EXTENSION 失败：
  - Windows：用 Stack Builder 为对应版本安装 pgvector 扩展后重试
  - macOS：确保 `brew install pgvector` 后再在目标数据库执行 `CREATE EXTENSION vector`
- 端口占用：修改 `postgresql.conf` 的 `port`，或停止占用 5432 的服务
- 密码认证失败：确保用户/密码正确，并在 `pg_hba.conf` 允许本地 `md5/scram-sha-256` 认证



