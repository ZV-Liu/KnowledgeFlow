import os
from typing import List, Tuple

import gradio as gr
from gradio.themes import Soft, colors

from rag_config import load_config, get_postgres_config, resolve_embedding_model, resolve_chat_model, get_defaults
from ingest import ingest_file
from rag_chain import answer_question, retrieve, build_context
from langchain_core.messages import HumanMessage, SystemMessage
from sql_store import init_db, create_user, authenticate_user, create_conversation, list_conversations, get_messages, add_message, update_conversation_title, list_categories as db_list_categories, add_category as db_add_category


CFG = load_config()
PG = get_postgres_config(CFG)
DEFAULT_SPLITTER, DEFAULT_RETRIEVAL, UI = get_defaults(CFG)
init_db()


# Modern Light Theme CSS
MODERN_CSS = """
/* 全局容器 - 占满整个页面 */
.gradio-container { 
    background: linear-gradient(135deg, #f8fafc 0%, #e2e8f0 50%, #cbd5e1 100%);
    min-height: 100vh;
    width: 100vw;
    margin: 0;
    padding: 0;
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
}

/* 确保内容占满整个页面 */
#component-0 {
    width: 100% !important;
    max-width: none !important;
    margin: 0 !important;
    padding: 0 !important;
}

/* 头部区域 */
.header-bar { 
    background: rgba(255, 255, 255, 0.9);
    backdrop-filter: blur(20px);
    border: 1px solid rgba(99, 102, 241, 0.2);
    border-radius: 16px;
    padding: 20px 24px;
    margin: 16px;
    box-shadow: 0 4px 20px rgba(99, 102, 241, 0.1);
}
.header-left { display: flex; flex-direction: column; gap: 8px; }
.app-title { 
    font-size: 28px; 
    font-weight: 700; 
    background: linear-gradient(135deg, #6366f1 0%, #8b5cf6 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin: 0;
}
.app-subtitle { 
    font-size: 14px; 
    color: #64748b;
    font-weight: 400;
}

/* 卡片样式 */
.card { 
    background: rgba(255, 255, 255, 0.9);
    backdrop-filter: blur(20px);
    border: 1px solid rgba(99, 102, 241, 0.1);
    border-radius: 16px;
    padding: 20px;
    margin: 16px;
    box-shadow: 0 4px 20px rgba(99, 102, 241, 0.08);
    transition: all 0.3s ease;
}
.card:hover {
    transform: translateY(-2px);
    box-shadow: 0 8px 30px rgba(99, 102, 241, 0.15);
}

/* 按钮样式 */
.gr-button { 
    border-radius: 12px !important;
    font-weight: 600 !important;
    transition: all 0.3s ease !important;
    border: none !important;
    padding: 12px 24px !important;
}
.gr-button.primary { 
    background: linear-gradient(135deg, #6366f1 0%, #8b5cf6 100%) !important;
    color: white !important;
    box-shadow: 0 4px 15px rgba(99, 102, 241, 0.3) !important;
}
.gr-button.primary:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 25px rgba(99, 102, 241, 0.4) !important;
}
.gr-button.secondary { 
    background: rgba(99, 102, 241, 0.1) !important;
    color: #6366f1 !important;
    border: 1px solid rgba(99, 102, 241, 0.2) !important;
}
.gr-button.secondary:hover {
    background: rgba(99, 102, 241, 0.15) !important;
    transform: translateY(-1px) !important;
}

/* 输入框样式 */
.gr-textbox, .gr-dropdown, .gr-number, .gr-slider { 
    border-radius: 12px !important;
    background: rgba(255, 255, 255, 0.9) !important;
    border: 1px solid rgba(99, 102, 241, 0.2) !important;
    color: #1e293b !important;
    transition: all 0.3s ease !important;
}
.gr-textbox:focus, .gr-dropdown:focus, .gr-number:focus {
    border-color: #6366f1 !important;
    box-shadow: 0 0 0 3px rgba(99, 102, 241, 0.1) !important;
}
.gr-textbox input, .gr-textbox textarea {
    background: transparent !important;
    color: #1e293b !important;
}

/* 聊天机器人样式 */
.gr-chatbot { 
    border-radius: 20px !important;
    background: rgba(255, 255, 255, 0.9) !important;
    border: 1px solid rgba(99, 102, 241, 0.1) !important;
    backdrop-filter: blur(20px) !important;
    box-shadow: 0 4px 20px rgba(99, 102, 241, 0.08) !important;
}
.gr-chatbot .message.user { 
    background: linear-gradient(135deg, #6366f1 0%, #8b5cf6 100%) !important;
    color: white !important;
    border-radius: 18px 18px 4px 18px !important;
    margin: 8px 0 !important;
    padding: 12px 16px !important;
    box-shadow: 0 4px 15px rgba(99, 102, 241, 0.3) !important;
}
.gr-chatbot .message.bot { 
    background: rgba(248, 250, 252, 0.9) !important;
    color: #1e293b !important;
    border-radius: 18px 18px 18px 4px !important;
    margin: 8px 0 !important;
    padding: 12px 16px !important;
    border: 1px solid rgba(99, 102, 241, 0.1) !important;
}

/* 头像和用户信息 */
.header-account { 
    display: flex; 
    align-items: center; 
    gap: 12px; 
    padding: 8px 12px;
    background: rgba(255, 255, 255, 0.9);
    border-radius: 12px;
    backdrop-filter: blur(10px);
    border: 1px solid rgba(99, 102, 241, 0.1);
}
.avatar-btn { 
    width: 40px; 
    height: 40px; 
    border-radius: 50% !important; 
    padding: 0 !important; 
    background: linear-gradient(135deg, #6366f1 0%, #8b5cf6 100%) !important;
    color: white !important;
    border: none !important;
    font-size: 18px !important;
    box-shadow: 0 4px 15px rgba(99, 102, 241, 0.3) !important;
}
.user-name { 
    font-size: 14px; 
    color: #1e293b;
    font-weight: 500;
}

/* 标签页样式 */
.gr-tabs { 
    background: rgba(255, 255, 255, 0.9) !important;
    border-radius: 16px !important;
    border: 1px solid rgba(99, 102, 241, 0.1) !important;
    backdrop-filter: blur(20px) !important;
    margin: 16px !important;
}
.gr-tab { 
    color: #64748b !important;
    font-weight: 500 !important;
    transition: all 0.3s ease !important;
}
.gr-tab.selected { 
    color: #6366f1 !important;
    background: rgba(99, 102, 241, 0.1) !important;
}

/* 折叠面板 */
.gr-accordion { 
    background: rgba(255, 255, 255, 0.9) !important;
    border: 1px solid rgba(99, 102, 241, 0.1) !important;
    border-radius: 12px !important;
    margin: 8px 0 !important;
}

/* 数据表格 */
.gr-dataframe { 
    background: rgba(255, 255, 255, 0.9) !important;
    border: 1px solid rgba(99, 102, 241, 0.1) !important;
    border-radius: 12px !important;
}

/* 文件上传区域 */
.gr-file { 
    background: rgba(255, 255, 255, 0.9) !important;
    border: 2px dashed rgba(99, 102, 241, 0.3) !important;
    border-radius: 16px !important;
    transition: all 0.3s ease !important;
}
.gr-file:hover {
    border-color: #6366f1 !important;
    background: rgba(99, 102, 241, 0.05) !important;
}

/* 页脚 */
.footer-bar { 
    padding: 16px 24px; 
    background: rgba(255, 255, 255, 0.9);
    backdrop-filter: blur(20px);
    border: 1px solid rgba(99, 102, 241, 0.1);
    color: #64748b; 
    font-size: 12px; 
    text-align: center; 
    border-radius: 16px;
    margin: 16px;
}

/* 滚动条样式 */
::-webkit-scrollbar {
    width: 8px;
}
::-webkit-scrollbar-track {
    background: rgba(99, 102, 241, 0.1);
    border-radius: 4px;
}
::-webkit-scrollbar-thumb {
    background: linear-gradient(135deg, #6366f1 0%, #8b5cf6 100%);
    border-radius: 4px;
}
::-webkit-scrollbar-thumb:hover {
    background: linear-gradient(135deg, #5b21b6 0%, #7c3aed 100%);
}

/* 确保所有内容占满页面 */
body, html {
    margin: 0;
    padding: 0;
    width: 100%;
    height: 100%;
}

/* 移除默认的边距和内边距 */
.gr-container {
    max-width: none !important;
    width: 100% !important;
    margin: 0 !important;
    padding: 0 !important;
}
"""


def ensure_category_dir(category: str) -> str:
    base = UI.get("data_dir", "./data")
    path = os.path.join(base, category)
    os.makedirs(path, exist_ok=True)
    return path


def list_category_files(category: str) -> List[str]:
    path = ensure_category_dir(category)
    if not os.path.exists(path):
        return []
    return sorted([f for f in os.listdir(path) if os.path.isfile(os.path.join(path, f))])


def get_model_names(section: str) -> List[str]:
    opts = CFG.get(section, {}).get("options", {})
    return list(opts.keys())


def build_models(sel_embed: str, sel_chat: str):
    # override active selections dynamically
    CFG["embeddings"]["active"] = sel_embed
    CFG["chat"]["active"] = sel_chat
    embeddings = resolve_embedding_model(CFG)
    chat_model = resolve_chat_model(CFG)
    return embeddings, chat_model


def on_upload(files, category, chunk_size, chunk_overlap, sel_embed, sel_chat, separators_text=None):
    if not files:
        return gr.update(value=""), list_category_files(category)
    saved = []
    cat_dir = ensure_category_dir(category)
    embeddings, chat_model = build_models(sel_embed, sel_chat)
    log_lines = []
    total_chunks = 0
    # parse separators
    seps = None
    if separators_text is not None:
        t = (separators_text or "").strip()
        if t:
            t = t.replace("\\n", "\n").replace("\\t", "\t")
            seps = [p.strip() for p in t.split(",")]
    for file in files:
        fname = os.path.basename(file.name)
        dest = os.path.join(cat_dir, fname)
        with open(file.name, "rb") as src, open(dest, "wb") as dst:
            dst.write(src.read())
        saved.append(dest)
        try:
            n = ingest_file(
                dest,
                category=category,
                embeddings=embeddings,
                chat_model=chat_model,
                pg=PG,
                chunk_size=int(chunk_size),
                chunk_overlap=int(chunk_overlap),
                add_start_index=bool(DEFAULT_SPLITTER.get("add_start_index", True)),
                separators=seps,
            )
            total_chunks += n
            log_lines.append(f"✓ {fname}: {n} chunks indexed")
        except Exception as e:
            log_lines.append(f"✗ {fname}: {e}")
    log = "\n".join(log_lines) + f"\n完成，索引片段总数: {total_chunks}"
    return log, list_category_files(category)


def on_query(chat_history, category, question, k, sel_embed, sel_chat):
    if not question:
        return chat_history
    embeddings, chat_model = build_models(sel_embed, sel_chat)
    try:
        answer, docs = answer_question(
            category=category,
            question=question,
            k=int(k),
            chat_model=chat_model,
            embeddings=embeddings,
            pg=PG,
        )
    except Exception as e:
        answer = f"查询失败: {e}"
    chat_history = chat_history + [[question, answer]]
    return chat_history


# ---- Account & Conversation helpers ----
def on_register(username, password):
    if not username or not password:
        return gr.update(value="请输入用户名与密码"), None
    try:
        uid = create_user(username, password)
        return gr.update(value="注册成功，请登录"), None
    except Exception as e:
        return gr.update(value=f"注册失败: {e}"), None


def on_login(username, password):
    if not username or not password:
        return gr.update(value="请输入用户名与密码"), None
    uid = authenticate_user(username, password)
    if uid is None:
        return gr.update(value="登录失败：用户名或密码错误"), None
    return gr.update(value=f"登录成功，欢迎 {username}"), {"user_id": uid, "username": username}


def on_logout():
    return gr.update(value="已退出登录"), None, None, [], gr.update(choices=[], value=None), gr.update(value="")


def refresh_conversations(user_state):
    if not user_state:
        return gr.update(choices=[], value=None)
    items = list_conversations(user_state["user_id"])
    choices = [f"{i['id']} - {i['title']}" for i in items]
    return gr.update(choices=choices, value=(choices[0] if choices else None))


def refresh_conversations_with_active(user_state, active_conv_id):
    if not user_state:
        return gr.update(choices=[], value=None)
    items = list_conversations(user_state["user_id"])
    choices = [f"{i['id']} - {i['title']}" for i in items]
    value = None
    if active_conv_id is not None:
        for i in items:
            if i["id"] == active_conv_id:
                value = f"{i['id']} - {i['title']}"
                break
    return gr.update(choices=choices, value=(value or (choices[0] if choices else None)))


def on_new_conversation(user_state, title, category):
    if not user_state:
        return gr.update(value="请先登录"), []
    if not title:
        title = "新的会话"
    conv_id = create_conversation(user_state["user_id"], title, category)
    choices_update = refresh_conversations(user_state)
    return gr.update(value=f"已创建会话 {conv_id}"), choices_update


def on_select_conversation(select_value):
    if not select_value:
        return [], None
    try:
        conv_id = int(str(select_value).split(" - ")[0])
    except Exception:
        return [], None
    msgs = get_messages(conv_id)
    chat = []
    for m in msgs:
        if m["role"] == "user":
            if len(chat) == 0 or chat[-1][1] is not None:
                chat.append([m["content"], None])
            else:
                chat[-1][0] = m["content"]
        else:
            if len(chat) == 0:
                chat.append([None, m["content"]])
            elif chat[-1][1] is None:
                chat[-1][1] = m["content"]
            else:
                chat.append([None, m["content"]])
    return chat, conv_id


def on_refresh_files(category):
    return list_category_files(category)


def app():
    categories = db_list_categories()
    if not categories:
        # fallback to config defaults
        categories = UI.get("categories", []) or ["LLM量化", "LLM评测"]
    embed_names = get_model_names("embeddings")
    chat_names = get_model_names("chat")
    default_embed = CFG.get("embeddings", {}).get("active", embed_names[0]) if embed_names else ""
    default_chat = CFG.get("chat", {}).get("active", chat_names[0]) if chat_names else ""

    theme_sky_blue = gr.themes.Default(primary_hue=gr.themes.colors.sky, secondary_hue=gr.themes.colors.blue)

    with gr.Blocks(
        title="个人知识库智能问答系统RAG", 
        theme=theme_sky_blue, 
        css=MODERN_CSS,
        fill_height=True
    ) as demo:
        current_user = gr.State(value=None)
        current_conv = gr.State(value=None)
        user_info_visible = gr.State(value=False)
        last_docs_state = gr.State(value=[])
        msg_map_state = gr.State(value=[])
        categories_state = gr.State(value=categories)
        msg_map_state = gr.State(value=[])

        # 登录面板（进入页面前登录）
        with gr.Group(visible=True) as login_panel:
            with gr.Column(elem_classes=["card"], scale=1):
                gr.Markdown("# 🔐 用户登录")
                gr.Markdown("请先登录以继续使用智能知识库系统")
                with gr.Row():
                    username = gr.Textbox(label="👤 用户名", placeholder="请输入用户名")
                    password = gr.Textbox(label="🔒 密码", type="password", placeholder="请输入密码")
                with gr.Row():
                    login_btn = gr.Button("🚀 登录", variant="primary", scale=1)
                    register_btn = gr.Button("📝 注册", variant="secondary", scale=1)
                auth_msg = gr.Textbox(label="📋 状态", interactive=False, show_copy_button=False)

        # 主体内容（登录后可见）
        with gr.Group(visible=False) as app_body:
            # 左上角账户信息（头像+用户名）
            with gr.Row(elem_classes=["header-account"]):
                avatar_btn = gr.Button("👤", elem_classes=["avatar-btn"], scale=0)
                user_name_md = gr.Markdown(value="", elem_classes=["user-name"])

            # Header
            with gr.Row(elem_classes=["card", "header-bar"]):
                gr.HTML(
                    """
                    <div class="header-left">
                      <div class="app-title">个人知识库智能问答系统RAG</div>
                      <div class="app-subtitle">PostgreSQL + PGVector · 支持多模型与多格式文档</div>
                    </div>
                    """
                )

            # 问答（Gemini 风格布局：左侧历史，右侧聊天与输入，模型与方向在输入区域）
            with gr.Tab("💬 智能问答"):
                with gr.Row():
                    with gr.Column(scale=1, elem_classes=["card"]):
                        gr.Markdown("### 📚 会话管理")
                        conv_title = gr.Textbox(label="新会话标题", placeholder="可留空，默认'新的会话'", lines=1)
                        create_conv_btn = gr.Button("✨ 新建会话", variant="primary", size="sm")
                        gr.Markdown("---")
                        conv_list = gr.Radio(choices=[], label="📜 历史会话", interactive=True)
                        gr.Markdown("---")
                        gr.Markdown("### 🏷️ 主题管理")
                        with gr.Row():
                            new_category = gr.Textbox(label="新建主题名", placeholder="例如：LLM微调", lines=1)
                            add_category_btn = gr.Button("➕", variant="secondary", size="sm")
                        cat_msg = gr.Markdown(value="", elem_classes=["text-center"])
                    with gr.Column(scale=3):
                        # 聊天区域
                        with gr.Row(elem_classes=["card"]):
                            chatbot = gr.Chatbot(height=500, show_label=False, container=True)
                        
                        # 模型选择区域
                        with gr.Row(elem_classes=["card"]):
                            with gr.Column(scale=1):
                                category = gr.Dropdown(choices=categories, value=categories[0], label="🎯 知识库主题")
                            with gr.Column(scale=1):
                                sel_chat = gr.Dropdown(choices=chat_names, value=default_chat, label="🤖 对话模型")
                        
                        # 问题输入区域
                        with gr.Row(elem_classes=["card"]):
                            question = gr.Textbox(
                                label="💭 你的问题", 
                                lines=3, 
                                placeholder="请输入你的问题，支持中文优先...",
                                show_label=False
                            )
                            with gr.Column(scale=0, min_width=120):
                                ask_btn = gr.Button("🚀 提问", variant="primary", size="lg")
                                clear_btn = gr.Button("🗑️ 清空", variant="secondary", size="sm")
                        
                        # 高级设置
                        with gr.Accordion("⚙️ 高级设置", open=False):
                            with gr.Row():
                                sel_embed = gr.Dropdown(choices=embed_names, value=default_embed, label="🧠 向量模型")
                                top_k = gr.Slider(1, 20, value=int(DEFAULT_RETRIEVAL.get("k", 5)), step=1, label="📊 检索条数")

                        # 参考资料与复制功能
                        with gr.Accordion("📖 参考资料（本轮）", open=False):
                            with gr.Row():
                                source_list = gr.Radio(choices=[], label="📄 检索片段", interactive=True)
                            source_preview = gr.Textbox(label="📝 片段内容", lines=8, interactive=False, show_copy_button=True)
                        
                        with gr.Row():
                            answer_copy = gr.Textbox(label="💬 本轮回答", lines=4, interactive=False, show_copy_button=True)
                        
                        with gr.Accordion("📋 消息复制", open=False):
                            with gr.Row():
                                msg_list = gr.Radio(choices=[], label="💭 消息选择", interactive=True)
                            msg_preview = gr.Textbox(label="📄 消息内容", lines=6, interactive=False, show_copy_button=True)
                        
                        with gr.Row():
                            export_btn = gr.Button("📤 导出会话", variant="secondary")
                        chat_export = gr.Textbox(label="📄 会话导出", lines=8, interactive=False, show_copy_button=True)

            with gr.Tab("📚 文档库"):
                # 文件上传区域
                with gr.Row(elem_classes=["card"]):
                    gr.Markdown("### 📁 文档上传")
                    file_uploader = gr.File(
                        label="📄 选择文档", 
                        file_count="multiple",
                        file_types=[".pdf", ".doc", ".docx", ".txt", ".md"]
                    )
                    refresh_btn = gr.Button("🔄 刷新目录", variant="secondary")
                
                # 文档处理参数
                with gr.Row(elem_classes=["card"]):
                    gr.Markdown("### ⚙️ 文档处理参数")
                    with gr.Column(scale=1):
                        chunk_size = gr.Number(
                            value=int(DEFAULT_SPLITTER.get("chunk_size", 800)), 
                            precision=0, 
                            label="📏 文档分块大小"
                        )
                    with gr.Column(scale=1):
                        chunk_overlap = gr.Number(
                            value=int(DEFAULT_SPLITTER.get("chunk_overlap", 120)), 
                            precision=0, 
                            label="🔄 分块重叠大小"
                        )
                    with gr.Column(scale=2):
                        separators = gr.Textbox(
                            value="\\n\\n,\\n, ,", 
                            label="✂️ 切分分隔符（按优先级，逗号分隔）",
                            placeholder="例如：\\n\\n,\\n,###, ,"
                        )
                
                # 知识库目录
                with gr.Row(elem_classes=["card"]):
                    kb_list = gr.Dataframe(
                        headers=["📄 文件名"], 
                        datatype=["str"], 
                        row_count=(1, "dynamic"), 
                        label="📚 知识库目录",
                        interactive=False
                    )
                
                # 处理日志
                with gr.Row(elem_classes=["card"]):
                    log = gr.Textbox(
                        label="📋 处理日志", 
                        lines=8, 
                        interactive=False,
                        show_copy_button=True
                    )

            # 用户信息面板（点击头像显示）
            with gr.Group(visible=False) as user_info_panel:
                with gr.Row(elem_classes=["card"]):
                    with gr.Column(scale=3):
                        user_info_md = gr.Markdown(value="")
                    with gr.Column(scale=1):
                        logout_btn = gr.Button("🚪 退出登录", variant="secondary")

        def update_kb_table(files: List[str]):
            return [[f] for f in files]

        def _parse_separators(text: str):
            s = (text or "").strip()
            if not s:
                return ["\n\n", "\n", " ", ""]
            s = s.replace("\\n", "\n").replace("\\t", "\t")
            parts = [p.strip() for p in s.split(",")]
            return [p for p in parts]

        file_uploader.upload(
            fn=on_upload,
            inputs=[file_uploader, category, chunk_size, chunk_overlap, sel_embed, sel_chat, separators],
            outputs=[log, kb_list],
            queue=True,
        )
        refresh_btn.click(
            fn=on_refresh_files,
            inputs=[category],
            outputs=[kb_list],
        )

        def _stream_answer(chat_history, user_state, conv_state, category_val, q, k_val, sel_e, sel_c):
            embeddings, chat_model = build_models(sel_e, sel_c)
            if not q:
                yield chat_history, conv_state, gr.update(choices=[], value=None), "", "", [], gr.update(choices=[], value=None), []
                return
            # 先检索，准备参考资料
            try:
                docs = retrieve(category=category_val, query=q, k=int(k_val), embeddings=embeddings, pg=PG)
            except Exception:
                docs = []
            choices = []
            payload = []
            for idx, d in enumerate(docs, 1):
                meta = d.metadata or {}
                src = os.path.basename(meta.get("source", ""))
                page = meta.get("page") or meta.get("page_number")
                label = f"[{idx}] {src}" + (f":p{page}" if page is not None else "")
                choices.append(label)
                payload.append({"label": label, "content": d.page_content})
            preview = payload[0]["content"] if payload else ""
            # 初始化聊天，助手先置空以便流式填充
            chat = (chat_history or []) + [[q, ""]]
            # 初始化消息复制映射（此时 A 为空）
            msg_choices = []
            msg_payload = []
            for i, pair in enumerate(chat, 1):
                if pair[0]:
                    msg_choices.append(f"Q{i}")
                    msg_payload.append({"key": f"Q{i}", "content": pair[0]})
            msg_default = (msg_choices[-1] if msg_choices else None)
            # 首次产出：渲染参考资料与空的回答
            yield chat, conv_state, gr.update(choices=choices, value=(choices[0] if choices else None)), preview, "", payload, gr.update(choices=msg_choices, value=msg_default), msg_payload

            # 构造提示并流式生成
            context = build_context(docs)
            system = (
                "You are an expert tutor for the selected research direction."
                " Answer strictly based on the provided context snippets."
                " If the answer is not in context, say you don't know."
                f" Focus direction: {category_val}."
            )
            user_prompt = (
                "Context:\n" + context + "\n\n" +
                "Question: " + q + "\n" +
                "Instructions: cite snippets as [#] when relevant; reply in Chinese."
            )
            messages = [SystemMessage(system), HumanMessage(user_prompt)]
            answer_text = ""
            try:
                for chunk in chat_model.stream(messages):
                    delta = (getattr(chunk, "content", "") or "")
                    if not delta:
                        continue
                    answer_text += delta
                    chat[-1][1] = answer_text
                    # 流式产出：只更新聊天与本轮回答，其余保持
                    yield chat, conv_state, gr.update(choices=choices, value=(choices[0] if choices else None)), preview, answer_text, payload, gr.update(choices=msg_choices, value=msg_default), msg_payload
            except Exception as e:
                answer_text = f"查询失败: {e}"
                chat[-1][1] = answer_text
                yield chat, conv_state, gr.update(choices=choices, value=(choices[0] if choices else None)), preview, answer_text, payload, gr.update(choices=msg_choices, value=msg_default), msg_payload

            # 末尾：补上参考映射文本，并写入会话
            ref_labels = []
            for idx, d in enumerate(docs, 1):
                meta = d.metadata or {}
                src = os.path.basename(meta.get("source", ""))
                page = meta.get("page") or meta.get("page_number")
                ref_labels.append(f"[{idx}] {src}" + (f":p{page}" if page is not None else ""))
            refs_md = ("\n\n参考资料:\n" + "\n".join(ref_labels)) if ref_labels else ""
            final_answer = (answer_text or "") + refs_md
            chat[-1][1] = final_answer

            # 更新消息复制映射（加入最终 A）
            last_idx = len(chat)
            msg_choices.append(f"A{last_idx}")
            msg_payload.append({"key": f"A{last_idx}", "content": final_answer})

            cid = conv_state
            created_new = False
            if user_state:
                if cid is None:
                    created_new = True
                    title = (q or "新的会话").strip()[:40]
                    cid = create_conversation(user_state["user_id"], title or "新的会话", category_val)
                add_message(cid, "user", q)
                add_message(cid, "assistant", final_answer)
                if created_new:
                    try:
                        title_prompt = (
                            "请基于以下对话生成一个简短的中文会话标题，不超过20个字，"
                            "只返回标题本身，不要引号或标点。\n\n"
                            f"用户：{q}\n"
                            f"助理：{answer_text}"
                        )
                        resp = chat_model.invoke(title_prompt)
                        new_title = (getattr(resp, "content", "") or "").strip().split("\n")[0]
                        new_title = (new_title or q or "新的会话").strip()[:40]
                        update_conversation_title(cid, new_title)
                    except Exception:
                        pass

            yield chat, cid, gr.update(choices=choices, value=(choices[0] if choices else None)), preview, final_answer, payload, gr.update(choices=msg_choices, value=f"A{len(chat)}"), msg_payload

        ask_btn.click(
            fn=_stream_answer,
            inputs=[chatbot, current_user, current_conv, category, question, top_k, sel_embed, sel_chat],
            outputs=[chatbot, current_conv, source_list, source_preview, answer_copy, last_docs_state, msg_list, msg_map_state],
        ).then(
            fn=lambda user_state, cid: refresh_conversations_with_active(user_state, cid),
            inputs=[current_user, current_conv],
            outputs=[conv_list],
        )
        question.submit(
            fn=_stream_answer,
            inputs=[chatbot, current_user, current_conv, category, question, top_k, sel_embed, sel_chat],
            outputs=[chatbot, current_conv, source_list, source_preview, answer_copy, last_docs_state, msg_list, msg_map_state],
        ).then(
            fn=lambda user_state, cid: refresh_conversations_with_active(user_state, cid),
            inputs=[current_user, current_conv],
            outputs=[conv_list],
        )

        def _clear():
            return [], ""

        clear_btn.click(fn=_clear, outputs=[chatbot, question])

        # 新建主题
        def on_add_category(cats, name):
            name = (name or "").strip()
            if not name:
                return cats, gr.update(), gr.update(value="请输入主题名")
            try:
                _, created = db_add_category(name)
            except Exception as e:
                # ignore if exists
                created = False
            # reload from DB to ensure consistency
            cats = db_list_categories()
            ensure_category_dir(name)
            tip = f"已创建主题：{name}" if created else f"主题已存在：{name}"
            return cats, gr.update(choices=cats, value=name), gr.update(value=tip)

        add_category_btn.click(
            fn=on_add_category,
            inputs=[categories_state, new_category],
            outputs=[categories_state, category, cat_msg],
        )

        # 选择参考资料时更新预览
        def on_pick_source(label, docs_state):
            if not label:
                return ""
            try:
                for item in docs_state or []:
                    if item.get("label") == label:
                        return item.get("content", "")
            except Exception:
                pass
            return ""

        source_list.change(
            fn=on_pick_source,
            inputs=[source_list, last_docs_state],
            outputs=[source_preview],
        )

        # 导出对话文本
        def export_chat(chat_history):
            lines = []
            for i, pair in enumerate(chat_history or []):
                user_msg = pair[0] or ""
                bot_msg = pair[1] or ""
                lines.append(f"Q{i+1}: {user_msg}\nA{i+1}: {bot_msg}")
            return "\n\n".join(lines)

        export_btn.click(fn=export_chat, inputs=[chatbot], outputs=[chat_export])

        # 选择消息时更新可复制内容
        def on_pick_msg(key, mapping):
            if not key:
                return ""
            try:
                for item in mapping or []:
                    if item.get("key") == key:
                        return item.get("content", "")
            except Exception:
                pass
            return ""

        msg_list.change(
            fn=on_pick_msg,
            inputs=[msg_list, msg_map_state],
            outputs=[msg_preview],
        )

        # Auth & user info bindings
        def on_post_login(user_state):
            if user_state:
                name = user_state.get("username", "")
                return (
                    gr.update(visible=False),  # hide login panel
                    gr.update(visible=True),   # show app body
                    f"{name}",               # user_name_md
                )
            return gr.update(), gr.update(), ""

        def on_post_logout():
            return (
                gr.update(visible=True),   # show login panel
                gr.update(visible=False),  # hide app body
                "",                       # user_name_md
                gr.update(visible=False),  # hide user info panel
            )

        def make_user_info(user_state):
            if not user_state:
                return "未登录"
            return f"### 账户信息\n- 用户名：{user_state.get('username','')}"

        def toggle_user_info(visible, user_state):
            new_vis = not bool(visible)
            return new_vis, gr.update(visible=new_vis), make_user_info(user_state)

        login_btn.click(
            fn=on_login,
            inputs=[username, password],
            outputs=[auth_msg, current_user],
        ).then(
            fn=on_post_login,
            inputs=[current_user],
            outputs=[login_panel, app_body, user_name_md],
        ).then(
            fn=refresh_conversations,
            inputs=[current_user],
            outputs=[conv_list],
        )

        register_btn.click(fn=on_register, inputs=[username, password], outputs=[auth_msg]).then(
            fn=lambda: gr.update(value="注册成功后请登录"),
            outputs=[auth_msg],
        )

        avatar_btn.click(
            fn=toggle_user_info,
            inputs=[user_info_visible, current_user],
            outputs=[user_info_visible, user_info_panel, user_info_md],
        )

        logout_btn.click(
            fn=on_logout,
            outputs=[auth_msg, current_user, current_conv, chatbot, conv_list, question],
        ).then(
            fn=on_post_logout,
            outputs=[login_panel, app_body, user_name_md, user_info_panel],
        )

        create_conv_btn.click(
            fn=on_new_conversation,
            inputs=[current_user, conv_title, category],
            outputs=[auth_msg, conv_list],
        )
        conv_list.change(
            fn=on_select_conversation,
            inputs=[conv_list],
            outputs=[chatbot, current_conv],
        )

        # init kb table
        demo.load(lambda c: update_kb_table(list_category_files(c)), inputs=[category], outputs=[kb_list])

        # Footer
        with gr.Row(elem_classes=["card", "footer-bar"]):
            gr.HTML("<div>© 2025 智能知识库 RAG 系统 · Modern Dark Theme</div>")

    return demo


if __name__ == "__main__":
    app().launch()


