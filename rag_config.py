import os
import re
from dataclasses import dataclass
from typing import Any, Dict, Tuple

import yaml


@dataclass
class PostgresConfig:
    connection: str
    use_jsonb: bool = True


def _expand_env(value: Any) -> Any:
    if isinstance(value, str):
        # support ${VAR} interpolation, keep empty if not set
        def repl(match: re.Match[str]) -> str:
            env_key = match.group(1)
            return os.environ.get(env_key, "")

        return re.sub(r"\$\{([^}]+)\}", repl, value)
    if isinstance(value, dict):
        return {k: _expand_env(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_expand_env(v) for v in value]
    return value


def load_config(path: str = "config.yaml") -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    return _expand_env(raw)


def get_postgres_config(cfg: Dict[str, Any]) -> PostgresConfig:
    pg = cfg.get("postgres", {})
    return PostgresConfig(
        connection=pg.get("connection") or os.environ.get("POSTGRES_CONN", ""),
        use_jsonb=bool(pg.get("use_jsonb", True)),
    )


def resolve_embedding_model(cfg: Dict[str, Any]):
    from langchain_openai import OpenAIEmbeddings
    from langchain_community.embeddings import OllamaEmbeddings

    emb_cfg = cfg.get("embeddings", {})
    active_key = emb_cfg.get("active")
    options = emb_cfg.get("options", {})
    if not active_key or active_key not in options:
        raise ValueError("Invalid embeddings.active key in config.yaml")
    selected = options[active_key]
    provider = selected.get("provider")
    model = selected.get("model")
    base_url = selected.get("base_url") or None
    api_key = selected.get("api_key") or None

    if provider == "openai":
        return OpenAIEmbeddings(model=model, base_url=base_url, api_key=api_key)
    if provider == "ollama":
        return OllamaEmbeddings(model=model, base_url=base_url)
    raise ValueError(f"Unsupported embeddings provider: {provider}")


def resolve_chat_model(cfg: Dict[str, Any]):
    from langchain_openai import ChatOpenAI
    from langchain_community.chat_models.ollama import ChatOllama

    chat_cfg = cfg.get("chat", {})
    active_key = chat_cfg.get("active")
    options = chat_cfg.get("options", {})
    if not active_key or active_key not in options:
        raise ValueError("Invalid chat.active key in config.yaml")
    selected = options[active_key]
    provider = selected.get("provider")
    model = selected.get("model")
    base_url = selected.get("base_url") or None
    api_key = selected.get("api_key") or None
    if provider == "openai":
        return ChatOpenAI(model=model, base_url=base_url, api_key=api_key)
    if provider == "ollama":
        return ChatOllama(model=model, base_url=base_url)
    raise ValueError(f"Unsupported chat provider: {provider}")


def get_defaults(cfg: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    splitter = cfg.get("splitter_defaults", {"chunk_size": 800, "chunk_overlap": 120, "add_start_index": True})
    retrieval = cfg.get("retrieval_defaults", {"k": 5})
    ui = cfg.get("ui", {"categories": [], "data_dir": "./data"})
    return splitter, retrieval, ui


