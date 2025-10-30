import datetime as dt
from typing import List, Optional, Tuple, Dict, Any

import bcrypt
import psycopg

from rag_config import load_config, get_postgres_config


CFG = load_config()
PG = get_postgres_config(CFG)


def _conninfo() -> str:
    # Convert SQLAlchemy-style URL (postgresql+psycopg://...) to psycopg format
    return (PG.connection or "").replace("+psycopg", "")


def init_db() -> None:
    conninfo = _conninfo()
    if not conninfo:
        raise ValueError("POSTGRES_CONN not configured for SQL store")
    with psycopg.connect(conninfo) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                create table if not exists users (
                  id bigserial primary key,
                  username text unique not null,
                  password_hash bytea not null,
                  created_at timestamptz default now()
                );
                create table if not exists categories (
                  id bigserial primary key,
                  name text unique not null,
                  created_at timestamptz default now()
                );
                create table if not exists conversations (
                  id bigserial primary key,
                  user_id bigint not null references users(id) on delete cascade,
                  title text not null,
                  category text,
                  created_at timestamptz default now(),
                  updated_at timestamptz default now()
                );
                create index if not exists idx_conversations_user_updated on conversations(user_id, updated_at desc);
                create table if not exists messages (
                  id bigserial primary key,
                  conversation_id bigint not null references conversations(id) on delete cascade,
                  role text not null check (role in ('user','assistant')),
                  content text not null,
                  created_at timestamptz default now()
                );
                create index if not exists idx_messages_conv_created on messages(conversation_id, created_at asc);
                """
            )
        conn.commit()


def create_user(username: str, password: str) -> int:
    pw_hash = bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt())
    with psycopg.connect(_conninfo()) as conn:
        with conn.cursor() as cur:
            cur.execute(
                "insert into users (username, password_hash) values (%s, %s) returning id",
                (username, psycopg.Binary(pw_hash)),
            )
            user_id = cur.fetchone()[0]
        conn.commit()
    return user_id


def authenticate_user(username: str, password: str) -> Optional[int]:
    with psycopg.connect(_conninfo()) as conn:
        with conn.cursor() as cur:
            cur.execute("select id, password_hash from users where username=%s", (username,))
            row = cur.fetchone()
            if not row:
                return None
            user_id, pw_hash = row[0], bytes(row[1])
            if bcrypt.checkpw(password.encode("utf-8"), pw_hash):
                return user_id
    return None


def create_conversation(user_id: int, title: str, category: str) -> int:
    with psycopg.connect(_conninfo()) as conn:
        with conn.cursor() as cur:
            cur.execute(
                "insert into conversations (user_id, title, category) values (%s, %s, %s) returning id",
                (user_id, title, category),
            )
            conv_id = cur.fetchone()[0]
        conn.commit()
    return conv_id


def list_conversations(user_id: int) -> List[Dict[str, Any]]:
    with psycopg.connect(_conninfo()) as conn:
        with conn.cursor() as cur:
            cur.execute(
                "select id, title, category, updated_at from conversations where user_id=%s order by updated_at desc",
                (user_id,),
            )
            rows = cur.fetchall()
            return [
                {"id": r[0], "title": r[1], "category": r[2], "updated_at": r[3].isoformat()}
                for r in rows
            ]


def get_messages(conv_id: int) -> List[Dict[str, Any]]:
    with psycopg.connect(_conninfo()) as conn:
        with conn.cursor() as cur:
            cur.execute(
                "select role, content, created_at from messages where conversation_id=%s order by created_at asc",
                (conv_id,),
            )
            rows = cur.fetchall()
            return [
                {"role": r[0], "content": r[1], "created_at": r[2].isoformat()}
                for r in rows
            ]


def add_message(conv_id: int, role: str, content: str) -> None:
    with psycopg.connect(_conninfo()) as conn:
        with conn.cursor() as cur:
            cur.execute(
                "insert into messages (conversation_id, role, content) values (%s, %s, %s)",
                (conv_id, role, content),
            )
            cur.execute(
                "update conversations set updated_at=now() where id=%s",
                (conv_id,),
            )
        conn.commit()


def update_conversation_title(conv_id: int, title: str) -> None:
    with psycopg.connect(_conninfo()) as conn:
        with conn.cursor() as cur:
            cur.execute(
                "update conversations set title=%s, updated_at=now() where id=%s",
                (title, conv_id),
            )
        conn.commit()


def list_categories() -> List[str]:
    with psycopg.connect(_conninfo()) as conn:
        with conn.cursor() as cur:
            cur.execute("select name from categories order by name asc")
            rows = cur.fetchall()
            return [r[0] for r in rows]


def add_category(name: str) -> Tuple[int, bool]:
    with psycopg.connect(_conninfo()) as conn:
        with conn.cursor() as cur:
            # try insert; if exists, do nothing and fetch existing id
            cur.execute(
                "insert into categories(name) values(%s) on conflict(name) do nothing returning id",
                (name,),
            )
            row = cur.fetchone()
            if row is not None:
                cid = row[0]
                created = True
            else:
                cur.execute("select id from categories where name=%s", (name,))
                cid = cur.fetchone()[0]
                created = False
        conn.commit()
    return cid, created

