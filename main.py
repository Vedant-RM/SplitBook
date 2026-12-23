import sqlite3
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, field_validator

import database


@asynccontextmanager
async def lifespan(app: FastAPI):
    database.init_db()
    yield


app = FastAPI(lifespan=lifespan)


# Pydantic validates incoming JSON payloads (types and constraints) before the route runs
class GroupCreate(BaseModel):
    name: str

    @field_validator("name")
    @classmethod
    def name_must_not_be_empty(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("name must not be empty")
        return cleaned


@app.post("/groups", status_code=201)
def create_group(group: GroupCreate):
    conn = database.get_connection()
    try:
        # Parameterized queries (?) separate SQL code from user input to prevent SQL injection
        cursor = conn.execute(
            "INSERT INTO groups (name) VALUES (?)",
            (group.name,),
        )
        conn.commit()
        new_id = cursor.lastrowid
    finally:
        conn.close()
    return {"id": new_id, "name": group.name}


@app.get("/groups")
def list_groups():
    conn = database.get_connection()
    try:
        rows = conn.execute("SELECT id, name, created_at FROM groups").fetchall()
    finally:
        conn.close()
    return [dict(row) for row in rows]


class MemberCreate(BaseModel):
    name: str

    @field_validator("name")
    @classmethod
    def name_must_not_be_empty(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("name must not be empty")
        return cleaned


@app.post("/groups/{group_id}/members", status_code=201)
def add_member(group_id: int, member: MemberCreate):
    conn = database.get_connection()
    try:
        group = conn.execute(
            "SELECT id FROM groups WHERE id = ?",
            (group_id,),
        ).fetchone()
        if group is None:
            raise HTTPException(status_code=404, detail="Group not found")

        try:
            cursor = conn.execute(
                "INSERT INTO members (group_id, name) VALUES (?, ?)",
                (group_id, member.name),
            )
            conn.commit()
        except sqlite3.IntegrityError:
            raise HTTPException(
                status_code=409,
                detail="Member already exists in this group",
            )
        new_id = cursor.lastrowid
    finally:
        conn.close()
    return {"id": new_id, "group_id": group_id, "name": member.name}


@app.get("/groups/{group_id}/members")
def list_members(group_id: int):
    conn = database.get_connection()
    try:
        group = conn.execute(
            "SELECT id FROM groups WHERE id = ?",
            (group_id,),
        ).fetchone()
        if group is None:
            raise HTTPException(status_code=404, detail="Group not found")

        rows = conn.execute(
            "SELECT id, group_id, name FROM members WHERE group_id = ?",
            (group_id,),
        ).fetchall()
    finally:
        conn.close()
    return [dict(row) for row in rows]
