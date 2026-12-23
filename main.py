from contextlib import asynccontextmanager

from fastapi import FastAPI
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
