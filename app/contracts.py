
import json
import os
from typing import Annotated, Literal
from fastapi import Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, ConfigDict, Field


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class Identity(Strict):
    tenant_id: str
    user_id: str
    role: Literal["user", "operator"]


bearer = HTTPBearer(auto_error=False)


def identity(auth: HTTPAuthorizationCredentials | None = Depends(bearer)):
    tokens = json.loads(os.environ["AUTH_TOKENS"])
    row = tokens.get(auth.credentials) if auth else None

    if not row:
        raise HTTPException(401, "invalid bearer token")

    return Identity(**row)


User = Annotated[Identity, Depends(identity)]
Short = Annotated[str, Field(min_length=1, max_length=200)]
Content = Annotated[str, Field(min_length=1, max_length=1800)]
Service = Literal["upload", "auth", "search"]


class Empty(Strict):
    pass


class Query(Strict):
    query: Short


class StatusArgs(Strict):
    service_id: Service


class TicketArgs(Strict):
    ticket_id: Annotated[str, Field(pattern=r"^T[0-9a-fA-F-]{1,36}$")]


class Draft(Strict):
    service_id: Service
    subject: Short
    description: Content
    priority: Literal["P1", "P2", "P3"]


class Ticket(Draft, TicketArgs):
    user_id: str
    tenant_id: str
    status: str


class Status(StatusArgs):
    region: str
    status: str
    incident_id: str | None
    description: str


class Account(Strict):
    tenant_id: str
    name: str
    plan: str
    region: str
    storage_used_gib: int
    storage_limit_gib: int


class Confirm(Strict):
    digest: str
    idempotency_key: Short


class Proposal(Strict):
    proposal_id: str
    digest: str
    content: Draft


class Message(Strict):
    text: Content
    idempotency_key: Short


class Fact(Strict):
    text: Content
