"""
Step 10: Human-in-the-Loop (HITL) Approval & Undo REST APIs.

Endpoints:
- GET  /api/v1/approvals/pending             -> List pending Tier 3 requests
- GET  /api/v1/approvals/{request_id}        -> Inspect approval / undo status
- POST /api/v1/approvals/{request_id}/approve -> Staff/HOD approves Tier 3 (opens 10-min undo window)
- POST /api/v1/approvals/{request_id}/reject  -> Staff/HOD rejects Tier 3
- POST /api/v1/approvals/{request_id}/undo    -> Requester or Staff undoes Tier 2 (5m) or Tier 3 (10m)
"""

from __future__ import annotations

import json
from typing import Any, Optional

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel

if __package__ and __package__.startswith("campusops."):
    from campusops.dependencies.auth import get_current_user
    from campusops.models.identity import AccessLevel
    from campusops.services.hitl import ApprovalNotFoundError, approval_gate
else:
    try:
        from dependencies.auth import get_current_user
        from models.identity import AccessLevel
        from services.hitl import ApprovalNotFoundError, approval_gate
    except ImportError:
        from campusops.dependencies.auth import get_current_user
        from campusops.models.identity import AccessLevel
        from campusops.services.hitl import ApprovalNotFoundError, approval_gate

router = APIRouter(prefix="/api/v1/approvals", tags=["HITL Approvals"])


class RejectPayload(BaseModel):
    reason: str = "Rejected by approver"


def _serialize_request(row: Any) -> dict[str, Any]:
    return {
        "request_id": row.id,
        "session_id": row.session_id,
        "user_id": row.user_id,
        "action_type": row.action_type,
        "action_params": json.loads(row.action_params_json),
        "risk_tier": row.risk_tier,
        "status": row.status,
        "approver_id": row.approver_id,
        "rejection_reason": row.rejection_reason,
        "result": json.loads(row.result_json) if row.result_json else None,
        "undo_expires_at": row.undo_expires_at,
        "created_at": row.created_at,
        "approved_at": row.approved_at,
        "undone_at": row.undone_at,
        "expires_at": row.expires_at,
    }


def _require_approver_role(current_user: dict[str, Any]) -> None:
    if int(current_user.get("level", 3)) > AccessLevel.LEVEL_2_STAFF.value:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Forbidden: Only Staff or HOD/Exec (Level 1-2) can approve or reject Tier 3 requests.",
        )


@router.get("/pending")
def list_pending_approvals(current_user: dict = Depends(get_current_user)) -> dict[str, Any]:
    user_level = int(current_user.get("level", 3))
    user_id = None if user_level <= AccessLevel.LEVEL_2_STAFF.value else current_user["user_id"]
    rows = approval_gate.list_pending(user_id=user_id)
    return {"pending": [_serialize_request(r) for r in rows]}


@router.get("/{request_id}")
def get_approval_status(
    request_id: str,
    current_user: dict = Depends(get_current_user),
) -> dict[str, Any]:
    row = approval_gate.get_request(request_id)
    if row is None:
        raise ApprovalNotFoundError(request_id)
    user_level = int(current_user.get("level", 3))
    if user_level > AccessLevel.LEVEL_2_STAFF.value and row.user_id != current_user["user_id"]:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Forbidden")
    return _serialize_request(row)


@router.post("/{request_id}/approve")
async def approve_request_endpoint(
    request_id: str,
    current_user: dict = Depends(get_current_user),
) -> dict[str, Any]:
    _require_approver_role(current_user)
    decision = await approval_gate.approve(
        request_id,
        approver_id=current_user["user_id"],
    )
    return {
        "status": decision.status,
        "request_id": decision.request_id,
        "risk_tier": decision.risk_tier,
        "result": decision.result,
        "undo_expires_at": decision.undo_expires_at,
        "message": decision.message,
    }


@router.post("/{request_id}/reject")
async def reject_request_endpoint(
    request_id: str,
    body: Optional[RejectPayload] = None,
    current_user: dict = Depends(get_current_user),
) -> dict[str, Any]:
    _require_approver_role(current_user)
    reason = body.reason if body else "Rejected by approver"
    decision = await approval_gate.reject(
        request_id,
        approver_id=current_user["user_id"],
        reason=reason,
    )
    return {
        "status": decision.status,
        "request_id": decision.request_id,
        "risk_tier": decision.risk_tier,
        "message": decision.message,
    }


@router.post("/{request_id}/undo")
async def undo_request_endpoint(
    request_id: str,
    current_user: dict = Depends(get_current_user),
) -> dict[str, Any]:
    user_level = int(current_user.get("level", 3))
    decision = await approval_gate.undo(
        request_id,
        actor_id=current_user["user_id"],
        allow_admin=(user_level <= AccessLevel.LEVEL_2_STAFF.value),
    )
    return {
        "status": decision.status,
        "request_id": decision.request_id,
        "risk_tier": decision.risk_tier,
        "result": decision.result,
        "message": decision.message,
    }
