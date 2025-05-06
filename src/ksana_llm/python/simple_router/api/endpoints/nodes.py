# Copyright 2024 Tencent Inc.  All rights reserved.
#
# ==============================================================================

"""API endpoints for node management in the KsanaLLM Router service.

This module contains the API endpoints for registering, updating and
monitoring compute nodes in the router service.
"""

import logging
from datetime import datetime
from typing import Dict, List, Optional

from fastapi import APIRouter, HTTPException, Path
from pydantic import BaseModel

from config import settings
from db import db
from models import NodeInfo

# Configure logging
logger = logging.getLogger("comm_coordinator")


# Request and response models
class DeviceInfoRequest(BaseModel):
    """Device information request.

    Attributes:
        local_rank: Local rank of the device.
        device_id: Device ID.
        memory_mb: Memory size in MB (optional).
        model: Device model name (optional).
    """

    local_rank: int
    device_id: int
    memory_mb: Optional[int] = None
    model: Optional[str] = None


class RegisterNodeRequest(BaseModel):
    """Register node request model.

    Attributes:
        host_address: Host address of the node.
        cluster_name: Name of the cluster (optional).
        group_name: Name of the group.
        group_role: Role of the group ("prefill" or "decode").
        node_rank: Rank of the node within the group.
        hostname: Hostname (optional).
        device: Device information (optional).
        device_count: Number of devices (optional).
        job_id: Job ID (optional).
        start_time: Start time (optional).
        comm_id: Communication ID (optional).
    """

    host_address: str
    cluster_name: Optional[str] = None
    group_name: str
    group_role: str  # "prefill" or "decode"
    node_rank: int
    hostname: Optional[str] = None
    device: Optional[str] = None  # Can be a string like "A10"
    device_count: Optional[int] = None
    job_id: Optional[str] = None
    start_time: Optional[str] = None
    comm_id: Optional[str] = None


class NodeResponse(BaseModel):
    """Node information response model.

    Attributes:
        node_id: ID of the node.
        hostname: Hostname.
        host_address: Host address.
        cluster_name: Name of the cluster.
        group_name: Name of the group.
        group_role: Role of the group.
        node_rank: Rank of the node within the group.
        device_count: Number of devices.
        is_online: Whether the node is online.
        last_heartbeat: Time of the last heartbeat.
    """

    node_id: str
    hostname: str
    host_address: str
    cluster_name: str
    group_name: str
    group_role: str
    node_rank: int
    device_count: int
    is_online: bool
    last_heartbeat: datetime


class SimpleNodeResponse(BaseModel):
    """Simplified node response model.

    Attributes:
        node_id: ID of the node.
        is_online: Whether the node is online.
        last_heartbeat: Time of the last heartbeat.
    """

    node_id: str
    is_online: bool
    last_heartbeat: datetime


class RankAssignment(BaseModel):
    """Rank assignment model.

    Attributes:
        local_rank: Local rank.
        global_rank: Global rank.
    """

    local_rank: int
    global_rank: int


class RankAssignmentData(BaseModel):
    """Complete rank assignment data model.

    Attributes:
        assignments: List of rank assignments.
        world_size: Size of the world (optional).
    """

    assignments: List[RankAssignment]
    world_size: Optional[int] = None


class HeartbeatRequest(BaseModel):
    """Heartbeat request model.

    Attributes:
        node_id: ID of the node.
    """

    node_id: str


class HeartbeatResponse(BaseModel):
    """Heartbeat response model.

    Attributes:
        node_id: ID of the node.
        node_name: Name of the node.
        is_online: Whether the node is online.
        group_ready: Whether the group is ready.
        node_role: Role of the node.
        timestamp: Current timestamp.
        prefill_groups: Information about prefill groups.
        decode_groups: Information about decode groups.
        comm_groups: Information about communication groups.
    """

    node_id: str
    node_name: str
    is_online: bool
    group_ready: bool
    node_role: str
    timestamp: datetime = datetime.now()
    prefill_groups: Dict[str, Dict[str, str]] = {}
    decode_groups: Dict[str, Dict[str, str]] = {}
    comm_groups: Dict[str, str] = {}


class RankAssignmentResponse(BaseModel):
    """Rank assignment response model.

    Attributes:
        node_id: ID of the node.
        assignments: List of rank assignments.
        world_size: Size of the world (optional).
    """

    node_id: str
    assignments: List[RankAssignment]
    world_size: Optional[int] = None


class RegisterCommIDRequest(BaseModel):
    """Register Communication ID request model.

    Attributes:
        node_id: ID of the node.
        comm_key: Communication key.
        comm_id: Communication ID.
    """

    node_id: str
    comm_key: str
    comm_id: str


# Create router
router = APIRouter()


@router.post("/", response_model=SimpleNodeResponse, status_code=201)
async def register_node(request: RegisterNodeRequest):
    """Register a new node in the system.

    Args:
        request: The node registration request.

    Returns:
        Information about the registered node.

    Raises:
        HTTPException: If registration fails.
    """
    try:
        # Validate group role
        if request.group_role not in ["prefill", "decode"]:
            raise HTTPException(
                status_code=400, detail="Group role must be 'prefill' or 'decode'"
            )

        # Handle hostname - if not provided, use IP address
        hostname = request.hostname or request.host_address.replace(".", "-")

        # Create node - removed comm_id related content
        cluster_name = (
            request.cluster_name if request.cluster_name else settings.cluster_name
        )

        node = NodeInfo(
            hostname=hostname,
            host_address=request.host_address,
            cluster_name=cluster_name,
            group_name=request.group_name,
            group_role=request.group_role,
            node_rank=request.node_rank,
            device=request.device,
            device_count=request.device_count,
            job_id=request.job_id,
            start_time=request.start_time,
            last_heartbeat=datetime.now(),
            is_online=True,
        )

        # Register node
        node_id = db.register_node(node)

        # Get registered node
        registered_node = db.get_node(node_id)
        if not registered_node:
            raise HTTPException(status_code=500, detail="Node registration failed")

        # Return simplified response
        return SimpleNodeResponse(
            node_id=registered_node.node_id,
            is_online=registered_node.is_online,
            last_heartbeat=registered_node.last_heartbeat,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Node registration failed: {str(e)}")
        raise HTTPException(
            status_code=500, detail=f"Node registration failed: {str(e)}"
        )


@router.post("/heartbeat", response_model=HeartbeatResponse)
async def node_heartbeat(request: HeartbeatRequest):
    """Update node heartbeat and get cluster information.

    Args:
        request: The heartbeat request.

    Returns:
        Updated information about the node and the cluster.

    Raises:
        HTTPException: If the node does not exist or heartbeat update fails.
    """
    try:
        # Update heartbeat
        success = db.update_heartbeat(request.node_id)
        if not success:
            raise HTTPException(status_code=404, detail="Node does not exist")

        # Get node
        node = db.get_node(request.node_id)
        if not node:
            raise HTTPException(status_code=404, detail="Node does not exist")

        # Get fresh heartbeat response data
        heartbeat_response = db.get_heartbeat_info(request.node_id)
        if not heartbeat_response:
            raise HTTPException(
                status_code=500, detail="Failed to get heartbeat response"
            )

        return heartbeat_response
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to process node heartbeat: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")


@router.get("/{node_id}", response_model=NodeResponse)
async def get_node(node_id: str = Path(..., description="Node ID")):
    """Get information about a specific node.

    Args:
        node_id: The ID of the node.

    Returns:
        Detailed information about the node.

    Raises:
        HTTPException: If the node does not exist.
    """
    node = db.get_node(node_id)
    if not node:
        raise HTTPException(status_code=404, detail=f"Node '{node_id}' does not exist")

    return NodeResponse(
        node_id=node.node_id,
        hostname=node.hostname,
        host_address=node.host_address,
        cluster_name=node.cluster_name,
        group_name=node.group_name,
        group_role=node.group_role,
        node_rank=node.node_rank,
        device_count=node.device_count,
        is_online=node.is_online,
        last_heartbeat=node.last_heartbeat,
    )


@router.post("/registerCommId", status_code=200)
async def register_comm_id(request: RegisterCommIDRequest):
    """Register Communication ID for a communication group.

    This endpoint is used to update the Communication ID of an existing communication group,
    typically called by the rank 0 of a prefill node.

    Args:
        request: The Communication ID registration request.

    Returns:
        A status message and the registered Communication ID.

    Raises:
        HTTPException: If registration fails or the node is not authorized.
    """
    if not request.node_id:
        raise HTTPException(status_code=400, detail="Node ID cannot be empty")

    node_info = db.get_node(request.node_id)
    if not node_info:
        raise HTTPException(
            status_code=404, detail=f"Node '{request.node_id}' does not exist"
        )

    if node_info.group_role != "prefill":
        raise HTTPException(
            status_code=403, detail="Only prefill nodes can register Communication ID"
        )

    if node_info.node_rank != 0:
        raise HTTPException(
            status_code=403, detail="Only rank 0 of prefill nodes can register Communication ID"
        )

    if not request.comm_id:
        raise HTTPException(status_code=400, detail="Communication ID cannot be empty")

    try:
        success = db.register_comm_id(request.comm_key, request.comm_id)
        if not success:
            raise HTTPException(
                status_code=404,
                detail=f"Communication group '{request.comm_key}' does not exist",
            )

        # Return response in specified format
        return {"status": "OK", "comm_id": request.comm_id}
    except Exception as e:
        logger.error(f"Failed to register Communication ID: {str(e)}")
        raise HTTPException(
            status_code=500, detail=f"Failed to register Communication ID: {str(e)}"
        )
