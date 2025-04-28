# Copyright 2024 Tencent Inc.  All rights reserved.
#
# ==============================================================================

from typing import Dict, List, Optional, Any, Literal
from datetime import datetime
import uuid
import logging
from pydantic import BaseModel, Field, validator

logger = logging.getLogger(__name__)


class NodeInfo(BaseModel):
    """Physical compute node information"""

    node_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    hostname: str
    host_address: str
    cluster_name: str = Field(default="default_cluster")
    group_name: str
    group_role: str
    node_rank: int  # Changed from node_idx to node_rank
    device: Optional[str]  # Changed from gpus to device, can be string or list
    device_count: int  # Changed from gpu_count to device_count
    last_heartbeat: datetime = Field(default_factory=datetime.now)
    is_online: bool = True
    nccl_id: Optional[str] = None
    job_id: Optional[str] = None
    start_time: Optional[str] = None

    class Config:
        validate_assignment = True
        arbitrary_types_allowed = True
        json_encoders = {datetime: lambda v: v.isoformat()}

    @validator("device")
    def validate_device(cls, v, values):
        """Validate device information"""
        # If it's a string, return directly
        if isinstance(v, str):
            return v

        # If it's a device list, check if local_rank is unique
        local_ranks = [g.local_rank for g in v]
        if len(local_ranks) != len(set(local_ranks)):
            raise ValueError("Device local_rank must be unique")
        return v

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary"""
        return {
            "node_id": self.node_id,
            "hostname": self.hostname,
            "host_address": self.host_address,
            "cluster_name": self.cluster_name,
            "group_name": self.group_name,
            "group_role": self.group_role,
            "node_rank": self.node_rank,
            "device_count": self.device_count,
            "is_online": self.is_online,
            "last_heartbeat": self.last_heartbeat.isoformat(),
            "device": self.device,
            "nccl_id": self.nccl_id,
            "job_id": self.job_id,
            "start_time": self.start_time,
        }


class CommGroupPair(BaseModel):
    """Communication group pair (prefill-decode)"""

    prefill_group: str
    decode_group: str
    nccl_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    created_at: datetime = Field(default_factory=datetime.now)
    last_active: datetime = Field(default_factory=lambda: datetime.now())

    class Config:
        json_encoders = {datetime: lambda v: v.isoformat()}


class GroupInfo(BaseModel):
    """Group information (prefill/decode group)"""

    group_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    group_name: str
    group_role: Literal["prefill", "decode"]
    cluster_name: str
    nodes: Dict[str, NodeInfo] = Field(default_factory=dict)  # node_id -> NodeInfo
    created_at: datetime = Field(default_factory=datetime.now)
    last_updated: datetime = Field(default_factory=lambda: datetime.now())
    is_ready: bool = False
    world_size: Optional[int] = (
        None  # Total process count, calculated from node count and devices per node
    )

    class Config:
        validate_assignment = True
        arbitrary_types_allowed = True
        json_encoders = {datetime: lambda v: v.isoformat()}

    def update_ready_state(self) -> bool:
        """Update group ready state"""
        # Check if there are online nodes
        online_nodes = [n for n in self.nodes.values() if n.is_online]

        if not online_nodes:
            self.is_ready = False
            return False

        # Calculate world_size
        device_count = sum(len(node.device) for node in online_nodes)
        self.world_size = device_count

        # Group is ready
        self.is_ready = True
        self.last_updated = datetime.now()

        return True

    def add_node(self, node: NodeInfo) -> bool:
        """Add or update node"""
        if node.group_name != self.group_name:
            return False

        self.nodes[node.node_id] = node
        self.last_updated = datetime.now()
        return True

    def get_node_by_rank(self, node_rank: int) -> Optional[NodeInfo]:
        """Get node by node rank"""
        for node in self.nodes.values():
            if node.node_rank == node_rank:
                return node
        return None


class ClusterInfo(BaseModel):
    """Cluster information"""

    cluster_name: str
    prefill_groups: Dict[str, GroupInfo] = Field(
        default_factory=dict
    )  # group_name -> GroupInfo
    decode_groups: Dict[str, GroupInfo] = Field(
        default_factory=dict
    )  # group_name -> GroupInfo
    comm_groups: Dict[str, CommGroupPair] = Field(
        default_factory=dict
    )  # comm_key -> CommGroupPair
    created_at: datetime = Field(default_factory=datetime.now)
    last_updated: datetime = Field(default_factory=lambda: datetime.now())
    is_active: bool = True
    inactive_group_timeout: int = (
        300  # Default 5 minute timeout for detecting inactive groups
    )

    class Config:
        validate_assignment = True
        arbitrary_types_allowed = True
        json_encoders = {datetime: lambda v: v.isoformat()}

    def get_group(self, group_name: str, group_role: str) -> Optional[GroupInfo]:
        """Get specified group"""
        if group_role == "prefill":
            return self.prefill_groups.get(group_name)
        elif group_role == "decode":
            return self.decode_groups.get(group_name)
        return None

    def add_group(self, group: GroupInfo) -> bool:
        """Add group to cluster"""
        if group.group_role == "prefill":
            self.prefill_groups[group.group_name] = group

            # Create communication pairs for each new prefill group and existing decode group
            for decode_group_name, _ in self.decode_groups.items():
                comm_key = f"{group.group_name}_{decode_group_name}"
                if comm_key not in self.comm_groups:
                    self.comm_groups[comm_key] = CommGroupPair(
                        prefill_group=group.group_name,
                        decode_group=decode_group_name,
                        nccl_id="",  # Initially set to empty string
                    )

        elif group.group_role == "decode":
            self.decode_groups[group.group_name] = group

            # Create communication pairs for each existing prefill group and new decode group
            for prefill_group_name, _ in self.prefill_groups.items():
                comm_key = f"{prefill_group_name}_{group.group_name}"
                if comm_key not in self.comm_groups:
                    self.comm_groups[comm_key] = CommGroupPair(
                        prefill_group=prefill_group_name,
                        decode_group=group.group_name,
                        nccl_id="",  # Initially set to empty string
                    )

        else:
            return False

        self.last_updated = datetime.now()
        return True

    def update_group_ready_state(self, group_name: str, group_role: str) -> bool:
        """Update ready state of specific group"""
        group = self.get_group(group_name, group_role)
        if not group:
            return False

        ready_state = group.update_ready_state()

        # If the group becomes ready, update the last active time of all related communication groups
        if ready_state:
            self._update_comm_group_activity(group_name, group_role)

        return ready_state

    def _update_comm_group_activity(self, group_name: str, group_role: str) -> None:
        """Update communication group last active time"""
        now = datetime.now()

        if group_role == "prefill":
            # Update all communication groups related to this prefill group
            for _, comm_group in self.comm_groups.items():
                if comm_group.prefill_group == group_name:
                    comm_group.last_active = now
        elif group_role == "decode":
            # Update all communication groups related to this decode group
            for _, comm_group in self.comm_groups.items():
                if comm_group.decode_group == group_name:
                    comm_group.last_active = now

    def check_nodes_heartbeat(self, timeout_seconds: int) -> List[str]:
        """Check all node heartbeats, return list of timed-out node IDs"""
        now = datetime.now()
        timeout_nodes = []

        # Check prefill nodes
        for group in self.prefill_groups.values():
            for node_id, node in group.nodes.items():
                if (
                    node.is_online
                    and (now - node.last_heartbeat).total_seconds() > timeout_seconds
                ):
                    node.is_online = False
                    timeout_nodes.append(node_id)
                    group.last_updated = now

        # Check decode nodes
        for group in self.decode_groups.values():
            for node_id, node in group.nodes.items():
                if (
                    node.is_online
                    and (now - node.last_heartbeat).total_seconds() > timeout_seconds
                ):
                    node.is_online = False
                    timeout_nodes.append(node_id)
                    group.last_updated = now

        if timeout_nodes:
            self.last_updated = now

        return timeout_nodes

    def clean_inactive_comm_groups(self) -> List[str]:
        """Clean communication group pairs that have been inactive for a long time"""
        now = datetime.now()
        inactive_keys = []

        # Check activity status of all communication group pairs
        for comm_key, comm_group in list(self.comm_groups.items()):
            # Get prefill and decode groups
            prefill_group = self.prefill_groups.get(comm_group.prefill_group)
            decode_group = self.decode_groups.get(comm_group.decode_group)

            # Check if groups exist and are active
            prefill_active = prefill_group and prefill_group.is_ready
            decode_active = decode_group and decode_group.is_ready

            # If at least one of the two groups doesn't exist or is inactive, and the communication group has timed out
            if (not prefill_active or not decode_active) and (
                now - comm_group.last_active
            ).total_seconds() > self.inactive_group_timeout:
                del self.comm_groups[comm_key]
                inactive_keys.append(comm_key)
                logger.info(f"Deleted inactive communication group pair: {comm_key}")

        if inactive_keys:
            self.last_updated = now

        return inactive_keys

    def get_comm_groups(self) -> Dict[str, str]:
        """Get NCCL IDs for all communication group pairs"""
        return {k: v.nccl_id for k, v in self.comm_groups.items()}
