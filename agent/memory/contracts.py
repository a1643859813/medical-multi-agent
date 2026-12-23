from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional
from datetime import datetime

class MemoryType(str, Enum): PROFILE="profile"; HEALTH_CONTEXT="health_context"; GOAL="goal"; EPISODIC="episodic"; CONVERSATION_SUMMARY="conversation_summary"
class MemoryStatus(str, Enum): ACTIVE="active"; PENDING="pending"; SUPERSEDED="superseded"; DELETED="deleted"; EXPIRED="expired"; COMPLETED="completed"; ABANDONED="abandoned"
class SourceType(str, Enum): USER_REPORTED="user_reported"; USER_PREFERENCE="user_preference"; USER_GOAL="user_goal"; USER_CONFIRMED_EPISODE="user_confirmed_episode"
class Sensitivity(str, Enum): LOW="low"; MEDIUM="medium"; HIGH="high"
class RequestedAction(str, Enum): CREATE="create"; UPDATE="update"; DELETE="delete"; FORGET_ALL="forget_all"; DISABLE_TYPE="disable_type"
@dataclass(frozen=True)
class MemoryRecord:
    memory_id:str; user_id:str; memory_type:MemoryType; key:str; value:str; status:MemoryStatus; source_type:SourceType; sensitivity:Sensitivity=Sensitivity.MEDIUM; importance:float=0.5; created_at:str=""; updated_at:str=""; expires_at:Optional[str]=None; supersedes_id:Optional[str]=None; confirmed:bool=False; version:int=1; subject_id:str="self"
@dataclass(frozen=True)
class MemoryCandidate:
    memory_type:MemoryType; key:str; value:str; source_type:SourceType; sensitivity:Sensitivity=Sensitivity.MEDIUM; importance:float=0.5; requested_action:RequestedAction=RequestedAction.CREATE; expires_at:Optional[str]=None; subject_id:str="self"
@dataclass(frozen=True)
class ConsentProfile:
    # Default is opt-in: a user who has never granted consent is NOT
    # authorized to have memories written or read. Enabling memory (or an
    # individual type) is an explicit, user-initiated action.
    user_id:str; memory_enabled:bool=False; allow_profile:bool=False; allow_health_context:bool=False; allow_goals:bool=False; allow_episodes:bool=False
@dataclass(frozen=True)
class MemoryContext:
    text:str; memory_count:int; memory_types:tuple[str,...]=(); available:bool=True
@dataclass(frozen=True)
class MemoryView:
    agent_name:str; allowed_types:tuple[MemoryType,...]
