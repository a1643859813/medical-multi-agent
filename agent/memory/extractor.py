from __future__ import annotations
from .contracts import *
class CandidateExtractor:
    def extract(self,text: str):
        if not isinstance(text,str): return []
        explicit=any(x in text for x in ("\u8bf7\u8bb0\u4f4f","\u4ee5\u540e\u8bb0\u4f4f","\u5e2e\u6211\u4fdd\u5b58","\u8bb0\u4e00\u4e0b","\u4ee5\u540e\u56de\u7b54\u65f6\u8003\u8651"))
        if not explicit: return []
        out=[]
        if "\u504f\u597d" in text or "\u7b80\u6d01" in text:
            out.append(MemoryCandidate(MemoryType.PROFILE,"response_preference",text,SourceType.USER_PREFERENCE,Sensitivity.LOW,0.5))
        if any(x in text for x in ("\u533b\u751f\u786e\u8bca","\u533b\u751f\u8bca\u65ad","\u957f\u671f\u670d\u7528","\u8fc7\u654f","\u8fc7\u654f\u53f2")):
            out.append(MemoryCandidate(MemoryType.HEALTH_CONTEXT,"user_reported_health",text,SourceType.USER_REPORTED,Sensitivity.HIGH,0.8))
        if any(x in text for x in ("\u76ee\u6807","\u51cf\u91cd","\u51cf\u76d0","\u6539\u5584\u7761\u7720")):
            out.append(MemoryCandidate(MemoryType.GOAL,"health_goal",text,SourceType.USER_GOAL,Sensitivity.MEDIUM,0.7))
        return out
