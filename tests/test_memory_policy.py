import unittest
from agent.memory import *
class T(unittest.TestCase):
 def test_opt_in_and_forbidden_source(self):
  s=SQLiteMemoryStore(); svc=MemoryService(store=s); c=MemoryCandidate(MemoryType.HEALTH_CONTEXT,"x","????",SourceType.USER_REPORTED); self.assertEqual(svc.manager.write_candidate("u",c)[1],"memory_disabled"); s.update_consent("u",memory_enabled=True,allow_health_context=True); self.assertEqual(svc.manager.write_candidate("u",c)[1],"ok"); s.update_consent("u",memory_enabled=False); self.assertEqual(svc.manager.write_candidate("u",MemoryCandidate(MemoryType.HEALTH_CONTEXT,"x","??",SourceType.USER_REPORTED))[1],"memory_disabled")
 def test_inferred_forbidden(self):
  s=SQLiteMemoryStore(); s.update_consent("u",memory_enabled=True,allow_profile=True); c=MemoryCandidate(MemoryType.PROFILE,"x","??",SourceType("user_preference")); self.assertEqual(MemoryService(store=s).manager.write_candidate("u",c)[1],"ok")


