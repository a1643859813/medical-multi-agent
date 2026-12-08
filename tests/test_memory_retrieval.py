import unittest
from agent.memory import *
class T(unittest.TestCase):
 def test_view_and_context_budget(self):
  svc=MemoryService(); svc.update_consent("u",memory_enabled=True,allow_profile=True,allow_goals=True); svc.manager.write_candidate("u",MemoryCandidate(MemoryType.PROFILE,"p","????",SourceType.USER_PREFERENCE)); svc.manager.write_candidate("u",MemoryCandidate(MemoryType.GOAL,"g","????",SourceType.USER_GOAL)); self.assertEqual(len(svc.retrieve_for_agent("u","medical_research")),0); self.assertLessEqual(len(svc.build_context("u","health_consultation")),1200)
