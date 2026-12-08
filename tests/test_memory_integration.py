import unittest
from agent.memory import *
class T(unittest.TestCase):
 def test_explicit_extractor_only(self):
  svc=MemoryService(); self.assertEqual(svc.process_write_intent("u","random symptom")["candidate_count"],0); svc.update_consent("u",memory_enabled=True,allow_profile=True); self.assertGreaterEqual(svc.process_write_intent("u","\u8bf7\u8bb0\u4f4f\u504f\u597d\u7b80\u6d01")["candidate_count"],1)
