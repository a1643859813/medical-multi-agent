import unittest
from agent.memory import *
class T(unittest.TestCase):
 def setUp(self): self.s=SQLiteMemoryStore(); self.s.update_consent("u",memory_enabled=True,allow_profile=True,allow_health_context=True,allow_goals=True,allow_episodes=True)
 def c(self,v="a",k="k",t=MemoryType.PROFILE): return MemoryCandidate(t,k,v,SourceType.USER_PREFERENCE)
 def test_create_isolated(self): self.s.create("u",self.c()); self.assertEqual(len(self.s.list_memories("u")),1); self.assertEqual(self.s.list_memories("x"),[])
 def test_upsert_supersedes_and_dedups(self): a=self.s.upsert("u",self.c("a")); self.assertEqual(self.s.upsert("u",self.c("a")).memory_id,a.memory_id); b=self.s.upsert("u",self.c("b")); self.assertEqual(self.s.get("u",a.memory_id).status,MemoryStatus.SUPERSEDED); self.assertEqual(self.s.list_memories("u")[0].memory_id,b.memory_id)
 def test_delete_all(self): self.s.create("u",self.c()); self.assertEqual(self.s.delete_all("u"),1); self.assertEqual(self.s.list_memories("u"),[])
