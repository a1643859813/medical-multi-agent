import os
import tempfile
import unittest
from agent.memory import *
from agent.model_client import MockModelClient, ModelReply
from agent.schemas import RouteResult, RouteType, SkillRequest
from agent.skills.medical_qa import MedicalQASkill
from agent.skills.tool_assisted_qa import ToolAssistedMedicalQASkill
from agent.tooling.contracts import ToolLoopLimits
from agent.tooling.executor import ControlledToolExecutor
from agent.tooling.registry import ToolRegistry
from agent.tooling.rag_tools import RetrieveGeneralEvidenceTool

def req(ctx=None):
    return SkillRequest("什么是高血压", "u", "s", RouteResult(RouteType.MEDICAL_QA, .9, "general_medical_knowledge"), memory_context=ctx)

class StageFRuntimeTests(unittest.TestCase):
    def test_file_sqlite_survives_reopen(self):
        old=os.getcwd()
        with tempfile.TemporaryDirectory() as d:
            os.chdir(d)
            try:
                a=SQLiteMemoryStore("memory/long_term.db")
                a.upsert("u", MemoryCandidate(MemoryType.PROFILE,"preference","简洁",SourceType.USER_PREFERENCE)); a.close()
                b=SQLiteMemoryStore("memory/long_term.db")
                self.assertEqual(b.list_memories("u")[0].value,"简洁"); b.close()
            finally: os.chdir(old)
    def test_memory_path_rejects_parent_escape(self):
        with self.assertRaises(ValueError): SQLiteMemoryStore("../escape.db")
    def test_memory_context_enters_medical_messages(self):
        c=MockModelClient(ModelReply("ok")); MedicalQASkill(c).run(req("- profile: 用户偏好简洁"))
        self.assertTrue(any("历史自述" in m["content"] and "用户偏好简洁" in m["content"] for m in c.requests[0].messages))
    def test_memory_context_enters_tool_assisted_messages(self):
        c=MockModelClient(ModelReply("ok")); r=ToolRegistry(); r.register(RetrieveGeneralEvidenceTool(None)); e=ControlledToolExecutor(c,r,ToolLoopLimits())
        ToolAssistedMedicalQASkill(c,e).run(req("- health_context: 用户明确自述"))
        self.assertTrue(any("历史自述" in m["content"] and "用户明确自述" in m["content"] for m in c.requests[0].messages))
    def test_health_switch_blocks_write_and_read(self):
        s=MemoryService(config={"enable_health_context":False})
        self.assertEqual(s.process_write_intent("u","请记住医生确诊高血压")["candidate_count"],0)
        self.assertEqual(s.build_context("u","health_consultation","高血压"),"")
    def test_episodic_switch_blocks_write_and_read(self):
        s=MemoryService(config={"enable_episodic":False})
        c=MemoryCandidate(MemoryType.EPISODIC,"episode","用户确认经历",SourceType.USER_CONFIRMED_EPISODE)
        self.assertEqual(s.manager.write_candidate("u",c)[1],"memory_type_disabled_by_harness")
        self.assertEqual(s.build_context("u","symptom_risk","经历"),"")
    def test_default_consent_is_disabled_until_opt_in(self):
        s=MemoryService(); self.assertFalse(s.get_consent("new").memory_enabled); s.disable_memory("u")
        self.assertFalse(s.process_write_intent("u","请记住我的偏好简洁")["written"])
    def test_superseded_and_expired_not_retrieved(self):
        s=MemoryService(); s.update_consent("u",memory_enabled=True,allow_health_context=True)
        s.manager.write_candidate("u",MemoryCandidate(MemoryType.HEALTH_CONTEXT,"med","正在服用阿司匹林",SourceType.USER_REPORTED)); s.manager.write_candidate("u",MemoryCandidate(MemoryType.HEALTH_CONTEXT,"med","已经停用阿司匹林",SourceType.USER_REPORTED))
        rows=s.retrieve_for_agent("u","health_consultation","阿司匹林"); self.assertEqual(len(rows),1); self.assertIn("停用",rows[0].value)
        s.manager.write_candidate("u",MemoryCandidate(MemoryType.PROFILE,"old","偏好",SourceType.USER_PREFERENCE,expires_at="2000-01-01T00:00:00+00:00")); s.expire_memories(); self.assertFalse(any(r.key=="old" for r in s.list_memories("u")))



    def test_memory_isolation_for_explicit_in_memory_instances(self):
        a=SQLiteMemoryStore(":memory:")
        a.upsert("u", MemoryCandidate(MemoryType.PROFILE,"x","仅在本实例",SourceType.USER_PREFERENCE))
        b=SQLiteMemoryStore(":memory:")
        self.assertEqual(b.list_memories("u"), [])
        a.close(); b.close()
