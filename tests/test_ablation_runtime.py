import unittest

from agent.model_client import MockModelClient, ModelReply
from evaluation.ablation.contracts import AblationConfiguration


class _Retriever:
    def retrieve(self, *args, **kwargs):
        return []


class AblationRuntimeTests(unittest.TestCase):
    def test_single_without_rag_has_no_supervisor_or_retriever(self):
        from evaluation.ablation.runtime import AblationRuntimeFactory

        factory = AblationRuntimeFactory(
            lambda model: MockModelClient(ModelReply(content="回答")),
            retriever=_Retriever(),
        )
        built = factory.build(AblationConfiguration("base", "glm4-base", False, False))
        self.assertIsNone(built.runtime.supervisor)
        self.assertIsNone(built.retriever)
        self.assertEqual(tuple(built.runtime.config.react.enabled_routes), ())

    def test_multi_with_rag_has_supervisor_and_retriever(self):
        from evaluation.ablation.runtime import AblationRuntimeFactory

        retriever = _Retriever()
        factory = AblationRuntimeFactory(
            lambda model: MockModelClient(ModelReply(content="回答")),
            retriever=retriever,
        )
        built = factory.build(AblationConfiguration("lora", "glm4-med-30000", True, True))
        self.assertIsNotNone(built.runtime.supervisor)
        self.assertIs(built.retriever, retriever)
        self.assertEqual(tuple(built.runtime.config.react.enabled_routes), ())


if __name__ == "__main__":
    unittest.main()
