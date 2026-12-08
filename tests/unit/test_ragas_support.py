"""Offline checks for the shared RAGAS evaluation adapter."""

from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import Mock, call, patch

from tests.evaluation import ragas_support


class RagasSupportTests(unittest.TestCase):
    def test_missing_index_is_rejected_before_initializing_models(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(FileNotFoundError, "Build it first"):
                ragas_support.create_catalog_retriever(Path(directory) / "missing")

    def test_evaluate_data_scores_twice_without_vertex_ai(self):
        data = {"user_input": ["question"], "reference": ["answer"],
                "retrieved_contexts": [["course"]]}
        dataset = object()
        llm = object()
        precision = object()
        recall = object()
        result = object()

        datasets = types.ModuleType("datasets")
        datasets.Dataset = types.SimpleNamespace(from_dict=Mock(return_value=dataset))
        openai = types.ModuleType("langchain_openai")
        openai.ChatOpenAI = Mock(return_value=llm)
        ragas = types.ModuleType("ragas")
        ragas.evaluate = Mock(return_value=result)
        metrics = types.ModuleType("ragas.metrics")
        metrics.LLMContextPrecisionWithReference = Mock(return_value=precision)
        metrics.LLMContextRecall = Mock(return_value=recall)
        chat_models = types.ModuleType("langchain_community.chat_models")
        chat_models.__path__ = []

        with patch.dict(sys.modules, {"datasets": datasets, "langchain_openai": openai,
                                      "ragas": ragas, "ragas.metrics": metrics,
                                      chat_models.__name__: chat_models}):
            sys.modules.pop(f"{chat_models.__name__}.vertexai", None)
            self.assertIs(ragas_support.evaluate_data(data), result)
            self.assertIs(ragas_support.evaluate_data(data), result)

        self.assertEqual(datasets.Dataset.from_dict.call_args_list, [call(data)] * 2)
        self.assertEqual(openai.ChatOpenAI.call_args_list, [call(model="gpt-4o-mini", temperature=0)] * 2)
        expected = call(dataset=dataset, metrics=[precision, recall], llm=llm, raise_exceptions=True)
        self.assertEqual(ragas.evaluate.call_args_list, [expected] * 2)


if __name__ == "__main__":
    unittest.main()
