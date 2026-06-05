import sys
import os
from unittest.mock import MagicMock

# Add project root directory to sys.path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Store original modules to prevent side-effects in other test suites
orig_torch = sys.modules.get('torch')
orig_transformers = sys.modules.get('transformers')

# Mock torch and transformers during import and execution of this module
sys.modules['torch'] = MagicMock()
sys.modules['transformers'] = MagicMock()

# Import the classes to test
from advance_chunking.late_chunking import LateChunkingEmbedder, PineconeRAGManager

def tearDownModule():
    # Immediately restore original modules after tests in this file have run
    if orig_torch is not None:
        sys.modules['torch'] = orig_torch
    else:
        sys.modules.pop('torch', None)

    if orig_transformers is not None:
        sys.modules['transformers'] = orig_transformers
    else:
        sys.modules.pop('transformers', None)

import unittest
from unittest.mock import patch
import numpy as np

class TestLateChunkingEmbedder(unittest.TestCase):

    @patch('transformers.AutoTokenizer')
    @patch('transformers.AutoModel')
    def setUp(self, mock_model, mock_tokenizer):
        self.mock_tok = MagicMock()
        mock_tokenizer.from_pretrained.return_value = self.mock_tok
        
        self.mock_mod = MagicMock()
        mock_model.from_pretrained.return_value = self.mock_mod
        
        self.embedder = LateChunkingEmbedder(model_name="jinaai/jina-embeddings-v2-small-en")

    def test_chunk_text_by_sentences(self):
        text = "Hello world. This is a test! What about this?"
        chunks = self.embedder.chunk_text_by_sentences(text)
        self.assertEqual(len(chunks), 3)
        self.assertEqual(chunks[0]["text"], "Hello world.")
        self.assertEqual(chunks[1]["text"], "This is a test!")
        self.assertEqual(chunks[2]["text"], "What about this?")

    def test_embed_late_chunking(self):
        offsets = [(0, 0)] + [(i*5, (i+1)*5) for i in range(8)] + [(0, 0)]
        
        mock_offset_mapping = MagicMock()
        mock_offset_mapping.__getitem__.return_value.cpu.return_value.numpy.return_value = offsets
        
        self.mock_tok.return_value = {
            "input_ids": MagicMock(),
            "attention_mask": MagicMock(),
            "offset_mapping": mock_offset_mapping
        }
        
        mock_tensor = MagicMock()
        self.embedder.model.return_value = (mock_tensor,)
        
        mock_tensor.__getitem__.return_value = mock_tensor
        mock_tensor.mean.return_value = mock_tensor
        mock_tensor.__truediv__.return_value = mock_tensor
        mock_tensor.cpu.return_value.tolist.return_value = [0.1] * 768
    
        chunks = [
            {"start_char": 0, "end_char": 20, "text": "Hello world. This is"},
            {"start_char": 20, "end_char": 40, "text": "a test! What about"}
        ]
        
        embeddings = self.embedder.embed_late_chunking("Hello world. This is a test! What about this?", chunks)
        self.assertEqual(len(embeddings), 2)
        self.assertEqual(len(embeddings[0]), 768)


class TestPineconeRAGManager(unittest.TestCase):

    @patch('advance_chunking.late_chunking.Pinecone')
    def setUp(self, mock_pinecone_class):
        self.mock_pc = MagicMock()
        mock_pinecone_class.return_value = self.mock_pc
        self.manager = PineconeRAGManager(api_key="fake-key")

    def test_create_index_if_not_exists_new(self):
        self.mock_pc.list_indexes.return_value = []
        self.manager.create_index_if_not_exists("new-index", dimension=768)
        self.mock_pc.create_index.assert_called_once()

    def test_create_index_if_not_exists_already(self):
        mock_index = MagicMock()
        mock_index.name = "existing-index"
        self.mock_pc.list_indexes.return_value = [mock_index]
        self.manager.create_index_if_not_exists("existing-index", dimension=768)
        self.mock_pc.create_index.assert_not_called()

    def test_upsert_rag_chunks(self):
        mock_index_instance = MagicMock()
        self.mock_pc.Index.return_value = mock_index_instance
        
        chunks = [{"text": "Chunk 1 content"}, {"text": "Chunk 2 content"}]
        embeddings = [[0.1]*768, [0.2]*768]
        
        self.manager.upsert_rag_chunks("test-index", "doc_1", chunks, embeddings)
        mock_index_instance.upsert.assert_called_once()

    def test_query_rag(self):
        mock_index_instance = MagicMock()
        self.mock_pc.Index.return_value = mock_index_instance
        mock_index_instance.query.return_value = {
            "matches": [
                {"id": "doc_1#chunk0", "score": 0.95, "metadata": {"text": "Chunk 1 content"}},
                {"id": "doc_1#chunk1", "score": 0.85, "metadata": {"text": "Chunk 2 content"}}
            ]
        }
        
        results = self.manager.query_rag("test-index", [0.1]*768, top_k=2)
        self.assertEqual(len(results), 2)
        self.assertEqual(results[0]["text"], "Chunk 1 content")
        self.assertEqual(results[0]["score"], 0.95)

    def test_delete_document_chunks(self):
        mock_index_instance = MagicMock()
        self.mock_pc.Index.return_value = mock_index_instance
        
        self.manager.delete_document_chunks("test-index", "doc_1")
        mock_index_instance.delete.assert_called_once_with(filter={"doc_id": {"$eq": "doc_1"}}, namespace="default")


if __name__ == "__main__":
    unittest.main()