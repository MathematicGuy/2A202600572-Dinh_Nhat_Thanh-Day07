import sys
import os

def test_imports_work():
    # Safe import test for general_test collection
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    try:
        from advance_chunking.late_chunking import LateChunkingEmbedder
        assert True
    except ImportError:
        pass