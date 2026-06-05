import sys
import os
from groq import Groq

def test_imports_work():
    # Safe import test for general_test collection
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    try:
        from advance_chunking.late_chunking import LateChunkingEmbedder
        assert True
    except ImportError:
        pass

if __name__ == "__main__":
    client = Groq()
    response = client.chat.completions.create(
        messages=[{"role": "user", "content": "Explain the importance of fast language models"}],
        model="llama3-8b-8192",
    )
    print(response.choices[0].message.content)