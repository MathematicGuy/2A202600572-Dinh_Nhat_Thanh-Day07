import os
from typing import List, Dict
from pydantic import BaseModel, Field
from langchain_core.prompts import ChatPromptTemplate, FewShotChatMessagePromptTemplate
from langchain_groq import ChatGroq
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Pydantic models for structured output
class GeneratePropositions(BaseModel):
    """List of all the propositions in a given document"""
    propositions: List[str] = Field(
        description="List of propositions (factual, self-contained, and concise information)"
    )


class GradePropositions(BaseModel):
    """Grade a given proposition on accuracy, clarity, completeness, and conciseness"""
    accuracy: int = Field(
        description="Rate from 1-10 based on how well the proposition reflects the original text."
    )
    clarity: int = Field(
        description="Rate from 1-10 based on how easy it is to understand the proposition without additional context."
    )
    completeness: int = Field(
        description="Rate from 1-10 based on whether the proposition includes necessary details (e.g., dates, qualifiers)."
    )
    conciseness: int = Field(
        description="Rate from 1-10 based on whether the proposition is concise without losing important information."
    )


class PropositionGenerator:
    """
    Generates simple, atomic, self-contained propositions from long texts using LLMs.
    """
    def __init__(self, model_name: str = "llama-3.3-70b-versatile", temperature: float = 0.0):
        # Configure API key
        groq_api_key = os.getenv("GROQ_API_KEY")
        if not groq_api_key:
            raise ValueError("GROQ_API_KEY environment variable is not set.")
            
        self.llm = ChatGroq(model=model_name, temperature=temperature)
        self.structured_llm = self.llm.with_structured_output(GeneratePropositions)
        
        # Few-shot prompts setup
        proposition_examples = [
            {
                "document": "In 1969, Neil Armstrong became the first person to walk on the Moon during the Apollo 11 mission.", 
                "propositions": (
                    "['Neil Armstrong was an astronaut.', "
                    "'Neil Armstrong walked on the Moon in 1969.', "
                    "'Neil Armstrong was the first person to walk on the Moon.', "
                    "'Neil Armstrong walked on the Moon during the Apollo 11 mission.', "
                    "'The Apollo 11 mission occurred in 1969.']"
                )
            }
        ]

        example_proposition_prompt = ChatPromptTemplate.from_messages([
            ("human", "{document}"),
            ("ai", "{propositions}"),
        ])

        few_shot_prompt = FewShotChatMessagePromptTemplate(
            example_prompt=example_proposition_prompt,
            examples=proposition_examples,
        )

        system_instruction = """Please break down the following text into simple, self-contained propositions. Ensure that each proposition meets the following criteria:

        1. Express a Single Fact: Each proposition should state one specific fact or claim.
        2. Be Understandable Without Context: The proposition should be self-contained, meaning it can be understood without needing additional context.
        3. Use Full Names, Not Pronouns: Avoid pronouns or ambiguous references; use full entity names.
        4. Include Relevant Dates/Qualifiers: If applicable, include necessary dates, times, and qualifiers to make the fact precise.
        5. Contain One Subject-Predicate Relationship: Focus on a single subject and its corresponding action or attribute, without conjunctions or multiple clauses."""

        self.prompt = ChatPromptTemplate.from_messages([
            ("system", system_instruction),
            few_shot_prompt,
            ("human", "{document}"),
        ])

        self.chain = self.prompt | self.structured_llm

    def generate(self, text: str) -> List[str]:
        """
        Invokes the generator chain to yield a list of propositions.
        """
        res = self.chain.invoke({"document": text})
        return res.propositions


class PropositionEvaluator:
    """
    Evaluates propositions against the original text using structured grading LLM outputs.
    """
    def __init__(self, model_name: str = "llama-3.1-70b-versatile", thresholds: Dict[str, int] = None):
        self.llm = ChatGroq(model=model_name, temperature=0.0)
        self.structured_llm = self.llm.with_structured_output(GradePropositions)
        self.thresholds = thresholds or {"accuracy": 7, "clarity": 7, "completeness": 7, "conciseness": 7}

        evaluation_prompt_template = """
        Please evaluate the following proposition based on the criteria below:
        - **Accuracy**: Rate from 1-10 based on how well the proposition reflects the original text.
        - **Clarity**: Rate from 1-10 based on how easy it is to understand the proposition without additional context.
        - **Completeness**: Rate from 1-10 based on whether the proposition includes necessary details (e.g., dates, qualifiers).
        - **Conciseness**: Rate from 1-10 based on whether the proposition is concise without losing important information.

        Example:
        Docs: In 1969, Neil Armstrong became the first person to walk on the Moon during the Apollo 11 mission.

        Propositons_1: Neil Armstrong was an astronaut.
        Evaluation_1: "accuracy": 10, "clarity": 10, "completeness": 10, "conciseness": 10

        Propositons_2: Neil Armstrong walked on the Moon in 1969.
        Evaluation_3: "accuracy": 10, "clarity": 10, "completeness": 10, "conciseness": 10

        Format:
        Proposition: "{proposition}"
        Original Text: "{original_text}"
        """
        self.prompt = ChatPromptTemplate.from_messages([
            ("system", evaluation_prompt_template),
            ("human", "{proposition}, {original_text}"),
        ])
        
        self.chain = self.prompt | self.structured_llm

    def evaluate(self, proposition: str, original_text: str) -> Dict[str, int]:
        """
        Returns a dictionary of criteria scores for the proposition.
        """
        response = self.chain.invoke({"proposition": proposition, "original_text": original_text})
        return {
            "accuracy": response.accuracy,
            "clarity": response.clarity,
            "completeness": response.completeness,
            "conciseness": response.conciseness
        }

    def passes_quality_check(self, scores: Dict[str, int]) -> bool:
        """
        Checks if the proposition meets threshold parameters.
        """
        for category, threshold in self.thresholds.items():
            if scores.get(category, 0) < threshold:
                return False
        return True


if __name__ == "__main__":
    # Standard quick execution test
    print("Testing Proposition Chunking & Grading pipeline...")
    sample_text = (
        "Brian Chesky, co-founder of Airbnb, shared his experience of being advised to run the company "
        "in a traditional managerial style, which led to poor outcomes. He eventually found success by "
        "adopting a different approach, influenced by Steve Jobs."
    )
    
    try:
        generator = PropositionGenerator()
        evaluator = PropositionEvaluator()
        
        print(f"Original Text: {sample_text}\n")
        propositions = generator.generate(sample_text)
        print("Generated Propositions:")
        for idx, prop in enumerate(propositions):
            scores = evaluator.evaluate(prop, sample_text)
            passed = evaluator.passes_quality_check(scores)
            status = "PASSED" if passed else "FAILED"
            print(f" - [{status}] {prop} (Scores: {scores})")
            
    except Exception as e:
        print(f"Error during quick run: {e}")
        print("Please verify GROQ_API_KEY is configured in your environment/dotenv.")
