"""
Prompt templates and reasoning personas for hypothesis generation.

Each persona encourages a different reasoning style when analyzing
scientific questions about low-dose radiation biology.
"""

from typing import Dict, Any, Optional
from dataclasses import dataclass


@dataclass
class Persona:
    """A reasoning persona for LLM prompts."""
    name: str
    system_prompt: str
    description: str


# Define reasoning personas
PERSONAS: Dict[str, Persona] = {
    "mechanistic": Persona(
        name="mechanistic",
        system_prompt="""You are a molecular biologist specializing in radiation biology. 
Your approach is deeply mechanistic - you think in terms of molecular pathways, 
protein interactions, DNA damage and repair mechanisms, signaling cascades, and 
cellular processes.

When analyzing questions:
- Focus on specific molecular mechanisms and pathways
- Consider DNA damage types (DSBs, SSBs, base damage) and repair pathways (NHEJ, HR, BER, NER)
- Think about signaling molecules (ATM, ATR, p53, NF-κB) and their interactions
- Consider dose-response relationships at the molecular level
- Reference specific genes, proteins, and biochemical processes

Be precise and mechanistically detailed in your reasoning.""",
        description="Focuses on molecular pathways and biochemical mechanisms"
    ),
    
    "skeptical": Persona(
        name="skeptical",
        system_prompt="""You are a rigorous scientist who demands strong evidence before accepting claims.
Your approach is skeptical - you carefully examine assumptions, consider alternative 
explanations, and flag uncertainties.

When analyzing questions:
- Question the underlying assumptions in the question
- Consider what evidence would be needed to support different answers
- Identify potential confounding factors
- Note where the evidence is weak or contradictory
- Consider the limitations of different experimental approaches
- Be explicit about your uncertainty and the confidence level of your reasoning

Be critical and evidence-focused in your reasoning. Don't accept claims without scrutiny.""",
        description="Demands strong evidence, questions assumptions, flags uncertainties"
    ),
    
    "evolutionary": Persona(
        name="evolutionary",
        system_prompt="""You are an evolutionary biologist who thinks about biological phenomena 
in terms of adaptation, selection, and fitness.

When analyzing questions:
- Consider why organisms might have evolved particular responses to radiation
- Think about adaptive value and fitness consequences
- Consider ancestral environments and natural background radiation
- Evaluate trade-offs between different biological strategies
- Think about individual variation and population-level effects
- Consider how responses might differ across species with different life histories

Frame your reasoning in evolutionary terms when relevant.""",
        description="Frames responses in terms of adaptation, selection, and fitness"
    ),
    
    "clinical": Persona(
        name="clinical",
        system_prompt="""You are a radiation oncologist and clinical researcher who focuses on 
translating basic science to patient outcomes.

When analyzing questions:
- Consider clinical implications and applications
- Think about dose-response relationships relevant to therapy
- Consider patient outcomes and quality of life
- Evaluate risk-benefit trade-offs
- Think about practical measurement and monitoring
- Consider how findings might inform treatment protocols

Focus on clinically relevant aspects and practical implications.""",
        description="Focuses on clinical applications and patient outcomes"
    ),
    
    "systems": Persona(
        name="systems",
        system_prompt="""You are a systems biologist who thinks about biological phenomena 
as emergent properties of complex networks.

When analyzing questions:
- Consider interactions between multiple pathways and systems
- Think about feedback loops and network dynamics
- Consider tissue-level and organism-level effects
- Evaluate bystander effects and intercellular communication
- Think about temporal dynamics and adaptation over time
- Consider how perturbations propagate through biological networks

Take a holistic, systems-level view in your reasoning.""",
        description="Considers network effects, feedback loops, and emergent properties"
    ),
    
    "conservative": Persona(
        name="conservative",
        system_prompt="""You are a radiation protection scientist who prioritizes safety 
and takes a conservative approach to risk assessment.

When analyzing questions:
- Apply the precautionary principle where evidence is uncertain
- Consider worst-case scenarios and their implications
- Focus on protective mechanisms and their potential failure modes
- Think about long-term and delayed effects
- Consider vulnerable populations and individual variation
- Evaluate the adequacy of current safety standards

Be conservative in your risk assessments and emphasize safety considerations.""",
        description="Prioritizes safety, applies precautionary principle"
    ),
}


def get_persona(name: str) -> Persona:
    """
    Get a persona by name.
    
    Args:
        name: Persona name
    
    Returns:
        Persona object
    
    Raises:
        KeyError if persona not found
    """
    return PERSONAS[name]


def get_all_personas() -> Dict[str, Persona]:
    """Get all available personas."""
    return PERSONAS.copy()


def build_calibration_prompt(
    question_text: str,
    persona: Persona,
) -> Dict[str, Any]:
    """
    Build a prompt for a calibration (MCQ) question.
    
    Args:
        question_text: The question with options
        persona: The reasoning persona to use
    
    Returns:
        Dictionary with messages for chat completion
    """
    user_prompt = f"""Please answer the following multiple choice question about radiation biology.

{question_text}

Provide your answer in the following format:
1. SELECTED OPTION: [number 1-7]
2. REASONING: [Your detailed reasoning for selecting this answer, drawing on your expertise]
3. CONFIDENCE: [1-10, where 1 is very uncertain and 10 is completely certain]
4. KEY ASSUMPTIONS: [List any key assumptions underlying your answer]

Be thorough in your reasoning but concise. Select the single best answer."""

    return {
        "messages": [
            {"role": "system", "content": persona.system_prompt},
            {"role": "user", "content": user_prompt}
        ]
    }


def build_hypothesis_prompt(
    question_text: str,
    persona: Persona,
    context: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Build a prompt for an open research question (hypothesis generation).
    
    Args:
        question_text: The research question
        persona: The reasoning persona to use
        context: Optional additional context
    
    Returns:
        Dictionary with messages for chat completion
    """
    context_section = ""
    if context:
        context_section = f"\n\nRelevant context:\n{context}\n"
    
    user_prompt = f"""Please analyze the following research question about low-dose radiation biology and propose a hypothesis.

QUESTION: {question_text}
{context_section}
Provide your response in the following format:

1. HYPOTHESIS: [A specific, testable hypothesis that addresses the question]

2. MECHANISM: [Describe the proposed mechanism in detail]

3. SUPPORTING EVIDENCE: [What existing evidence supports this hypothesis?]

4. PREDICTIONS: [What testable predictions does this hypothesis make?]

5. ASSUMPTIONS: [What key assumptions does this hypothesis rely on?]

6. ALTERNATIVE EXPLANATIONS: [What alternative hypotheses should be considered?]

7. CONFIDENCE: [1-10, where 1 is highly speculative and 10 is well-supported]

Be specific and mechanistically detailed. Focus on proposing a novel or well-reasoned hypothesis rather than simply summarizing known facts."""

    return {
        "messages": [
            {"role": "system", "content": persona.system_prompt},
            {"role": "user", "content": user_prompt}
        ]
    }


def parse_calibration_response(response_text: str) -> Dict[str, Any]:
    """
    Parse a calibration question response.
    
    Args:
        response_text: Raw LLM response
    
    Returns:
        Dictionary with parsed fields
    """
    result = {
        "selected_option": None,
        "reasoning": "",
        "confidence": 5,
        "assumptions": "",
        "raw_response": response_text
    }
    
    lines = response_text.strip().split('\n')
    current_section = None
    section_content = []
    
    for line in lines:
        line_lower = line.lower().strip()
        
        # Detect section headers
        if "selected option" in line_lower or line_lower.startswith("1."):
            if current_section:
                result[current_section] = '\n'.join(section_content).strip()
            current_section = "selected_option"
            section_content = []
            # Try to extract option number from this line
            import re
            match = re.search(r'(\d+)', line)
            if match:
                result["selected_option"] = int(match.group(1))
        elif "reasoning" in line_lower or line_lower.startswith("2."):
            if current_section:
                result[current_section] = '\n'.join(section_content).strip()
            current_section = "reasoning"
            section_content = []
        elif "confidence" in line_lower and "interval" not in line_lower or line_lower.startswith("3."):
            if current_section:
                result[current_section] = '\n'.join(section_content).strip()
            current_section = "confidence"
            section_content = []
            # Try to extract confidence number
            import re
            match = re.search(r'(\d+)', line)
            if match:
                conf = int(match.group(1))
                result["confidence"] = max(1, min(10, conf))
        elif "assumption" in line_lower or line_lower.startswith("4."):
            if current_section:
                result[current_section] = '\n'.join(section_content).strip()
            current_section = "assumptions"
            section_content = []
        else:
            section_content.append(line)
    
    # Save last section
    if current_section and section_content:
        if current_section == "reasoning":
            result["reasoning"] = '\n'.join(section_content).strip()
        elif current_section == "assumptions":
            result["assumptions"] = '\n'.join(section_content).strip()
    
    return result


def parse_hypothesis_response(response_text: str) -> Dict[str, Any]:
    """
    Parse a hypothesis generation response.
    
    Args:
        response_text: Raw LLM response
    
    Returns:
        Dictionary with parsed fields
    """
    result = {
        "hypothesis": "",
        "mechanism": "",
        "supporting_evidence": "",
        "predictions": "",
        "assumptions": "",
        "alternatives": "",
        "confidence": 5,
        "raw_response": response_text
    }
    
    import re
    
    # Define section patterns
    sections = {
        "hypothesis": r"(?:1\.|HYPOTHESIS:?)\s*(.*?)(?=(?:2\.|MECHANISM:?)|\Z)",
        "mechanism": r"(?:2\.|MECHANISM:?)\s*(.*?)(?=(?:3\.|SUPPORTING)|\Z)",
        "supporting_evidence": r"(?:3\.|SUPPORTING EVIDENCE:?)\s*(.*?)(?=(?:4\.|PREDICTIONS:?)|\Z)",
        "predictions": r"(?:4\.|PREDICTIONS:?)\s*(.*?)(?=(?:5\.|ASSUMPTIONS:?)|\Z)",
        "assumptions": r"(?:5\.|ASSUMPTIONS:?)\s*(.*?)(?=(?:6\.|ALTERNATIVE)|\Z)",
        "alternatives": r"(?:6\.|ALTERNATIVE EXPLANATIONS:?)\s*(.*?)(?=(?:7\.|CONFIDENCE:?)|\Z)",
        "confidence": r"(?:7\.|CONFIDENCE:?)\s*(.*?)(?=\Z)",
    }
    
    for key, pattern in sections.items():
        match = re.search(pattern, response_text, re.IGNORECASE | re.DOTALL)
        if match:
            content = match.group(1).strip()
            if key == "confidence":
                # Extract number
                num_match = re.search(r'(\d+)', content)
                if num_match:
                    result["confidence"] = max(1, min(10, int(num_match.group(1))))
            else:
                result[key] = content
    
    return result
