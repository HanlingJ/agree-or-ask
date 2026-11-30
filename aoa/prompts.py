"""Prompt templates of Agree-or-Ask, verbatim.

Placeholders: {caption} is the description that a sample reads or, when it reads both, the strict description followed by
"Second description:" and the type-aware one; {history} lists earlier sub-questions with the answers of the Perception Module;
{options} is empty for open questions; {fmt} is the answer format; {candidates} lists the distinct answers of the draw; {k} = m.
"""

# Perception Module: the two question-blind descriptions.
STRICT = ("Describe the image(s) in detail: objects, attributes, positions and relations, and transcribe all text, numbers, "
          "labels, axes and table entries exactly. Report only what is visible: do not solve, calculate or infer anything that is "
          "not drawn or written. For diagrams, list every label, number, unit and mark (right-angle marks, equal-length ticks, "
          "parallel marks, arcs) and say exactly which point, segment or angle each one belongs to.")

TYPE_AWARE = ("Describe the image(s) for someone who cannot see them. First say what kind of image it is (for example a geometry "
              "diagram, a chart or plot, a table, a map, a photo, a screenshot or a document). Then: for a diagram, list every point, "
              "line and shape and every label, number, unit and mark (right-angle marks, equal-length ticks, parallel marks, arcs), and "
              "say exactly which point, segment or angle each one belongs to; for a chart or plot, give the title, the axis labels and "
              "tick values and the legend, and read off every data value as precisely as you can; for a table, transcribe it row by row; "
              "for a photo or scene, describe the objects with their counts, colours, positions and relations. Transcribe all text and "
              "numbers exactly. Report what is shown: do not solve the problem or calculate anything that is not shown.")

SECOND = "\n\nSecond description:\n"          # joins the two descriptions when a call reads both

# Perception Module: the sub-question prompt of DRP. It holds the sub-question only (no question, options or answers).
SUBQUESTION = ("You are a professional visual analysis assistant. Please provide your analysis in JSON format with two parts:\n\n"
               "1. reasoning: Detailed analysis considering:\n"
               "   - Main visual elements in the image(s)\n"
               "   - Spatial relationships between these elements\n"
               "   - Any details that might help answer the question\n"
               "   - If multiple images, describe each and their relationships\n"
               "2. answer: Direct response to the question\n\n"
               "Question: {s}\n\n"
               "Please return your response in this format:\n"
               "```json\n"
               "{{\n"
               '    "reasoning": "detailed analysis process",\n'
               '    "answer": "your answer",\n'
               "}}\n"
               "```")

# Reasoning Module: decision of each sample in each draw.
DECISION = """You are answering a question about an image that you cannot see. A visual assistant can look at the image for you.
What you know so far:
Image description (written by the visual assistant, may be imprecise or incomplete):
{caption}
{history}
Question: {question}
{options}
First decide whether the information above is sufficient to answer the question with confidence.
- If it is sufficient, reply exactly in this format:
Decision: ANSWER
Final Answer: {fmt}
- If it is not sufficient, ask the visual assistant for the missing visual information. Ask at most {k} short, specific
questions about what is shown in the image (it cannot do calculations for you). Reply exactly in this format:
Decision: ASK
Question 1: ...
Question 2: ..."""

# Reasoning Module: the Questioner, when the samples answer but disagree. It reads both descriptions.
QUESTIONER = """You are answering a question about an image that you cannot see. A visual assistant can look at the image for you.
What you know so far:
Image description (written by the visual assistant, may be imprecise or incomplete):
{caption}
{history}
Question: {question}
{options}
Different lines of reasoning lead to different answers: {candidates}. Ask the visual assistant at most {k} short, specific questions about
what is shown in the image whose answers would decide between these candidates (it cannot do calculations for you). Do not mention the candidate answers or any value you expect in the questions. Reply exactly
in this format:
Question 1: ...
Question 2: ..."""

# Reasoning Module: forced answer after n rounds.
FORCED = """You are answering a question about an image that you cannot see. A visual assistant looked at the image for you.
Image description (may be imprecise or incomplete):
{caption}
{history}
Question: {question}
{options}
Give your best answer now, even if you are not certain. Reply in this format:
Final Answer: {fmt}"""

# Qwen3's early-stop text, appended when the thinking is not closed within the token budget.
EARLY_STOP = "\n\nConsidering the limited time by the user, I have to give the solution based on the thinking directly now.\n</think>\n\n"


def history_block(history):
    if not history:
        return ""
    return "Questions you asked and the visual assistant's answers:\n" + "".join(f"Q: {q}\nA: {a}\n" for q, a in history)
