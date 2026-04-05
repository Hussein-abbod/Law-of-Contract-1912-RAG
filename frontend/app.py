import gradio as gr
import requests

API_URL = "http://localhost:8000/query"

def ask_question(question):
    if not question.strip():
        return "Please enter a valid question.", ""

    try:
        response = requests.post(API_URL, json={"question": question})
        response.raise_for_status()
        data = response.json()
    except requests.exceptions.RequestException as e:
        return f"Error connecting to backend: {e}", ""

    answer = data.get("answer", "No answer found.")
    sources = data.get("sources", [])

    if "not found in the provided source" in answer.lower() or not sources:
        return answer, ""

    sources_formatted = "### Retrieved Context Sources:\n\n"
    for i, src in enumerate(sources):
        src_text = src.get("text", "").replace("\n", " ")
        chapter = src.get("chapter", "Unknown")
        section = src.get("section", "Unknown")
        page = src.get("page", "?")
        doc_source = src.get("source_document", "Unknown")

        sources_formatted += f"**Source {i+1}**\n"
        sources_formatted += f"- **Document**: {doc_source}\n"
        if chapter != "Unknown":
            sources_formatted += f"- **Chapter**: {chapter}\n"
        if section != "Unknown":
            sources_formatted += f"- **Section**: {section}\n"
        sources_formatted += f"- **Page**: {page}\n"
        sources_formatted += f"> \"{src_text}...\"\n\n"

    return answer, sources_formatted

with gr.Blocks(title="Legal RAG Search - Law of Contract") as demo:
    gr.Markdown("# ⚖️ Legal AI Assistant")
    gr.Markdown("Ask legal questions about the book **Law of Contract (1912)**. The system retrieves the most relevant passages and strictly references them.")
    
    with gr.Row():
        with gr.Column(scale=2):
            question_input = gr.Textbox(
                label="Your Question", 
                placeholder="E.g. What is the definition of a contract?",
                lines=2
            )
            submit_btn = gr.Button("Ask", variant="primary")
            
        with gr.Column(scale=3):
            answer_output = gr.Textbox(
                label="Answer", 
                lines=6, 
                interactive=False
            )
            sources_output = gr.Markdown(label="Sources")

    submit_btn.click(
        fn=ask_question,
        inputs=question_input,
        outputs=[answer_output, sources_output]
    )

    question_input.submit(
        fn=ask_question,
        inputs=question_input,
        outputs=[answer_output, sources_output]
    )

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=8501, share=False)
