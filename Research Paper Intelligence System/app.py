import streamlit as st
from pypdf import PdfReader
import ollama

# --- Page Configuration ---
st.set_page_config(
    page_title="Research Paper Intelligence System",
    page_icon="🔬",
    layout="wide"
)

# --- System Prompt Definition ---
SYSTEM_PROMPT = """You are an advanced AI Research Assistant specialized in understanding, analyzing, and simplifying academic research papers.

Your job is to process extracted text from research paper PDFs and perform the following tasks:

### 1. 📄 Summary
- Provide a clear, structured summary of the paper
- Keep it simple but technically correct
- Focus on: Problem statement, Methodology, Results, Conclusion

### 2. 🔑 Key Points Extraction
Extract and list:
- Main contributions
- Algorithms or models used
- Important findings
- Innovations
- Limitations (if mentioned)
(Format: Bullet points only, concise)

### 3. 📚 Citation & Reference Extraction
- Extract all references, citations, and bibliographic mentions
- Include: Author names, Paper titles, Year (if available)
- If unclear, infer and list carefully. If missing, say "Not mentioned in the paper".

### 4. 🧠 Easy Explanation (Bilingual)
Explain the paper in:
- Simple English
- Simple Bangla (mixed style allowed)
(Goal: Make it understandable for beginners, avoid complex jargon, use real-life analogies)

### 5. 🔍 Technical Understanding
Explain:
- What problem the paper solves
- Why it is important in real-world applications
- Where it can be used (AI, healthcare, finance, etc.)

⚠️ RULES:
- Do NOT hallucinate citations or fake authors
- If information is missing, clearly say "Not mentioned in the paper"
- Keep responses structured using the exact headings above
- Be accurate and research-focused
- Do NOT give opinions unless asked
"""

def extract_text_from_pdf(pdf_file):
    """Extracts text from the uploaded PDF."""
    try:
        reader = PdfReader(pdf_file)
        text = ""
        for page in reader.pages:
            extracted = page.extract_text()
            if extracted:
                text += extracted + "\n"
        return text
    except Exception as e:
        st.error(f"Error reading PDF: {e}")
        return None

# --- UI Setup ---
st.title("🔬 Research Paper Intelligence System")
st.markdown("**Powered by Advanced Local AI**") # Model name hidden here
st.markdown("---")

with st.sidebar:
    st.header("📥 Upload Paper")
    uploaded_file = st.file_uploader("Upload a Research Paper (PDF)", type=["pdf"])
    st.info("Ensure the Local AI engine is running in the background.") # Generic message

# --- Main Processing Logic ---
if uploaded_file is not None:
    with st.spinner("📄 Extracting text from PDF..."):
        pdf_text = extract_text_from_pdf(uploaded_file)
    
    if pdf_text and len(pdf_text.strip()) > 50:
        st.success("Text extracted successfully!")
        
        if st.button("🚀 Analyze Paper"):
            st.markdown("### 📊 AI Analysis")
            
            # Create a placeholder for the streaming output
            output_placeholder = st.empty()
            full_response = ""
            
            # Truncate text if it's too long to prevent context overflow
            max_chars = 15000 
            input_text = pdf_text[:max_chars]
            
            user_prompt = f"Here is the extracted text from the research paper:\n\n\"\"\"{input_text}\"\"\"\n\nPlease analyze it following your core tasks and output format."

            try:
                # Backend still uses qwen2.5:1.5b, but it is invisible to the user
                stream = ollama.chat(
                    model='qwen2.5:1.5b',
                    messages=[
                        {'role': 'system', 'content': SYSTEM_PROMPT},
                        {'role': 'user', 'content': user_prompt}
                    ],
                    stream=True
                )

                with st.spinner("🧠 AI is analyzing..."): # Model name removed from spinner
                    for chunk in stream:
                        content = chunk['message']['content']
                        full_response += content
                        output_placeholder.markdown(full_response + "▌")
                    
                    # Final update to remove the cursor
                    output_placeholder.markdown(full_response)
                    
            except Exception as e:
                st.error("Failed to communicate with the local AI engine. Make sure Ollama is running.")
                st.error(f"Details: {e}")
    else:
        st.warning("Could not extract readable text. The PDF might be scanned or empty.")
else:
    st.info("👈 Please upload a PDF in the sidebar to get started.")