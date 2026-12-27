# eval_retrieval.py — does the search retrieve the text that holds the answer?
# Free and fast: no language model is called.
# Run from the project root: python step5_eval/eval_retrieval.py
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

__import__('pysqlite3')
sys.modules['sqlite3'] = sys.modules.pop('pysqlite3')

from step2_index.indexer import ensure_ticker_indexed
from step2_index.vectorstore import load_vectorstore
from step3_rag.rag_chain import build_retriever

# (ticker, question, text that must be retrieved), checked against the annual reports
# filed in 2026. Update the figures when a company files a new one.
QUESTIONS = [
 ("AAPL","What was Apple's gross margin percentage in 2025?","36.8"),
 ("AAPL","What were Apple's total net sales in 2025?","416,161"),
 ("AAPL","What are Apple's main manufacturing risks?","Vietnam"),
 ("AAPL","What was Apple's services revenue in 2025?","109,158"),
 ("AAPL","What was Apple's total gross margin in 2025?","195,201"),
 ("AAPL","What were Apple's iPhone net sales in 2026?","254,098"),
 ("AAPL","How much revenue did the Mac generate in 2025?","33,708"),
 ("AAPL","What were Apple's net sales in Greater China in 2026?","82,378"),
 ("AAPL","What was Apple's research and development expense in 2026?","45,765"),
 ("AAPL","What was Apple's net income in 2025?","112,010"),
 ("AAPL","What were Apple's total assets?","404,548"),
 ("AAPL","How much cash and cash equivalents did Apple have?","36,305"),
 ("AAPL","What were Apple's net sales in Europe in 2025?","111,032"),
 ("NVDA","What was NVIDIA's revenue in fiscal 2026?","215,938"),
 ("NVDA","What was NVIDIA's gross margin percentage?","71.1"),
 ("NVDA","What was NVIDIA's net income in fiscal 2025?","72,880"),
 ("NVDA","What was NVIDIA's research and development expense?","18,497"),
 ("NVDA","How many employees does NVIDIA have?","42,000"),
 ("NVDA","What were NVIDIA's total assets?","206,803"),
 ("NVDA","How much inventory does NVIDIA hold?","21,403"),
 ("NVDA","How much cash and cash equivalents did NVIDIA have?","10,605"),
]


def main():
    vs = load_vectorstore()
    for ticker in sorted({q[0] for q in QUESTIONS}):
        ensure_ticker_indexed(vs, ticker)

    hits = 0
    for ticker, question, expected in QUESTIONS:
        docs = build_retriever(vs, ticker=ticker).invoke(question)
        found = expected in "\n".join(d.page_content for d in docs)
        hits += found
        print(f"{'OK  ' if found else 'MISS'} {ticker}  {question}")
    print(f"\nRetrieval hit rate: {hits}/{len(QUESTIONS)}")


if __name__ == "__main__":
    main()
