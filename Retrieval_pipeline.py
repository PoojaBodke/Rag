from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage

load_dotenv()
persistent_directory= "db/chroma_db"
embedding_model = OpenAIEmbeddings(model="text-embedding-3-small")

db= Chroma(
    persist_directory=persistent_directory,
    embedding_function=embedding_model,
    collection_metadata={"hnsw:space": "cosine"}
)

query = "How much did Microsoft pay to acquire GitHub?"

retriever=db.as_retriever(search_kwargs={"k":5})

relevant_docs= retriever.invoke(query)

print(f"User Query: {query}")
print("--Context--")
for i,doc in enumerate(relevant_docs, 1):
    print(f"Document{i}:\n{doc.page_content}\n")

#Combine the query and the relevant document content
combined_input =f"""Based on the following document, please answer the question:{query}

Documents:
{chr(10).join([f"-{doc.page_content}" for doc in relevant_docs])}

Please provide a clear, helpful answer using only the information from these documents. If you can't find the answer in the doc say "I don't have enough information to provide the answer"
"""
model=ChatOpenAI(model="gpt-4o")

message=[
    SystemMessage(content="You are a helpful assistant"),
    HumanMessage(content=combined_input)
]

result=model.invoke(message)
print("\n--Generated Response--")

print("Content Only")
print(result.content)

